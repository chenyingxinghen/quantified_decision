"""§33 staging 不改变整日数据或抽样对；不要求本地面板或 CUDA。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.experiments import return_path_full_train_perf as perf
from scripts.experiments.return_path_controls_loss import PAIR_COUNT, _sample_pairs, make_day_targets


@pytest.fixture
def bank():
    dates = ['2021-12-30', '2021-12-31', '2022-01-04', '2022-12-29']
    parts = [slice(0, 4), slice(4, 7), slice(7, 12), slice(12, 14)]
    raw = SimpleNamespace(dates=dates, parts=parts)
    truth = np.repeat(np.arange(14, dtype=np.float64)[:, None], 7, axis=1)
    truth[1] = truth[0]  # 成熟标签并列
    truth[12:, -1] = np.nan  # 只有路径更新
    rank = torch.arange(28, dtype=torch.float32).reshape(14, 2)
    windows = [SimpleNamespace(rank=rank[:7], raw=SimpleNamespace(parts=parts[:2])),
               SimpleNamespace(rank=rank[7:], raw=SimpleNamespace(parts=[slice(0, 5), slice(5, 7)]))]
    return SimpleNamespace(raw=raw, devices=windows, refs=[(0, 0), (0, 1), (1, 0), (1, 1)],
                           day_targets=make_day_targets(raw, truth, 'cpu'))


def test_packed_entries_match_legacy_in_shuffled_order(bank):
    order = [2, 0, 3, 1]
    rank_buffer = torch.full((256, 2), -1, dtype=torch.float32)
    pair_buffer = torch.full((4 * PAIR_COUNT, 2), -1, dtype=torch.long)
    for epoch in (1, 2):
        rank_buffer.fill_(-1)
        pair_buffer.fill_(-1)
        layout, r, p = perf.pack_block(bank, order, 27, epoch, rank_buffer, pair_buffer)
        assert r == layout[-1].rank.stop
        assert sum(entry.rank.stop - entry.rank.start for entry in layout) == 14
        assert [entry.day for entry in layout] == order
        for entry in layout:
            stride_bytes = rank_buffer.stride(0) * rank_buffer.element_size()
            assert (entry.rank.start * stride_bytes) % 256 == 0
            k, j = bank.refs[entry.day]
            window = bank.devices[k]
            torch.testing.assert_close(rank_buffer[entry.rank], window.rank[window.raw.parts[j]], rtol=0, atol=0)
            target = bank.day_targets[entry.day]
            pairs = _sample_pairs(len(target.rows), target.date_key, 27, epoch)
            actual = pair_buffer[entry.pairs].T
            assert np.array_equal(actual.numpy(), pairs)
            if pairs.size:
                assert actual.stride() == torch.from_numpy(pairs).stride()
                assert not torch.any(actual[0] == actual[1])
            else:
                assert actual.shape == (2, 0)
        assert torch.all(rank_buffer[r:] == -1)
        assert torch.all(pair_buffer[p:] == -1)


def test_packing_rejects_truncation(bank):
    with pytest.raises(ValueError, match='超出'):
        perf.pack_block(bank, [0], 7, 1, torch.empty(3, 2), torch.empty(PAIR_COUNT, 2, dtype=torch.long))
    with pytest.raises(ValueError, match='超出'):
        perf.pack_block(bank, [0], 7, 1, torch.empty(4, 2), torch.empty(0, 2, dtype=torch.long))


def test_staged_rank_replaces_only_the_cpu_rank_view(bank):
    window = bank.devices[1]
    rank = torch.zeros_like(window.rank[:5])
    histories = tuple(torch.full((3, 2), i) for i in range(4))
    window.inputs = lambda i, arch: (window.rank[window.raw.parts[i]], *histories) if arch == 'joint' else (window.rank,)
    staged = perf._StagedInputs(bank, 2, rank)
    result = staged.inputs(2, 'joint')
    assert result[0] is rank
    assert all(a is b for a, b in zip(result[1:], histories, strict=True))
    assert staged.inputs(2, 'rank') == (rank,)
    with pytest.raises(ValueError, match='训练日'):
        staged.inputs(0, 'joint')


def test_resident_targets_preserve_tensors_and_strides(bank, monkeypatch):
    monkeypatch.setattr(perf, 'check', lambda deadline: None)
    result = perf.resident_targets(bank, 'cpu', 0)
    for staged, reference in zip(result, bank.day_targets, strict=True):
        assert staged.date_key == reference.date_key
        for key in perf._TARGET_FIELDS:
            value = getattr(staged, key)
            original = getattr(reference, key)
            assert torch.equal(value, original)
            assert value.stride() == original.stride()


def test_prepared_updates_match_legacy_optimizer_trajectory(bank):
    from copy import deepcopy

    from scripts.experiments.return_path_controls_loss import step
    from scripts.experiments.return_path_full_train_bench import snapshot

    class Model(torch.nn.Linear):
        def forward(self, x):
            y = super().forward(x)
            return y[:, 0], y[:, 1:]

    def inputs(window, i):
        return (window.rank[window.raw.parts[i]],)

    for window in bank.devices:
        window.inputs = lambda i, arch, w=window: inputs(w, i)
    bank.inputs = lambda i, arch: inputs(bank.devices[bank.refs[i][0]], bank.refs[i][1])
    old = Model(2, 8)
    new = deepcopy(old)
    opt_old = torch.optim.AdamW(old.parameters())
    opt_new = torch.optim.AdamW(new.parameters())
    rank_buffer = torch.empty(256, 2)
    pair_buffer = torch.empty(4 * PAIR_COUNT, 2, dtype=torch.long)
    for epoch, order in enumerate(([2, 0, 3, 1], [3, 0, 1, 2]), 1):
        layout, _, _ = perf.pack_block(bank, order, 27, epoch, rank_buffer, pair_buffer)
        for entry in layout:
            i = entry.day
            prepared = perf._StagedInputs(bank, i, rank_buffer[entry.rank])
            a = step(old, opt_old, bank, bank.day_targets, i, arch='rank', loss='binned_gain',
                     pair_seed=27, epoch=epoch)
            b = perf.staged_step(new, opt_new, prepared, bank.day_targets, i, arch='rank',
                                 pairs=pair_buffer[entry.pairs].T)
            meta_a, state_a = snapshot(old, opt_old, a)
            meta_b, state_b = snapshot(new, opt_new, b)
            assert meta_a == meta_b and torch.equal(state_a, state_b)


def test_wall_clock_gate_counts_setup_and_replication():
    from scripts.experiments.return_path_full_train_bench import project

    def trials(*rates):
        return [{'block': 'shuffled', 'ms_per_update': rate} for rate in rates]

    timing = {'joint': trials(30, 20, 21, 29), 'rank': trials(13, 4, 5, 12)}
    assert project(timing, 3287, 220, 1)['worth_enabling']
    assert not project(timing, 3287, 220, 300)['worth_enabling']
    timing['rank'] = trials(13, 4, 15, 12)
    assert not project(timing, 3287, 220, 1)['worth_enabling']


def test_bench_stops_before_loading_data_when_training_is_active(monkeypatch):
    from scripts.experiments import return_path_full_train_bench as bench

    def unexpected():
        pytest.fail('不能在正式训练期间初始化 CUDA')

    monkeypatch.setattr(bench, 'active_trainers', lambda: [1234])
    monkeypatch.setattr(bench, 'configure_cuda', unexpected)
    with pytest.raises(RuntimeError, match='1234'):
        bench.run()

