from types import SimpleNamespace

import pytest
import torch

from scripts.experiments import return_path_controls as runner


def test_matrix_changes_only_one_stream_or_one_training_factor():
    cells = {x.name: x for x in runner.cells()}
    assert len(cells) == len(runner.cells()) == 13
    base = cells['base7']
    for label, field in [('init27', 'init'), ('order27', 'order'), ('pairs27', 'pairs')]:
        diffs = {k for k, v in vars(base).items() if k != 'name' and v != getattr(cells[label], k)}
        assert diffs == {field}
    for s in (7, 27):
        family = [c for c in cells.values() if c.init == c.order == c.pairs == s]
        assert {c.loss for c in family if c.arch == 'joint'} == {
            'continuous_equal', 'continuous_gain', 'binned_equal', 'binned_gain'}
        assert cells[f'rank{s}'].loss == cells[f'base{s}'].loss == 'binned_gain'


@pytest.mark.parametrize('winner', [2, 8])
def test_fixed_and_selected_snapshots_keep_the_actual_epoch_weights(monkeypatch, tmp_path, winner):
    class Counter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

    bank = SimpleNamespace(raw=SimpleNamespace(dates=['2022-01-04', '2022-01-05']), rank=torch.zeros(1))
    monkeypatch.setattr(runner, 'new_model', lambda *args: Counter())
    monkeypatch.setattr(runner, 'optimizer', lambda m: None)
    monkeypatch.setattr(runner, 'check', lambda deadline: None)
    monkeypatch.setattr(runner, 'gradient_probe', lambda *args, **kwargs: {})

    @torch.no_grad()
    def increment(model, *args, **kwargs):
        model.weight.add_(1)
        return torch.tensor([1., 1., 0., 0.1, 10., 8.])

    def check_snapshot(out, tag, model, dat, norms, cols, cell, info, epoch, val_ic, steps):
        assert model.weight.item() == epoch * len(steps)
        return {'epoch': epoch, 'updates': epoch * len(steps), 'checkpoint': tag}

    monkeypatch.setattr(runner, 'step', increment)
    monkeypatch.setattr(runner, 'checkpoint', check_snapshot)
    monkeypatch.setattr(runner, 'validation_ic', lambda m, *args: -abs(m.weight.item()/2 - winner))
    res = runner.train_cell(tmp_path / 'base7', runner.cells()[0], {'fit': bank, 'select': bank}, None, None,
                            [0, 1], [0, 1], None, None, {}, float('inf'))
    assert res['checkpoints']['fixed']['epoch'] == 8
    assert res['checkpoints']['best']['epoch'] == winner
    assert len(res['curve']) == winner + runner.PATIENCE
    assert (res['checkpoints']['best']['checkpoint'] == 'fixed') == (winner == 8)
