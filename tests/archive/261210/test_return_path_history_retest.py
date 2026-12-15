from collections import Counter
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.experiments import return_path_history_retest as train
from scripts.experiments import return_path_history_retest_protocol as protocol
from scripts.experiments.return_path_joint_protocol import sha256


@pytest.fixture
def axis():
    return pd.bdate_range('2014-01-01', '2020-12-31').strftime('%Y-%m-%d')


@pytest.mark.parametrize('year', protocol.YEARS)
def test_earlier_fold_has_separate_signal_and_quote_bounds(axis, year):
    s, blocks = protocol.layout(axis, year)
    assert [v.days for v in s.values()] == [140, 44, 48]
    assert blocks[-1] == (s['fit'], s['fit'].end)
    assert [axis.get_loc(span.start) - axis.get_loc(span.warm) for span, _ in blocks] == [59]*4
    assert all(axis.get_loc(cap)-axis.get_loc(span.end) == 8 for span,cap in blocks[:-1])
    assert all(cap <= s['fit'].end for _,cap in blocks)
    assert axis.get_loc(s['select'].start) == axis.get_loc(s['fit'].end) + 1
    assert axis.get_loc(s['test'].start) == axis.get_loc(s['select'].end) + 1
    assert s['test'].end == axis[axis.searchsorted(f'{year}-12-31', side='right')-1]
    assert (s, blocks) == protocol.layout(axis[axis <= s['test'].end], year)


@pytest.mark.parametrize('year', [2016, 2021, 2022, 2025, 2026])
def test_other_years_fail_before_data_access(monkeypatch, year):
    monkeypatch.setattr(pd, 'read_parquet', lambda *a,**k: pytest.fail('访问了行情'))
    with pytest.raises(ValueError):
        protocol.calendar(year)


@pytest.mark.parametrize('seed', [7, 27])
def test_only_date_assignment_changes_not_order_or_maturity(axis, seed):
    splits, blocks = protocol.layout(axis, 2018)
    out = {pool:protocol.date_log(axis, blocks, seed, pool) for pool in protocol.POOLS}
    order = np.random.default_rng(seed)
    recent = axis[axis.slice_indexer(splits['fit'].start, splits['fit'].end)].tolist()
    for short,wide in zip(out['short'], out['wide'], strict=True):
        indices = order.permutation(138)
        assert short == [recent[j] for j in indices]
        assert len(set(wide)) == 138
        assert all(w == s for w,s,j in zip(wide,short,indices,strict=True) if j >= 132)
        assert all(w <= recent[j] for w,j in zip(wide,indices,strict=True))
    a,b = (Counter(d for ep in out[pool] for d in ep) for pool in protocol.POOLS)
    assert sum(a.values()) == sum(b.values()) == 1104
    assert Counter(a.values()) == {8:138}
    assert Counter(b.values()) == {8:6, 2:528}
    assert max(b) < splits['select'].start


def test_scoring_cannot_touch_test_before_the_global_barrier(monkeypatch):
    def not_locked():
        raise ValueError('second fit missing')
    monkeypatch.setattr(train, 'locked_inputs', not_locked)
    monkeypatch.setattr(train, 'score_fold', lambda *a: pytest.fail('读取了 test'))
    monkeypatch.setattr(train, 'admission', lambda: pytest.fail('启动了 GPU'))
    with pytest.raises(ValueError, match='second fit missing'):
        train.score()


def test_distinct_initial_weights_have_distinct_fingerprints():
    model = torch.nn.Linear(3, 1)
    before = train.initial_digest(model)
    copy = torch.nn.Linear(3, 1); copy.load_state_dict(model.state_dict())
    assert train.initial_digest(copy) == before
    copy.weight.detach().add_(1.)
    assert train.initial_digest(copy) != before


def test_both_fits_require_complete_matching_artifacts(tmp_path, monkeypatch, axis):
    def cal(year):
        s, blocks = protocol.layout(axis,year)
        return axis, s, blocks
    monkeypatch.setattr(protocol, 'calendar', cal)
    for year in protocol.YEARS:
        _, splits, blocks = cal(year)
        d=tmp_path/f'wf{year}'; d.mkdir()
        file=d/'locked'; file.write_bytes(b'fixture for SHA before any parquet is read')
        h=sha256(file)
        pt={'epoch':8,'updates':1104,'checkpoint':'locked','checkpoint_sha256':h,
            'select_scores':'locked','select_sha256':h}
        groups = {p:{c.name:{'config':asdict(c),'schedule':protocol.date_log(axis,blocks,c.order,p),
                     'point':pt,'initial_state_sha256':str(c.init)} for c in train.cells() if c.name in protocol.NAMES}
                  for p in protocol.POOLS}
        m={'protocol':protocol.PROTOCOL,'year':year,'fixed_updates':1104,'ranges':{k:asdict(v) for k,v in splits.items()},
           'cells':groups,'source_sha256':protocol.source_hashes(),'predecessor_sha256':h}
        (d/'fit.json').write_text(json.dumps(m),encoding='utf-8')
    assert set(protocol.locked_inputs(tmp_path)) == set(protocol.YEARS)
    m['cells']['wide']['base7']['schedule'][0][0] = splits['test'].start
    (d/'fit.json').write_text(json.dumps(m),encoding='utf-8')
    with pytest.raises(ValueError, match='更新数'):
        protocol.locked_inputs(tmp_path)
    (file).write_bytes(b'wrong')
    with pytest.raises(ValueError, match='SHA-256'):
        protocol.locked_inputs(tmp_path)
