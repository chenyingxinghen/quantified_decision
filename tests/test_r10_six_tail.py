import numpy as np
import pandas as pd
from scripts.eval import audit_r10_six_tail as audit


def test_opposite_directions_ties_and_missing():
    data = audit.direction(np.array([2., 2., 3., 0.]), np.array([.1, -.1, -.5, np.nan]),
                           np.array([False, False, True, False]))
    assert data['all_pairs'] == 2 and data['all_hit'] == .25
    assert data['other_hit'] == .5 and data['delist_hit'] == 0
    assert np.isnan(audit.direction(np.array([1.]), np.array([np.nan]), np.array([False]))['all_hit'])


def test_omitted_winner_excludes_selected_and_lower_than_median():
    y = np.array([-.5, .2, np.nan, -.1, .18, .1, .19, .5])
    tail = np.array([True, True, True, False, False, True, True, False])
    hits = audit.tail_head(np.arange(5), tail, y, y == -.5, np.arange(8))
    assert [h['code'] for h in hits] == [0, 1, 2]
    assert hits[0]['omitted_winners'] == 1 and hits[0]['delisted']
    result = audit.price(np.arange(5), y, y == -.5, .02)
    assert np.isnan(result['excess']) and result['unknown'] == 1
    assert result['delisted'] == result['loss'] == 1 and result['gain'] == 2


def test_mature_reference_counts_use_full_signal_universe():
    y = np.zeros(301)
    y[-4:] = [.1, -.5, -.1, np.nan]
    frame = pd.DataFrame(dict(date='day', vol=np.arange(len(y)), r_10=y,
                              r10_reason=np.where(y == -.5, 'delisted', 'scheduled')))
    row = audit.refs.count_refs(frame).iloc[0]
    assert row['active'] == 300 and row['tail'] == 3 and row['delist'] == 1
    assert row['tail_pairs'] == row['opposite_pairs'] == 2
    assert row['refs'] == row['tail_gain_n'] == 1


def test_reference_switch_same_scale_gradient_and_fallback():
    import torch
    from scripts.experiments import train_r10_tail as train
    y = np.linspace(-.2, .2, 101)
    y[0] = np.nan
    valid = np.arange(1, 101)
    rows = slice(0, len(y))
    target = train.head.head_targets(y, [valid], np.arange(101), [rows])[0]
    tail = np.zeros(len(y), dtype=bool)
    tail[[0, 1, 5, 99, 100]] = True
    score = torch.zeros(len(y), requires_grad=True)
    stats = torch.zeros(2, dtype=torch.long)
    enriched = train.enrich(target, valid, y, tail)
    loss = train.tail_loss(score, rows, [enriched], 1, stats)
    assert stats.tolist() == [4, 1]
    original = train.head.head_loss(score, rows, [target], 1)
    torch.testing.assert_close(loss, original)
    loss.backward()
    assert score.grad[0] == score.grad[5] == 0
    assert score.grad[99] == score.grad[100] < score.grad[98] < 0
    tail[99:] = False
    fallback = train.enrich(target, valid, y, tail)
    mixed = train.tail_loss(score, rows, [fallback], 1, stats)
    assert stats.tolist() == [8, 1]
    torch.testing.assert_close(torch.autograd.grad(mixed, score)[0], torch.autograd.grad(original, score)[0])


def test_pilot_requires_both_years_and_same_day_pairs():
    from scripts.eval import audit_r10_tail_pilot as pilot
    d = pd.DataFrame([dict(year=year,seed=seed,date=day,arm=arm,ic=float(arm=='K20H5T'),
                           excess=float(arm=='K20H5T'),screen_excess=.25,screen_gain=1,
                           delist_hit=float(arm=='K20H5T'),other_hit=.5,all_hit=.5,
                           gain=1,loss=1,delisted=0,unknown=0,tail=0)
                      for year in pilot.PILOT for seed in (7,27) for day in (1,2)
                      for arm in ('K20H5T','K20H5','A')])
    tables, passed = pilot.compare(d)
    assert passed and tables['summary'].at['vs_screen','delta'] == .75
    d.loc[(d.year==2022)&(d.arm=='K20H5'),'excess'] = 1.1
    d.loc[(d.arm=='A')&(d.date==1),'excess'] = np.nan
    tables, passed = pilot.compare(d)
    assert not passed and tables['summary'].at['vs_A','n'] == 4
