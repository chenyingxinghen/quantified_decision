import csv

from config import pipeline as cfg
from core.data.industry import OTHER, load_industry_map, map_industry
from core.data.legacy_industry_map import map_legacy


def test_all_legacy_names_map_to_a_coarse_code():
    with open(cfg.DATA_DIR/'industry_map.csv', encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    valid = {r['coarse_category'] for r in rows if r['coarse_category'] not in ('其他', '')}
    legacy = [r['raw_industry'] for r in rows
              if r['coarse_category'] == '其他' and r['broad_category'] not in ('', '未分类')]
    assert legacy
    for name in legacy:
        code = map_legacy(name)
        assert code in valid, name


def test_current_scheme_names_are_untouched_by_legacy_map():
    # 现行 61 类内的名字（source_standard=code:XX）不走旧映射
    assert map_legacy('C39计算机、通信和其他电子设备制造业') is None
    assert map_legacy('A03畜牧业') is None
    mp = load_industry_map(scheme='coarse')
    assert map_industry('C39计算机、通信和其他电子设备制造业', mp) == 'C39'
    # 2012 申万旧代码（不在现行 61 类）则被对齐，G59 -> G58
    assert map_legacy('G59装卸搬运和仓储业') == 'G58'


def test_legacy_map_eliminates_other_for_early_years():
    mp = load_industry_map(scheme='coarse')
    legacy_names = ['交通运输仓储业-仓储业', '批发和零售贸易-化工材料批发业',
                    '制造业-纺织业-棉纺织业', '采掘业-煤炭采选业']
    for name in legacy_names:
        assert map_industry(name, mp) != OTHER
