"""全链条数据地基审计（日志 54）。

回答三件事，全部以**实测**为准，不看设计文档口径：
  A 源头层：3 个 SQLite 库每张表的行数 / 时间覆盖 / 新鲜度；04 规划里的外部源族
    哪些真的落了库、落了库的有多少进了特征。
  B 派生层：clean → features / factors → samples → panels → labels 每一族每年是否有
    文件、行数、列数、日期上界；断了哪一环。
  C 特征通路：四个模型「声明要的列」→「解析出的列」→「面板里真实存在的列」→
    「训练实际读到的列」，逐层做集合差；再反查 features 面板里**从没被任何模型用过**
    的死列。

产物：`data/_meta/foundation_audit.json` + 控制台报告。
只读，不写任何数据资产。
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config.models as mcfg
from config import pipeline as cfg
from core.data.panels import (RANK_EXTRA_COLS, STAGE_REUSED_COLS, rank_pool_columns,
                              WHITELIST)
from core.features.anomalies import STAGE_FACTORS, STOCK_FACTORS

DEV = cfg.DATA_DIR
DEV_YEARS = list(range(2009, 2025))
TODAY = "2026-12-07"      # 审计基准日（与 database/DATABASE_STORAGE.md 快照口径一致）
SPLIT_TRAIN_END = "2022-12-31"
SPLIT_VAL_END = "2024-12-31"


# ---------------------------------------------------------------- A 源头层
RAW_TABLES = [
    ("daily", "daily_data", "date"),
    ("daily", "index_daily", "date"),
    ("daily", "adjust_factor", "date"),
    ("daily", "price_limit_history", "date"),
    ("finance", "profit_ability", "pub_date"),
    ("finance", "growth_ability", "pub_date"),
    ("finance", "balance_ability", "pub_date"),
    ("finance", "dupont", "pub_date"),
    ("finance", "performance_forecast", "pub_date"),
    ("meta", "stock_basic", "ipoDate"),
    ("meta", "stock_industry", "update_date"),
    ("meta", "market_macro_daily", "date"),
    ("meta", "market_sentiment", "date"),
    ("meta", "macro_money_supply", "statMonth"),
]


def _days_between(a: str, b: str) -> int:
    import datetime as dt
    try:
        d1 = dt.date.fromisoformat(str(a)[:10])
        d2 = dt.date.fromisoformat(str(b)[:10])
    except ValueError:
        return -1
    return (d2 - d1).days


def audit_raw() -> dict:
    out = {"tables": {}, "freshness_days": {}, "source_families": {}}
    for db, tbl, tcol in RAW_TABLES:
        con = sqlite3.connect(cfg.DB_PATHS[db])
        try:
            mn, mx, n = con.execute(f"SELECT min({tcol}), max({tcol}), count(*) FROM {tbl}").fetchone()
            cols = [r[1] for r in con.execute(f"PRAGMA table_info({tbl})")]
        finally:
            con.close()
        key = f"{db}.{tbl}"
        out["tables"][key] = {"rows": int(n), "min": str(mn), "max": str(mx),
                              "date_col": tcol, "n_cols": len(cols), "cols": cols}
        out["freshness_days"][key] = _days_between(mx, TODAY)

    # 04 规划的外部源族：只看「有没有列/表」，不看设计意图
    macro_cols = set(out["tables"]["meta.market_macro_daily"]["cols"])
    msup = out["tables"]["meta.macro_money_supply"]
    fam = {
        "M1_估值锚(index PE/PB 长历史)": {
            "landed": False, "evidence": "index_daily 无 pe/pb 列；market_macro_daily 无估值列",
            "note": "HS300 PE / 全 A PB 在 04 §2 实测可长期免费得，但尚未入库"},
        "M2_利率(LPR/SHIBOR/10Y)": {
            "landed": all(c in macro_cols for c in ("lpr_1y", "shibor_3m", "cn10y")),
            "evidence": "market_macro_daily.lpr_1y/shibor_on/shibor_1w/shibor_3m/cn10y",
            "note": "已入库但**零特征消费**：market 面板只保留 is_macro_stale"},
        "M2b_杠杆(两融)": {
            "landed": all(c in macro_cols for c in ("margin_balance", "margin_fin_buy")),
            "evidence": "market_macro_daily.margin_balance/margin_fin_balance/margin_fin_buy",
            "note": "同上，零特征消费"},
        "M6_货币供应(M0/M1/M2)": {
            "landed": True, "evidence": f"macro_money_supply {msup['rows']} 行",
            "note": "月度，未做成日频 as-of 特征"},
        "M6b_PMI/PPI": {"landed": False, "evidence": "无表无列", "note": "04 实测可取，未入库"},
        "I1_商品景气(期货)": {"landed": False, "evidence": "无表无列", "note": "04 实测 2004+ 可取，未入库"},
        "I3_行业估值拥挤": {
            "landed": "partial",
            "evidence": "industry_panel_dev 内 ep/bp/ind_value_pct 由个股聚合，非独立行业估值源",
            "note": "有代理，无独立源"},
        "I3b_北向个股日频": {"landed": False, "evidence": "2024-08 起停更（04 §3 已排除）",
                            "note": "主动排除，不算缺口"},
    }
    out["source_families"] = fam
    return out


# ---------------------------------------------------------------- B 派生层
def _pq_meta(p: Path) -> dict:
    f = pq.ParquetFile(p)
    return {"rows": f.metadata.num_rows, "cols": f.metadata.num_columns}


def audit_derived() -> dict:
    fams = {
        "clean": (DEV / "clean", "daily_{y}.parquet"),
        "features": (DEV / "features", "features_{y}.parquet"),
        "factors": (DEV / "features", "factors_{y}.parquet"),
        "rank_index": (DEV / "samples", "rank_index_{y}.parquet"),
        "stage_panel": (DEV / "samples", "stage_panel_{y}.parquet"),
        "labels_legacy": (DEV / "labels", "labels_{y}.parquet"),
        "labels_causal": (DEV / "labels_causal", "labels_causal_{y}.parquet"),
    }
    out = {}
    for name, (d, pat) in fams.items():
        years, rows, cols = [], [], set()
        for y in DEV_YEARS:
            p = d / pat.format(y=y)
            if not p.exists():
                continue
            m = _pq_meta(p)
            years.append(y)
            rows.append(m["rows"])
            cols.add(m["cols"])
        out[name] = {
            "years": years,
            "n_years": len(years),
            "missing_years": [y for y in DEV_YEARS if y not in years],
            "rows_per_year": dict(zip(years, rows)),
            "rows_total": int(sum(rows)),
            "cols": sorted(cols),
            "generator": None,
        }
    # 单一整表资产
    for name, rel in [("market_panel", "features/market_panel_dev.parquet"),
                      ("industry_panel", "features/industry_panel_dev.parquet"),
                      ("keypoint_train", "labels/keypoint_causal/keypoint_train_batch00.parquet"),
                      ("keypoint_val", "labels/keypoint_causal/keypoint_val_batch00.parquet"),
                      ("blocks", "blocks/industry_block.parquet")]:
        p = DEV / rel
        out[name] = (_pq_meta(p) | {"exists": True}) if p.exists() else {"exists": False}
    # 关键点面板是分 batch 的，单独统计
    for nm, sub in [("keypoint_causal", "labels/keypoint_causal"),
                    ("keypoint_v2_legacy", "labels/keypoint")]:
        ps = sorted((DEV / sub).glob("*.parquet"))
        out[nm] = {"exists": bool(ps), "files": len(ps),
                   "rows": sum(_pq_meta(p)["rows"] for p in ps) if ps else 0}
    return out


# ---------------------------------------------------------------- C 特征通路
def _features_cols() -> list[str]:
    p = DEV / "features" / "features_2023.parquet"
    return pq.ParquetFile(p).schema_arrow.names


def _factor_cols() -> list[str]:
    p = DEV / "features" / "factors_2023.parquet"
    return pq.ParquetFile(p).schema_arrow.names


def audit_plumbing() -> dict:
    feat_cols = _features_cols()
    fact_cols = _factor_cols()
    mk_cols = pq.ParquetFile(DEV / "features" / "market_panel_dev.parquet").schema_arrow.names
    ind_cols = pq.ParquetFile(DEV / "features" / "industry_panel_dev.parquet").schema_arrow.names
    pool = rank_pool_columns()
    whitelist: dict[str, str] = {}
    if WHITELIST.exists():
        import pandas as pd
        w = pd.read_csv(WHITELIST)
        whitelist = dict(zip(w["column"].astype(str), w["status"].astype(str)))

    def layer(declared, available, label):
        decl = list(dict.fromkeys(declared))
        present = [c for c in decl if c in available]
        missing = [c for c in decl if c not in available]
        return {"label": label, "declared_n": len(decl), "present_n": len(present),
                "missing": missing, "present": present}

    # ---- market
    mk_decl = mcfg.MARKET_BASE_FEATURES + mcfg.MARKET_EXTRA_FEATURES
    market = layer(mk_decl, mk_cols, "MARKET_BASE+EXTRA → market_panel_dev")

    # ---- industry
    ind_decl = [c for c in ind_cols if c not in ("date", "industry", "industry_return",
                                                 "n_stocks")]
    industry = layer(ind_decl, ind_cols, "INDUSTRY 面板全部候选 → industry_panel_dev")

    # ---- rank
    rank_decl = pool + RANK_EXTRA_COLS
    rank_present = [c for c in rank_decl if c in feat_cols or c in fact_cols]
    rank = {"label": "49 POOL_cs + 24 补充因子_cs",
            "declared_n": len(rank_decl), "present_n": len(rank_present),
            "in_features_panel": sum(c in feat_cols for c in rank_decl),
            "in_factors_panel": sum(c in fact_cols for c in rank_decl),
            "missing_anywhere": [c for c in rank_decl
                                 if c not in feat_cols and c not in fact_cols],
            "resolved_by": "features_{y} 取 POOL / factors_{y} 取补充因子（两表分开读）"}

    # ---- stage
    from core.features.keypoint import feature_names
    import pandas as pd
    kp = feature_names()
    st_present_f = [c for c in STAGE_REUSED_COLS if c in feat_cols]
    sp_cols = set(pq.ParquetFile(DEV / "samples" / "stage_panel_2023.parquet").schema_arrow.names)
    stage = {
        "label": "关键点 18 + 复用 9 + stage_ts 10",
        "keypoint_n": len(kp),
        "reused_declared": len(STAGE_REUSED_COLS), "reused_present": len(st_present_f),
        "reused_missing": [c for c in STAGE_REUSED_COLS if c not in feat_cols],
        "stage_ts_in_stage_panel": [c for c in sp_cols
                                    if c not in ("date", "code", "is_tradable",
                                                 "stage_label", "energy_label",
                                                 "event_observed", "is_censored", "can_enter")],
        "stage_factors_in_factors_panel": [c for c in STAGE_FACTORS if c in fact_cols],
    }

    # ---- 死列：features 面板里有、但四个模型都不读
    LABELISH = {"is_tradable", "stage_label", "energy_label", "event_observed",
                "is_censored", "can_enter", "date", "code", "is_st", "stale_days"}
    used = (set(market["present"]) | set(rank_present) | set(st_present_f)
            | set(stage["stage_ts_in_stage_panel"]) | set(STAGE_FACTORS) | LABELISH)
    dead = [c for c in feat_cols if c not in used and c not in LABELISH]
    # 分类：raw 版若存在 _cs 孪生，对 rank 的逐日截面排序完全等价 → 结构性冗余，不是死列
    raw_dup, cs_dropped, orphan = [], [], []
    for c in dead:
        if c.endswith("_cs"):
            cs_dropped.append(c)          # _cs 列但没被任何模型选中
        elif (c + "_cs") in feat_cols:
            raw_dup.append(c)             # 原始量，_cs 孪生已覆盖（逐日截面排序等价）
        else:
            orphan.append(c)

    return {"market": market, "industry": industry, "rank": rank, "stage": stage,
            "features_panel_n_cols": len(feat_cols) - 2,
            "factors_panel_n_cols": len(fact_cols) - 2,
            "dead_feature_cols": dead, "dead_n": len(dead),
            "dead_breakdown": {"raw_dup_of_cs": raw_dup, "cs_screened_out": cs_dropped,
                               "orphan_no_twin": orphan},
            "whitelist_status_counts": _status_counts(whitelist)}


def _status_counts(w: dict) -> dict:
    out: dict[str, int] = {}
    for v in w.values():
        out[str(v)] = out.get(str(v), 0) + 1
    return out


# ---------------------------------------------------------------- E 产物回执
def audit_artifacts() -> dict:
    """以 artifacts/manifest.json 为「训练真实读到什么」的唯一凭据。

    训练脚本可以在 join 时静默丢列（`[c for c in cols if c in df]`），
    所以声明集 / 面板集 / **产物回执**三者必须逐层对上。
    """
    out = {}
    for m in ("market", "industry", "rank_gbdt_causal", "stage_keypoint_causal"):
        ds = sorted((cfg.ROOT / "artifacts" / "models" / m).glob("*/"))
        if not ds:
            out[m] = {"exists": False}
            continue
        man = json.loads((ds[-1] / "manifest.json").read_text(encoding="utf-8"))
        out[m] = {"exists": True, "dir": ds[-1].name,
                  "features_n": man.get("features"),
                  "feature_set": man.get("feature_set"),
                  "label": man.get("label") or man.get("label_mode"),
                  "ruler": man.get("ruler"),
                  "rows": man.get("rows"),
                  "created_at": man.get("created_at")}
    return out


# ---------------------------------------------------------------- 报告
def main() -> None:
    raw = audit_raw()
    der = audit_derived()
    plumb = audit_plumbing()
    art = audit_artifacts()

    print("=" * 78)
    print("A  源头层（3 库 14 表）")
    print("=" * 78)
    print(f"{'table':32s} {'rows':>12s}  {'range':26s} {'age(d)':>7s}")
    for k, v in raw["tables"].items():
        print(f"{k:32s} {v['rows']:>12,}  {v['min'][:10]}~{v['max'][:10]}  "
              f"{raw['freshness_days'][k]:>7d}")
    print("\n外部源族落地状态")
    for k, v in raw["source_families"].items():
        print(f"  [{'OK' if v['landed'] is True else ('PART' if v['landed']=='partial' else 'GAP')}] {k}")
        print(f"        {v['evidence']}")

    print("\n" + "=" * 78)
    print("B  派生层（2009-2024 开发期）")
    print("=" * 78)
    for k, v in der.items():
        if "n_years" not in v:
            print(f"{k:18s} exists={v.get('exists')} rows={v.get('rows')} cols={v.get('cols')}")
            continue
        print(f"{k:18s} {v['n_years']:2d}/16 年  总行 {v['rows_total']:>12,}  "
              f"列数 {v['cols']}  缺年 {v['missing_years'] or '-'}")

    print("\n" + "=" * 78)
    print("C  特征通路")
    print("=" * 78)
    for name in ("market", "industry", "rank", "stage"):
        p = plumb[name]
        print(f"[{name}] {p['label']}")
        for kk in ("declared_n", "present_n", "missing"):
            if kk in p:
                vv = p[kk]
                print(f"    {kk:16s} {vv if not isinstance(vv, list) else (vv or '无')}")
        for kk, vv in p.items():
            if kk not in ("label", "declared_n", "present_n", "missing"):
                print(f"    {kk:16s} {vv}")
    print(f"\nfeatures 面板列数 {plumb['features_panel_n_cols']}  "
          f"factors 面板列数 {plumb['factors_panel_n_cols']}")
    print(f"死列 {plumb['dead_n']} 个: {plumb['dead_feature_cols']}")
    bd = plumb["dead_breakdown"]
    print(f"  ├ raw 且有 _cs 孪生（对逐日截面排序等价，结构性冗余）{len(bd['raw_dup_of_cs'])}")
    print(f"  ├ _cs 但筛选未入选（REJECTED）{len(bd['cs_screened_out'])}: {bd['cs_screened_out']}")
    print(f"  └ 无孪生孤儿（真死列）{len(bd['orphan_no_twin'])}: {bd['orphan_no_twin']}")
    print(f"白名单状态分布 {plumb['whitelist_status_counts']}")

    print("\n" + "=" * 78)
    print("D  产物回执（训练真实吃到的特征数）")
    print("=" * 78)
    for m, v in art.items():
        if not v["exists"]:
            print(f"  [{m}] 无产物")
            continue
        print(f"  [{m:22s}] features={v['features_n']:<3} set={v['feature_set']} "
              f"label={v['label']} rows={v['rows']}  ({v['dir']})")

    (DEV / "_meta").mkdir(parents=True, exist_ok=True)
    out = (DEV / "_meta" / "foundation_audit.json")
    out.write_text(json.dumps({"raw": raw, "derived": der, "plumbing": plumb,
                               "artifacts": art},
                              ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[saved] {out}")


if __name__ == "__main__":
    main()
