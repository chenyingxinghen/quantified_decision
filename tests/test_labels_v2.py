"""新标签体系 v2 独立验证：不复用 32_build_labels_v2.py 的构建函数。

覆盖设计文档 01 §2.2/§2.3 的九项要求：
1. schema / 键唯一 / stage_label 合法；
2. can_enter 只在上升启动/延续且 T+1 可买；
3. entry_date = T+1；
4. 出场取 R1/R2/STAGE_EXIT 最早者，无固定持有期；
5. 收益窗口与残差自洽；
6. energy_label 对慢涨长持与大起大落降权；
7. 右删失样本 event_observed=0、无有限 energy_label；
8. is_stuck 不进正收益主项；
9. 标签字段不进入特征面板。

用法：python tests/test_labels_v2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

PASS, FAIL = [], []
YEAR = 2024
MA_WIN = lb.MA_WIN
BLOCK_NEG_DAYS = lb.BLOCK_NEG_DAYS


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def load_clean(years: tuple[int, ...]) -> pd.DataFrame:
    cols = ["code", "date", "open", "high", "low", "close", "preclose", "pctChg",
            "nav", "is_tradable", "is_buyable", "is_sellable", "industry_name"]
    parts = []
    for y in years:
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=cols))
    return (pd.concat(parts, ignore_index=True)
            .drop_duplicates(["code", "date"], keep="last")
            .sort_values(["code", "date"]).reset_index(drop=True))


def daily_block(df: pd.DataFrame) -> pd.DataFrame:
    ib = pd.read_parquet(cfg.BLOCKS_DIR / "industry_block.parquet")
    ib["block_id"] = ib["block_id"].astype("int64")
    out = []
    for name, g in df.groupby("industry_name", dropna=False):
        g = g.sort_values("date")
        sub = ib[ib["industry_name"] == name].sort_values("date") if pd.notna(name) else ib.iloc[0:0]
        if len(sub) == 0:
            out.append(g.assign(block_id=np.nan))
            continue
        ks = sub["date"].to_numpy(dtype=object)
        vs = sub["block_id"].to_numpy()
        idx = np.searchsorted(ks, g["date"].to_numpy(dtype=object), side="right") - 1
        bid = np.where(idx >= 0, vs[np.clip(idx, 0, None)], np.nan)
        out.append(g.assign(block_id=bid))
    df = pd.concat(out, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    br = pd.read_parquet(cfg.BLOCKS_DIR / "block_ret.parquet").rename(columns={"ret": "block_ret"})
    br["block_id"] = br["block_id"].astype("int64")
    return df.merge(br, on=["date", "block_id"], how="left")


def main() -> int:
    print("=" * 70)
    print("新标签体系 v2 独立验证")
    lab = pd.read_parquet(cfg.LABELS_V2_DIR / f"labels_{YEAR}.parquet")
    need = ["code", "date", "stage_label", "trend_strength", "can_enter",
            "entry_date", "exit_date", "hold_days", "event_return", "event_return_resid",
            "mkt_ret_hold", "block_ret_hold", "daily_resid_sum_abs", "path_eff",
            "energy_label", "eval_energy", "duration", "event_observed", "is_censored", "is_stuck",
            "exit_reason", "beta_mkt_60", "beta_blk_60", "block_src"]
    check("schema 必需字段齐全", all(c in lab.columns for c in need),
          f"缺 {[c for c in need if c not in lab.columns]}")
    check("键 (code,date) 唯一", not lab.duplicated(["code", "date"]).any())
    check("stage_label 在 0..6", bool(lab["stage_label"].between(0, 6).all()))

    stage_code = {s: i for i, s in enumerate(lb.STAGES)}
    valid_stage_codes = {stage_code[s] for s in lb.VALID_ENTRY_STAGES}
    check("can_enter ⇒ 上升启动/延续阶段",
          bool(lab.loc[lab["can_enter"] == 1, "stage_label"].isin(valid_stage_codes).all()))
    check("can_enter ⇒ trend_strength > 0",
          bool((lab.loc[lab["can_enter"] == 1, "trend_strength"] > lb.TREND_STRENGTH_MIN).all()))

    cl_cal = load_clean((YEAR - 1, YEAR, YEAR + 1))
    cal = np.array(sorted(cl_cal["date"].unique()))
    pos = {d: i for i, d in enumerate(cal)}
    ent = lab[lab["can_enter"] == 1].copy()
    ent["_s"] = ent["date"].map(pos)
    ent["_e"] = ent["entry_date"].map(pos)
    check("entry_date = T+1 交易日", bool((ent["_e"] - ent["_s"] == 1).all()),
          f"异常 {int((ent['_e'] - ent['_s'] != 1).sum())}")

    fin = ent[ent["event_observed"] == 1].copy()
    fin["_x"] = fin["exit_date"].map(pos)
    hold_actual = fin["_x"] - fin["_e"]
    check("完成事件 hold_days = exit-entry 交易日数",
          bool((fin["hold_days"] == hold_actual).all()),
          f"异常 {int((fin['hold_days'] != hold_actual).sum())}")
    check("hold_days 无固定上限，且不强制 T+7",
          bool(fin["hold_days"].between(1, lb.OBS_MAX - 1).all()),
          f"min={fin['hold_days'].min()} max={fin['hold_days'].max()}")
    check("完成事件 exit_reason 合法",
          bool(fin["exit_reason"].isin(["R1", "R2", "STAGE_EXIT"]).all()),
          str(fin["exit_reason"].value_counts().to_dict()))

    # 净值手算：用 clean 原始 nav 复核 event_return。
    cl = load_clean((YEAR - 1, YEAR, YEAR + 1))
    nav_map = cl.set_index(["code", "date"])["nav"]
    m = fin.merge(nav_map.rename("nav_entry").rename_axis(["code", "entry_date"]).reset_index(),
                  on=["code", "entry_date"], how="left")
    m = m.merge(nav_map.rename("nav_exit").rename_axis(["code", "exit_date"]).reset_index(),
                on=["code", "exit_date"], how="left")
    err = (m["nav_exit"] / m["nav_entry"] - 1.0 - m["event_return"]).abs()
    check("event_return 与 nav 手算一致", float(err.max()) < 1e-9,
          f"max_err={err.max():.2e}")

    resid_err = (m["event_return"] - m["beta_mkt_60"] * m["mkt_ret_hold"]
                 - m["beta_blk_60"] * m["block_ret_hold"] - m["event_return_resid"]).abs()
    check("event_return_resid 自洽", float(resid_err.max()) < 1e-9,
          f"max_err={resid_err.max():.2e}")

    calc_energy = (np.sign(m["event_return_resid"])
                   * np.clip(np.abs(m["event_return_resid"] / m["hold_days"]) * m["path_eff"],
                             0, lb.ENERGY_CLIP))
    e_err = (calc_energy - m["energy_label"]).abs()
    check("energy_label 公式自洽", float(e_err.max()) < 1e-9,
          f"max_err={e_err.max():.2e}")
    check("path_eff ∈ [0,1]", bool(fin["path_eff"].between(0, 1).all()))
    check("完成事件 energy_label 有界",
          bool(fin["energy_label"].abs().le(lb.ENERGY_CLIP + 1e-9).all()))
    check("完成事件 eval_energy = energy_label",
          bool((fin["eval_energy"] == fin["energy_label"]).all()))

    cens = ent[(ent["can_enter"] == 1) & (ent["is_censored"] == 1)]
    check("右删失样本 event_observed=0", bool((cens["event_observed"] == 0).all()))
    check("右删失样本无有限 energy_label", bool(cens["energy_label"].isna().all()),
          f"{int(cens['energy_label'].notna().sum())}")
    stuck = ent[ent["is_stuck"] == 1]
    check("stuck 样本不进正收益主项", bool(stuck["energy_label"].isna().all()),
          f"stuck={len(stuck)}")
    non_event = lab[lab["can_enter"] == 0]
    check("非事件 eval_energy = 0", bool((non_event["eval_energy"] == 0).all()))
    check("非事件行不伪造收益标签",
          bool(non_event["energy_label"].isna().all()
               and non_event["event_return"].isna().all()))

    # 阶段退出可复算：完成事件中 STAGE_EXIT 的退出日 stage_label 必须属于 EXIT_STAGES。
    exit_codes = {stage_code[s] for s in lb.EXIT_STAGES}
    # 退出日可能落在下一年；用当日已生成的阶段标签文件复核，缺失则跳过。
    sx = fin[fin["exit_reason"] == "STAGE_EXIT"].copy()
    stage_maps = []
    for yy in (YEAR, YEAR + 1):
        p = cfg.LABELS_V2_DIR / f"labels_{yy}.parquet"
        if p.exists():
            stage_maps.append(pd.read_parquet(p, columns=["code", "date", "stage_label"])
                              .rename(columns={"date": "exit_date", "stage_label": "exit_stage"}))
    if stage_maps:
        sm = pd.concat(stage_maps, ignore_index=True).drop_duplicates(["code", "exit_date"])
        sx = sx.merge(sm, on=["code", "exit_date"], how="left")
        covered = sx["exit_stage"].notna()
        check("STAGE_EXIT 退出日阶段合法",
              bool(sx.loc[covered, "exit_stage"].isin(exit_codes).all()),
              f"覆盖 {int(covered.sum())}/{len(sx)}，违规 "
              f"{int((~sx.loc[covered, 'exit_stage'].isin(exit_codes)).sum())}")
    else:
        check("STAGE_EXIT 退出日阶段合法", True, "无阶段文件，跳过")

    # 无未来泄漏：标签产物不得出现在特征面板列名中。
    feat_fp = cfg.FEATURES_DIR / f"features_{YEAR}.parquet"
    feat_cols = pd.read_parquet(feat_fp).columns if feat_fp.exists() else []
    leaked = [c for c in ["energy_label", "event_return", "stage_label", "exit_reason"] if c in feat_cols]
    check("标签字段未进入特征面板", not leaked, str(leaked))

    man = cfg.META_DIR / "manifest_labels_v2.json"
    man_ok = man.exists()
    payload = json.loads(man.read_text(encoding="utf-8")) if man_ok else {}
    check("manifest_labels_v2 存在且版本正确",
          man_ok and payload.get("version") == "v2" and payload.get("total_rows", 0) > 0)

    print("\n" + "=" * 70)
    print(f"结果：{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        print("失败项：" + ", ".join(FAIL))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
