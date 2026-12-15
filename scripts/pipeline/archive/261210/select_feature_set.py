"""执行特征分组与冗余剔除，产出可复算的分组表与白名单。

流程
----
1. 读列级相关矩阵（`data/_meta/feature_corr_matrix.csv`，由 22 号脚本产出）
2. **列级去冗余**：按 `config/families.py` 的 FAMILY_PRIORITY 排序列，
   贪心保留；若某列与已保留列的 |ρ| ≥ REDUNDANCY_RHO 则剔除，
   剔除列状态置 REDUNDANT 并**列入冗余度补充组 RG**
3. **族级诊断标签**：按 FAMILY_GATE 标注（ACTIVE / EXCLUDED，仅为单因子方向标签，**无门禁效力**），附原因
4. 合并输出：
   - `data/_meta/feature_groups.json`  列 → 组 / 状态 / 原因 / 与谁重复
   - `data/_meta/feature_whitelist.csv`  三张清单：ACTIVE / EXCLUDED / REDUNDANT
   - `logs/feature_selection.md`         人读报告

原则：**物理数据不删**。被剔除的列仍留在 features 面板，只是不进模型，
保证任何时候都能复算、可回退。

用法： python scripts/pipeline/select_feature_set.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from config import families as fam  # noqa: E402
from core.data import io as common  # noqa: E402

LOG = common.get_logger("feature_select", "feature_selection.log")


def column_owner() -> tuple[dict, dict]:
    """返回 (列 → 原生族, 列 → 声明它的 ACTIVE 族)。

    原生族用于保留优先级排序（复用列归其原生族 A/A′）；
    声明族用于状态判定——r2_20 等列原生属 A 族（已证伪），
    但被 I 族（已定案入池）声明为成员，因此仍是 ACTIVE。
    """
    mf = json.loads((cfg.META_DIR / "features_manifest.json").read_text(encoding="utf-8"))
    owner: dict[str, str] = {}
    claimed: dict[str, str] = {}
    for k, v in mf["layers"].items():
        if k == "A_prime":
            cols = ["beta_mkt_60", "beta_ind_60", "resid_vol20"]
        elif k in ("I", "J"):
            cols = v.get("new_columns", [])
        else:
            cols = v["features"]
        for c in cols:
            owner[c] = k
        # ACTIVE 族声明的全部成员（含复用列）
        gate, _ = fam.FAMILY_GATE.get(k, ("EXCLUDED", ""))
        if gate == "ACTIVE":
            for c in v["features"]:
                claimed[c] = k
    return owner, claimed


def main() -> int:
    t0 = time.time()
    corr_path = cfg.META_DIR / "feature_corr_matrix.csv"
    if not corr_path.exists():
        LOG.error("缺列级相关矩阵：%s（先跑 22_family_redundancy.py）", corr_path)
        return 1
    M = pd.read_csv(corr_path, index_col=0)
    owner, claimed = column_owner()
    cols = [c for c in M.columns if c in owner]
    LOG.info("待分组列 %d 个（矩阵 %d 列）；其中 %d 列被 ACTIVE 族声明",
             len(cols), M.shape[0], len(claimed))

    # ---- 1. 列级去冗余（按优先级贪心）----
    # 优先级：被 ACTIVE 族声明的列最优先（-1），再按族优先级
    order = sorted(cols, key=lambda c: (-1 if c in claimed else 0,
                                        fam.FAMILY_PRIORITY.get(owner[c], 99), c))
    kept: list[str] = []
    redundant: dict[str, dict] = {}
    for c in order:
        if not kept:
            kept.append(c)
            continue
        sub = M.loc[c, kept].abs()
        j = sub.idxmax()
        rho = float(sub[j])
        if rho >= fam.REDUNDANCY_RHO:
            redundant[c] = {"duplicate_of": j, "abs_rho": round(rho, 6),
                            "owner_family": owner[c]}
        else:
            kept.append(c)
    LOG.info("列级去冗余：保留 %d，剔除 %d（阈值 |ρ|≥%.2f）",
             len(kept), len(redundant), fam.REDUNDANCY_RHO)

    # ---- 2. 合并状态与分组 ----
    records = []
    for c in sorted(cols):
        o = owner[c]
        gate_status, gate_reason = fam.FAMILY_GATE.get(o, ("UNREGISTERED", "未登记证据标签"))
        if c in redundant:
            # 结构性重复 → 冗余度补充组。这是**唯一**的剔除依据。
            status = "REDUNDANT"
            group = "RG"
            reason = (f"与 {redundant[c]['duplicate_of']} 相关 |ρ|="
                      f"{redundant[c]['abs_rho']:.4f} ≥ {fam.REDUNDANCY_RHO}（结构性重复）")
        else:
            # 其余全部入池组，按语义归入维度组。
            # 族级证据卡结论只作**诊断标签**，不作逐列剔除依据（2026-12-03 规则修订）：
            # 单因子无效但对交互有意义是核心工作假设；消融沿组做，组内列的信息量正是要测的东西。
            status = "POOL"
            group = fam.COLUMN_GROUP_OVERRIDE.get(c, fam.FAMILY_TO_GROUP.get(o, "RG"))
            reason = f"[{gate_status}] {gate_reason}"
        records.append({
            "column": c, "family": o, "claimed_by": claimed.get(c, ""),
            "group": group, "status": status, "gate_status": gate_status,
            "reason": reason,
            "duplicate_of": redundant.get(c, {}).get("duplicate_of", ""),
            "abs_rho_with_dup": redundant.get(c, {}).get("abs_rho", ""),
        })
    df = pd.DataFrame(records).sort_values(
        ["status", "group", "family", "column"]).reset_index(drop=True)

    # ---- 3. 输出 ----
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "redundancy_rho": fam.REDUNDANCY_RHO,
        "group_meta": fam.GROUPS,
        "counts": df["status"].value_counts().to_dict(),
        "group_counts": df.groupby(["group", "status"]).size().to_dict().__repr__()
        if False else {f"{g}|{s}": int(n) for (g, s), n in
                       df.groupby(["group", "status"]).size().items()},
        "columns": records,
        "note": "物理数据不删；剔除只影响模型输入的取列范围。",
    }
    (cfg.META_DIR / "feature_groups.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(cfg.META_DIR / "feature_whitelist.csv", index=False, encoding="utf-8")

    # ---- 4. 报告 ----
    L = ["# 特征分组与冗余剔除", "",
         f"生成时间：{out['generated_at']}　列总数：{len(df)}　"
         f"列级去冗余阈值：|ρ| ≥ {fam.REDUNDANCY_RHO}", "",
         "## 1. 状态汇总", "",
         "| 状态 | 列数 | 含义 |", "|---|---:|---|",
         f"| POOL | {int((df.status=='POOL').sum())} | 入池组：按语义归入维度组 G1–G5 |",
         f"| REDUNDANT | {int((df.status=='REDUNDANT').sum())} | 冗余度补充组 RG："
         f"与其他列结构性重复，**唯一的剔除依据** |", "",
         "> 族级证据卡结论只作**诊断标签**（单因子方向），不作逐列剔除依据——"
         "单因子无效但对交互有意义是核心工作假设；消融要沿组做，组内列是否含信息正是要测的内容。", "",
         "## 2. 维度组 × 状态（附组级证据标签，非准入）", "",
         "| 组 | 名称 | 入池组列数 | 冗余组列数 | 组级证据标签 |", "|---|---|---:|---:|---|"]
    for g in fam.GROUP_ORDER:
        sub = df[df["group"] == g]
        gates = sorted(set(sub["gate_status"])) if len(sub) else []
        L.append(f"| {g} | {fam.GROUPS[g]['name']} | {int((sub.status=='POOL').sum())} | "
                 f"{int((sub.status=='REDUNDANT').sum())} | {', '.join(gates) or '-'} |")
    L += ["", "## 3. 入池组清单（POOL，按维度组）", "",
          "| 组 | 列 | 族 | 证据标签（非准入） |", "|---|---|---|---|"]
    for g in fam.GROUP_ORDER:
        if g == "RG":
            continue
        for _, r in df[(df.group == g) & (df.status == "POOL")].iterrows():
            L.append(f"| {g} | `{r['column']}` | {r['family']} | {r['gate_status']} |")
    L += ["", "## 4. 冗余度补充组 RG（结构性重复，保留供复算/消融对照）", "",
          "| 列 | 族 | 与谁重复 | \\|ρ\\| |", "|---|---|---|---:|"]
    for _, r in df[df.status == "REDUNDANT"].iterrows():
        L.append(f"| `{r['column']}` | {r['family']} | `{r['duplicate_of']}` | "
                 f"{r['abs_rho_with_dup']} |")
    L += ["", "## 5. 族级证据标签说明（仅为单因子方向诊断，无门禁效力）", "",
          "| 族 | 标签 | 依据 |", "|---|---|---|"]
    seen = set()
    for _, r in df.iterrows():
        if r["family"] in seen:
            continue
        seen.add(r["family"])
        L.append(f"| {r['family']} | {r['gate_status']} | {r['reason']} |")
    (cfg.LOGS_DIR / "feature_selection.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    common.write_manifest("feature_selection", {
        "n_columns": len(df),
        "pool": int((df.status == "POOL").sum()),
        "redundant": int((df.status == "REDUNDANT").sum()),
        "redundancy_rho": fam.REDUNDANCY_RHO,
    })
    LOG.info("完成：POOL %d / REDUNDANT %d，耗时 %.1fs",
             int((df.status == "POOL").sum()), int((df.status == "REDUNDANT").sum()),
             time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
