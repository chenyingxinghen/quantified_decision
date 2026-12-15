"""Stage 1 准入校验：三项同时满足才输出 READY。

三项（01 §6 新标签体系）：
  A 构造完整性：test_clean / test_features / test_features_ijb / test_features_rest
    / test_causality（真实截断重算）全过
  B 新标签层正确：test_labels_v2 全过 + manifest_labels_v2 存在且字段完整
  C 留一消融协议：config/ablation.py 关键字段完整 + 预注册文档存在

旧 test_labels / manifest_labels 只作历史诊断，不参与当前准入。
产物：logs/stage1_readiness.md、data/_meta/stage1_readiness.json，并刷新数据指纹。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("G:/ai_proj/quantified_research")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import pipeline as cfg  # noqa: E402
from scripts import common  # noqa: E402

PY = sys.executable
TESTS_A = ["tests/test_clean.py", "tests/test_features.py",
           "tests/test_features_ijb.py", "tests/test_features_rest.py",
           "tests/test_causality.py"]
TESTS_B = ["tests/test_labels_v2.py"]
PROTO_DOC = ROOT / "docs/工作日志/13_Stage1_v2准入与消融预注册.md"
PAT = re.compile(r"(?:结果：|TOTAL:\s*)(\d+)\s*PASS\s*/\s*(\d+)\s*FAIL")


def run_test(rel: str) -> dict:
    p = subprocess.run([PY, str(ROOT / rel)], capture_output=True, text=True,
                       cwd=str(ROOT), timeout=1800)
    out = (p.stdout or "") + (p.stderr or "")
    m = PAT.search(out)
    if m:
        passed, failed = int(m.group(1)), int(m.group(2))
    else:
        passed, failed = 0, -1
    return {"test": rel, "exit": p.returncode, "pass": passed, "fail": failed,
            "ok": p.returncode == 0 and failed == 0 and passed > 0}


def check_protocol() -> dict:
    """协议字段完整性（读 config/ablation.py 的公开常量）。"""
    try:
        from config import ablation as ab
        req = {
            "LABEL_VERSION": getattr(ab, "LABEL_VERSION", None),
            "TRAIN_TARGET": getattr(ab, "TRAIN_TARGET", None),
            "EVAL_TARGET": getattr(ab, "EVAL_TARGET", None),
            "TRAIN_FILTER": getattr(ab, "TRAIN_FILTER", None),
            "EVAL_POOL": getattr(ab, "EVAL_POOL", None),
            "PURGE_DAYS": getattr(ab, "PURGE_DAYS", None),
            "GROUPS": list(getattr(ab, "GROUPS", [])),
            "DELETION_PATH": list(getattr(ab, "DELETION_PATH", [])),
            "PRIMARY_METRIC": getattr(ab, "PRIMARY_METRIC", None),
            "SEEDS": list(getattr(ab, "SEEDS", [])),
            "HOLM_ALPHA": getattr(ab, "HOLM_ALPHA", None),
            "N_COMPARISONS": getattr(ab, "N_COMPARISONS", None),
            "OOS_POLICY": getattr(ab, "OOS_POLICY", None),
            "EXPECTATIONS": dict(getattr(ab, "EXPECTATIONS", {})),
            "SAMPLE_FRAC": getattr(ab, "SAMPLE_FRAC", None),
            "LOFO_ONLY": getattr(ab, "LOFO_ONLY", None),
            "LOFO_AT_FULL": getattr(ab, "LOFO_AT_FULL", None),
            "T_ABS_MIN": getattr(ab, "T_ABS_MIN", None),
            "NOISE_REPLICATES": getattr(ab, "NOISE_REPLICATES", None),
            "n_cells": len(ab.ablation_cells()),
            "stats_tool": (ROOT / "scripts/pipeline/29b_ablation_stats.py").exists(),
            "stats_test": (ROOT / "tests/test_ablation_stats.py").exists(),
        }
        ok = (req["LABEL_VERSION"] == "v2" and req["TRAIN_TARGET"] == "energy_label"
              and req["EVAL_TARGET"] == "eval_energy" and req["TRAIN_FILTER"] == "event_observed=1"
              and req["EVAL_POOL"] == "all_tradable" and req["PURGE_DAYS"] == 60
              and len(req["GROUPS"]) == 5 and set(req["DELETION_PATH"]) == set(req["GROUPS"])
              and req["PRIMARY_METRIC"] == "ndcg@5" and len(req["SEEDS"]) >= 5
              and req["HOLM_ALPHA"] is not None and req["N_COMPARISONS"] and
              req["OOS_POLICY"] == "report_once" and len(req["EXPECTATIONS"]) == 5
              # 细胞枚举必须与 Holm 分母一致，否则校正口径与实际比较数脱节
              and req["n_cells"] == req["N_COMPARISONS"]
              and req["LOFO_AT_FULL"] is True
              and req["SAMPLE_FRAC"] is not None and 0 < req["SAMPLE_FRAC"] < 1
              and req["T_ABS_MIN"] is not None
              and req["NOISE_REPLICATES"] and req["stats_tool"] and req["stats_test"]
              and (ROOT / "scripts/pipeline/33_stage1_v2.py").exists()
              and (ROOT / "scripts/pipeline/33b_stage1_v2_stats.py").exists()
              and PROTO_DOC.exists())
        return {"ok": bool(ok), **req, "doc_exists": PROTO_DOC.exists()}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e), "doc_exists": PROTO_DOC.exists()}


def main() -> int:
    t0 = time.time()
    a = [run_test(t) for t in TESTS_A]
    b = [run_test(t) for t in TESTS_B]
    man = cfg.META_DIR / "manifest_labels_v2.json"
    man_ok = man.exists()
    man_payload = json.loads(man.read_text(encoding="utf-8")) if man_ok else {}
    labels_ok = (man_ok and man_payload.get("version") == "v2"
                 and "stage1_scope" in man_payload
                 and int(man_payload.get("total_rows", 0)) > 1_000_000
                 and len(man_payload.get("years", [])) == 18)
    proto = check_protocol()

    gate_a = all(x["ok"] for x in a)
    gate_b = all(x["ok"] for x in b) and labels_ok
    gate_c = proto["ok"]
    ready = gate_a and gate_b and gate_c

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gates": {"A_construction": gate_a, "B_labels_v2": gate_b, "C_ablation_protocol": gate_c},
        "ready": ready,
        "tests_A": a, "tests_B": b,
        "labels_manifest_ok": labels_ok,
        "labels_version": "v2",
        "labels": {k: man_payload.get(k) for k in ("version", "total_rows", "years", "stage1_scope")} if man_ok else {},
        "protocol": proto,
    }
    (cfg.META_DIR / "stage1_readiness.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    fp = common.db_fingerprint()
    common.save_fingerprint(time.strftime("%Y%m%d_%H%M%S"), fp)

    L = ["# Stage 1 准入校验", "",
         f"生成时间：{out['generated_at']}　耗时：{time.time() - t0:.0f}s",
         f"数据指纹：`{fp['fingerprint_sha256']}`", "",
         f"## 判定：{'READY' if ready else 'NOT_READY'}", "",
         "| 准入项 | 结果 | 依据 |", "|---|---|---|",
         f"| A 构造完整性 | {'PASS' if gate_a else 'FAIL'} | 五套独立验证（含因果截断） |",
         f"| B 新标签层 v2 | {'PASS' if gate_b else 'FAIL'} | test_labels_v2 + manifest_labels_v2 |",
         f"| C 留一消融协议预注册 | {'PASS' if gate_c else 'FAIL'} | config/ablation.py + 预注册文档 |",
         "", "## 明细", "", "| 测试 | PASS | FAIL | 退出码 |", "|---|---:|---:|---:|"]
    for x in a + b:
        L.append(f"| `{x['test']}` | {x['pass']} | {x['fail']} | {x['exit']} |")
    L += ["", "## 标签层", "",
          f"- 标签版本：v2（旧 manifest_labels 仅历史诊断）",
          f"- manifest 存在且完整：{labels_ok}",
          f"- 行数：{man_payload.get('total_rows')}　年份数：{len(man_payload.get('years', []))}",
          f"- Stage 1 口径：{man_payload.get('stage1_scope')}", "",
          "## 消融协议", ""]
    if proto.get("ok"):
        L += [f"- 消融单位：{proto['GROUPS']}",
              f"- 删除路径：{' → '.join(proto['DELETION_PATH'])}",
              f"- 标签：{proto.get('LABEL_VERSION')}　训练目标：{proto.get('TRAIN_TARGET')}"
              f"　评估目标：{proto.get('EVAL_TARGET')}　purge：{proto.get('PURGE_DAYS')}",
              f"- 主判据：{proto['PRIMARY_METRIC']}　种子：{proto['SEEDS']}",
              f"- Holm N={proto['N_COMPARISONS']}　OOS：{proto['OOS_POLICY']}",
              f"- 预注册文档：{'存在' if proto['doc_exists'] else '缺失'}"]
    else:
        L.append(f"- **协议不完整**：{proto}")
    (cfg.LOGS_DIR / "stage1_readiness.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L))
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
