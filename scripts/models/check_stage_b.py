from __future__ import annotations

import sys
from functools import cache, partial
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.data.io import db_fingerprint
from scripts.models import stage_b_data as data, stage_b_training as training
from scripts.models.common import DEV_YEARS, STAGE_B_ITEMS, STAGE_B_REPORT, stage_b_code_hash, stage_b_inputs, write_report


def main() -> int:
    if not __debug__:
        raise SystemExit("阶段 B 必须在启用断言的 Python 下运行。")
    start = perf_counter()
    fp = db_fingerprint()
    inputs = stage_b_inputs()
    code = stage_b_code_hash()
    synthetic = cache(training.synthetic)
    specs = [
        ("数据指纹", partial(data.fingerprints, fp)),
        ("原始库只读", data.readonly),
        ("行业 as-of", partial(data.asof, False)),
        ("财务 as-of", partial(data.asof, True)),
        ("停牌双轨", data.suspension),
        ("尺度不变", data.scale),
        ("无前视", data.causality),
        ("宏观停更", data.macro),
        ("标签与特征隔离", data.feature_schema),
        ("事件段时点", data.event_timing),
        ("β 同窗口同样本", data.beta),
        ("右删失", data.censoring),
        ("purge", data.purge),
        ("rank 标签单调性", data.monotonicity),
        ("batch 构造", training.batches),
        ("归一化", training.normalization),
        ("损失可导", training.loss),
        ("梯度健康", lambda: training.gradients(synthetic())),
        ("合成数据自检", lambda: training.recovery(synthetic())),
        ("smoke test", training.smoke),
        ("成本参数", training.costs),
        ("扩展/滚动切窗", training.windows),
    ]
    checks = {}
    for i, (name, check) in enumerate(specs, 1):
        began = perf_counter()
        try:
            evidence = check()
            ok = evidence.pop("ok", True)
        except Exception as exc:
            ok = False
            evidence = {"error": f"{type(exc).__name__}: {exc}"}
        verdict = "PASS" if ok else "FAIL"
        checks[str(i)] = {"item": name, "status": verdict, "evidence": evidence,
                          "seconds": round(perf_counter() - began, 2)}
        print(f"{i:02d} {verdict} {name}", flush=True)
    end_fp = db_fingerprint()["fingerprint_sha256"]
    fingerprint = fp["fingerprint_sha256"]
    if end_fp != fingerprint:
        checks["1"]["status"] = "FAIL"
        checks["1"]["evidence"]["fingerprint_changed_during_run"] = end_fp
    end_inputs = stage_b_inputs()
    changes = sorted(name for name in inputs.keys() | end_inputs.keys()
                     if name not in inputs or name not in end_inputs or inputs[name] != end_inputs[name])
    missing = sorted(name for name, stamp in inputs.items() if stamp is None)
    code_changed = code != stage_b_code_hash()
    if changes or missing or code_changed:
        checks["1"]["status"] = "FAIL"
        checks["1"]["evidence"].update(changed_inputs=changes, missing_inputs=missing, code_changed=code_changed)
    count = sum(r["status"] == "PASS" for r in checks.values())
    passed = set(checks) == STAGE_B_ITEMS and count == len(STAGE_B_ITEMS)
    path = write_report(STAGE_B_REPORT, {"stage": "B", "verdict": "PASS" if passed else "FAIL",
                                        "fingerprint": fingerprint, "development_years": DEV_YEARS,
                                        "inputs": inputs, "code_hash": code,
                                        "checks": checks, "passed": count,
                                        "seconds": round(perf_counter() - start, 2)})
    print(f"{count}/{len(STAGE_B_ITEMS)} PASS; {path}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
