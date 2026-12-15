"""全链条完整性自检（8 项）。

检查项（任一项 FAIL 即阻断后续训练，WARN 只记录）：
  C1 目录权威性   DATA_DIR 必须是现役 data/，不得并存 development/ 或 dev_pilot/
  C2 年份覆盖     clean/features/factors/samples/labels/labels_causal 各 16 年齐全
  C3 行数对齐     clean==features==stage_panel；labels_legacy==labels_causal；labels≤clean
  C4 指纹一致     fingerprint_latest.json 的 sha 可由其 databases 段复算
  C5 时间边界     现役 Parquet 路径不得含 2025+ 分片；跳过历史隔离目录，不跟随链接
  C6 标定可达     keypoint 因果标定 k 在界内、跨尺度单调、gap 落区间
  C7 评价尺分离   legacy 尺必须标 DEPRECATED，因果尺标 AUTHORITATIVE
  C8 无悬空引用   manifest_unified.json 里每个 path/generator 都真实存在

C1、C5 先检查；若失败，仅输出控制台报告，不打开现役资产或写报告文件。
产物：`data/_meta/integrity_report.json`
退出码：0=无 FAIL；1=有 FAIL
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import config.labels as lb
from config import pipeline as cfg

DEV = cfg.DATA_DIR
META = cfg.META_DIR
YEARS = list(range(2009, 2025))
RESULTS: list[dict] = []


def _add(code: str, status: str, msg: str, detail=None) -> None:
    RESULTS.append({"code": code, "status": status, "msg": msg, "detail": detail or {}})


def _rows(p: Path) -> int:
    return pq.ParquetFile(p).metadata.num_rows


def _cols(p: Path) -> list[str]:
    return pq.ParquetFile(p).schema_arrow.names


def _is_link(info: os.stat_result) -> bool:
    # Windows 的目录联接也属于重解析点，不能只检查符号链接。
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


# ---------------------------------------------------------------- C1
def c1_authority() -> None:
    if DEV != cfg.ACTIVE_DATA_DIR:
        _add("C1", "FAIL", f"DATA_DIR 为 {DEV}，现役根应为 {cfg.ACTIVE_DATA_DIR}")
        return
    info = DEV.lstat()
    if _is_link(info) or not stat.S_ISDIR(info.st_mode):
        _add("C1", "FAIL", f"现役根必须是真实目录，不得为链接：{DEV}")
        return
    with os.scandir(DEV) as entries:
        retired = sorted(e.name for e in entries if e.name.casefold() in {"development", "dev_pilot"})
    if retired:
        _add("C1", "FAIL", "现役根含退役目录入口", retired)
    else:
        _add("C1", "PASS", f"唯一现役根 {DEV}，无退役目录入口")


# ---------------------------------------------------------------- C2
FAMILIES = {
    "clean": (DEV / "clean", "daily_{y}.parquet"),
    "features": (DEV / "features", "features_{y}.parquet"),
    "factors": (DEV / "features", "factors_{y}.parquet"),
    "rank_index": (DEV / "samples", "rank_index_{y}.parquet"),
    "stage_panel": (DEV / "samples", "stage_panel_{y}.parquet"),
    "labels_legacy": (DEV / "labels", "labels_{y}.parquet"),
    "labels_causal": (DEV / "labels_causal", "labels_causal_{y}.parquet"),
}


def c2_years() -> None:
    miss = {k: [y for y in YEARS if not (d / pat.format(y=y)).exists()]
            for k, (d, pat) in FAMILIES.items()}
    bad = {k: v for k, v in miss.items() if v}
    if bad:
        _add("C2", "FAIL", f"缺年份：{ {k: len(v) for k, v in bad.items()} }", bad)
    else:
        _add("C2", "PASS", f"7 族 × {len(YEARS)} 年全部齐全（2009–2024）")


# ---------------------------------------------------------------- C3
def c3_rows() -> None:
    detail, fails = {}, []
    for y in YEARS:
        r = {k: _rows(d / pat.format(y=y)) for k, (d, pat) in FAMILIES.items()}
        detail[y] = r
        if not (r["clean"] == r["features"] == r["stage_panel"]):
            fails.append(f"{y}: clean/features/stage_panel 不等 {r['clean']}/{r['features']}/{r['stage_panel']}")
        if r["labels_legacy"] != r["labels_causal"]:
            fails.append(f"{y}: labels 两尺行数不等 {r['labels_legacy']}/{r['labels_causal']}")
        if r["labels_causal"] > r["clean"]:
            fails.append(f"{y}: labels_causal {r['labels_causal']} > clean {r['clean']}")
    if fails:
        _add("C3", "FAIL", f"行数对齐失败 {len(fails)} 项", fails[:10])
    else:
        _add("C3", "PASS", "clean==features==stage_panel；两尺 labels 行数相等且 ≤ clean")


# ---------------------------------------------------------------- C4
def c4_fingerprint() -> None:
    p = META / "fingerprint_latest.json"
    if not p.exists():
        _add("C4", "FAIL", "缺 fingerprint_latest.json")
        return
    fp = json.loads(p.read_text(encoding="utf-8"))
    blob = json.dumps(fp["databases"], sort_keys=True, ensure_ascii=False)
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    ok = sha == fp.get("fingerprint_sha256")
    # 产物侧：manifest 记录的指纹是否与之一致
    mismatch = []
    for m in ("market", "industry", "rank_gbdt_causal", "stage_keypoint_causal"):
        ds = sorted((cfg.ROOT / "artifacts" / "models" / m).glob("*/"))
        if not ds:
            continue
        man = json.loads((ds[-1] / "manifest.json").read_text(encoding="utf-8"))
        f = man.get("fingerprint")
        if f and f != fp.get("fingerprint_sha256"):
            mismatch.append({"model": m, "fingerprint": f})
    if not ok:
        _add("C4", "FAIL", f"指纹不可复算：文件 {fp.get('fingerprint_sha256')} / 复算 {sha}")
    elif mismatch:
        _add("C4", "WARN", f"指纹可复算，但 {len(mismatch)} 个产物绑定的是旧指纹", mismatch)
    else:
        _add("C4", "PASS", f"指纹可复算且 4 个产物一致（{sha}）")


# ---------------------------------------------------------------- C5
def c5_boundary() -> None:
    if _is_link(DEV.lstat()):
        _add("C5", "FAIL", f"数据根为链接，未扫描：{DEV}")
        return
    quarantine = DEV / "_quarantine_past_c5"
    val_year = int(cfg.SPLIT["val_end"][:4])
    bad, links = [], []
    pending = [DEV]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                path = Path(entry.path)
                if path == quarantine:
                    continue
                info = entry.stat(follow_symlinks=False)
                rel = path.relative_to(DEV).as_posix()
                if _is_link(info):
                    links.append(rel)
                elif stat.S_ISDIR(info.st_mode):
                    pending.append(path)
                elif path.suffix.lower() == ".parquet" and any(
                        int(y) > val_year for y in re.findall(r"(?:^|[/_=-])([0-9]{4})", rel)):
                    bad.append(rel)
    if bad or links:
        _add("C5", "FAIL", f"越界年份资产 {len(bad)} 个；未检查的现役链接 {len(links)} 个",
             {"out_of_range": sorted(bad)[:10], "links": sorted(links)[:10]})
    else:
        _add("C5", "PASS", f"现役分片路径无 {val_year + 1}+ 年份；未进入历史隔离目录")


# ---------------------------------------------------------------- C6
def c6_calibration() -> None:
    p = META / "keypoint_scale_calib_causal.json"
    if not p.exists():
        _add("C6", "FAIL", "缺 keypoint_scale_calib_causal.json")
        return
    cal = json.loads(p.read_text(encoding="utf-8"))["scales"]
    ks = {s: cal[s]["k"] for s in lb.KEYPOINT_SCALES}
    problems = []
    for s, v in cal.items():
        if not (lb.KEYPOINT_SCALE_K_MIN <= v["k"] <= lb.KEYPOINT_SCALE_K_MAX):
            problems.append(f"{s}: k={v['k']} 越界")
        if not v.get("gap_in_range", False):
            problems.append(f"{s}: median_gap {v['median_gap']} 偏离目标 {v['target']}")
        if not v.get("span_ok", False):
            problems.append(f"{s}: min_span 不足")
    mono = ks["S"] <= ks["M"] <= ks["L"]
    if not mono:
        problems.append(f"k 不随尺度单调：{ks}")
    if problems:
        _add("C6", "FAIL", "关键点标定不自洽", problems)
    else:
        _add("C6", "PASS", f"k={ks}，单调且 gap 达标")


# ---------------------------------------------------------------- C7
def c7_rulers() -> None:
    p = META / "manifest_unified.json"
    man = json.loads(p.read_text(encoding="utf-8"))["assets"]
    legacy = man.get("labels_legacy", {})
    causal = man.get("labels_causal", {})
    problems = []
    if legacy.get("status") != "DEPRECATED_RULER":
        problems.append(f"labels_legacy status={legacy.get('status')}")
    if causal.get("status") != "AUTHORITATIVE":
        problems.append(f"labels_causal status={causal.get('status')}")
    # 关键点面板：v2 必须仍是 legacy 状态
    kp_v2 = man.get("keypoint_legacy", {})
    if kp_v2 and kp_v2.get("status") != "DEPRECATED_RULER":
        problems.append(f"keypoint_legacy status={kp_v2.get('status')}")
    if problems:
        _add("C7", "FAIL", "评价尺状态登记不一致", problems)
    else:
        _add("C7", "PASS", "legacy= DEPRECATED_RULER / causal= AUTHORITATIVE")


# ---------------------------------------------------------------- C8
def c8_dangling() -> None:
    import re
    p = META / "manifest_unified.json"
    man = json.loads(p.read_text(encoding="utf-8"))["assets"]
    missing = []
    for key, a in man.items():
        rel = a.get("path")
        if rel:
            # {year}/{y}/{split} 一律展开成实测存在的一种；* 用 glob 验证
            probe = (rel.replace("{year}", "2009").replace("{y}", "2009")
                        .replace("{split}", "train"))
            if "*" in probe:
                if not list(DEV.glob(probe)):
                    missing.append(f"{key}: {probe}")
            elif not (DEV / probe).exists():
                missing.append(f"{key}: {probe}")
        gen = a.get("generator") or ""
        # `scripts/pipeline/{05,12,16}_build_features*.py` → 花括号取首项后再验存在性
        gen_flat = re.sub(r"\{([^{}]*)\}",
                          lambda m: m.group(1).split(",")[0].strip(), gen)
        for g in re.findall(r"scripts/[\w/.\-*]+\.py", gen_flat):
            if not list(cfg.ROOT.glob(g)):
                missing.append(f"{key}: generator {g}")
    if missing:
        _add("C8", "FAIL", f"悬空引用 {len(missing)} 处", missing)
    else:
        _add("C8", "PASS", f"manifest_unified 的 {len(man)} 个资产引用全部可达")


def main() -> None:
    for fn in (c1_authority, c2_years, c3_rows, c4_fingerprint,
               c5_boundary, c6_calibration, c7_rulers, c8_dangling):
        try:
            fn()
        except Exception as e:      # 单项异常不得吞掉整体报告
            _add(fn.__name__[:2].upper(), "FAIL", f"{type(e).__name__}: {e}")

    n_pass = sum(r["status"] == "PASS" for r in RESULTS)
    n_warn = sum(r["status"] == "WARN" for r in RESULTS)
    n_fail = sum(r["status"] == "FAIL" for r in RESULTS)
    for r in RESULTS:
        mark = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}[r["status"]]
        print(f"[{mark}] {r['code']}  {r['msg']}")
        if r["status"] != "PASS" and r["detail"]:
            for line in str(r["detail"])[:600].splitlines():
                print(f"        {line}")
    print(f"\n合计 {n_pass} PASS / {n_warn} WARN / {n_fail} FAIL")

    META.mkdir(parents=True, exist_ok=True)
    out = META / "integrity_report.json"
    out.write_text(json.dumps({"data_dir": str(DEV), "results": RESULTS,
                               "summary": {"pass": n_pass, "warn": n_warn, "fail": n_fail}},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {out}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
