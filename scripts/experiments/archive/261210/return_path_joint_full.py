"""§8 全量路径监督：年度投影、全期日组重排，复用 §6 的模型和训练步骤。"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import pipeline as cfg
from scripts.experiments import return_path_joint as joint
from scripts.experiments.return_path_joint_data import (
    BARS, MARKET, DeviceWindow, RawWindow, Targets, aligned_paths, build_inputs, dev_file,
    feature_columns, fit_norms, load_window, make_targets,
)
from scripts.experiments.return_path_joint_protocol import (
    ARMS, DEV, EPOCHS, FEATURE_SHA, HISTORY, KEY, NORM_ROWS, OUT, PARAMETERS, PATH_UNIT, PATH_WEIGHT,
    SEEDS, TRAIN, checked_output, sha256,
)
from scripts.experiments.return_path_labels import BAR_COLUMNS, HORIZON, build_return_paths, return_columns
from core.models.norm import NormStats

PROTOCOL = "return_path_joint_full_supervision"
TRAIN_END = "2022-12-31"
MAX_BARS, MAX_ROWS, MAX_PASSES = 1_600_000, 10_200_000, 205_000_000
MAX_SECONDS, MIN_FREE_RAM, MAX_RSS = 1800, 8, 11
FIT, MODELS, SCORES = "joint_full_fit.json", "joint_full_models.pt", "joint_full_scores.parquet"
PATH_COLUMNS = return_columns()
SCHEMA = pa.schema(list(joint.SCORE_SCHEMA) + [pa.field(c, pa.float64()) for c in PATH_COLUMNS])
GIB = joint.GIB


def check_budget(deadline: float) -> None:
    if time.perf_counter() >= deadline:
        raise TimeoutError(f"全量路径监督超过 {MAX_SECONDS} 秒硬限")
    if psutil.Process().memory_info().rss > MAX_RSS * GIB:
        raise MemoryError("进程工作集超过 11 GiB")


def train_axis() -> pd.Index:
    if cfg.SPLIT["train_end"] != TRAIN_END:
        raise ValueError("项目 Train 上界与 §8 不符")
    market = pd.read_parquet(dev_file(cfg.CLEAN_DIR / "market_daily.parquet"), columns=["date"],
                             filters=[("date", "<=", TRAIN_END)])
    axis = pd.Index(market["date"].sort_values())
    if (len(axis) != 3348 or axis.hasnans or not axis.is_unique
            or (axis[0], axis[HISTORY - 1], axis[-1]) != ("2009-03-30", "2009-06-25", "2022-12-30")):
        raise ValueError("Train 市场日轴与跑前覆盖核验不符")
    return axis


def train_ranges(axis: pd.Index):
    """起点含、终点不含。信号轴只拆存储，暖机属于前 59 市场日。"""
    starts = [HISTORY - 1, *(i for i in range(HISTORY, len(axis)) if axis[i][:4] != axis[i-1][:4])]
    return list(zip(starts, [*starts[1:], len(axis)], strict=True))


def train_read(root, name, fields, lo: str, hi: str):
    if not "2009-03-30" <= lo <= hi <= TRAIN_END:
        raise ValueError("取数试图越过 §8 Train 轴")
    parts = [pd.read_parquet(dev_file(root / f"{name}_{year}.parquet"), columns=list(fields),
                             filters=[("date", ">=", lo), ("date", "<=", hi)])
             for year in range(int(lo[:4]), int(hi[:4]) + 1)]
    frame = parts[0] if len(parts) == 1 else pd.concat(parts, ignore_index=True)
    if not 0 < len(frame) <= MAX_BARS or not frame["date"].between(lo, hi).all():
        raise ValueError(f"{name}: {lo}..{hi} 取数或边界异常")
    return frame


@dataclass
class Shard:
    raw: RawWindow
    target: Targets
    quotes: int
    quote_end: str
    truth: np.ndarray | None = None


def load_shard(axis: pd.Index, start: int, stop: int, cols, *, keep_truth=False) -> Shard:
    if not HISTORY - 1 <= start < stop <= len(axis) or axis[-1] > TRAIN_END:
        raise ValueError("分块日期非法")
    warm, a, b = axis[start - HISTORY + 1], axis[start], axis[stop - 1]
    quote_stop = min(len(axis), stop + HORIZON + 1)
    cap = axis[quote_stop - 1]
    bars = train_read(cfg.CLEAN_DIR, "daily", BARS, warm, b)
    snap = train_read(cfg.FEATURES_DIR, "features", [*KEY, *cols], a, b)
    f = pd.read_parquet(dev_file(cfg.MARKET_FEATURE_PANEL), columns=["date", *MARKET],
                        filters=[("date", ">=", warm), ("date", "<=", b)])
    past_axis = axis[start - HISTORY + 1:stop]
    if len(f) != len(past_axis) or set(f["date"]) != set(past_axis):
        raise ValueError(f"{a}..{b} 市场面板错位")
    # 先构造点时输入；后续报价从不传给 build_inputs。
    raw = build_inputs(bars, snap, f, past_axis, a, cols)
    n_bars = len(bars)
    quotes = bars.loc[bars["date"].ge(a), list(BAR_COLUMNS)]
    if quote_stop > stop:
        later = train_read(cfg.CLEAN_DIR, "daily", BAR_COLUMNS, axis[stop], cap)
        n_bars += len(later)
        quotes = pd.concat([quotes, later], ignore_index=True)
    if n_bars > MAX_BARS:
        raise ValueError(f"{a}..{b} 暖机和标签报价合计超过 160 万行")
    labels = build_return_paths(quotes, axis[start:quote_stop], start=a, end=b, label_end=cap)
    panel = raw.keys.merge(labels, on=KEY, how="left", validate="one_to_one", indicator=True)
    if not panel["_merge"].eq("both").all() or not panel[KEY].equals(raw.keys):
        raise ValueError(f"{a}..{b} 路径标签键错位")
    truth = panel[PATH_COLUMNS].to_numpy(dtype=np.float64)
    for j in range(HORIZON):
        first_hidden = max(0, quote_stop - j - 2 - start)
        if first_hidden < len(raw.parts) and np.isfinite(truth[raw.parts[first_hidden].start:, j]).any():
            raise ValueError(f"{a}..{b} R{j+1} 超越报价截止日")
    t = make_targets(raw, truth)
    if not t.steps or not t.mask[:, -1].any():
        raise ValueError(f"{a}..{b} 没有成熟标签")
    return Shard(raw, t, n_bars, cap, truth if keep_truth else None)


def iter_pools(shards, name):
    for i, s in enumerate(shards):
        raw, target = s.raw, s.target
        if name == "rank":
            yield raw.rank[target.mask[:, -1]]
            continue
        lo = 0 if i == 0 else HISTORY - 1  # 其余片的暖机已由前一片贡献。
        hi = raw.local_day(target.steps[-1]) + 1 if i == len(shards) - 1 else len(raw.axis)
        if name == "market":
            yield raw.market[lo:hi]
        else:
            a = getattr(raw, name)[:, lo:hi]
            yield a[a[..., -1] > 0, :-1]


def full_norms(shards) -> dict[str, NormStats]:
    norms = {}
    for name in ("rank", "stage", "industry", "market"):
        counts = [len(a) for a in iter_pools(shards, name)]
        edges = np.r_[0, np.cumsum(counts)]
        if edges[-1] == 0:
            raise ValueError(f"{name} 无归一化样本")
        take = np.linspace(0, edges[-1]-1, min(NORM_ROWS, edges[-1]), dtype=np.int64)
        chunks = []
        for k, a in enumerate(iter_pools(shards, name)):
            l, r = np.searchsorted(take, edges[k:k+2])
            if l < r:
                # 取全片时保留旧轴布局，避免 NumPy 归约次序带来的 ULP 差。
                chunks.append(a if r - l == len(a) else a[take[l:r] - edges[k]])
        x = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        if len(x) != len(take) or not np.isfinite(x).any(axis=0).all():
            raise ValueError(f"{name} 训练归一化样本缺字段或不一致")
        norms[name] = NormStats.fit(x)
    return norms


@dataclass
class DayTable:
    dates: list[str]
    parts: list[slice]

    def local_day(self, i: int) -> int:
        return HISTORY - 1 + i


class FullBank:
    """提供与训练步骤兼容的日索引。快照在 CPU，紧凑时序在 CUDA。"""
    def __init__(self, shards, norms, device, deadline):
        n = sum(len(s.raw.keys) for s in shards)
        self.targets = (torch.empty(n, device=device, dtype=torch.float32),
                        torch.empty((n, HORIZON), device=device, dtype=torch.float32),
                        torch.empty((n, HORIZON), device=device, dtype=torch.bool))
        self.raw = DayTable([], [])
        self.refs, self.steps, self.rank_steps, self.devices = [], [], [], []
        self.device = device
        off = 0
        for k, s in enumerate(shards):
            x, t = s.raw, s.target
            w = DeviceWindow(x, norms, "cpu")
            for name in ("stage", "industry", "market", "stock", "idx", "member"):
                setattr(w, name, getattr(w, name).to(device))
            w.groups = [g.to(device) for g in w.groups]
            w.raw = DayTable(x.dates.tolist(), x.parts)
            self.devices.append(w)
            j = len(self.refs)
            self.steps.extend(j + i for i in t.steps)
            self.rank_steps.extend(j + i for i in t.steps if t.mask[x.parts[i], -1].any())
            self.refs.extend((k, i) for i in range(len(x.parts)))
            self.raw.parts.extend(slice(off + a.start, off + a.stop) for a in x.parts)
            self.raw.dates.extend(w.raw.dates)
            next_off = off + len(x.keys)
            for dst, src in zip(self.targets, (t.q, t.y, t.mask), strict=True):
                dst[off:next_off].copy_(torch.from_numpy(src))
            off = next_off
            check_budget(deadline)
            joint.gate(deadline, resources=True)
        if off != n or self.raw.dates != sorted(set(self.raw.dates)):
            raise ValueError("全局训练日重复或行次错位")

    def inputs(self, i: int, arm: str):
        k, j = self.refs[i]
        rank, *rest = self.devices[k].inputs(j, arm)
        return (rank.to(self.device, non_blocking=True), *rest)


def check_parity(axis, cols) -> None:
    # 同口径短训窗：逐点路径、监督和拟合统计必须复现旧入口。
    a = int(axis.searchsorted(TRAIN.start))
    s = load_shard(axis, a, len(axis), cols)
    raw, _, bars = load_window(TRAIN, cols)
    t = make_targets(raw, aligned_paths(raw, bars, TRAIN))
    if not raw.keys.equals(s.raw.keys) or not raw.dates.equals(s.raw.dates) or not all(
            np.array_equal(getattr(t, f), getattr(s.target, f)) for f in ("mask", "y", "q")):
        raise AssertionError("§6/§8 同窗候选或监督不一致")
    norm = fit_norms(raw, t)
    if {k: v.to_dict() for k, v in norm.items()} != {k: v.to_dict() for k, v in full_norms([s]).items()}:
        raise AssertionError("单分块全量归一化未复现 §6")
    orig, one = DeviceWindow(raw, norm, "cpu"), DeviceWindow(s.raw, norm, "cpu")
    for i in (0, len(raw.parts)//2, len(raw.parts)-1):
        if not all(torch.equal(x, y) for x, y in zip(orig.inputs(i, "joint"), one.inputs(i, "joint"), strict=True)):
            raise AssertionError("§6/§8 同窗日输入不一致")
    del orig, one, raw, bars, t, s
    # 跨真实年界：两段和未切片版必须保持同样的输入及年末成熟标签。
    b = int(axis.searchsorted("2022-01-01"))
    lo, hi = b - 8, b + 10
    whole = load_shard(axis[:hi], lo, hi, cols)
    left, right = (load_shard(axis[:hi], p, q, cols) for p, q in ((lo, b), (b, hi)))
    if not left.target.mask[left.raw.parts[-1], -1].any() or not whole.raw.keys.equals(
            pd.concat([left.raw.keys, right.raw.keys], ignore_index=True)):
        raise AssertionError("真实年界丢掉了候选或跨年成熟标签")
    for name in ("mask", "y", "q"):
        if not np.array_equal(getattr(whole.target, name), np.concatenate([getattr(z.target, name) for z in (left,right)])):
            raise AssertionError(f"真实年界 {name} 不一致")
    orig = DeviceWindow(whole.raw, norm, "cpu")
    j = 0
    for s in (left, right):
        w = DeviceWindow(s.raw, norm, "cpu")
        for i in range(len(s.raw.parts)):
            if not all(torch.equal(x, y) for x, y in zip(orig.inputs(j,"joint"), w.inputs(i,"joint"), strict=True)):
                raise AssertionError(f"真实年界日输入不一致: {s.raw.dates[i]}")
            j += 1
    print("[parity] §6 同窗与 2021→2022 跨年真实样本标签/输入通过", flush=True)


def score(models, norms, cols, device, deadline):
    frames = []
    for w in DEV:
        raw, head, _ = load_window(w, cols, prefix=True)
        dat, first = DeviceWindow(raw, norms, device), DeviceWindow(head, norms, device)
        joint.verify_prefix(dat, first)
        for seed in SEEDS:
            result = {}
            for arm in ARMS:
                model = models[seed][arm]
                values, prefix = joint.predict(model, dat, arm, deadline), joint.predict(model, first, arm, deadline)
                if not np.array_equal(values[raw.parts[0]], prefix):
                    raise AssertionError(f"{w.name}/{seed}/{arm} 首日截断预测不一致")
                result[arm] = values
            r, j = result["rank"], result["joint"]
            paths = j[:, 1:].astype(np.float64) * PATH_UNIT
            frames.append(raw.keys.assign(seed=seed, rank_score=r[:, 0], joint_score=j[:, 0],
                                          **dict(zip(PATH_COLUMNS, paths.T, strict=True))))
        print(f"[score {w.name}] {w.rows:,} candidates per seed; full window and prefix checked", flush=True)
        del dat, first, raw, head
        torch.cuda.empty_cache()
    frame = pd.concat(frames, ignore_index=True)
    keys = [*KEY, "seed"]
    previous = pd.read_parquet(checked_output("joint_scores.parquet"), columns=keys)
    if frame.duplicated(keys).any() or not np.array_equal(frame[keys].sort_values(keys).to_numpy(),
                                                         previous.sort_values(keys).to_numpy()):
        raise AssertionError("开发窗候选键不同于 §6")
    return frame


def save(report, frame, models, deadline):
    paths = [checked_output(name) for name in (SCORES, MODELS, FIT)]
    if any(p.exists() for p in paths):
        raise FileExistsError("保留已有全量实验结果，拒绝覆盖")
    with tempfile.TemporaryDirectory(dir=OUT, prefix=".joint-full-staging-") as tmp:
        a, b, c = (Path(tmp) / p.name for p in paths)
        pq.write_table(pa.Table.from_pandas(frame, schema=SCHEMA, preserve_index=False), a,
                       compression="zstd", row_group_size=65_536)
        weights = {str(s): {arm: {k: t.cpu() for k, t in models[s][arm].state_dict().items()}
                            for arm in ARMS} for s in SEEDS}
        torch.save(weights, b)
        read = torch.load(b, map_location="cpu", weights_only=True)
        if any(not torch.equal(x, read[s][arm][k]) or not torch.isfinite(x).all().item()
               for s, entries in weights.items() for arm, state in entries.items() for k, x in state.items()):
            raise AssertionError("全量权重回读异常")
        if pq.ParquetFile(a).metadata.num_rows != len(frame):
            raise AssertionError("全量得分写入行数不一致")
        report.update(scores_sha256=sha256(a), models_sha256=sha256(b), score_rows=len(frame),
                      peak_reserved_GiB=torch.cuda.max_memory_reserved()/GIB)
        c.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        check_budget(deadline)
        joint.gate(deadline, resources=True)
        for src, dst in zip((a,b,c), paths, strict=True):
            if dst.exists():
                raise FileExistsError(f"目标被占用: {dst}")
            src.rename(dst)


def run(check_only=False):
    started = time.perf_counter()
    deadline = started + MAX_SECONDS
    if not check_only and any(checked_output(p).exists() for p in (FIT, MODELS, SCORES)):
        raise FileExistsError("全量产物已存在，未启动训练")
    if psutil.virtual_memory().available < MIN_FREE_RAM * GIB:
        raise MemoryError("开跑可用 RAM 不满 8 GiB")
    cols, axis = feature_columns(), train_axis()
    torch.set_num_threads(2)
    check_parity(axis, cols)
    if check_only:
        return
    device, hardware = joint.configure_cuda()
    shards, stats = [], []
    for lo, hi in train_ranges(axis):
        s = load_shard(axis, lo, hi, cols)
        shards.append(s)
        stats.append({**s.raw.coverage(), "quote_rows": s.quotes, "label_through": s.quote_end,
                      "steps": len(s.target.steps), "label_rows": s.target.mask.sum(axis=0).tolist()})
        print(f"[shard {axis[lo][:4]}] {stats[-1]['rows']:,} candidates, {stats[-1]['steps']} supervised days; quotes through {s.quote_end}", flush=True)
        check_budget(deadline)
    rows = sum(x["rows"] for x in stats)
    labeled = sum(sum(s.raw.parts[i].stop - s.raw.parts[i].start for i in s.target.steps) for s in shards)
    passes = int(labeled) * EPOCHS * len(SEEDS) * len(ARMS)
    if not 0 < rows <= MAX_ROWS or not 0 < passes <= MAX_PASSES:
        raise ValueError("全期候选或训练行次超预算")
    norms = full_norms(shards)
    bank = FullBank(shards, norms, device, deadline)
    del s, shards
    pilot = joint.pilot(bank, bank.targets, bank.steps, bank.rank_steps, device, deadline)
    print(f"[training-start] {len(bank.steps):,} days x {EPOCHS} epochs x {len(SEEDS)} seeds x {len(ARMS)} arms; {passes:,} candidate passes", flush=True)
    models, fits = {}, {}
    for seed in SEEDS:
        models[seed], fits[str(seed)] = {}, {}
        for arm in ARMS:
            check_budget(deadline)
            print(f"[fit-start] seed={seed} arm={arm}", flush=True)
            models[seed][arm], fits[str(seed)][arm] = joint.fit(bank, bank.targets, bank.steps, arm=arm,
                                                              seed=seed, device=device, deadline=deadline)
    train = {"warmup_from": axis[0], "start": axis[HISTORY-1], "end": axis[-1], "label_ceiling": TRAIN_END,
             "days": len(bank.raw.dates), "rows": rows, "steps_per_epoch": len(bank.steps),
             "rank_steps": len(bank.rank_steps), "last_path_signal": bank.raw.dates[bank.steps[-1]],
             "last_rank_signal": bank.raw.dates[bank.rank_steps[-1]], "candidate_passes": passes,
             "shards": stats, "fits": fits}
    del bank
    torch.cuda.empty_cache()
    frame = score(models, norms, cols, device, deadline)
    report = {"protocol": PROTOCOL, "hardware": hardware, "train": train, "pilot": pilot,
              "seeds": list(SEEDS), "parameters": PARAMETERS, "epochs": EPOCHS,
              "path_unit": PATH_UNIT, "path_weight": PATH_WEIGHT, "gbdt_model_input": False,
              "normalization": {k: n.to_dict() for k, n in norms.items()}, "feature_sha256": FEATURE_SHA,
              "dev_prefix_exact": True, "dev_keys_match_section6": True,
              "source_sha256": {fn: sha256(Path(__file__).with_name(fn)) for fn in (
                  Path(__file__).name, "return_path_joint.py", "return_path_joint_data.py", "return_path_joint_model.py",
                  "return_path_joint_protocol.py", "return_path_labels.py")},
              "compute_seconds": round(time.perf_counter()-started, 3)}
    save(report, frame, models, deadline)
    print(f"[saved] {FIT}, {MODELS}, {SCORES}; total {time.perf_counter()-started:.3f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="仅真实同窗和跨年门禁，不训练")
    modes.add_argument("--train", action="store_true", help="通过门禁后全量训练并保存")
    try:
        run(parser.parse_args().check)
    except TimeoutError as e:
        raise SystemExit(f"未完成：全量协议墙钟/预估上限 {MAX_SECONDS}s；{e}") from e
