"""stage v2：验证期预测 vs 标签构造的 K 线对照页。

目的：不只看汇总指标，直接看模型提名落在标签中心之前/之中/之后。
每张卡选一个目标事件（命中 / 滞后 / 漏掉 / 跨尺度一致），画：
  - K 线 + nav
  - v2 标签中心（红=U 低点，绿=D 高点）与三尺度色带
  - 模型提名（蓝色三角，NMS=5，预算=该票该尺度真值事件数）
  - 真值事件到最近提名的虚线（距离 ≤20 日才画）
  - 卡内 6 个 (尺度×U/D) 的命中/距离汇总 + 逐日概率表

口径：seed 7，val 2023-01-03~2024-12-31；预算用真值事件数，仅作对照，不是实盘预算。
输出：docs/work_log/75_stage预测vs标签对照.html
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import labels as lb  # noqa: E402
from config import pipeline as cfg  # noqa: E402

ART = ROOT / "artifacts" / "models" / "stage_keypoint" / "stage_keypoint_7_20261207_003917"
VAL_DIR = cfg.LABELS_DIR / "keypoint"
OUT = ROOT / "docs" / "work_log" / "75_stage预测vs标签对照.html"
NMS = 5
SCALES = list(lb.KEYPOINT_SCALES)
CLS = {"U": 1, "D": 2}
WIN = 130


def load_labels() -> pd.DataFrame:
    fs = sorted(glob.glob(str(VAL_DIR / "keypoint_val_batch*.parquet")))
    if not fs:
        raise SystemExit("缺少 val 标签面板")
    d = pd.concat([pd.read_parquet(f, columns=["code", "date", "cS", "cM", "cL"]) for f in fs],
                  ignore_index=True)
    d["code"] = d["code"].astype(str)
    d["date"] = d["date"].astype(str)
    return d.sort_values(["code", "date"]).reset_index(drop=True)


def load_predictions(codes: set[str]) -> pd.DataFrame:
    idx = pd.read_parquet(ART / "val_index.parquet")
    idx["code"] = idx["code"].astype(str)
    idx["date"] = idx["date"].astype(str)
    mask = idx["code"].isin(codes).to_numpy()
    sub = idx.loc[mask].reset_index(drop=True)
    logp = np.load(ART / "val_logp.npy", mmap_mode="r")
    p = np.exp(np.asarray(logp[mask], dtype=np.float32))
    out = sub.copy()
    for i, s in enumerate(SCALES):
        for j, c in enumerate(lb.KEYPOINT_CLASSES):
            if c == "N":
                continue
            out[f"p{s}_{c}"] = p[:, i * len(lb.KEYPOINT_CLASSES) + j]
    return out


def load_ohlc(codes: set[str], start: str = "2023-01-01", end: str = "2024-12-31") -> pd.DataFrame:
    parts = []
    for y in (2023, 2024):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=["code", "date", "open", "high", "low", "close", "nav"])
            d["code"] = d["code"].astype(str)
            d["date"] = d["date"].astype(str)
            parts.append(d[d["code"].isin(codes)])
    if not parts:
        raise SystemExit("缺少 clean 行情")
    return pd.concat(parts, ignore_index=True).drop_duplicates(["code", "date"], keep="last")


def nms_pick(score: np.ndarray, k: int, tol: int = NMS) -> np.ndarray:
    n = len(score)
    if k <= 0 or n == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(-score, kind="stable")
    dead = np.zeros(n, dtype=bool)
    picked: list[int] = []
    for i in order:
        i = int(i)
        if dead[i]:
            continue
        picked.append(i)
        dead[max(0, i - tol):min(n, i + tol + 1)] = True
        if len(picked) >= k:
            break
    return np.asarray(sorted(picked), dtype=np.int64)


def nearest_dists(true_idx: np.ndarray, pred_idx: np.ndarray) -> np.ndarray:
    if len(true_idx) == 0 or len(pred_idx) == 0:
        return np.empty(0, dtype=np.int64)
    n = len(pred_idx)
    j = np.searchsorted(pred_idx, true_idx)
    lo = pred_idx[np.clip(j - 1, 0, n - 1)]
    hi = pred_idx[np.clip(j, 0, n - 1)]
    d_lo = np.where(j > 0, np.abs(true_idx - lo), np.inf)
    d_hi = np.where(j < n, np.abs(true_idx - hi), np.inf)
    pick = np.where(d_lo <= d_hi, lo, hi)
    return (pick - true_idx).astype(np.int64)


def per_stock(df: pd.DataFrame) -> dict:
    out: dict = {}
    for s in SCALES:
        for name, cls in CLS.items():
            t = np.flatnonzero(df[f"c{s}"].to_numpy() == cls)
            score = df[f"p{s}_{name}"].to_numpy(dtype=np.float64)
            picks = nms_pick(score, len(t))
            d = nearest_dists(t, picks)
            ad = np.abs(d)
            out[f"{s}_{name}"] = {
                "n_true": int(len(t)), "n_pred": int(len(picks)),
                "hits5": int((ad <= 5).sum()),
                "hit_rate": round(float((ad <= 5).mean()), 4) if len(t) else None,
                "median": float(np.median(ad)) if len(ad) else None,
                "p90": float(np.percentile(ad, 90)) if len(ad) else None,
                "lag": int(((ad > 5) & (ad <= 20)).sum()),
                "miss": int((ad > 20).sum()),
                "true": t, "picks": picks, "d": d,
            }
    return out


def choose_anchor(m: dict, mode: str) -> int | None:
    t, d = m["true"], m["d"]
    if len(t) == 0:
        return None
    ad = np.abs(d)
    if mode == "hit":
        idx = np.flatnonzero(ad <= 5)
    elif mode == "lag":
        idx = np.flatnonzero((ad > 5) & (ad <= 20))
    elif mode == "miss":
        idx = np.flatnonzero(ad > 20)
    else:
        idx = np.arange(len(t))
    if len(idx) == 0:
        return None
    # 取该类里距离最典型的一例（中位），保证不是极端样本
    order = idx[np.argsort(ad[idx])]
    return int(t[order[len(order) // 2]])


def build_card(df: pd.DataFrame, code: str, tag: str, anchor: int, m: dict) -> dict:
    sdf = df[df["code"] == code].sort_values("date").reset_index(drop=True)
    n = len(sdf)
    a = max(0, min(anchor - WIN // 2, n - WIN))
    b = min(n, a + WIN)
    a = max(0, b - WIN)
    w = sdf.iloc[a:b].reset_index(drop=True)
    c = {s: [int(x) for x in w[f"c{s}"].to_numpy()] for s in SCALES}
    p = {f"{s}_{name}": [round(float(x), 3) for x in w[f"p{s}_{name}"].to_numpy()]
         for s in SCALES for name in CLS}
    picks = {}
    for s in SCALES:
        for name in CLS:
            key = f"{s}_{name}"
            picks[key] = [int(i - a) for i in m[key]["picks"] if a <= i < b]
    return {
        "code": code, "tag": tag, "n": len(w),
        "date": [str(x)[:10] for x in w["date"]],
        "ohlc": [[round(float(x), 3) for x in row]
                 for row in w[["open", "high", "low", "close"]].to_numpy()],
        "nav": [round(float(x), 4) for x in w["nav"].to_numpy()],
        "c": c, "p": p, "picks": picks,
        "stats": {k: {kk: vv for kk, vv in v.items() if kk not in ("true", "picks", "d")}
                  for k, v in m.items()},
    }


def build_html(cards: list[dict]) -> str:
    payload = json.dumps(cards, ensure_ascii=False, separators=(",", ":"))
    return _TEMPLATE.replace("__DATA__", payload)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>stage v2 — 预测 vs 标签</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--fg:#e6edf3;--mut:#8b949e;--bd:#30363d;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.55 -apple-system,"Segoe UI",sans-serif;padding:24px}
h1{font-size:18px;margin:0 0 6px;font-weight:600}
.sub{color:var(--mut);margin-bottom:20px;font-size:12px;max-width:1100px;line-height:1.7}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:16px 18px;margin-bottom:22px}
.card h2{font-size:14px;margin:0 0 4px;font-weight:600}
.meta{color:var(--mut);font-size:11px;margin-bottom:10px}
svg{width:100%;height:auto;display:block}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin:8px 0 0;font-size:11px;color:var(--mut)}
.legend span{display:inline-flex;align-items:center;gap:5px}
.dot{width:10px;height:10px;border-radius:2px;display:inline-block}
.tri{width:0;height:0;border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:9px solid #79c0ff;display:inline-block}
table{border-collapse:collapse;width:100%;font-size:11px}
th,td{border-bottom:1px solid var(--bd);padding:3px 6px;text-align:right;font-variant-numeric:tabular-nums}
th{color:var(--mut);font-weight:400;background:var(--panel)}
td:first-child,th:first-child{text-align:left}
.tblwrap{max-height:260px;overflow:auto;margin-top:10px;border:1px solid var(--bd);border-radius:6px}
.u{color:#f85149}.d{color:#3fb950}.nn{color:#6e7681}.pred{color:#79c0ff}
.sum{margin:8px 0 0;font-size:11px;color:var(--mut);line-height:1.8}
.sum b{color:var(--fg);font-weight:500}
</style></head><body>
<h1>stage v2 — 验证期预测 vs 标签构造</h1>
<div class="sub">
seed 7，val 2023-01-03~2024-12-31。每张卡选一个目标事件，窗口 130 交易日。
<b>圆点</b>=v2 标签中心（红 U / 绿 D）；<b>上方三条色带</b>=标签 S/M/L；
<b>下方三条预测轨道</b>=模型 S/M/L 提名（▲=U，▼=D，颜色=尺度，白色描边=±5 内命中真值；NMS=5，预算=该票该尺度真值事件数）。
预算为 oracle 对照口径，不是实盘预算。
</div>
<div id="app"></div>
<script>
const DATA=__DATA__;
const SC=["S","M","L"], CL={0:"#6e7681",1:"#f85149",2:"#3fb950"}, NM={0:"N",1:"U",2:"D"};
const PC={S:"#79c0ff",M:"#d29922",L:"#bc8cff"};
function hitAt(c,sc,name,i){
  const cls=name==="U"?1:2;
  for(let d=-5;d<=5;d++){const j=i+d;if(j>=0&&j<c.n&&c.c[sc][j]===cls)return true;}
  return false;
}
function chart(c){
  const W=1180,padL=54,padR=18,padT=24,kh=230,nh=72,gap=16,n=c.n,iw=W-padL-padR,dx=iw/n,cw=Math.max(1.2,dx*0.55);
  const bh=12,bgap=4,bandTop=padT+kh+gap+nh+18,bandsH=3*bh+2*bgap;
  const predH=22,predGap=6,predTop=bandTop+bandsH+24,predsH=3*predH+2*predGap,H=predTop+predsH+42;
  let lo=1e9,hi=-1e9;c.ohlc.forEach(o=>{lo=Math.min(lo,o[2]);hi=Math.max(hi,o[1])});
  const kY=v=>padT+kh-(v-lo)/(hi-lo||1)*kh;
  let nlo=1e9,nhi=-1e9;c.nav.forEach(v=>{nlo=Math.min(nlo,v);nhi=Math.max(nhi,v)});
  const ny0=padT+kh+gap,nY=v=>ny0+nh-(v-nlo)/(nhi-nlo||1)*nh;
  const X=i=>padL+i*dx+dx/2;
  let s=`<svg viewBox="0 0 ${W} ${H}">`;
  for(let g=0;g<=4;g++){const v=lo+(hi-lo)*g/4,y=kY(v);
    s+=`<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#30363d" stroke-width="0.5"/>`;
    s+=`<text x="${padL-6}" y="${y+3}" fill="#8b949e" font-size="9.5" text-anchor="end">${v.toFixed(2)}</text>`;}
  for(let i=0;i<n;i++){const o=c.ohlc[i],x=X(i),up=o[3]>=o[0],col=up?'#f85149':'#3fb950';
    s+=`<line x1="${x}" y1="${kY(o[1])}" x2="${x}" y2="${kY(o[2])}" stroke="${col}" stroke-width="0.8" opacity="0.8"/>`;
    const y1=kY(Math.max(o[0],o[3])),y2=kY(Math.min(o[0],o[3]));
    s+=`<rect x="${x-cw/2}" y="${y1}" width="${cw}" height="${Math.max(0.9,y2-y1)}" fill="${up?col:'none'}" stroke="${col}" stroke-width="0.8" opacity="0.8"/>`;}
  s+=`<polyline points="${c.nav.map((v,i)=>`${X(i)},${nY(v)}`).join(' ')}" fill="none" stroke="#79c0ff" stroke-width="1.2" opacity="0.45"/>`;
  // label circles
  SC.forEach((sc,si)=>{
    for(let i=0;i<n;i++){const v=c.c[sc][i]; if(v===0)continue;
      s+=`<circle cx="${X(i)}" cy="${nY(c.nav[i])}" r="${2.6+si*0.7}" fill="${CL[v]}" stroke="#161b22" stroke-width="0.8"/>`;}
  });
  s+=`<text x="10" y="${bandTop-5}" fill="#8b949e" font-size="10">标签</text>`;
  s+=`<text x="10" y="${predTop-5}" fill="#8b949e" font-size="10">预测</text>`;
  // 上方：标签色带
  SC.forEach((sc,bi)=>{const y0=bandTop+bi*(bh+bgap);
    s+=`<text x="${padL-6}" y="${y0+9}" fill="#8b949e" font-size="10" text-anchor="end">${sc}</text>`;
    for(let i=0;i<n;i++){const cl=c.c[sc][i];
      s+=`<rect x="${padL+i*dx}" y="${y0}" width="${dx+0.5}" height="${bh}" fill="${CL[cl]}" opacity="${cl===0?0.35:0.95}"/>`;}
  });
  // 下方：模型预测轨道（三条）
  SC.forEach((sc,bi)=>{
    const y0=predTop+bi*(predH+predGap);
    s+=`<text x="${padL-6}" y="${y0+11}" fill="#8b949e" font-size="10" text-anchor="end">P${sc}</text>`;
    s+=`<rect x="${padL}" y="${y0}" width="${iw}" height="${predH}" rx="3" fill="#21262d" stroke="#30363d" stroke-width="0.5"/>`;
    for(const name of ["U","D"]){
      const arr=c.picks[sc+"_"+name]||[];
      arr.forEach(i=>{
        const x=X(i),hit=hitAt(c,sc,name,i),edge=hit?'#e6edf3':'#161b22',ew=hit?1.2:0.6;
        s+=`<line x1="${x}" y1="${y0+2}" x2="${x}" y2="${y0+predH-2}" stroke="${PC[sc]}" stroke-width="0.6" opacity="0.25"/>`;
        if(name==="U"){
          s+=`<path d="M${x-4.4} ${y0+15}L${x+4.4} ${y0+15}L${x} ${y0+4}Z" fill="${PC[sc]}" stroke="${edge}" stroke-width="${ew}"/>`;
        }else{
          s+=`<path d="M${x-4.4} ${y0+7}L${x+4.4} ${y0+7}L${x} ${y0+18}Z" fill="${PC[sc]}" stroke="${edge}" stroke-width="${ew}"/>`;
        }
      });
    }
  });
  const dateY=predTop+predsH+15;
  for(let i=0;i<n;i+=8){s+=`<text x="${X(i)}" y="${dateY}" fill="#8b949e" font-size="9" text-anchor="middle" transform="rotate(-38 ${X(i)} ${dateY})">${c.date[i].slice(5)}</text>`;}
  s+='</svg>'; return s;
}
function card(c,idx){
  const st=c.stats;
  let sum='';
  SC.forEach(s=>["U","D"].forEach(name=>{const m=st[s+"_"+name];
    if(!m||!m.n_true)return;
    sum+=`<span style="margin-right:14px"><b>${s}-${name}</b> 真值 ${m.n_true} / 命中@±5 ${m.hits5} (${(m.hit_rate*100).toFixed(0)}%) / 中位 ${m.median??"—"}d / p90 ${m.p90??"—"}d / 漏 ${m.miss}</span>`;}));
  let rows='<table><thead><tr><th>日期</th><th>close</th><th>nav</th><th>S</th><th>M</th><th>L</th>'+
    '<th>pS_U</th><th>pS_D</th><th>pM_U</th><th>pM_D</th><th>pL_U</th><th>pL_D</th><th>提名</th></tr></thead><tbody>';
  for(let k=0;k<c.n;k++){
    const cls=x=>x===1?'u':(x===2?'d':'nn');
    let tags=[];
    SC.forEach(s=>["U","D"].forEach(name=>{if((c.picks[s+"_"+name]||[]).includes(k))tags.push(s+name);}));
    rows+=`<tr${tags.length?' style="background:#1b222b"':''}><td>${c.date[k]}</td><td>${c.ohlc[k][3].toFixed(2)}</td><td>${c.nav[k].toFixed(3)}</td>`+
      `<td class="${cls(c.c.S[k])}">${NM[c.c.S[k]]}</td><td class="${cls(c.c.M[k])}">${NM[c.c.M[k]]}</td><td class="${cls(c.c.L[k])}">${NM[c.c.L[k]]}</td>`+
      `<td>${c.p.S_U[k].toFixed(2)}</td><td>${c.p.S_D[k].toFixed(2)}</td><td>${c.p.M_U[k].toFixed(2)}</td><td>${c.p.M_D[k].toFixed(2)}</td><td>${c.p.L_U[k].toFixed(2)}</td><td>${c.p.L_D[k].toFixed(2)}</td>`+
      `<td class="pred">${tags.join(" ")}</td></tr>`;
  }
  rows+='</tbody></table>';
  return `<div class="card"><h2>${idx+1}. ${c.code} — ${c.tag}</h2>`+
    `<div class="meta">${c.date[0]} ~ ${c.date[c.n-1]} · ${c.n} 交易日 · 上=标签 S/M/L，下=预测 P-S/P-M/P-L · 预算=真值数 · NMS=5</div>`+
    chart(c)+
    `<div class="legend"><span><i class="dot" style="background:#f85149"></i>U 标签中心</span><span><i class="dot" style="background:#3fb950"></i>D 标签中心</span><span><i class="tri"></i>预测 U（▲）</span><span><i class="tri" style="transform:rotate(180deg)"></i>预测 D（▼）</span><span>白色描边=±5 内命中</span><span>颜色=尺度：S 蓝 / M 黄 / L 紫</span></div>`+
    `<div class="sum">${sum}</div><div class="tblwrap">${rows}</div></div>`;
}
document.getElementById("app").innerHTML=DATA.map((c,i)=>card(c,i)).join('');
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    lab = load_labels()
    g = lab.groupby("code")
    stat = pd.DataFrame({
        "n": g.size(),
        "SU": g.apply(lambda x: int((x.cS == 1).sum()), include_groups=False),
        "SD": g.apply(lambda x: int((x.cS == 2).sum()), include_groups=False),
        "MU": g.apply(lambda x: int((x.cM == 1).sum()), include_groups=False),
        "MD": g.apply(lambda x: int((x.cM == 2).sum()), include_groups=False),
        "LU": g.apply(lambda x: int((x.cL == 1).sum()), include_groups=False),
        "LD": g.apply(lambda x: int((x.cL == 2).sum()), include_groups=False),
        "tri": g.apply(lambda x: int(((x.cS == 1) & (x.cM == 1) & (x.cL == 1)).sum()),
                       include_groups=False),
    })
    stat = stat[stat["n"] >= 150]
    candidates: set[str] = set()
    for col in ("SU", "SD", "MU", "LU", "tri"):
        candidates |= set(stat.sort_values(col, ascending=False).head(30).index)
    print(f"[cand] {len(candidates)} 票")

    pred = load_predictions(candidates)
    df = lab[lab["code"].isin(candidates)].merge(pred, on=["code", "date"], how="inner")
    ohlc = load_ohlc(candidates)
    df = df.merge(ohlc, on=["code", "date"], how="inner")
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    print(f"[data] {len(df):,} 行 / {df.code.nunique()} 票")

    metrics = {code: per_stock(sub) for code, sub in df.groupby("code", sort=False)}
    used: set[str] = set()
    picks: list[tuple[str, str, str, str]] = []

    def choose(tag: str, key: str, mode: str, min_n: int) -> None:
        best = None
        for code, m in metrics.items():
            if code in used:
                continue
            x = m[key]
            if x["n_true"] < min_n:
                continue
            if mode == "hit":
                score = x["hit_rate"] or 0
            elif mode == "lag":
                score = (x["lag"] / x["n_true"]) if x["n_true"] else 0
            elif mode == "miss":
                score = (x["miss"] / x["n_true"]) if x["n_true"] else 0
            else:
                score = 1
            if best is None or score > best[0]:
                best = (score, code, m)
        if best is None:
            return
        _, code, m = best
        anchor = choose_anchor(m[key], mode)
        if anchor is None:
            return
        used.add(code)
        picks.append((tag, code, key, mode, anchor, m))

    choose("S-U 命中", "S_U", "hit", 8)
    choose("S-U 滞后", "S_U", "lag", 8)
    choose("M-U 命中", "M_U", "hit", 5)
    choose("L-U 偏离", "L_U", "miss", 3)
    choose("S-D 命中", "S_D", "hit", 8)

    # 跨尺度一致 U：直接找同日 cS=cM=cL=1 的样本
    for code in stat.sort_values("tri", ascending=False).index:
        if code in used or int(stat.loc[code, "tri"]) <= 0:
            continue
        sub = df[df["code"] == code].sort_values("date").reset_index(drop=True)
        idx = np.flatnonzero((sub["cS"] == 1) & (sub["cM"] == 1) & (sub["cL"] == 1))
        if len(idx) == 0:
            continue
        used.add(code)
        picks.append(("跨尺度 U 对照", code, "S_U", "triple", int(idx[len(idx) // 2]),
                      metrics[code]))
        break

    cards = []
    for tag, code, key, mode, anchor, m in picks:
        card = build_card(df, code, tag, anchor, m)
        cards.append(card)
        print(f"  {code} {tag}: anchor={anchor} n={card['n']}")

    if not cards:
        raise SystemExit("没有可用样本")
    Path(a.out).write_text(build_html(cards), encoding="utf-8")
    print(f"[write] {a.out} ({len(cards)} 卡)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
