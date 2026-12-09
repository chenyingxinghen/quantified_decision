"""关键点标签 v2 的 K 线可视化复核（03 §9-5）。

目的：人工确认三尺度切分与直觉一致，而不是只看统计量。生成自包含 HTML，
每张卡展示：K 线 + nav + **S/M/L 三条色带** + 各尺度枢轴标记 + 逐日标签表。

色带映射（中国习惯）：
    灰 = N 无事件 · 红 = U 上升起点 · 绿 = D 下降起点
软标签概率以透明度表示（中心不透明、扩散边缘半透明）。

选样不是硬编码——在指定期内按四类结构自动检索：
    1. 长趋势多次回撤（L=N 且 S=D 较多）        → 检验「回撤由跨尺度组合承载」
    2. 尺度一致的趋势启动（L=M=S=U 较多）        → 检验粗尺度是否也认为这是起点
    3. 频繁小尺度事件但 L 始终无事件（震荡）      → 检验「不追」的判据
    4. 大尺度下行起点（L=D 且 S=D）              → 检验真反转识别

用法（指定 --out 可避免覆盖工作日志中的历史报告）：
    python scripts/diagnostics/45_keypoint_visual.py --out data/_meta/keypoint_visual.html
    python scripts/diagnostics/45_keypoint_visual.py --codes 000004 301182 --start 2023-03-01 --end 2023-09-30 --out data/_meta/keypoint_visual.html
"""
from __future__ import annotations

import argparse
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

KP_DIR = cfg.LABELS_DIR / "keypoint"
OUT_HTML = cfg.ROOT / "docs" / "work_log" / "44_关键点标签K线复核.html"
RAW_COLS = ["code", "date", "open", "high", "low", "close", "nav",
            "is_suspended", "is_outlier", "is_new"]

_TAG = {0: "N", 1: "U", 2: "D"}


def _load_labels(split: str, cols: list[str] | None = None) -> pd.DataFrame:
    fs = sorted(KP_DIR.glob(f"keypoint_{split}_batch*.parquet"))
    if not fs:
        raise SystemExit(f"缺少面板: {KP_DIR}/keypoint_{split}_batch*.parquet")
    need = cols or (["code", "date"] + [f"c{s}" for s in lb.KEYPOINT_SCALES]
                    + [f"y{s}_{c}" for s in lb.KEYPOINT_SCALES for c in lb.KEYPOINT_CLASSES])
    return pd.concat([pd.read_parquet(f, columns=need) for f in fs], ignore_index=True)


def _load_ohlc(start: str, end: str) -> pd.DataFrame:
    parts = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        p = cfg.CLEAN_DIR / f"daily_{y}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=RAW_COLS,
                                         filters=[("date", ">=", start), ("date", "<=", end)]))
    if not parts:
        raise SystemExit("clean 数据缺失")
    return pd.concat(parts, ignore_index=True).drop_duplicates(["code", "date"], keep="last")


def _scan_candidates(lab: pd.DataFrame, min_days: int = 150) -> dict[str, list[str]]:
    """按四类结构检索股票，返回每类的前 2 只。"""
    g = lab.groupby("code")
    stat = pd.DataFrame({
        "n": g.size(),
        "pullback": g.apply(lambda x: int(((x.cL == 0) & (x.cS == 2)).sum()), include_groups=False),
        "pb_start": g.apply(lambda x: int(((x.cL == 0) & (x.cS == 1)).sum()), include_groups=False),
        "align_up": g.apply(lambda x: int(((x.cL == 1) & (x.cM == 1) & (x.cS == 1)).sum()),
                            include_groups=False),
        "real_down": g.apply(lambda x: int(((x.cL == 2) & (x.cS == 2)).sum()), include_groups=False),
        "s_only": g.apply(lambda x: int(((x.cL == 0) & (x.cS != 0)).sum()), include_groups=False),
    })
    stat = stat[stat["n"] >= min_days].copy()
    if stat.empty:
        return {}

    def top(col: str, k: int = 2) -> list[str]:
        s = stat.sort_values(col, ascending=False)
        return [c for c in s.index[:k] if s.loc[c, col] > 0]

    return {
        "长趋势内多次回撤": top("pullback"),
        "三尺度一致的上升起点": top("align_up"),
        "小尺度频繁事件、大尺度无": top("s_only"),
        "大尺度真下行": top("real_down"),
    }


def _slice(lab: pd.DataFrame, ohlc: pd.DataFrame, code: str,
           start: str, end: str) -> dict | None:
    o = ohlc[(ohlc["code"] == code) & (ohlc["date"] >= start) & (ohlc["date"] <= end)]
    o = o.sort_values("date")
    if len(o) < 10:
        return None
    m = lab[lab["code"] == code][["code", "date"] + [f"c{s}" for s in lb.KEYPOINT_SCALES]]
    d = o[["code", "date"]].merge(m, on=["code", "date"], how="left")
    keep = (d[f"c{s}"].notna() for s in lb.KEYPOINT_SCALES)
    d = d[pd.concat(keep, axis=1).all(axis=1)]
    if len(d) < 10:
        return None
    o = o[o["date"].isin(d["date"])].reset_index(drop=True)
    d = d.reset_index(drop=True)
    n = len(o)
    return {
        "code": code,
        "n": n,
        "date": [str(x)[:10] for x in o["date"]],
        "ohlc": [[round(float(x), 3) for x in row]
                 for row in o[["open", "high", "low", "close"]].to_numpy()],
        "nav": [round(float(x), 4) for x in o["nav"].to_numpy()],
        "c": {s: [int(x) for x in d[f"c{s}"].to_numpy()] for s in lb.KEYPOINT_SCALES},
    }


def _build_html(cards: list[dict], k_by_scale: dict, meta: dict) -> str:
    payload = json.dumps(cards, ensure_ascii=False, separators=(",", ":"))
    kjs = json.dumps({s: round(float(k_by_scale[s]), 3) for s in lb.KEYPOINT_SCALES})
    tjs = json.dumps({s: lb.SCALE_T[s] for s in lb.KEYPOINT_SCALES})
    return _TEMPLATE.replace("__DATA__", payload).replace("__K__", kjs).replace("__T__", tjs) \
        .replace("__META__", json.dumps(meta, ensure_ascii=False))


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>关键点标签 v2 — K 线复核</title>
<style>
:root{--bg:#0d1117;--panel:#161b22;--fg:#e6edf3;--mut:#8b949e;--bd:#30363d;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.6 -apple-system,"Segoe UI",sans-serif;padding:24px}
h1{font-size:18px;margin:0 0 6px;font-weight:600}
.sub{color:var(--mut);margin-bottom:20px;font-size:12px;max-width:1000px}
.card{background:var(--panel);border:1px solid var(--bd);border-radius:10px;padding:16px 18px;margin-bottom:22px}
.card h2{font-size:14px;margin:0 0 4px;font-weight:600}
.meta{color:var(--mut);font-size:11px;margin-bottom:10px}
svg{width:100%;height:auto;display:block}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:8px 0 0;font-size:11px;color:var(--mut)}
.legend span{display:inline-flex;align-items:center;gap:5px}
.dot{width:10px;height:10px;border-radius:2px;display:inline-block}
.note{color:var(--mut);font-size:11px;margin-top:8px;line-height:1.7}
code{background:#21262d;padding:1px 5px;border-radius:4px;color:#79c0ff}
table{border-collapse:collapse;width:100%;margin-top:12px;font-size:11px}
th,td{border-bottom:1px solid var(--bd);padding:3px 6px;text-align:right;font-variant-numeric:tabular-nums}
th{color:var(--mut);font-weight:400;background:var(--panel)}
td:first-child,th:first-child{text-align:left}
.tblwrap{max-height:300px;overflow:auto;margin-top:10px;border:1px solid var(--bd);border-radius:6px}
.badge{display:inline-block;padding:0 6px;border-radius:3px;font-size:10px;color:#fff}
.u{color:#f85149}.d{color:#3fb950}.nn{color:#6e7681}
.combo{font-size:10px;padding:0 5px;border-radius:3px;border:1px solid var(--bd)}
</style></head><body>
<h1>关键点标签 v2 — K 线复核</h1>
<div class="sub">
规格 <code>docs/design/03_关键点趋势标签设计.md</code>。三尺度 zigzag：<b>S</b>=10 日 / <b>M</b>=20 日 / <b>L</b>=40 日，
阈值 <code>θ_k = k_k·ATR20/close</code>，k 见每卡 meta。枢轴按<b>它开启的段</b>命名：开启上升段 → <b class="u">U 上升起点</b>（低点），
开启下降段 → <b class="d">D 下降起点</b>（高点）。<b>没有回撤点/反弹点/震荡起点</b>——回撤由「L=N 且 S=D」这类跨尺度组合读出。<br>
色带：<span class="nn">灰=N 无事件</span> · <span class="u">红=U</span> · <span class="d">绿=D</span>；透明度=软标签权重（中心 1.0，邻域按三角核衰减）。
每根 K 线下方三条色带自上而下为 S / M / L。nav 上的圆点是该尺度的枢轴中心，同色连线是同一尺度认定的「一段」
（S 灰细虚 / M 黄虚 / L 紫实）；三尺度同时有事件的日子画竖虚线，用于对齐检查。
<div id="kc" class="note"></div>
</div>
<div id="app"></div>
<script>
const DATA=__DATA__, K=__K__, T=__T__, META=__META__;
const SC=["S","M","L"];
const CL={0:"#6e7681",1:"#f85149",2:"#3fb950"};
const NM={0:"N",1:"U",2:"D"};
document.getElementById("kc").innerHTML="k_k = "+SC.map(s=>s+":"+K[s]).join(" · ")+" &nbsp;|&nbsp; T = "+SC.map(s=>s+":"+T[s]+"d").join(" · ")+" &nbsp;|&nbsp; 选样：共 "+DATA.length+" 段 / "+META.source;

function band(c,s,i){return CL[c[s][i]];}
function chart(c){
  const W=1180,padL=54,padR=18,padT=24;
  const kh=250,nh=90,gap=18,n=c.n,iw=W-padL-padR,dx=iw/n,cw=Math.max(1.2,dx*0.58);
  const bh=13,bgap=5, bandTop=padT+kh+gap+nh+16;
  const bandsH=3*bh+2*bgap, H=bandTop+bandsH+40;
  let lo=1e9,hi=-1e9;c.ohlc.forEach(o=>{lo=Math.min(lo,o[2]);hi=Math.max(hi,o[1])});
  const kY=v=>padT+kh-(v-lo)/(hi-lo||1)*kh;
  let nlo=1e9,nhi=-1e9;c.nav.forEach(v=>{nlo=Math.min(nlo,v);nhi=Math.max(nhi,v)});
  const ny0=padT+kh+gap, nY=v=>ny0+nh-(v-nlo)/(nhi-nlo||1)*nh;
  const X=i=>padL+i*dx+dx/2;
  let s=`<svg viewBox="0 0 ${W} ${H}">`;
  // 网格
  for(let g=0;g<=4;g++){const v=lo+(hi-lo)*g/4,y=kY(v);
    s+=`<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#30363d" stroke-width="0.5"/>`;
    s+=`<text x="${padL-6}" y="${y+3}" fill="#8b949e" font-size="9.5" text-anchor="end">${v.toFixed(2)}</text>`;}
  // K 线
  for(let i=0;i<n;i++){const o=c.ohlc[i],x=X(i),up=o[3]>=o[0],col=up?'#f85149':'#3fb950';
    s+=`<line x1="${x}" y1="${kY(o[1])}" x2="${x}" y2="${kY(o[2])}" stroke="${col}" stroke-width="0.8" opacity="0.85"/>`;
    const y1=kY(Math.max(o[0],o[3])),y2=kY(Math.min(o[0],o[3]));
    s+=`<rect x="${x-cw/2}" y="${y1}" width="${cw}" height="${Math.max(0.9,y2-y1)}" fill="${up?col:'none'}" stroke="${col}" stroke-width="0.8" opacity="0.85"/>`;}
  // nav
  s+=`<polyline points="${c.nav.map((v,i)=>`${X(i)},${nY(v)}`).join(' ')}" fill="none" stroke="#79c0ff" stroke-width="1.2" opacity="0.55"/>`;
  s+=`<text x="${padL-6}" y="${ny0+8}" fill="#79c0ff" font-size="9.5" text-anchor="end">nav</text>`;
  // 三尺度枢轴连线：直观显示段跨度差异（S 淡细 / M 中 / L 粗亮）
  const style={S:{c:"#8b949e",w:0.9,o:0.5,r:2.4},M:{c:"#d29922",w:1.4,o:0.8,r:3.2},L:{c:"#bc8cff",w:2.2,o:1.0,r:4.2}};
  ["L","M","S"].forEach(sc=>{
    const pts=[];for(let i=0;i<n;i++){if(c.c[sc][i]!==0)pts.push(i);}
    for(let k=0;k+1<pts.length;k++){ // 枢轴之间连段（同色，表示该尺度认定的"一段"）
      const a=pts[k],b=pts[k+1];
      s+=`<line x1="${X(a)}" y1="${nY(c.nav[a])}" x2="${X(b)}" y2="${nY(c.nav[b])}" `+
         `stroke="${style[sc].c}" stroke-width="${style[sc].w}" opacity="${style[sc].o}" stroke-dasharray="${sc==='L'?'':'2 2'}"/>`;
    }
    pts.forEach(i=>{const cl=c.c[sc][i];
      s+=`<circle cx="${X(i)}" cy="${nY(c.nav[i])}" r="${style[sc].r}" fill="${cl===1?'#f85149':'#3fb950'}" `+
         `stroke="${style[sc].c}" stroke-width="1.1"/>`;});
  });
  // 三条色带
  ["S","M","L"].forEach((sc,bi)=>{
    const y0=bandTop+bi*(bh+bgap);
    s+=`<text x="${padL-6}" y="${y0+10}" fill="#8b949e" font-size="10" text-anchor="end">${sc}</text>`;
    for(let i=0;i<n;i++){const cl=c.c[sc][i];
      s+=`<rect x="${padL+i*dx}" y="${y0}" width="${dx+0.5}" height="${bh}" fill="${CL[cl]}" opacity="${cl===0?0.45:1}"/>`;}
  });
  // 三尺度同时有事件 → 竖虚线（贯穿全图，用于对齐检查）
  for(let i=0;i<n;i++){if(["S","M","L"].every(sc=>c.c[sc][i]!==0)){
    s+=`<line x1="${X(i)}" y1="${padT}" x2="${X(i)}" y2="${bandTop+bandsH}" stroke="#d29922" stroke-width="0.7" stroke-dasharray="3 3" opacity="0.55"/>`;}}
  for(let i=0;i<n;i+=8){
    s+=`<text x="${X(i)}" y="${bandTop+bandsH+16}" fill="#8b949e" font-size="9" text-anchor="middle" transform="rotate(-38 ${X(i)} ${bandTop+bandsH+16})">${c.date[i].slice(5)}</text>`;}
  s+='</svg>';
  return s;
}
function ldir(c,i){
  // L 尺度最近的已完成事件决定当前所处大段的方向（0=未定）
  for(let j=i;j>=0;j--){if(c.c.L[j]!==0)return c.c.L[j];}
  return 0;
}
function combo(l,m,s,dL){
  // 关键：L=N 不带方向，必须结合「L 最近事件」才能读出语义
  if(l===0&&s===0) return '';
  const dirTxt = dL===1?'大段上升中':(dL===2?'大段下降中':'大段未定');
  if(l!==0&&s!==0){
    if(l===2&&s===2) return `<span class="combo" style="border-color:#f85149;color:#f85149">真反转：尺度一致转空</span>`;
    if(l===1&&m===1&&s===1) return `<span class="combo" style="border-color:#d29922;color:#d29922">三尺度一致启动</span>`;
    if(l===1&&s===1) return `<span class="combo" style="border-color:#3fb950;color:#3fb950">大尺度转多（小尺度同向）</span>`;
    if(l===2&&s===1) return `<span class="combo" style="border-color:#d29922;color:#d29922">小尺度转多但大尺度仍向下</span>`;
    return '';
  }
  // L=N：小尺度事件相对于大段方向的含义
  if(s===2) return dL===1
    ? '<span class="combo" style="border-color:#f85149;color:#f85149">回撤开始（大段上升中的小段转空）</span>'
    : (dL===2 ? '<span class="combo" style="border-color:#8b949e;color:#8b949e">下跌延续（大段下降中的小段转空）</span>'
              : '<span class="combo" style="border-color:#8b949e;color:#8b949e">小尺度转空（大段未定）</span>');
  if(s===1) return dL===1
    ? '<span class="combo" style="border-color:#3fb950;color:#3fb950">回撤结束/再入场（大段上升中的小段转多）</span>'
    : (dL===2 ? '<span class="combo" style="border-color:#d29922;color:#d29922">反弹（大段下降中的小段转多）</span>'
              : '<span class="combo" style="border-color:#8b949e;color:#8b949e">小尺度转多（大段未定）</span>');
  return '';
}
function card(c,i){
  const n=c.n, ch=chart(c);
  let sy0=c.nav[0], sy1=c.nav[n-1];
  let rows='<table><thead><tr><th>日期</th><th>close</th><th>nav</th><th>S</th><th>M</th><th>L</th><th>L段方向</th><th>跨尺度解读</th></tr></thead><tbody>';
  for(let k=0;k<n;k++){
    const cs=c.c.S[k],cm=c.c.M[k],cl=c.c.L[k],dl=ldir(c,k);
    const cls=x=>x===1?'u':(x===2?'d':'nn');
    const dlt=dl===1?'<span class="u">↑大段上升</span>':(dl===2?'<span class="d">↓大段下降</span>':'<span class="nn">—未定</span>');
    rows+=`<tr><td>${c.date[k]}</td><td>${c.ohlc[k][3].toFixed(2)}</td><td>${c.nav[k].toFixed(3)}</td>`+
      `<td class="${cls(cs)}">${NM[cs]}</td><td class="${cls(cm)}">${NM[cm]}</td><td class="${cls(cl)}">${NM[cl]}</td>`+
      `<td>${dlt}</td><td style="text-align:left">${combo(cl,cm,cs,dl)}</td></tr>`;
  }
  rows+='</tbody></table>';
  // 结构统计 + 各尺度段跨度中位（视觉判断的数字佐证）
  let cnt=(f)=>c.c.S.reduce((a,_,k)=>a+(f(c.c.L[k],c.c.M[k],c.c.S[k])?1:0),0);
  const gaps=(sc)=>{const p=[];for(let i=0;i<n;i++)if(c.c[sc][i]!==0)p.push(i);
    if(p.length<2)return '—';const g=[];for(let i=1;i<p.length;i++)g.push(p[i]-p[i-1]);
    g.sort((a,b)=>a-b);return g[Math.floor(g.length/2)]+'d';};
  const statInfo=`段跨度中位 S ${gaps("S")} / M ${gaps("M")} / L ${gaps("L")} · `+
    `L=N且S=D ${cnt((l,m,s)=>l===0&&s===2)}日 · L=D且S=D ${cnt((l,m,s)=>l===2&&s===2)}日 · `+
    `三尺度一致U ${cnt((l,m,s)=>l===1&&m===1&&s===1)}日 · 全N ${cnt((l,m,s)=>l===0&&m===0&&s===0)}日`;
  const lg='<div class="legend">'+
    '<span><i class="dot" style="background:#6e7681;opacity:.45"></i>N 无事件</span>'+
    '<span><i class="dot" style="background:#f85149"></i>U 上升起点（低点）</span>'+
    '<span><i class="dot" style="background:#3fb950"></i>D 下降起点（高点）</span>'+
    '<span><i class="dot" style="background:#8b949e;height:3px;border-radius:1px"></i>S 段连线（细虚）</span>'+
    '<span><i class="dot" style="background:#d29922;height:3px;border-radius:1px"></i>M 段连线（黄虚）</span>'+
    '<span><i class="dot" style="background:#bc8cff;height:3px;border-radius:1px"></i>L 段连线（紫实）</span>'+
    '<span style="color:#d29922">┆ 三尺度同时有事件</span></div>';
  return `<div class="card"><h2>${i+1}. ${c.code} — ${c.tag||""}</h2>`+
    `<div class="meta">${c.date[0]} ~ ${c.date[n-1]} · ${n} 交易日 · nav ${sy0.toFixed(3)} → ${sy1.toFixed(3)} (${((sy1/sy0-1)*100).toFixed(1)}%) · ${statInfo}</div>`+
    ch+lg+`<div class="tblwrap">${rows}</div></div>`;
}
DATA.forEach((c,i)=>{});
document.getElementById("app").innerHTML=DATA.map((c,i)=>card(c,i)).join('');
</script></body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--codes", nargs="*", default=None, help="指定代码则跳过自动检索")
    ap.add_argument("--win", type=int, default=130,
                    help="密集区间长度（默认 130 ≈ 3.2×T_L，否则看不到 L 尺度的段结构）")
    ap.add_argument("--pad-right", type=int, default=20, dest="pad_right",
                    help="密集区间右端再往后延多少日。**不可设为 0**：窗口右端若正好切在"
                         "argmax(rolling) 的末端，右边界必然贴着事件，看图上会误判成"
                         "「标签在右边界堆叠」的 bug（见 03 §13.3）")
    ap.add_argument("--out", default=str(OUT_HTML))
    a = ap.parse_args()

    cal = json.loads((cfg.META_DIR / "keypoint_scale_calib.json").read_text(encoding="utf-8"))
    ks = {s: float(cal["k"][s]) for s in lb.KEYPOINT_SCALES}

    lab = _load_labels(a.split, ["code", "date"] + [f"c{s}" for s in lb.KEYPOINT_SCALES])
    lab = lab[(lab["date"] >= a.start) & (lab["date"] <= a.end)]
    print(f"[load] {len(lab):,} 行 / {lab['code'].nunique()} 票")

    if a.codes:
        picks = [("指定", [c for c in a.codes])]
    else:
        picks = list(_scan_candidates(lab).items())
        print("[scan] " + ", ".join(f"{k}: {v}" for k, v in picks))

    ohlc = _load_ohlc(a.start, a.end)
    cards = []
    seen: set[str] = set()
    for tag, codes in picks:
        for code in codes:
            if code in seen:
                continue
            sub = lab[lab["code"] == code]
            if sub.empty:
                continue
            # 取该票事件最密集的 win 日区间，**右端再延 pad_right 日**。
            # 不延就会出现「右边界总有关键点」的视觉假象：argmax(rolling(win).sum())
            # 给出的区间右端恰好是密集事件区的最后一天，等于把窗口切在事件上。
            e = (sub[f"cL"] != 0).astype(int) + (sub[f"cS"] != 0).astype(int)
            ser = pd.Series(e.to_numpy(), index=sub["date"].to_numpy()).sort_index()
            if len(ser) > a.win:
                roll = ser.rolling(a.win).sum()
                if roll.notna().any():
                    end_i = int(np.nanargmax(roll.to_numpy()))
                    d0 = ser.index[max(0, end_i - a.win + 1)]
                    d1 = ser.index[min(len(ser) - 1, end_i + a.pad_right)]
                else:
                    d0, d1 = ser.index[0], ser.index[min(a.win - 1, len(ser) - 1)]
            else:
                d0, d1 = ser.index[0], ser.index[-1]
            card = _slice(lab, ohlc, code, str(d0)[:10], str(d1)[:10])
            if card:
                card["tag"] = tag
                cards.append(card)
                seen.add(code)
                print(f"  {code} {tag}: {card['n']} 日 {card['date'][0]}~{card['date'][-1]}")

    if not cards:
        raise SystemExit("没有可用的示例段")

    meta = {"source": f"{a.split} {a.start}~{a.end}", "k": ks}
    html = _build_html(cards, ks, meta)
    Path(a.out).write_text(html, encoding="utf-8")
    print(f"[write] {a.out}  ({len(html)/1024:.0f} KB, {len(cards)} 卡)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
