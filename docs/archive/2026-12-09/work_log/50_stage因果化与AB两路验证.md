# 50 stage 因果化 + A/B 两路验证

日期：2026-12-07

---

## 0. 结论速览

| 路线 | 结果 |
|---|---|
| **stage 因果化** | 设计理念保持，k 重标定 1.4188/2.2719/3.6125，面板 train/val 门禁全 PASS |
| **A：因果标签重训 rank** | ✅ **成功翻正**：Top5 −5.19% → **+0.66%/+1.06%**，五分位恢复单调，p=0.000 |
| **B：收紧入场（预注册）** | ❌ B0–B3 **全部 FAIL**，收紧越强越差，p≈0.5 ⇒ 问题在池不在模型 |
| 阶段 F OOS | 仍搁置，等因果 stage 训练门禁结果 |

---

## 1. stage 从可实现逼近重构（项目设计 05）

用户要求："stage 标签的构建要从可实现逼近入手，确保维持原来的设计理念"。

**保持的**：3 尺度×3 槽位、U/D 起点语义（无回撤/反弹/震荡类）、跨尺度组合承载回撤、
θ_k = clip(k·ATR20/close,1%,20%)、三角核 α=0.3、r=1/2/4、MIN_SPAN 3/5/10、
饱和掩码、18+19 特征、标定口径（间距中位 = 10/20/40）。

**唯一改动**：pivot 确认从"未来端点 b"改为"t 时刻状态转移"；U/D 中心从真实枢轴价位点
锚定到**确认日**；扩散只向后不向过去（旧版 d<0 的权重依赖后来确认，是确认式响应来源）。

### 两个在实现中抓到的真 bug

1. **守卫阻断状态转移**（`keypoints_causal.causal_centers`）：
   最初写成"MIN_SPAN 挡住就不切 trend"，同一段后续 bar 反复触发确认 →
   间距被压到 MIN_SPAN（S=5/M=6/L=10），k 全部撞上限 4.1，门禁失败。
   修法：`switch()` 先无条件切 trend/ext，再决定是否发标签。
2. **标定脚本量纲**（`59_calibrate_keypoint_causal._gaps`）：
   `base` 已是 `atr/close`，却又传 `close=100` 反推，导致 θ 与虚构价格耦合。
   修法：直接 `θ = clip(k·base, min, max)` —— 修后 k 从全 4.1 变成 1.4188/2.2719/3.6125。

### 性能

标定 23 s（300 票 × 11 二分类）；面板 train 91 s / val 105 s（1017.8 万 / 248 万行）。
因果面板密度：S 3.6/3.8%、M 1.9/2.0%、L 1.0/0.8%（train），与旧版 S 3.96%、M 2.02%、L 0.78% 几乎相同。

---

## 2. A 路：因果标签重训 rank（成功）

`scripts/exp/60_train_rank_causal.py`，2 seed × 300 轮，面板 372 万 train / 77 万 val，
模型名 `rank_gbdt_causal` **独立**，不覆盖生产模型。

### 结果（因果尺，Val 424 天）

| 模型 | Top5 净 | 超池 | 五分位 q0→q4 | p |
|---|---:|---:|---|---:|
| 旧 `rank_gbdt` s7（日志 49） | **−5.19%** | −4.57pp | 0.33 → −1.24（递减） | 1.000 |
| **因果 `rank_gbdt_causal` s7** | **+0.66%** | +1.28pp | **−1.31 → +0.42（单调递增）** | **0.000** |
| **因果 `rank_gbdt_causal` s27** | **+1.06%** | +1.68pp | **−1.35 → +0.45（单调递增）** | **0.000** |

- 五分位恢复严格单调（−1.31 / −0.34 / +0.02 / +0.23 / +0.42%），双 seed 差 ≤0.03pp；
- 零假设 p=0.000（1000 次同日随机抽样）；
- 训练报告独立口径 `net_per_trade` +0.658% / +1.056%（扣 0.0021 成本），`excess_vs_universe` +1.07/+1.47pp；
- 注意绝对值很小，且 hit_rate 仅 40% —— alpha 集中在长持有段（`long_gt20` +11.76%/+9.90%，n≈118），
  短持有段（≤5 日）为负（−1.56%，n≈1000）。

**结论**：rank 的问题不是"没有 alpha"，是"标签学错了量"。换成因果目标后排序能力 recoverable。

---

## 3. B 路：入场收紧（失败，按预注册停手）

`docs/项目设计/06_因果入场收紧_预注册.md` 先写死方案与判据，再跑 `scripts/diagnose/61_entry_tightening.py`。
评价尺固定 fwd5（不依赖出场规则），窗口 424 天，同期全市场等权 fwd5 = **+0.11%**。

| 方案 | 日均只数 | fwd5 净 | 超全市场 | p | 判据 |
|---|---:|---:|---:|---:|---|
| B0 基线 | 1823 | −0.53% | −0.43pp | 0.495 | FAIL |
| B1 强度 Top30% | 1154 | −0.60% | −0.50pp | 0.499 | FAIL |
| B2 连续≥3日 | 1508 | −0.58% | −0.48pp | 0.493 | FAIL |
| B3 交集 | 952 | **−0.64%** | −0.54pp | 0.492 | FAIL |

- 收紧越强收益越差（B0→B3 每步约 −0.04pp）；
- p≈0.49 说明池内构成与同量随机抽样无差别 ⇒ 趋势强度、持续天数这两个因果量**没有选股信息**；
- 超全市场为负 ⇒ 该池系统性偏向短期回撤票，与"已确认上行"的直觉相反。

按预注册 §5：不扫描阈值、不换尺、不追加方案。**B 路结论：问题在池，不在模型。**
A 路的成功进一步印证：同样的池子里，因果重训的 rank 仍能选出 +0.7~1.1% 的头部。

---

## 4. 当前状态与下一步

- 因果 stage 全量 2 seed 训练中（`scripts/models/train_stage_keypoint_causal.py`，
  预估 48 min：原 v2 实测 4 min/epoch × 6 epoch 早停 × 2 seed）。
  完成后跑 §6.1/§6.2/§6.4 门禁，判断是否仍为诊断项。
- 阶段 F OOS 继续搁置；开箱前需定：`rank_gbdt_causal` 是否成为新生产模型、
  market/industry 是否在因果尺上重训（当前均无有效增量证据）。
- `01`/`02` 设计文档已同步作废声明与当前定案；`03` 保留为 v2 原始规格（历史留档），
  `05` 为因果版规格。

---

## 5. 文件变更

新增：
`core/labels/keypoints_causal.py`、
`scripts/pipeline/{59_calibrate_keypoint_causal,60_build_keypoint_causal_panel}.py`、
`scripts/models/train_stage_keypoint_causal.py`、
`scripts/exp/60_train_rank_causal.py`、
`scripts/diagnose/{61_entry_tightening,62_rank_retrain_eval}.py`、
`data/_meta/keypoint_scale_calib_causal.json`、
`data/labels/keypoint_causal/`（不进 git）、
`data/development/labels_causal/`（2009–2024 全年份）、
`_meta/{rank_gbdt_causal_train,rank_retrain_eval,entry_tightening}.json`、
`artifacts/models/rank_gbdt_causal/{7,27}/`、
`docs/项目设计/{05_关键点标签因果化,06_因果入场收紧_预注册}.md`。

修改：`01_四模型架构设计.md`（级联图 + 作废声明）、`02_实现计划与检验标准.md`（§4 重写）。
