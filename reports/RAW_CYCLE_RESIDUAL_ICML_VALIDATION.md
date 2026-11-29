# Raw Generation-Cycle Residual：P0–P3 验证与 ICML 研究定位

基线代码：`bfd22c4`。本轮实验固定 Max bank aggregation，不以测试结果事后选择
Mean/Median。除特别说明外，ARForensics 结果为 1000 real、每目标 250 fake 的示例协议，
不能当作 84k 全量评估或独立数据集复证。

## 1. 方法定义与数学公式

对参考 AR 模型 `m`、尺度 `k`，记 likelihood 统计为 `L_{m,k}`，量化误差为
`Q_{m,k}`，尺度元数据为 `c_k`，decoder reconstruction error 为 `R_{m,k}`。
真实 reference 上拟合：

\[
\hat R_{m,k}=g_m(L_{m,k},Q_{m,k},c_k),\qquad
E^{cycle}_{m,k}=R_{m,k}-\hat R_{m,k}.
\]

当前保留模型是固定 `ridge=1` 的线性条件均值和真实 selection 上的全局稳健尺度：

\[
s_m=1.4826\operatorname{MAD}(E^{cycle}_m)+10^{-6},\qquad
Z_{m,k}=E^{cycle}_{m,k}/s_m.
\]

图像先对尺度取均值，再对 model bank 取 Max。阈值只由独立真实 calibration 的
split-conformal 分位数确定。Raw 版本不使用 fake 标签拟合检测分数，但需要 AR
参考模型、真实 reference/selection 和 calibration，不能称为 universal zero-shot。

## 2. 与 Full DART 的本质区别

| 维度 | Full DART | Raw Cycle Residual |
|---|---|---|
| 科学问题 | 多阶段信号如何联合分类 | 给定前序阶段，R 是否偏离真实条件关系 |
| 核心计算 | `f_theta(L,Q,R,c)` | `R-g(L,Q,c)` |
| 检测器监督 | 需要其他家族 fake labels | 条件分数不需要 fake labels |
| 真实数据用途 | 归一化、训练、选择、校准 | 条件拟合、尺度估计、校准 |
| 方法贡献 | 多尺度监督特征融合 | 真实参考条件一致性残差 |
| 主要风险 | 组合创新和监督信息差异 | 条件形式、参考域、聚合、codec 和低 FPR |

P2 中 Full 使用 DARG fake train/validation，Raw 没有这些监督信息；二者是严格
数据/测试配对，不是相同训练信息下的比较。

## 3. P0：条件关系统计机制

实现：`analysis/cycle_residual_stats.py`、`analysis/dart_cycle_condition_p0.py`。
统一 9 seeds、七家族、同一 reference/selection/calibration/test、相同 bank 和
测试图像。shuffle 只在 reference 的每个尺度内联合打乱 L,Q，保留 c；selection
不打乱。每个条件均保存 R、R̂、residual 的逐图分数。

| 分数 | Macro AUROC | TPR@1%FPR | TPR@5%FPR |
|---|---:|---:|---:|
| Raw R | 0.86271 | 0.0894 | 0.3706 |
| Residual-L | 0.86422 | 0.1305 | 0.3792 |
| Residual-Q | 0.87513 | 0.1690 | 0.4137 |
| Residual-LQ | 0.87680 | 0.1792 | 0.4171 |
| Residual-LQc | **0.87684** | **0.1802** | **0.4173** |
| Shuffled LQ, c retained | 0.85837 | 0.0994 | 0.3517 |

预注册判定结果：

- LQc−Raw R = **+0.01413**，seed 配对差值 95% CI `[0.01123, 0.01703]`，
  9/9 seeds 的逐图 bootstrap CI 为正，残差信号假设得到支持。
- LQc−L-only = +0.01265，9/9 seeds 为正。
- LQc−shuffled = +0.01850，9/9 seeds 为正。
- LQc−Q-only = +0.00171，仅 2/9 seeds 为正，L 的增量较弱。
- LQc−LQ = **+0.000042**，0/9 seeds 为正，scale metadata 必要性不成立。

结论应写成 **Q-dominant LQ conditional residual**，不能声称完整 L,Q,c 联合
条件化都必要。真实 selection R²：L-only 0.0099、Q-only 0.1198、LQ 0.1270、
LQc 0.1269、shuffle −0.0451。条件解释力有限，不能宣称强生成定律。

审计：63 fold-seeds、1134 个逐图分数/阈值和 4536 个低 FPR 点全部独立复算一致；
与原 cycle validation 的最大分数误差为 `2.24e-13`。

## 4. P1：Conditional Mean-Variance 负面结果

实现：`analysis/cycle_residual_mean_variance.py` 及 `dart_cycle_mean_variance_*`。
条件均值只在真实 reference 拟合；条件尺度在独立真实 selection 上学习，calibration
和 test 不参与。方差目标是 reference 外残差平方，分位数目标是残差绝对值中位数。

| 模型 | ARF 9-seed Macro AUROC | 相对 M1 | TPR@1%/5%FPR |
|---|---:|---:|---:|
| M1 Ridge + global MAD | **0.87684 ± 0.00479** | — | **0.1802 / 0.4173** |
| M2 Ridge + conditional MAD | 0.87684 ± 0.00481 | +0.000003 | 0.1805 / 0.4171 |
| M3 Ridge + conditional variance | 0.83752 ± 0.03450 | −0.03932 | 0.0748 / 0.2624 |
| M4 Ridge + conditional quantile | 0.86063 ± 0.01053 | −0.01621 | 0.0913 / 0.3273 |
| M5 Nonlinear + conditional variance | 0.85455 ± 0.00888 | −0.02229 | 0.0803 / 0.3203 |

M3 预注册 GO=false，M2/M4/M5 也没有通过。M3 预测尺度/全局 MAD 达到
0.05–5.40，部分 seed 明显失稳；M2 仅为 0.91–1.11，没有性能收益。复杂模型不能
凭训练拟合或个别家族增益保留。

跨 codec 的 M3−M1：Original −0.03400、JPEG95 −0.02796、JPEG85 −0.02149、
JPEG75 −0.01277、JPEG50 −0.00947。M3 外部 ImageNet-V2 AUROC 也低 0.01666。
M2 在各 codec 基本持平但不改善压缩退化。

跨来源复核中，M1 的 DARG→DARG macro AUROC 约 0.7216，TPR@1%FPR 仅
0.0275，FPR 最高 12%；M2–M5 没有稳定修复。balanced→DARG 同样只有约
0.02–0.04 的 TPR@1%FPR。这仍是最重要的失效边界之一。

审计：主实验 315 个、codec 300 个、跨来源 435 个分数全部复算一致。决定：
**保留 M1，停止条件方差、条件分位数和非线性均值扩展。**

## 5. P2：统一 9-seed Full vs Raw 严格配对

实现：`analysis/dart_cycle_full_paired_p2.py`。seeds 0–4 复用已归档 Full，seeds
5–8 补训同一配置；Raw 与 P0 完全共享测试。审计逐图核对所有复用分数。

| 方法 | Macro AUROC | TPR@0.1%/1%/5%FPR | 阈值工作点 TPR | 最大 FPR |
|---|---:|---:|---:|---:|
| Full DART | 0.84070 ± 0.01195 | **0.0773** / 0.1456 / 0.3424 | 0.2914 | 8.33% |
| Raw Residual | **0.87684 ± 0.00479** | 0.0200 / **0.1802 / 0.4173** | **0.3846** | **7.00%** |

Raw−Full 的平均经验配对增益为 **+0.03614**，seed 差值 95% CI
`[0.02575, 0.04653]`；9/9 seeds 的逐图 paired CI 为正。Raw 的最坏 FPR 单侧
95% 上界为 9.83%，Full 为 11.35%。

| 家族 | Full AUROC | Raw AUROC | Raw−Full |
|---|---:|---:|---:|
| Infinity | **0.94336** | 0.90229 | −0.04107 |
| Janus-Pro | 0.91729 | **0.96633** | +0.04903 |
| LlamaGen | 0.77430 | **0.80672** | +0.03242 |
| Open-MAGVIT2 | 0.81621 | **0.88264** | +0.06644 |
| RAR | 0.79215 | **0.88111** | +0.08896 |
| Switti | **0.84209** | 0.83597 | −0.00612 |
| VAR | 0.79953 | **0.86282** | +0.06329 |

Raw 并非逐家族占优，且在极端 0.1% FPR 工作点明显弱于 Full。每 100 fake 的
false negatives 范围 Raw 为 16–86、Full 为 32–94；Infinity/Switti 上 Raw 的 FN
更多。论文主表必须保留这些结果，不能只报告 macro 平均值。

审计：63 fold-seeds、126 个方法条目、25200 个配对测试分数全部复算一致。

## 6. P3：独立外部 real/fake 验证协议

实现：`analysis/dart_cycle_external_p3.py`。本地 `provenance_eval` 提供独立
ImageNet real 与 LlamaGen/RAR/VAR fake。示例使用 1000 real，固定互斥
500 calibration/500 test，每个目标 300 fake；不下载新数据。

P0 表明 Q-only 接近完整模型，因此 P3 使用 `E[R|Q]`，只提取 VQ quantization 和
decoder reconstruction，不需要类别标签或文本提示。测试目标对应的参考模型家族
从 bank 严格排除；full-bank 只作参考覆盖对照。三个划分用于估计校准波动，不当作
三个独立数据集。

### P3 结果：Q-only 增益依赖目标参考模型覆盖

| 参考 bank / 分数 | Macro AUROC | TPR@1%/5%FPR | FPR 范围 |
|---|---:|---:|---:|
| 排除目标家族，Raw R | **0.61677 ± 0.00783** | **0.0348 / 0.1319** | 3.0%–5.0% |
| 排除目标家族，Residual-Q | 0.59344 ± 0.00926 | 0.0285 / 0.1093 | 2.8%–5.2% |
| 完整参考 bank，Raw R | 0.72855 ± 0.00997 | 0.0430 / 0.2304 | 3.0%–4.4% |
| 完整参考 bank，Residual-Q | **0.85134 ± 0.00747** | **0.0759 / 0.3193** | 2.8%–3.8% |

严格排除目标家族时，Residual−Raw R 的经验均值为 **−0.02334**，seed 差值
95% CI `[−0.02981, −0.01686]`，3/3 seeds 的逐图 CI 均为负。逐家族 Raw R→
Residual-Q 为：LlamaGen 0.76111→0.72938、RAR 0.46620→0.43998、VAR
0.62301→0.61095，三个家族各自也都是 3/3 seeds 负向 CI。

完整 bank 时配对增益为 **+0.12279**，3/3 seeds 正向 CI，但逐家族明显不均衡：
RAR 从 0.51610 提升到 0.92126（约 +0.405），LlamaGen 从 0.76102 降至
0.73608，VAR 从 0.90853 降至 0.89668。宏平均正增益主要由目标 RAR 参考模型
驱动，不能解释为未知家族泛化。

500/500 外部 calibration/test 使 FPR 点估计接近名义 5%：Residual-Q 在排除 bank
和完整 bank 下最坏单侧 95% 上界分别为 7.09% 和 5.47%。这说明阈值校准可工作，
但校准不能修复排序信号不足。

**边界：** P3 验证的是 Q-only 简化版，不是完整 LQc 在该独立数据上的直接评估；
完整 LQc 仍需具备合法条件标签的新外部实验。尽管如此，本结果已经否定 Q-only
在严格未知家族下的通用性，并直接证明参考模型覆盖是主要失效因素。

审计：36 个外部分数、36 组互斥 calibration/test 和 18 个家族排除条目全部复算
一致；配对结果见 `outputs/dart_cycle_external_p3/dart_cycle_external_p3_significance.json`。

## 7. 理论解释与统计假设

定义 `m_r(X)=E_r[R|X]`、`m_f(X)=E_f[R|X]`，`X=(L,Q,c)`。若条件估计一致：

\[
E_r[E^{cycle}|X]\approx0,\qquad
E_f[E^{cycle}|X]=m_f(X)-m_r(X)=\delta(X).
\]

可证伪假设是：在某些未知 AR 家族上，条件均值偏移 `delta(X)` 相对于真实残差
噪声足够稳定，使残差分数获得检测功效。若进一步假设 `||delta(X)||>=delta_0>0`
且真实噪声有方差或次高斯尾部，可以推导条件检验功效或风险界；这些假设必须逐域
验证，不能推出任意未知生成器、codec shift 或外部阈值自动有效。

无正则最小二乘满足 `X^T(R-X beta_hat)=0`。Ridge 是收缩估计，不满足严格的无正则
正交方程。投影性质不等于标签条件独立、AUROC 提升或因果识别。P0 的低 R²和
metadata 负面结果进一步要求把理论主张限定为经验条件去相关，而非普遍生成定律。

## 8. 创新性与 ICML 审稿风险

最可信的贡献不是“使用 residual”这一已有概念，而是研究 **AR 生成阶段之间的真实
参考条件关系偏离**，并用同尺度 R/R̂/residual、shuffle 和严格配对证明增量。
P0 支持残差超出 Raw R，P2 支持七家族示例 macro 优势，这是积极证据。

主要审稿风险：

1. Q 已解释大部分条件化收益，完整 generation-cycle 叙述可能过强。
2. R²低，不能将检测增益直接解释为已确认的生成机制。
3. 极端 0.1% FPR 较弱，Infinity/Switti 上 Full 更好。
4. DARG 低 FPR、JPEG 压缩和外部阈值仍有失效。
5. 与 PiD、GFRE、传统条件残差的概念区别需要清楚表述和公平实验。
6. 示例集多 seed 不是独立数据复证，不能过度宣称外部泛化。

P3 进一步表明 Q-only 在严格未知家族上显著退化，完整 bank 的正增益又主要由
RAR 目标参考模型驱动。因此当前不宜把 Raw Cycle Residual 宣称为已经成熟的通用
ICML 检测算法。更可信的定位是：**条件残差何时有效、为何依赖参考模型覆盖的
系统性评测与失效机制研究**。若后续完整 LQc 不能在新的独立 benchmark 上通过
预注册验证，应坚持这一定位，避免通过增加模块掩盖机制边界。

## 9. 与既有方法的公平对比建议

| 方法 | 主要证据 | fake 监督 | 公平比较要求 |
|---|---|---|---|
| PRADA | token likelihood | 通常不需要本方法式 fake 训练 | 相同 AR bank、缺失家族排除、相同测试图 |
| D³QE | 离散分布/quantization | 视复现配置 | 区分通用特征与目标 tokenizer 证据 |
| Data Provenance | codebook/decoder provenance | 依赖具体信号和微调配置 | 区分原始 encoder 与 finetuned encoder |
| PiD | 像素分解残差 | 按官方协议 | 相同 real/fake、calibration 和低 FPR |
| GFRE | 通用视觉特征重建残差 | 按官方协议 | 说明任务适用性和公开实现偏差 |
| Full DART | L/Q/R 监督融合 | 需要 | 明确其额外交付 fake train/validation |
| Raw Cycle Residual | 真实条件关系偏离 | 条件分数不需要 | 相同 bank、真实划分、Max 和阈值协议 |

不同任务设置的官方数字不能直接排序。后续主表应同时列参考模型可用性、fake
监督、外部 calibration 和计算成本，不能仅比较 AUROC。

## 10. 八周执行计划

- 第 1 周：完成 P0/P1 复核与独立审计，论文条件主张收缩为 Q-dominant LQ。
- 第 2 周：完成 P2/P3 和更大 calibration 的 FPR 风险上界。
- 第 3 周：统一 PRADA、D³QE、Data Provenance 的 bank/测试/校准对照。
- 第 4 周：在任务适用时补 PiD/GFRE；增加一个新 tokenizer/decoder 家族。
- 第 5 周：条件模型、ridge、逐尺度、参考池和计算成本敏感性分析。
- 第 6 周：完成条件偏移假设下的有限理论命题及失效边界。
- 第 7 周：论文初稿、逐家族/低 FPR/外部 benchmark 图表和附录。
- 第 8 周：独立复现、冻结预注册主表、写作修改与投稿材料。

不再启动 Full+residual、条件方差或无关新网络路线。独立 P3 已不支持 Q-only
的未知家族增量，现阶段转向参考模型覆盖、条件校准和跨域失效机制研究；完整 LQc
只有在新的独立数据上通过预注册验证后，才重新考虑通用方法论文定位。

## 复现与审计入口

- P0：`analysis/dart_cycle_condition_p0.py` + `_audit.py`
- P1：`analysis/dart_cycle_mean_variance_p1.py`、`transfer.py`、`robustness.py`
- P2：`analysis/dart_cycle_full_paired_p2.py` + `_audit.py`
- P3：`analysis/dart_cycle_external_p3.py` + `_audit.py` + `_significance.py`
- 向量化 bootstrap：`analysis/paired_bootstrap.py`，已与原实现做同 RNG 等价测试

## 后续外部伪条件验证更新

统一伪条件 Lp/LpQ/LpQc 的 5-seed 适配实验仍未通过严格未知家族 GO：Raw R
为 0.61902，LpQ/LpQc 为 0.60325/0.60213，均 5/5 seeds 负向 CI。该实验不是
oracle LQ/LQc 的直接替代，但进一步说明简单增加条件或事后融合缺少依据。
完整协议限制、结果和融合可行性见
`reports/RAW_CYCLE_RESIDUAL_EXTERNAL_CONDITIONS_AND_FUSION.md`。
