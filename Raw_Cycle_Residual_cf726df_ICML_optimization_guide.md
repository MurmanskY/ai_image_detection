# Raw Cycle Residual：最新实验评估与 ICML 优化指南

**研究目标：** 将 Raw Generation-Cycle Residual
发展为自回归生成图像取证方法，并评估其 ICML 方法论文潜力。\
**GitHub 仓库：** https://github.com/MurmanskY/ai_image_detection\
**本轮基准 Commit：**
[`cf726dfabdacdcdf502ff01b0f04615752d3ce40`](https://github.com/MurmanskY/ai_image_detection/commit/cf726dfabdacdcdf502ff01b0f04615752d3ce40)\
**主要实验报告：**
`reports/RAW_CYCLE_RESIDUAL_ICML_VALIDATION.md`，RESULTS.md 第 39--40
节。\
**指南用途：**
作为下一轮代码修改、实验优化、结果审计和论文写作的执行依据。

------------------------------------------------------------------------

## 0. 执行摘要：目前做到什么程度？

本轮已经完成 P0 条件消融、P1 条件均值---方差比较、P2 Full/Raw 严格
9-seed 配对、P3 外部未知家族验证，并完成逐图指标独立复算。

核心判断：

1.  **Raw Cycle Residual 在 ARForensics 七家族示例协议中明显优于 Full
    DART。** P2 严格 9-seed 配对结果：Raw 0.87684，Full
    0.84070，平均配对增益 +0.03614，9/9 seeds 的逐图 bootstrap CI 为正。
2.  **条件残差的主要条件变量是 Quantization Error（Q）。** L
    的增量较小，Scale Metadata 没有可测得的稳定增益。
3.  **条件方差、条件分位数和非线性方差扩展均未改善性能。** 保留 Ridge +
    Global MAD，不继续堆叠复杂统计模型。
4.  **外部 P3 对 Q-only 简化版给出负面结果。**
    排除目标参考模型时，Residual-Q 低于 Raw R；完整 bank
    的增益主要由目标 RAR 参考模型驱动。
5.  **方法目前最重要的限制是参考模型覆盖依赖、低 FPR、DARG 域内失效和
    JPEG 退化。** 不能宣称通用未知生成器检测或 codec-invariant。

**建议的研究定位：** 以真实参考条件关系构造 AR generation-cycle
residual，研究其检测增益、参考模型覆盖依赖、外部校准和跨域失效机制。当前仍是有潜力的方法候选，尚不能称为已经成熟的通用
ICML 检测算法。

### 本轮最终方法决策

-   保留 **Raw Cycle Residual：Ridge + Global MAD**。
-   Full DART 作为强监督基线，不再与 residual 简单拼接。
-   P0 结果支持 Q 为主条件变量；LQ 是下一轮最值得验证的精简候选。
-   Scale Metadata 的必要性未获支持，优先从主方法中移除。
-   不继续条件方差、条件分位数和非线性方差扩展。
-   P3 的 Q-only 外部负结果必须保留，不能用 ARForensics 上的高 AUROC
    覆盖它。

------------------------------------------------------------------------

# 一、方法定义与最新证据

## 1.1 Full DART

Full DART 将多种生成阶段特征输入监督式检测器：

\[ S\_{`\mathrm{Full}`{=tex}}(x)=f\_`\theta`{=tex}(L,Q,R,c) \]

其中：

-   (L)：Token Likelihood Distribution；
-   (Q)：Quantization Error；
-   (R)：Decoder Reconstruction Error；
-   (c)：scale metadata。

Full DART 是重要的监督融合基线，但其特征来源与 PRADA、D³QE、Data
Provenance 等已有研究存在联系。

## 1.2 Raw Cycle Residual

对参考 AR 模型 (m) 和生成尺度 (k)，定义：

\[ X\_{m,k}=\[L\_{m,k},Q\_{m,k},c_k\] \]

仅利用真实 reference 拟合条件均值：

\[ `\hat `{=tex}R\_{m,k}=g_m(L\_{m,k},Q\_{m,k},c_k) \]

当前实现使用固定 Ridge：

\[ `\lambda=1`{=tex} \]

构造残差：

\[ E\^{cycle}*{m,k}=R*{m,k}-`\hat `{=tex}R\_{m,k} \]

在独立真实 selection 集上估计全局稳健尺度：

\[ s_m=1.4826`\operatorname{MAD}`{=tex}(E\^{cycle}\_m)+10\^{-6} \]

标准化：

\[ Z\_{m,k}=`\frac{E^{cycle}_{m,k}}{s_m}`{=tex} \]

随后先对图像的 scale 求均值，再对 reference model bank 做 Max
aggregation。最终检测阈值由独立真实 calibration 集确定。

Raw Residual 不使用 fake labels 拟合条件检测分数，但仍需要 AR
参考模型、真实 reference、selection 和 calibration
数据。不能称为完全无模型知识的 universal zero-shot detector。

## 1.3 关键科学问题

传统融合检测研究：

\[ S=f(L,Q,R) \]

Raw Residual 研究：

\[ E\^{cycle}=R-E_r\[R`\mid `{=tex}L,Q,c\] \]

即：

**给定 AR 生成链的前序统计状态，实际 decoder reconstruction
是否符合真实参考图像所具有的条件关系？**

这比单纯比较 Reconstruction Error
的大小更具体，但仍是一个需要跨域验证的统计假设，不是已经证明的普遍生成定律。

------------------------------------------------------------------------

# 二、P0：条件变量消融------到底哪些条件变量必要？

## 2.1 实验结果

统一 9 seeds、七家族、相同 reference/selection/calibration/test、相同
bank 和测试图像。

  分数                        Macro AUROC    TPR@1%FPR    TPR@5%FPR
  ------------------------- ------------- ------------ ------------
  Raw R                           0.86271       0.0894       0.3706
  Residual-L                      0.86422       0.1305       0.3792
  Residual-Q                      0.87513       0.1690       0.4137
  Residual-LQ                     0.87680       0.1792       0.4171
  Residual-LQc                **0.87684**   **0.1802**   **0.4173**
  Shuffled LQ, c retained         0.85837       0.0994       0.3517

配对结果：

-   LQc − Raw R：**+0.01413**，seed 配对差值 95% CI
    `[0.01123, 0.01703]`，9/9 seeds 逐图 bootstrap CI 为正。
-   LQc − L-only：+0.01265，9/9 seeds 为正。
-   LQc − shuffled：+0.01850，9/9 seeds 为正。
-   LQc − Q-only：+0.00171，仅 2/9 seeds 为正。
-   LQc − LQ：**+0.000042**，0/9 seeds 为正。

真实 selection (R\^2)：

  条件模型     Selection R²
  ---------- --------------
  L-only             0.0099
  Q-only             0.1198
  LQ                 0.1270
  LQc                0.1269
  Shuffled          −0.0451

## 2.2 正确解释

1.  Q 是主要条件变量。
2.  L 单独作用很弱；加入 L 后相对 Q-only 的平均增益只有 +0.00171，且只有
    2/9 seeds 为正。
3.  LQ 与 LQc 几乎完全相同；Scale Metadata 的必要性没有得到支持。
4.  联合打乱 L/Q 与 R
    的对应关系后性能下降，说明正确的条件对应关系比任意配对更有价值。
5.  真实 selection R² 只有约 0.127，不能宣称模型已经完整解释真实 AR
    生成机制。

**建议：下一轮将 LQ 作为精简主候选，与现有 LQc 在外部数据上配对验证。**
目前 P3 只验证了 Q-only，并没有直接验证 LQ 或 LQc，因此不能提前断言
LQ/LQc 的外部泛化结果。

## 2.3 P0 对论文主张的影响

原先可能写成：

"Likelihood、Quantization 和 Scale Metadata
三者共同构成必要的生成循环条件。"

现在应收缩为：

**Quantization-dominant conditional reconstruction residual，Likelihood
提供有限的补充信息，而 Scale Metadata 未表现出必要增益。**

不要把 LQc 的完整特征集合都写成必要创新。

------------------------------------------------------------------------

# 三、P1：条件方差与复杂模型扩展------负面结果

## 3.1 实验结果

  模型   方案                                 ARF 9-seed Macro AUROC     相对 M1
  ------ ---------------------------------- ------------------------ -----------
  M1     Ridge + Global MAD                    **0.87684 ± 0.00479**         ---
  M2     Ridge + Conditional MAD                   0.87684 ± 0.00481   +0.000003
  M3     Ridge + Conditional Variance              0.83752 ± 0.03450    −0.03932
  M4     Ridge + Conditional Quantile              0.86063 ± 0.01053    −0.01621
  M5     Nonlinear + Conditional Variance          0.85455 ± 0.00888    −0.02229

P1 预注册 GO=false。M2/M4/M5 也没有通过。

M3 预测尺度与全局 MAD 的比值达到 0.05--5.40，部分 seed 不稳定。M2
的尺度比值只有 0.91--1.11，几乎没有性能收益。

跨 codec 的 M3−M1：

  Codec        AUROC 差值
  ---------- ------------
  Original       −0.03400
  JPEG95         −0.02796
  JPEG85         −0.02149
  JPEG75         −0.01277
  JPEG50         −0.00947

M3 在 ImageNet-V2 外部测试上的 AUROC 也低 0.01666。

## 3.2 决策

**保留 M1：Ridge + Global MAD。**

停止：

-   Conditional Variance；
-   Conditional Quantile；
-   Nonlinear + Conditional Variance；
-   为了复杂而增加的条件尺度模型。

注意：M5
同时改变了均值模型和条件方差模型，不能据此单独断言"所有非线性条件均值都无效"。但目前没有证据值得继续投入非线性扩展。

------------------------------------------------------------------------

# 四、P2：Full DART 与 Raw Residual 的严格 9-seed 配对

## 4.1 总体结果

  ---------------------------------------------------------------------------------------
  方法       Macro AUROC   TPR@0.1%FPR    TPR@1%FPR    TPR@5%FPR   阈值工作点    最大 FPR
                                                                          TPR 
  ---------- ----------- ------------- ------------ ------------ ------------ -----------
  Full DART    0.84070 ±    **0.0773**       0.1456       0.3424       0.2914       8.33%
                 0.01195                                                      

  Raw        **0.87684 ±        0.0200   **0.1802**   **0.4173**   **0.3846**   **7.00%**
  Residual     0.00479**                                                      
  ---------------------------------------------------------------------------------------

Raw−Full：

-   平均经验配对增益：**+0.03614**；
-   seed 差值 95% CI：`[0.02575, 0.04653]`；
-   9/9 seeds 的逐图 paired CI 为正；
-   Raw 最坏 FPR 单侧 95% 上界：9.83%；
-   Full 最坏 FPR 单侧 95% 上界：11.35%。

这是一项有力证据，说明 Raw Residual
在当前七家族示例协议下具有稳定的宏平均排序增益。

## 4.2 逐家族结果

  家族              Full AUROC     Raw AUROC   Raw−Full
  -------------- ------------- ------------- ----------
  Infinity         **0.94336**       0.90229   −0.04107
  Janus-Pro            0.91729   **0.96633**   +0.04903
  LlamaGen             0.77430   **0.80672**   +0.03242
  Open-MAGVIT2         0.81621   **0.88264**   +0.06644
  RAR                  0.79215   **0.88111**   +0.08896
  Switti           **0.84209**       0.83597   −0.00612
  VAR                  0.79953   **0.86282**   +0.06329

Raw 并非逐家族都优于 Full。Infinity 和 Switti 上 Full 更好。

## 4.3 必须正视的低 FPR 问题

Raw 的 TPR@1% 和 TPR@5% 高于 Full，但 TPR@0.1% 明显更低：

-   Full：0.0773；
-   Raw：0.0200。

因此不能笼统地写"Raw 在所有低 FPR 区间都更好"。

建议：

1.  将 TPR@1% 和 TPR@5% 作为当前主要低 FPR 指标；
2.  将 TPR@0.1% 明确列为 Raw 的失效边界；
3.  扩大真实 calibration 样本，避免用很小的 calibration set
    估计极端尾部分位数；
4.  报告逐家族 TPR/FPR，而不是只报 macro AUROC。

对 0.1% FPR，数百张 calibration
样本不足以稳定估计尾部阈值。若要严肃报告该工作点，应尽可能准备数千至一万级独立真实
calibration 样本，并报告置信上界。

## 4.4 对 Full DART 的定位

-   Full DART：强监督融合基线；在 Infinity、Switti 和 0.1% FPR
    工作点具有优势。
-   Raw Residual：当前主研究候选；宏平均 AUROC、1%/5% TPR 和最大 FPR
    更好。

不能把 Raw 描述成逐家族全面支配 Full。

------------------------------------------------------------------------

# 五、P3：真正未知家族外部验证------最重要的限制

## 5.1 P3 协议

P3 使用本地 `provenance_eval` 数据：

-   ImageNet real：1000 张；
-   LlamaGen fake：300 张；
-   RAR fake：300 张；
-   VAR fake：300 张；
-   外部真实图像互斥划分：500 calibration / 500 test；
-   3 个划分用于评估 calibration 波动；
-   目标生成器对应参考模型从 bank 排除；
-   完整 bank 只作为目标参考模型可用的对照。

**重要：P3 验证的是 Q-only 简化版，不是完整 LQc 或 LQ。**

## 5.2 严格排除目标参考家族

  方法                     Macro AUROC    TPR@1%FPR    TPR@5%FPR     FPR 范围
  ------------ ----------------------- ------------ ------------ ------------
  Raw R          **0.61677 ± 0.00783**   **0.0348**   **0.1319**   3.0%--5.0%
  Residual-Q         0.59344 ± 0.00926       0.0285       0.1093   2.8%--5.2%

Residual-Q−Raw R：

-   平均配对差：−0.02334；
-   seed 差值 95% CI：`[−0.02981, −0.01686]`；
-   3/3 seeds 的逐图 CI 均为负。

逐家族：

  家族           Raw R   Residual-Q
  ---------- --------- ------------
  LlamaGen     0.76111      0.72938
  RAR          0.46620      0.43998
  VAR          0.62301      0.61095

三个家族均为负向变化。

**结论：Q-only Residual 不具备当前外部未知家族协议下的通用泛化能力。**

## 5.3 完整参考 bank

  ------------------------------------------------------------------------
  方法            Macro AUROC      TPR@1%FPR      TPR@5%FPR       FPR 范围
  ------------ -------------- -------------- -------------- --------------
  Raw R             0.72855 ±         0.0430         0.2304     3.0%--4.4%
                      0.00997                               

  Residual-Q      **0.85134 ±     **0.0759**     **0.3193**     2.8%--3.8%
                    0.00747**                               
  ------------------------------------------------------------------------

Residual-Q 的平均配对增益 +0.12279，3/3 seeds 的逐图 CI 为正。

但逐家族增益：

-   RAR：0.51610 → 0.92126，约 +0.405；
-   LlamaGen：0.76102 → 0.73608，下降；
-   VAR：0.90853 → 0.89668，下降。

因此，完整 bank 的宏平均增益主要由目标 RAR
参考模型驱动。这属于**目标参考模型可用时的覆盖收益**，不能解释为未知家族泛化。

## 5.4 P3 对下一步的决定性影响

P0 表明 Q-only 在 ARForensics 上接近 LQc；P3 却表明 Q-only
在外部严格未知家族上不如 Raw R。

这意味着不能因为 P0 的差距很小，就把 LQc 直接简化为 Q-only。

下一轮必须在同一个 P3 外部数据上直接比较：

1.  Raw R；
2.  Residual-Q；
3.  Residual-L；
4.  Residual-LQ；
5.  Residual-LQc。

所有模型使用同一批真实
reference、selection、calibration、同一测试图和相同目标家族排除规则。

这项实验是判断 L 是否能帮助跨域迁移的关键。

------------------------------------------------------------------------

# 六、目前方法做到什么程度？创新性与 ICML 判断

## 6.1 已经具备的贡献

### 贡献一：真实参考条件下的 AR 重建残差

提出：

\[ E\^{cycle}=R-`\hat `{=tex}R(L,Q,c) \]

将检测从边缘特征融合转为真实参考条件关系偏离。

### 贡献二：残差增量的严格证据

P0 同尺度 R/R̂/residual 分解、shuffle control、9-seed 配对支持 residual
相对原始 R 的增量。

### 贡献三：参考模型覆盖决定残差的适用边界

P3 表明目标参考模型缺失和可用时，Q-only Residual
的结果差异很大。这是重要的系统性发现。

## 6.2 当前创新性的短板

  维度       当前情况                            主要风险
  ---------- ----------------------------------- -------------------------------
  新统计量   有条件残差构造                      条件残差本身并非全新概念
  机制解释   有条件均值偏移假设                  真实 selection R² 较低
  条件变量   Q 主导，L 增量小，metadata 不必要   完整 LQc 叙事过强
  外部泛化   Q-only P3 失败                      LQ/LQc 尚未外部验证
  参考覆盖   完整 bank 大幅改善                  增益主要来自目标 RAR 参考模型
  低 FPR     1%/5% 有优势                        0.1% 明显弱
  跨域       ARF 表现好                          DARG→DARG 低 FPR 弱
  Codec      各压缩质量仍有增益                  JPEG50 AUROC 仍明显退化

## 6.3 ICML 投稿判断

**目前已经形成有价值的方法候选，但还不足以稳妥地声称达到 ICML
成熟投稿水准。**

最重要的原因不是 ARForensics 上 AUROC 不够高，而是外部未知家族 P3 显示
Q-only 版本失败，完整 LQc/LQ 版本还没有完成同协议验证。

建议将论文主张限定为：

> Real-reference conditional reconstruction residuals can improve AR
> image forensics under certain reference-bank and data-distribution
> conditions, while their transferability is constrained by model-bank
> coverage and domain shift.

不要声称 universal detection、codec invariance 或完全 zero-shot。

------------------------------------------------------------------------

# 七、下一轮如何优化方法性能？

## P0：在 P3 外部协议上验证 L、LQ、LQc

**这是下一轮第一项实验，不是先改网络。**

当前外部 P3 只测了 Q-only，无法回答完整方法是否能解决 Q-only 的失效。

实验矩阵：

  条件模型       条件变量   目的
  -------------- ---------- --------------------------------------
  Raw R          无         原始重建基线
  Residual-Q     Q          当前外部失败版本
  Residual-L     L          判断 likelihood 是否提供外部互补信息
  Residual-LQ    L+Q        最重要的精简候选
  Residual-LQc   L+Q+c      判断 metadata 是否在外部有价值

控制要求：

-   完全相同的外部真实 reference/selection；
-   同一 calibration/test 图像；
-   同一 fake 测试样本；
-   同一目标家族排除 bank；
-   Max aggregation 固定；
-   不允许依据 test 选择方法；
-   至少 5 seeds，重要结论 9 seeds；
-   逐图 paired bootstrap 和 FPR Wilson 上界。

**预先设定判定：** LQ/LQc 必须在严格排除目标参考家族时超过 Raw R，并在
TPR@5%FPR 不劣于 Raw R 的前提下改善
AUROC。若没有增益，就不能宣称条件残差改善了外部未知家族泛化。

## P1：将主方法简化为 Q-dominant LQ，而不是盲目保留所有变量

P0 结果显示：

-   Q-only：0.87513；
-   LQ：0.87680；
-   LQc：0.87684。

因此可以研究一个更简洁的主方法：

\[ E\^{cycle}\_{LQ}=R-`\hat `{=tex}R(L,Q) \]

理由：

1.  Q 是主要条件变量；
2.  L 可能提供小幅补充；
3.  scale metadata 没有必要性证据；
4.  LQ 与 LQc 在当前 ARF 协议几乎相同。

但这只是当前最合理的精简候选，必须通过 P3
外部验证后才能确定为最终主方法。

## P2：优化参考模型 bank，而不是先优化网络

P3 的结果说明参考模型覆盖是重要变量。

建议做系统的 leave-one-family-out 和 leave-two-families-out 实验：

-   目标参考模型可用；
-   目标参考模型不可用；
-   同家族模型可用但目标版本不可用；
-   同范式模型可用；
-   完全不同 tokenizer/decoder 家族可用。

每个设置都报告：

-   Bank composition；
-   Bank size；
-   每个目标家族 AUROC；
-   TPR@1%/5%FPR；
-   FPR 置信上界；
-   Max aggregation 的真实 calibration threshold。

不要把完整 bank 包含目标模型时的高分称为未知家族泛化。

### 聚合策略

当前 Max 在外部 ImageNet-V2 上比 Mean/Median 稳定，因此继续固定 Max
为主协议。

可以把 Mean、Median、固定权重作为消融。若要提出 coverage-aware
aggregation，必须在独立 selection 阶段固定规则，不能根据 test fake
分数选权重。

## P3：解决低 FPR 尾部不稳定

当前 Raw：

-   TPR@0.1%FPR：0.0200；
-   TPR@1%FPR：0.1802；
-   TPR@5%FPR：0.4173。

建议：

1.  增加独立真实 calibration 数量；
2.  重点报告 1% 和 5% 工作点；
3.  0.1% 工作点只有在 calibration 样本足够大时才作强结论；
4.  对每个家族分别报告 TPR/FPR；
5.  报告 Wilson 单侧 FPR 上界；
6.  不通过事后阈值调节改变 AUROC 或排序能力。

## P4：分析 DARG 与 JPEG 失效

DARG→DARG 的低 FPR 仍然弱，JPEG50 下 AUROC 仍明显退化。

建议只做机制分析，不立即增加复杂模块：

-   不同来源下 (R)、(`\hat `{=tex}R)、Residual 的分布；
-   不同参考模型的 residual correlation；
-   不同 scale 的 residual 贡献；
-   JPEG 前后 Q 与 R 的变化；
-   真实 reference 的来源变化是否改变条件残差模型。

如果某一改进只能在单一数据集或单一 codec 上提高 AUROC，不应进入主方法。

------------------------------------------------------------------------

# 八、必须补充的公平 Baseline

最终论文建议至少包括：

  Baseline               主要证据                         比较重点
  ---------------------- -------------------------------- -------------------------
  PRADA                  Token likelihood                 相同可用参考 bank
  D³QE                   Quantization/codebook evidence   量化统计的增量
  Data Provenance        Codebook/decoder provenance      decoder 证据的增量
  Raw Reconstruction R   原始重建误差                     residual 化是否真正有用
  Residual-Q             Q 条件残差                       条件变量消融
  Residual-LQ            LQ 条件残差                      推荐精简候选
  Residual-LQc           LQc 条件残差                     当前完整条件版本
  Full DART              监督式 L/Q/R 融合                强监督基线

比较时明确：

-   哪些方法需要 fake labels；
-   哪些方法只用真实 reference；
-   参考模型 bank 是否相同；
-   目标家族是否被排除；
-   calibration 数据是否相同；
-   图像预处理和测试图是否相同。

不能把不同数据集、不同参考信息和不同训练监督下的官方 AUROC
直接排成一个排行榜。

------------------------------------------------------------------------

# 九、建议的 ICML 论文主线

## 9.1 推荐题目

**Learning Reference-Conditioned Reconstruction Residuals for
Autoregressive Image Forensics**

中文：

**面向自回归图像取证的参考条件重建残差学习**

## 9.2 建议的三项贡献

### Contribution 1：条件残差问题建模

研究真实参考图像中：

\[ m_r(X)=E_r\[R`\mid `{=tex}X\] \]

其中 (X) 由 AR 生成链前序证据构成。

定义：

\[ E\^{cycle}=R-m_r(X) \]

检测对象是实际 reconstruction 相对真实参考条件关系的偏离。

### Contribution 2：严格的残差增量验证

通过 Raw R、Residual-L、Residual-Q、Residual-LQ、Residual-LQc、Shuffled
control 和 Full DART，证明条件残差相对原始 reconstruction
的增量，并明确哪些条件变量真正必要。

### Contribution 3：参考覆盖与失效边界

研究目标参考模型缺失、完整 bank、跨真实来源、JPEG 压缩、外部 calibration
和低 FPR 工作点。

重点是揭示残差方法的适用条件，而不是宣称无条件泛化。

## 9.3 理论表述边界

定义：

\[ m_r(X)=E_r\[R`\mid `{=tex}X\],`\qquad`{=tex}
m_f(X)=E_f\[R`\mid `{=tex}X\] \]

则：

\[ E\^{cycle}=R-m_r(X) \]

在条件均值估计一致的理想情况下：

\[ E_r\[E\^{cycle}`\mid `{=tex}X\]`\approx0`{=tex} \]

而：

\[ E_f\[E\^{cycle}`\mid `{=tex}X\]=m_f(X)-m_r(X) \]

如果：

\[ m_f(X)=m_r(X)+`\delta`{=tex}(X) \]

则 residual 的条件均值偏移为 (`\delta`{=tex}(X))。

可研究在 (`\delta`{=tex}(X)) 稳定非零、真实残差噪声受控时的检测功效。

但不能由此推出任意未知生成器都可检测、跨 codec 自动稳定或外部
calibration 自动有效。

------------------------------------------------------------------------

# 十、下一轮科研执行清单

  --------------------------------------------------------------------------------------------------
  优先级            任务               具体目标                         通过条件
  ----------------- ------------------ -------------------------------- ----------------------------
  P0                P3 外部 L/LQ/LQc   确认 L 是否能补救 Q-only         严格排除目标 bank
                    消融               外部失败                         后配对增益为正

  P1                确定最终条件变量   LQ 与 LQc 选择                   外部验证和 ARF 均无明显退化

  P2                Bank coverage      leave-one/leave-two-family-out   区分已覆盖与未覆盖任务
                    系统实验                                            

  P3                扩大真实           稳定 FPR 尾部                    单侧风险上界满足预注册目标
                    calibration                                         

  P4                DARG/JPEG 失效分析 解释跨域和压缩退化               明确方法适用边界

  P5                公平 Baseline      PRADA/D³QE/Data Provenance/Full  相同测试与参考协议
                                       DART                             

  P6                论文写作           方法、理论、结果、局限           所有主张有对应实验支持
  --------------------------------------------------------------------------------------------------

## 应停止的工作

-   不再增加条件方差、条件分位数和非线性方差网络；
-   不再把 residual 拼接进 Full DART；
-   不再用完整 bank 的结果声称未知家族泛化；
-   不根据 test 选择 Max/Mean/Median；
-   不将三次重复划分当作三个独立数据集；
-   不宣称 codec-invariant 或 universal zero-shot；
-   不只报告 macro AUROC，忽略 0.1%/1%/5% FPR 的差异。

------------------------------------------------------------------------

# 十一、最终研究决策

## 当前应保留的版本

**Raw Cycle Residual，Ridge + Global MAD，Max aggregation。**

## 当前最值得测试的精简版本

\[ `\boxed{E^{cycle}_{LQ}=R-\hat R(L,Q)}`{=tex} \]

它比 LQc 更简洁，因为 scale metadata
没有表现出必要增益。但它还没有完成独立 P3
外部验证，不能提前宣布最终定型。

## 当前最重要的未解决问题

P3 的 Q-only Residual 在严格排除目标参考模型时低于原始 R，而完整 bank
的增益主要由 RAR 目标参考模型驱动。

因此必须回答：

**LQ/LQc 是否能在真正没有目标参考模型的外部未知家族上，保留 ARForensics
中观察到的残差增益？**

这是下一轮最重要、最有判别力的实验。

## 最终判断

Raw Cycle Residual
已经具备一个有价值的独立条件残差统计量、严格的同尺度消融、9-seed
配对增益和外部失效证据。它比原来的 Full DART 更有方法创新潜力。

但当前不能称为成熟的通用 ICML 检测算法。真正决定论文竞争力的，不是继续把
0.87684 提高到 0.89，而是证明：

1.  条件残差确实包含超出原始 R 的信息；
2.  LQ/LQc 在严格外部未知家族中有效；
3.  增益不是目标参考模型覆盖带来的假象；
4.  低 FPR 和跨域失效边界被充分量化；
5.  与已有残差方法的差异有明确统计解释。

**最终建议：保留 Raw Cycle Residual 为唯一主线，Full DART
退居强监督基线。下一步优先完成 P3 外部 L/LQ/LQc
消融和参考模型覆盖实验，不再扩展条件方差或网络复杂度。**
