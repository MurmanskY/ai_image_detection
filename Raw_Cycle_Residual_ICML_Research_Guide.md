# Raw Generation-Cycle Residual：ICML 2027 科研实验指南

**研究主线：** Learning Generation-Cycle Residuals for Autoregressive
Image Forensics\
**当前代码基准：** GitHub `bfd22c4`\
**仓库：** https://github.com/MurmanskY/ai_image_detection\
**指南目的：** 指导下一阶段代码修改、实验设计、验证和论文准备。

------------------------------------------------------------------------

## 0. 执行摘要与决策

最新实验显示，Raw Cycle Residual 是目前比 Full DART
更值得深入研究的方向。

核心区别：

-   **Full DART：** 将 Likelihood、Quantization、Reconstruction
    作为特征输入监督检测器，学习联合分类函数 (f(L,Q,R))。
-   **Raw Cycle Residual：** 只利用真实参考数据学习条件关系
    (`\hat `{=tex}R=E_r\[R`\mid `{=tex}L,Q,c\])，再计算实际
    Reconstruction 相对真实条件预期的偏离 (R-`\hat `{=tex}R)。

当前证据支持把 Raw Cycle Residual 作为主要研究候选，把 Full DART
保留为强监督基线。不要继续把 residual 简单堆叠进 Full DART：参数匹配的
Full+residual 在 ARForensics 七家族上没有稳定增益，预注册 GO=false。

**当前尚不能宣称 Raw Cycle Residual 已达到 ICML 成熟投稿状态。**
最需要补齐的是条件机制消融、条件方差建模、严格外部验证、低 FPR
风险控制，以及与既有残差检测工作的公平比较。

### 当前最重要的研究问题

> 为什么真实 AR
> 参考模型所学习的条件重建关系，在生成图像上会产生系统性残差偏离？这种偏离是否包含超出原始
> Reconstruction Error 的独立取证信息？

下一阶段所有实验都应围绕这个问题，而不是继续增加未经验证的新特征。

------------------------------------------------------------------------

# 一、方法定义：Raw Cycle Residual 是什么？

## 1.1 Full DART：监督式多信号融合

原始 Full DART 使用：

\[ X=(L,Q,R) \]

其中：

-   (L)：Token Likelihood Distribution；
-   (Q)：Quantization Error；
-   (R)：Decoder Reconstruction Error；
-   (c)：scale metadata，例如 scale index、scale length。

监督检测器为：

\[ S\_{`\mathrm{DART}`{=tex}}(x)=f\_`\theta`{=tex}(L,Q,R,c) \]

其本质是学习多个已有生成阶段证据的联合分类表示。它是重要的强基线，但其主要输入信号分别与
PRADA、D³QE、Data Provenance
等已有研究存在联系，因此不能把"把三个特征放在一起"作为唯一创新点。

## 1.2 Raw Cycle Residual：真实参考条件下的条件一致性检测

对参考模型 (m) 和生成尺度 (k)，定义：

\[ X\_{m,k}=\[L\_{m,k},Q\_{m,k},c_k\] \]

使用真实图像 reference 拟合条件预测器：

\[ `\hat `{=tex}R\_{m,k}=g_m(L\_{m,k},Q\_{m,k},c_k) \]

当前实现使用 Ridge Regression，固定：

\[ `\lambda=1`{=tex} \]

然后计算：

\[ e\_{m,k}=R\_{m,k}-`\hat `{=tex}R\_{m,k} \]

使用真实 selection 集估计 robust scale：

\[ s_m=1.4826`\operatorname{MAD}`{=tex}(e_m)+`\epsilon`{=tex} \]

得到标准化残差：

\[ Z\_{m,k}=`\frac{R_{m,k}-\hat R_{m,k}}{s_m}`{=tex} \]

最后进行尺度平均，并对 model bank 中的模型分数聚合。当前主协议采用 Max
aggregation；Mean 和 Median 作为对照，不得根据测试结果事后选择最优聚合。

### 当前实现对应代码

-   `analysis/dart_interaction.py`
-   `analysis/dart_cycle_validation.py`
-   `analysis/dart_cycle_decomposition.py`
-   `analysis/dart_cycle_robustness.py`
-   `analysis/dart_full_residual_comparison.py`
-   `analysis/dart_external_calibration.py`
-   `docs/method_cycle_residual.md`
-   `reports/DART_VS_CYCLE_RESIDUAL.md`
-   `reports/RESULTS.md` 第 35--38 节

## 1.3 两种方法的本质区别

  ---------------------------------------------------------------------------------------------
  维度                    Full DART                  Raw Cycle Residual
  ----------------------- -------------------------- ------------------------------------------
  科学问题                多阶段特征如何联合分类     给定前序阶段，重建是否符合真实条件关系

  核心计算                (f(L,Q,R,c))               (R-`\hat `{=tex}R(L,Q,c))

  检测器训练              需要 fake 监督标签         Raw 版本不需要 fake labels 训练检测器

  真实数据作用            归一化、训练、选择、校准   条件拟合、残差尺度估计、校准

  方法性质                监督式特征融合             条件一致性残差

  创新对象                联合表示                   新构造的条件残差分数

  主要风险                工程组合创新不足           条件模型简单、域依赖、聚合敏感、压缩退化
  ---------------------------------------------------------------------------------------------

注意：Raw Residual 不需要 fake labels 来拟合条件检测分数，但仍依赖目标
AR 参考模型、真实 reference 数据和 calibration
数据。因此不能称为完全无需模型知识的 universal zero-shot detector。

------------------------------------------------------------------------

# 二、当前实验结果：已知证据与边界

以下数字来自当前仓库 `RESULTS.md` 第 35--38 节和方法报告。不同实验的
seed
数、数据划分和评估协议并不完全相同，不能把所有均值当作严格配对比较。

## 2.1 同尺度 R、预测值 R̂、Residual 分解

ARForensics 七家族示例实验，9 seeds：

  聚合方式     原始 R   条件预测 R̂   Raw Residual
  ---------- -------- ------------ --------------
  Max          0.8590       0.5961     **0.8768**
  Mean         0.8485       0.5891     **0.8802**
  Median       0.8463       0.5857     **0.8770**

Residual 相对原始 R 的增益：

  聚合方式     AUROC 增益
  ---------- ------------
  Max             +0.0179
  Mean            +0.0318
  Median          +0.0307

三种聚合下，9/9 seeds 的逐图 paired bootstrap CI 均为正。

解释：

1.  单独使用条件预测值 R̂ 的检测能力较弱；
2.  原始 Reconstruction 本身有判别能力；
3.  条件残差化后，检测性能进一步提高；
4.  目前证据支持 residual 包含超出原始 R 的增量信息。

但不能据此声称已证明普遍生成定律。Selection 上的条件预测 (R\^2) 均值仅为
current 0.127、DARG 0.152、balanced 0.156，条件模型解释力有限。

## 2.2 与 Full DART 的七家族示例性能比较

  方法                  Macro AUROC   TPR@1%FPR   TPR@5%FPR
  ------------------- ------------- ----------- -----------
  Full DART                  0.8456       0.145       0.339
  Raw Residual Max           0.8768       0.180       0.417
  Raw Residual Mean      **0.8802**   **0.223**       0.407

Raw Residual Max 相对 P0 Full 的 paired ΔAUROC 为 +0.0236，3/3 seeds
的区间为正；相对 L+R 为 +0.0295。

**限制：** Full 原始七家族汇总为 5 seeds，Raw Residual 为 9
seeds。不能将两者的汇总均值当作完整 9-seed 配对结果。下一轮需要统一
seed、测试图像和数据划分。

## 2.3 Full+Residual 负面结果

参数匹配实验：

  协议                  Full   Full+residual   平均 paired Δ
  ------------- ------------ --------------- ---------------
  DARG 四家族         0.7675      **0.7755**         +0.0080
  ARF 七家族      **0.8444**          0.8425         −0.0020

ARF 七家族中，TPR@5% 从 0.3426 降至 0.3357，预注册 GO=false。

**决策：不要继续把 residual 堆叠进 Full。** Raw Residual
应作为独立方法，与 Full DART 监督融合基线比较。

## 2.4 来源迁移实验

  来源协议 / 测试             Raw Residual Max AUROC
  ------------------------- ------------------------
  Current real=ARF → ARF             0.8768 ± 0.0048
  DARG real/fake → ARF           **0.8827 ± 0.0021**
  ARF+DARG balanced → ARF            0.8814 ± 0.0024
  DARG → DARG 四家族                 0.7186 ± 0.0124
  来源平衡 → DARG 四家族             0.7249 ± 0.0071

Residual 在 ARF 测试协议上保持较好宏 AUROC，但 DARG→DARG 的低 FPR
检出率较弱，TPR@1%FPR 只有 0.025，FPR 最高达到 12%。

这说明不能宣称跨所有真实来源和生成器都具有稳定泛化。

## 2.5 外部真实 calibration/test

ImageNet-V2 300 张外部真实图像分成互斥的 150 calibration / 150
test，模型和特征完全冻结，只重新估计 conformal threshold。

  方法              原阈值外部 FPR   外部再校准 FPR        AUROC
  --------------- ---------------- ---------------- ------------
  原始 R，Max                7.91%            6.04%       0.7913
  Residual，Max              9.60%        **5.29%**   **0.8848**

这支持"独立外部 calibration
可以改善阈值迁移"，但不支持零样本外部校准保证。不同划分的 FPR 为
1.33%--10.0%，150 张校准样本仍偏少；重复划分使用相同 300
张图像，不能当作独立数据集复证。

## 2.6 跨 Codec

Raw Residual Max：

  Codec        Macro AUROC
  ---------- -------------
  Original          0.9022
  JPEG95            0.8571
  JPEG85            0.7908
  JPEG75            0.7398
  JPEG50            0.6830

Residual 相对原始 R 在各压缩级别仍有优势，但自身也明显退化，不能声称
codec-invariant。

Mean/Median 在 ImageNet-V2 外部测试上明显弱于
Max，说明聚合策略具有域依赖。当前建议固定 Max 为主协议，Mean/Median
只作消融。

------------------------------------------------------------------------

# 三、创新性判断：为什么 Raw Residual 比 Full DART 更有潜力？

## 3.1 Residual 本身并非全新概念

残差检测、条件残差、重建残差和基于正常数据学习残差分布，都是已有研究思路。

相关工作包括：

-   PRADA：token likelihood；
-   D³QE：quantization/codebook evidence；
-   Data Provenance：codebook 与 decoder 证据；
-   PiD：像素级分解残差；
-   GFRE：通用视觉特征重建残差；
-   传统异常检测中的条件重建残差。

因此不能把贡献简单写成"提出一种新的 residual-based detector"。

## 3.2 真正可能构成创新的区别

已有方法通常比较图像与重建图像之间的误差，或者直接利用某种特征重建残差。

Raw Cycle Residual 研究的是：

**给定 AR 生成链前序统计证据，实际 Decoder Reconstruction
是否符合真实参考条件关系？**

定义：

\[ X=(L,Q,c) \]

真实条件关系：

\[ m_r(X)=E_r\[R`\mid `{=tex}X\] \]

候选残差信号：

\[ E\^{cycle}=R-m_r(X) \]

对于真实图像，如果条件模型估计充分：

\[ E_r\[E\^{cycle}`\mid `{=tex}X\]`\approx 0`{=tex} \]

对于生成图像：

\[ E_f\[E\^{cycle}`\mid `{=tex}X\] = E_f\[R`\mid `{=tex}X\]-m_r(X) \]

因此 residual 反映的是生成图像相对真实参考条件关系的偏离。

这比单纯观察 Reconstruction Error 大小更有明确的统计问题。

但上述公式是条件残差的统计解释，不等于已经证明所有 AR
生成器必然遵循统一的生成循环规律。

## 3.3 当前理论能证明什么、不能证明什么

无正则最小二乘满足：

\[ X\^`\top`{=tex}(R-X`\hat`{=tex}`\beta`{=tex})=0 \]

这说明训练残差与设计矩阵列空间正交。

当前实现使用 Ridge：

\[
`\hat`{=tex}`\beta`{=tex}=(X^`\top `{=tex}X+`\lambda `{=tex}P)^{-1}X\^`\top `{=tex}R
\]

所以不能直接声称严格正交。Ridge 是收缩估计。

上述性质不能推出：

-   residual 与标签条件独立；
-   residual 一定提高 AUROC；
-   真实与生成图像必然遵循不同的条件生成关系；
-   跨 codec 或跨真实来源阈值自动有效；
-   因果识别或普遍生成定律。

论文应将可证明的投影性质与经验检测增益分开陈述。

------------------------------------------------------------------------

# 四、目前最需要解决的五个问题

## 问题 1：条件残差是否真正具有生成机制意义？

当前条件预测器是线性 Ridge：

\[ `\hat `{=tex}R=g(L,Q,c) \]

审稿人可能会问：

-   为什么使用线性条件关系？
-   为什么不是 Polynomial Regression、Kernel Ridge、GAM 或 Quantile
    Regression？
-   全局 MAD 是否能处理不同条件下的异方差？
-   是否存在某些 scale 被过度放大或缩小？

### 改进：Conditional Mean-Variance Modeling

先估计：

\[ `\hat`{=tex}`\mu`{=tex}(X)=E_r\[R`\mid `{=tex}X\] \]

再估计：

\[ `\hat`{=tex}`\sigma`{=tex}(X)=
`\sqrt{\operatorname{Var}_r(R\mid X)}`{=tex} \]

构造：

\[ Z\^{cycle}= `\frac{R-\hat\mu(X)}`{=tex}
{`\hat`{=tex}`\sigma`{=tex}(X)+`\epsilon`{=tex}} \]

建议对比：

  方案   条件均值               条件尺度
  ------ ---------------------- ----------------------
  M0     不预测                 Global MAD
  M1     Ridge                  Global MAD
  M2     Ridge                  Conditional MAD
  M3     Ridge                  Conditional Variance
  M4     Nonlinear Regression   Conditional Variance

先从简单方法开始。只有 Conditional Variance 在未知家族、跨来源和跨 Codec
下稳定有效，才保留复杂版本。

## 问题 2：为什么 ARF 上有效，但 DARG→DARG 较弱？

当前结果：

-   ARF→ARF：0.8768；
-   DARG→ARF：0.8827；
-   Balanced→ARF：0.8814；
-   DARG→DARG：0.7186。

这说明 residual 可能学习到一种在特定真实数据和 AR
模型体系下有效的条件偏离，而不是已经证明能够跨所有来源迁移的普遍规律。

建议研究：

-   不同真实数据集的条件残差分布；
-   不同 AR decoder 对条件关系的影响；
-   不同生成器家族的残差方向；
-   真实 reference 改变后，残差模型是否需要重新拟合；
-   模型变化与测试分布变化如何区分。

## 问题 3：Max、Mean、Median 的表现不一致

ARF 七家族：

-   Mean：0.8802；
-   Max：0.8768；
-   Median：0.8770。

ImageNet-V2 外部测试：

  聚合       外部再校准 AUROC
  -------- ------------------
  Max              **0.8848**
  Mean                 0.7199
  Median               0.6088

说明不同参考模型残差之间可能存在相关性、分布差异和模型特异性。

**建议暂时固定 Max 为主协议，Mean/Median 作为消融。**
不要根据不同测试集事后选择最好的聚合方式。

## 问题 4：跨 Codec 仍然退化

Residual Max 从 Original 0.9022 下降到 JPEG50 0.6830。

建议研究：

-   Likelihood 分布在压缩前后的变化；
-   Quantization Error 与压缩噪声的关系；
-   Reconstruction 条件残差的方差变化；
-   不同 scale 对 JPEG 的敏感程度。

先解释 Residual 为什么退化，不要直接用 JPEG 训练数据掩盖问题。

## 问题 5：外部 calibration 仍不充分

150/150 的 ImageNet-V2 实验是积极证据，但仍存在：

-   小校准集；
-   FPR 在划分间波动；
-   重复划分使用相同图像；
-   外部 real 与 ARForensics fake 的组合不等于完整独立 benchmark。

下一步增加独立真实来源和校准样本，报告 Wilson 置信区间及 FPR
单侧风险上界，并使用真正独立的外部 fake 测试集。

------------------------------------------------------------------------

# 五、下一阶段必须完成的实验指南

## P0：条件关系机制消融（最高优先级）

目标：证明 L、Q、scale metadata 的联合条件化确实必要。

建议建立以下对照：

  方法                   条件预测器                   要回答的问题
  ---------------------- ---------------------------- ------------------------------
  Raw R                  无                           原始重建误差基线
  Residual-L             (E\[R`\mid `{=tex}L\])       likelihood 条件化是否足够
  Residual-Q             (E\[R`\mid `{=tex}Q\])       quantization 条件化是否足够
  Residual-LQ            (E\[R`\mid `{=tex}L,Q\])     两类证据联合是否必要
  Residual-LQc           (E\[R`\mid `{=tex}L,Q,c\])   当前完整条件关系是否带来增益
  Shuffled Residual      打乱条件变量                 排除偶然残差效果
  Conditional Variance   条件均值与方差               检查异方差影响

所有实验必须：

-   使用相同 reference/selection/calibration/test 划分；
-   相同生成器 bank；
-   相同测试图像；
-   固定主聚合为 Max；
-   对比同尺度 R、R̂ 和 residual；
-   至少 5 seeds，关键结论建议 9 seeds；
-   保留逐图分数和 paired bootstrap。

**关键判定：** 如果 (R-E\[R`\mid `{=tex}L\]) 已经达到完整
(R-E\[R`\mid `{=tex}L,Q,c\])
的效果，那么当前复杂条件生成循环解释就需要收缩。如果只有完整联合条件化稳定有效，创新主张才更有说服力。

## P1：条件方差建模

比较：

1.  Global MAD；
2.  Conditional MAD；
3.  Conditional Variance Regression；
4.  Conditional Quantile Regression；
5.  Ridge 与一个合理的非线性条件模型。

评价：

-   Macro AUROC；
-   TPR@0.1%、1%、5%FPR；
-   FPR 及 Wilson 上界；
-   跨家族波动；
-   JPEG95/85/75/50；
-   ImageNet-V2 外部真实校准；
-   条件模型 R² 和残差分布。

不要因为复杂模型训练集拟合更好就保留它。必须在独立真实 selection 和未知
fake 测试上证明收益。

## P2：统一的 Full vs Raw Residual 严格配对实验

当前 Full 与 Residual 的部分汇总 seed 数不同。需要统一：

-   同一组 9 seeds；
-   同一真实 reference/selection/calibration/test；
-   同一 fake train/validation/test；
-   同一参考模型 bank；
-   同一预处理；
-   同一测试图像；
-   同一主聚合规则。

输出：

-   每个 seed 的 macro AUROC；
-   每个生成器 AUROC；
-   paired ΔAUROC；
-   逐图 paired bootstrap CI；
-   TPR@1%/5%FPR；
-   FPR Wilson CI；
-   每个生成器 false-negative 分析。

注意：Raw Residual 不需要 fake labels 拟合检测器，Full DART 需要 fake
监督训练。二者训练信息不同，论文应明确说明，不能声称是完全相同训练信息下的比较。

## P3：更强的外部验证

至少补充：

1.  更大的独立真实 calibration 集；
2.  一个独立来源的 real/fake benchmark；
3.  新 AR tokenizer/decoder 家族；
4.  未知家族严格留出；
5.  外部校准集和外部测试集完全分离；
6.  预注册阈值与聚合规则；
7.  FPR 单侧置信上界。

ImageNet-V2 当前结果只能作为外部真实校准初步证据，不应作为完整外部检测
benchmark 的替代。

## P4：与已有残差检测方法公平比较

建议主表包含：

-   PRADA；
-   D³QE；
-   Data Provenance；
-   PiD；
-   GFRE（在其公开实现和任务适用范围允许时）；
-   Raw Reconstruction；
-   Full DART；
-   Raw Cycle Residual；
-   Conditional Variance 版本（如果有效）。

需要区分：

-   哪些方法可以在相同 AR 参考模型上运行；
-   哪些方法需要训练 fake；
-   哪些方法只需要真实 reference；
-   是否使用相同测试图像；
-   是否使用相同 calibration real；
-   是否允许目标生成器参考模型。

不要将不同任务设置的官方数字直接当作严格公平对比。

------------------------------------------------------------------------

# 六、理论部分应该如何写？

## 6.1 真实条件关系与生成条件关系

定义：

\[ m_r(X)=E_r\[R`\mid `{=tex}X\] \]

\[ m_f(X)=E_f\[R`\mid `{=tex}X\] \]

其中 (X=(L,Q,c))。

Raw Cycle Residual：

\[ E\^{cycle}=R-m_r(X) \]

如果条件估计一致：

\[ E_r\[E\^{cycle}`\mid `{=tex}X\]`\approx 0`{=tex} \]

而生成图像：

\[ E_f\[E\^{cycle}`\mid `{=tex}X\] =m_f(X)-m_r(X) \]

若：

\[ m_f(X)=m_r(X)+`\delta`{=tex}(X) \]

则：

\[ E_f\[E\^{cycle}`\mid `{=tex}X\]=`\delta`{=tex}(X) \]

这给出一个清晰的研究假设：

**生成图像在给定 AR 前序统计状态时，其 Reconstruction
条件关系可能偏离真实参考条件关系。**

## 6.2 可以尝试证明的命题

在明确的条件均值估计一致性、残差噪声和偏移假设下，研究 residual
分数能否区分真实与生成分布。

例如，若在某个条件区域内存在稳定的条件均值偏移：

\[ \|`\delta`{=tex}(X)\|`\geq `{=tex}`\delta`{=tex}\_0\>0 \]

且条件残差噪声具有有界方差或次高斯尾部，则可以研究相应的条件检验功效或风险界。

但需要明确：

-   该命题只在给定假设下成立；
-   不能推出任意未知生成器都可检测；
-   不能推出 codec shift 下自动有效；
-   不能把残差正交性当作真假可分性的证明。

理论的目标是解释残差为什么可能有效，以及它在什么条件下失效，而不是制造一个过强的普遍定理。

------------------------------------------------------------------------

# 七、论文创新点与 ICML 定位

## 7.1 推荐论文标题

**Learning Generation-Cycle Residuals for Autoregressive Image
Forensics**

中文：

**面向自回归图像取证的生成循环条件残差学习**

## 7.2 建议的三项贡献

### Contribution 1：新问题建模

提出 AR 生成图像的条件生成循环一致性检测问题。

区别于传统边缘特征融合，研究不同生成阶段统计证据之间的条件关系。

### Contribution 2：新检测分数

提出真实参考条件下的生成循环残差：

\[ E\^{cycle}=R-`\hat `{=tex}R(L,Q,c) \]

Raw 版本不需要 fake labels
来拟合检测器，通过真实参考和独立校准完成检测。

### Contribution 3：跨家族机制分析

系统研究：

-   不同 AR 家族的残差偏离；
-   Model-bank aggregation；
-   跨真实数据来源；
-   JPEG 压缩；
-   外部校准；
-   低 FPR 工作点。

要强调适用边界，不要宣称 universal detection。

## 7.3 ICML 审稿人最可能关注的问题

  -----------------------------------------------------------------------------------------------
  维度                    可能质疑                       必须提供的证据
  ----------------------- ------------------------------ ----------------------------------------
  Originality             这是否只是传统条件残差应用？   与 PiD、GFRE、传统残差和简单条件模型对比

  Soundness               真实参考条件关系是否合理？     独立真实数据验证、条件分布分析

  Method                  为什么用 Ridge？               条件模型形式与正则敏感性

  Generalization          为什么 DARG→DARG 较弱？        来源迁移和独立 benchmark

  Calibration             外部 FPR 是否可控？            更大独立 calibration 与风险上界

  Robustness              JPEG 压缩是否破坏残差？        跨 Codec 和失效分析

  Significance            是否解决了实际问题？           目标参考模型缺失下的检测表现和成本分析
  -----------------------------------------------------------------------------------------------

目前更适合以 General 方法论文为目标，但不能把录用视为确定结果。

------------------------------------------------------------------------

# 八、ICML 2027 冲刺时间表

当前时间为 2026 年 11 月 28 日，距离 ICML 2027 论文截止时间 2027 年 1 月
22 日约八周。建议优先完成决定论文主张的实验，不再开启大规模无关方向。

  --------------------------------------------------------------------------------
  阶段                    重点任务                         交付物
  ----------------------- -------------------------------- -----------------------
  第一周                  Residual-L/Q/LQ/LQc、shuffle     条件机制消融表
                          对照                             

  第二周                  Conditional                      条件方差实验
                          MAD/Variance、模型形式敏感性     

  第三周                  统一 9-seed Full vs Residual     最终主结果表
                          配对实验                         

  第四周                  更大外部                         外部泛化与 FPR 风险报告
                          calibration、独立来源验证        

  第五周                  与 PRADA、D³QE、Data             公平 baseline 表
                          Provenance、PiD/GFRE 对比        

  第六周                  理论命题、复杂度、失效机制分析   方法与理论章节

  第七周                  论文初稿、附录、图表             完整投稿稿件

  第八周                  复现检查、写作修改、投稿材料     最终提交版本
  --------------------------------------------------------------------------------

如果某项实验结果不支持预设假设，应保留负结果并调整论文主张，不要通过反复调参追求预期结论。

------------------------------------------------------------------------

# 九、最终科研决策

## 应保留

-   Raw Cycle Residual 作为主研究候选；
-   Full DART 作为强监督基线；
-   Raw Reconstruction 作为最直接基线；
-   Max aggregation 作为当前预注册主协议；
-   R/R̂/residual 同尺度分解；
-   严格独立 calibration/test；
-   跨来源和跨 Codec 失效分析。

## 暂时停止

-   不再把 residual 堆叠进 Full DART；
-   不再增加没有明确统计假设的新特征；
-   不因某个测试集 Mean/Median 更好而事后切换聚合；
-   不宣称 universal、codec-invariant 或零样本校准保证；
-   不把多次重复划分当成独立数据集；
-   不仅凭 AUROC 提升宣称条件生成机制已经被证明。

## 最终判断

Raw Cycle Residual 是目前最值得冲击 ICML 的方向。它比 Full DART
更明确地提出了一个独立的条件残差统计量，并且当前同尺度分解、九 seed
配对和外部校准结果提供了初步支持。

但当前仍存在四个核心风险：

1.  条件预测模型较简单，且真实 selection (R\^2) 较低；
2.  DARG→DARG 的低 FPR 表现较弱；
3.  JPEG 压缩仍导致明显退化；
4.  外部 calibration 样本量和独立 benchmark 仍不足。

**最终建议：Full DART 退居强基线，Raw Cycle Residual
成为唯一主线。优先完成条件关系消融、条件方差建模、统一 9-seed
配对比较和更大规模独立外部验证。**

最重要的不是让 residual 模块变复杂，而是证明：

**真实参考条件关系的偏离，确实是一个可复现、可解释、具有跨家族价值的 AR
图像取证信号。**
