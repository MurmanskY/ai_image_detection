# SAFE：Split-calibrated Forensic E-values

## 动机与方法

DoU 在未压缩 ARF 上接近满分，但 JPEG 下明显退化；QS 整体较弱，却在低质量 codec 上相对稳定。SAFE 不增加新的视觉 backbone 或 AR 标量，而是解决不同专家优势反转时的稳健合并问题。

对专家 \(j\) 的 real calibration 分数 \(c_1,\dots,c_n\) 和待测分数 \(s\)，定义上尾 split-conformal p-value：

\[
p_j(s)=\frac{1+\sum_{i=1}^n\mathbf1\{c_i\ge s\}}{n+1},\qquad
 e_j(s)=\tfrac12p_j(s)^{-1/2}.
\]

P0 前固定 \(S_{\rm SAFE}=(e_{\rm DoU}+e_{\rm QS})/2\)。权重不依赖测试标签，也不根据测试结果调节。

## 理论保证

若新 real 样本与对应 calibration real 可交换，则 \(p_j\) 是 super-uniform。对任意 super-uniform \(p\) 和 \(0<b<1\)，

\[
E[(1-b)p^{-b}]\le\int_0^1(1-b)u^{-b}\,du=1.
\]

所以每个 \(e_j\) 都是 real 零假设下的 e-value。对任意非负、和为 1 的可预测权重 \(w_j\)，凸合并仍满足 \(E[\sum_jw_je_j]\le1\)，不需要专家独立。由 Markov 不等式，

\[
\Pr_{\rm real}(S_{\rm SAFE}\ge1/\alpha)\le\alpha.
\]

该保证针对阈值误报，不保证 AUROC 提升。原图 calibration 到 JPEG 或新真实来源存在分布偏移，不能直接套用保证；codec 内和 V2 内校准才对应本轮可交换设置。

## P0：五 codec、五 seeds

每案例 500 real calibration + 500 real test + 300 fake test，图像、位置与 DoU/QS 完全相同。

| Codec | SAFE | DoU | QS |
|---|---:|---:|---:|
| Original | 0.99821 | **1.00000** | 0.74538 |
| JPEG95 | 0.91384 | **0.93393** | 0.72132 |
| JPEG85 | 0.88871 | **0.89896** | 0.75448 |
| JPEG75 | **0.80505** | 0.78743 | 0.72236 |
| JPEG50 | **0.73807** | 0.68275 | 0.68927 |
| **跨 codec 宏平均** | **0.86878** | 0.86061 | 0.72656 |

SAFE−DoU 平均 **+0.00816**，SAFE−QS 为 **+0.14221**；最差 codec 相对两个单专家的最好最差值提高 **0.04879**。5/5 seeds 满足相对 DoU 的预设非劣区间，2/5 seeds 的配对 95% CI 完全为正。P0 GO=true。结论是跨 codec 稳健性改善，而不是每个 codec 都优于 DoU。

## P1：七未知家族、五 seeds

每案例 200 real calibration + 300 real test + 100 fake test，严格排除目标家族。

| 方法 | 七家族宏平均 | 最差家族均值 |
|---|---:|---:|
| SAFE | 0.99955 | 0.99871 |
| DoU | **0.99991** | **0.99961** |
| QS | 0.79161 | 0.67949 |

SAFE−DoU 仅 **−0.00037**，7/7 家族满足 0.005 非劣，5/5 seeds 的配对区间满足非劣；SAFE−QS 为 **+0.20794**。P1 GO=true，说明等权合并未破坏 DoU 在未压缩未知家族上的近满分表现。

## P2：ImageNetV2 独立真实来源

| Calibration | SAFE | DoU | QS |
|---|---:|---:|---:|
| ARF 原校准 | 0.99880 | **0.99917** | 0.82035 |
| V2 内校准 | 0.99774 | **0.99932** | 0.82434 |

V2 内校准 SAFE−DoU 为 −0.00158，点估计满足 0.005 非劣，SAFE−QS 为 +0.17340；但仅 3/5 seeds 满足预设配对区间，未达到 4/5，故 **P2 GO=false**。这是“均值较强但外部区间证据不足”，不能写成外部复证通过。

## 审计与创新性边界

- P0：25 个分数归档、10 个配对区间独立复算，误差为 0。
- 七家族：35 个分数归档、10 个配对区间独立复算，误差为 0。
- V2：10 个分数归档、20 个配对区间独立复算，误差为 0。
- DoU 使用官方 SD1.4 transfer 权重，QS 使用非目标 AR fake 训练；SAFE 不增加标签，但底层专家训练来源不同，不能称为等训练预算比较。

SAFE 相比普通分数量表融合具有明确的 e-value 误报保证，并展示了有实际价值的 codec 稳健收益。但 PIT/e-value 和凸合并本身是已知统计工具，**当前版本不能仅凭这些结果宣称 ICML 方法创新性充分或 universal SOTA**。论文级扩展需要独立数据上的可预测权重学习、更多真实来源和生成器、低 FPR 验证，以及与 IAPL 等方法的严格同图比较。

## 补充验证

IAPL 严格同图比较与低 FPR 已完成，见 `reports/SAFE_IAPL_AND_LOW_FPR.md`。五 codec 上
SAFE−IAPL=+0.16698，3/3 CI 正向；七家族 SAFE−IAPL=−0.00103，但非劣区间仅 2/3 seeds，
总 GO=false。SAFE 的 codec TPR@1%/5%FPR 为 0.36307/0.52507，略低于 DoU，不能宣称所有
低 FPR 指标领先。累计 196 个分数归档和 145 个配对区间复核误差为 0。
