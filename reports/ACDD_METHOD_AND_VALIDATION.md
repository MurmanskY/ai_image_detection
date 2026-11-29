# ACDD：Anchored Coverage-Dropout Detector

## 1. 研究动机

此前实验给出三类证据：

- Raw/conditional residual 在部分 ARF 设置有效，但外部参考模型失配时明显失败；
- 严格留出 UnivFD 的语义表示更稳定，但仍有提升空间；
- 直接拼接 Full DART 与 residual 没有稳定收益，说明简单融合容易过拟合参考模型。

ACDD 的目标不是再增加一个残差，而是解决：

> 如何让语义主干获得量化/重建证据的补充，同时在目标 tokenizer/decoder 缺失时避免依赖特定参考模型？

## 2. 方法定义

设冻结语义检测器为 `s_theta(x)`，第 `m` 个参考模型的 R/Q/Residual 特征为
`p_m(x)`。训练时为每个样本独立生成参考覆盖掩码 `M`：

\[
M_m\sim\operatorname{Bernoulli}(0.5),
\]

并保证至少一个参考模型可用。聚合函数为：

\[
A_M(x)=[\operatorname{Mean}_{m:M_m=1}p_m(x),
        \operatorname{Max}_{m:M_m=1}p_m(x)].
\]

最终检测 logit：

\[
S(x)=s_\theta(x)+g_\psi(A_M(x)).
\]

`g_psi` 是小型修正器，最后一层零初始化，因此训练开始时严格等于语义主干。
只优化 `g_psi`，冻结 `s_theta`。最佳 checkpoint 包含初始语义模型：若修正项不能
提高源家族 validation AP，则直接回退到语义主干。验证和测试使用完整可用 bank，
不根据测试选择权重。

创新点是 **coverage regularization + semantic anchoring + validation fallback**，不是
简单特征拼接。覆盖丢弃让修正项在参考模型缺失时仍学习有效映射，语义锚定限制其
破坏主干的泛化能力。

## 3. 严格同条件实验

数据：ARF 官方 validation，真实 ImageNet 类别条件。每个 seed 使用互斥的
300 reference、200 selection、3000 calibration、2500 test 和 1000 LlamaGen fake。

- 语义训练只使用相同 reference/selection 和 DARG 非 LlamaGen fake；
- 参考 bank 排除 LlamaGen；
- 修正器输入为 R、Q、Residual-Q、Residual-LQ 的均值/最大值；
- 五个 seeds、相同图像、相同 calibration/test；
- GO：ACDD 相对语义平均 AUROC≥+0.005、至少 4/5 seeds 逐图 CI 为正、
  TPR@5%FPR 非劣、最大 FPR≤10%。

## 4. 主实验结果

| 方法 | AUROC | TPR@0.1%/1%/5%FPR | 最大 FPR 单侧95%上界 |
|---|---:|---:|---:|
| Raw R（既有同图结果） | 0.74848 ± 0.00348 | 0.0088 / 0.0858 / 0.2728 | 5.77% |
| Residual-LQ（既有同图结果） | 0.71379 ± 0.00512 | 0.0084 / 0.0724 / 0.2344 | 5.85% |
| UnivFD 语义主干 | 0.83094 ± 0.00883 | 0.0398 / 0.1974 / 0.4162 | 6.24% |
| 普通语义+取证融合 | 0.82037 ± 0.02339 | 0.0378 / 0.2052 / 0.4532 | 6.36% |
| **ACDD** | **0.85807 ± 0.01093** | **0.0546 / 0.2430 / 0.4934** | 6.66% |

ACDD−语义的平均 AUROC 增益为 **+0.02713**，5/5 seeds 的逐图 paired CI 均为正，
预注册 **GO=true**。ACDD−普通融合为 +0.03770。语义主干的既有归档结果为
0.83275，新配对主干为 0.83094，差异很小。

普通融合在源家族 validation AP 上往往更高，但外部 AUROC 更低且 seed 方差更大；
覆盖丢弃则同时改善外部均值和稳定性。这直接支持覆盖正则化的作用，而不是仅因为
适配器参数增加。

审计：15 个主方法分数全部独立复算通过，AUROC 误差为 0；所有适配器均满足
`best_val_AP >= initial_val_AP` 的回退约束。

## 5. 与既有方法的公平解释

- D³QE 的 0.90206 是官方 known-family 监督结果，不能与严格未知家族 ACDD 直接排名。
- Data Provenance Combined 的 0.99935 使用目标 LlamaGen 原始 encoder，说明
  target-specific provenance 很强，但不回答未知家族问题。
- ACDD 的比较对象是相同训练信息的 UnivFD、Raw R、Residual-LQ 和普通融合。
  它目前证明的是**在严格 LlamaGen 留出下的增益**，不是 universally better detector。

## 6. 独立三家族复测

在 LlamaGen/RAR/VAR 的 `provenance_eval` 上分别执行目标家族 fake 训练排除
和参考 bank 排除。该阶段只使用 R、Q、Residual-Q，避免类别标签差异。

### 6.1 原 ACDD 未通过整体泛化

| 方法 | 三家族 Macro AUROC | LlamaGen | RAR | VAR |
|---|---:|---:|---:|---:|
| Raw R | 0.61323 | 0.75371 | 0.47057 | 0.61541 |
| Residual-Q | 0.59847 | 0.73437 | 0.44581 | 0.61522 |
| UnivFD 语义主干 | **0.90147 ± 0.00305** | 0.80664 | **0.97065** | 0.92713 |
| 普通融合 | 0.80555 | 0.81868 | 0.67032 | 0.92765 |
| 原 ACDD | 0.87471 ± 0.00966 | **0.85406** | 0.84170 | **0.92838** |

原 ACDD 相对语义为 −0.02676，0/5 seeds 正向 CI，GO=false。它仍然在 LlamaGen
上有效，但 RAR 上严重破坏已经非常强的语义主干。这说明覆盖丢弃只能缓解参考
过拟合，不能自动保证整体安全。

### 6.2 风险约束没有额外作用

加入“validation AUROC 不退化才采用修正项”的规则后，所有 seed 与原 ACDD 完全
一致。源 validation 无法识别目标域退化，因此不再扩展这一版本。

### 6.3 校准门槛版：最佳整体折中，但严格 GO=false

最终固定规则：真实 selection 上修正项的中位绝对偏移若超过语义 logit 标准差的
0.5 倍，则关闭修正项。该规则不使用 fake，也不根据 test 调参。

| 方法 | 主协议 AUROC | 三家族 Macro AUROC |
|---|---:|---:|
| UnivFD 语义主干 | 0.83094 ± 0.00883 | 0.90147 ± 0.00305 |
| 原 ACDD | **0.85807 ± 0.01093** | 0.87471 ± 0.00966 |
| **Calibrated-Gate ACDD** | 0.84078 ± 0.01699 | **0.90759 ± 0.00509** |

三家族逐目标结果：

| 目标 | 语义主干 | Calibrated-Gate ACDD |
|---|---:|---:|
| LlamaGen | 0.80664 | **0.82332** |
| RAR | **0.97065** | **0.97065** |
| VAR | 0.92713 | **0.92881** |

门槛版相对语义的主协议/三家族增益分别为 +0.00984/+0.00612，但只有 2/5 seeds
的逐图 CI 为正，严格 GO=false。RAR 上全部回退语义主干，避免了原 ACDD 约 0.13
的灾难性下降；LlamaGen 上仅部分 seed 保留增益。校准门槛的 TPR@1%/5%FPR 为
0.3689/0.6627，语义为 0.3567/0.6498；TPR@0.1%FPR 则没有改善。

主协议 25 个、三家族 105 个方法分数全部独立复算通过，AUROC 误差为 0。

## 7. 最终方法选择与 ICML 边界

**Calibrated-Gate ACDD 是当前整体表现与安全性最好的候选**：三家族宏平均 0.90759，
高于语义和原 ACDD，同时避免强主干崩溃。创新点应表述为：

1. 语义锚定的小修正器，而不是继续堆叠 residual；
2. 覆盖丢弃降低对特定 tokenizer/decoder 的依赖；
3. 真实校准漂移门槛在风险过大时回退语义主干。

但目前仍不建议直接宣称为成熟 ICML 通用方法：

- 只有 2/5 seeds 的配对 CI 为正，稳定增益未达预注册标准；
- 主协议原 ACDD 的 0.85807 高于门槛版的 0.84078，门槛用一部分收益换安全；
- 方法依赖其他家族 fake 监督，不是 real-only；
- 需要量化/重建特征提取，仍有计算成本；
- 应在 7–8 个独立家族上预注册门槛规则与阈值敏感性，并扩大真实 calibration。

最终建议是：**保留 Calibrated-Gate ACDD 作为新方法候选，保留 UnivFD 作为强基线，
不再继续叠加融合模块。若后续独立家族不能稳定超过语义主干，则将论文定位为
覆盖正则化与失效控制研究，而不是 universal detector。**

## 8. QS-ACDD 理论与性能升级

分位数收缩 QS-ACDD 将门槛改为连续缩放 `S+κΔ`，使独立 calibration 的 95%
修正分位数落在风险预算内。DKW 给出有限样本大修正尾部界，主协议/三家族分别为
0.074795/0.110736，实测全部满足。QS-ACDD 主协议 AUROC=0.85011、三家族宏平均
0.91134，均 5/5 seeds 配对 CI 为正、GO=true，同时避免 RAR 崩溃。完整定理、证明
和结果见 `reports/QS_ACDD_THEORY_AND_VALIDATION.md`。
