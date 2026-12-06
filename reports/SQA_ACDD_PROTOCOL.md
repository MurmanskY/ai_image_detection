# SQA-ACDD：带源风险证书的选择性分位数适配

## 核心机器学习问题

在参考模型和真实来源发生偏移时，适配器不应始终启用。SQA-ACDD 将问题拆成两个可审计部分：

1. **是否值得适配**：独立源数据上的有限样本风险证书；
2. **目标 real 上修正是否过大**：原有 QS 的分位数收缩与 DKW 尾部界。

最终规则为

\[
Z=\begin{cases}S+\kappa\Delta,&\text{源风险证书通过},\\S,&\text{否则回退语义主干}.\end{cases}
\]

证书通过只表示源家族风险有统计证据，不表示任意未知家族必然改善。

## 独立性与冻结协议

主 P0 使用 ARF validation 固定清单、非目标 DARG fake 和 VAR-d20/VAR-d30/RAR-L 参考 bank：

- real reference 300：训练；
- real selection 200：语义头/adapter 选择；
- 原 calibration 3000 固定拆为 source-certificate real 1000 与最终 calibration real 2000；
- real test 2500：最终测试；
- 每个非目标 DARG 生成器 train100/val50/source-certificate fake100；
- 严格未知 LlamaGen fake 1000，仅在最终测试使用；
- 5 seeds、α=0.05、τ=0.5、β=0.05、证书 δ=0.05。

源 certificate fake 来自 `fake_split` 的独立 test 部分，不参与训练或源 validation 模型选择。
目标 fake、目标 test real 和最终 calibration 均不参与证书判定。

## 有限样本源风险定理

对源家族 \(g\)，用独立 real 和 fake 上的 Brier loss 差 \(D^r_i,D^f_i\in[-1,1]\)，定义等权风险差

\[
\hat d_g=\frac1{2n_r}\sum_iD^r_{g,i}+\frac1{2n_f}\sum_iD^f_{g,i}.
\]

由加权 Hoeffding 和 G 个源家族的并集界，以至少 \(1-\delta\) 概率，对所有 g 同时有

\[
d_g\le\hat d_g+\sqrt{\frac{\log(2G/\delta)}{2}
\left(\frac1{4n_r}+\frac1{4n_f}\right)}.
\]

只有所有源家族 UCB≤0 时才启用适配；否则输出语义主干，风险差严格为 0。
在额外覆盖假设 \(d_T\le\max_gd_g+\varepsilon_{\rm cover}\) 下，目标风险满足
\(d_T\le\varepsilon_{\rm cover}\)。若覆盖假设不成立，不能声称未知目标无风险。

## 与 QS 的理论关系

证书控制“是否启用”，QS 继续控制 real 分布上的修正尾部。最终 calibration 与测试 real
可交换时，原有 \(\alpha+\sqrt{\log(2/\beta)/(2n)}\) 尾部界仍适用于启用后的 QS 分支。
回退分支没有修正。该定理不保证 fake TPR、AUROC 或任意来源偏移下的性能。

## P0 GO

- SQA 平均 AUROC 不低于 QS 超过 0.005；
- 相对语义至少 +0.005，且 ≥4/5 seeds 配对 CI 正向；
- 报告证书启用率、每家族风险 UCB、目标修正尾部、FPR 和低 FPR TPR；
- 若证书始终通过，SQA 只是 QS 的理论封装，不宣称性能创新；若始终回退，则框架没有实际价值。

P0 通过后才扩展七家族、codec 和独立 V2；所有阶段使用同一冻结原则，不拼接不同协议的最优结果。
