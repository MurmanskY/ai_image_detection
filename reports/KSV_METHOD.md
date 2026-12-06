# KSV：Kernel Support Violation

## Motivation

现有 PRADA 使用条件/无条件 token 似然，SPIT 使用未截断条件分布的 PIT，但 AR 图像实际并不是从完整条件分布直接采样。以 VAR 官方生成为例，采样使用逐尺度 CFG、top-k=900、top-p=0.96；RAR 使用随时间变化的 CFG 和温度。**采样支持集本身可能比似然均值更直接地留下取证痕迹。**

对前缀 \(h_t\)，定义实际生成核

\[
q_m(k\mid h_t)=\operatorname{Truncate}_{k,p}
\left(\operatorname{softmax}\frac{(1+\delta_t)\ell_c(k)-\delta_t\ell_u(k)}{T}\right).
\]

KSV 为

\[
\Delta_m(x)=\frac1L\sum_t\mathbf1\{q_m(z_t\mid h_t)=0\},\qquad S_{\rm KSV}=-\Delta_m(x).
\]

bank 取最大 KSV，即最少支持违反。辅助 GKL 为截断归一化后的 token 对数概率均值，数值上下限预先固定为 −50；主判定只使用 KSV，不在测试后选择统计量。

## 理论依据

**支持证书。** 若 token 序列由匹配核 \(q_m\) 产生，则每个 token 必满足 \(q_m(z_t\mid h_t)>0\)，所以 KSV=0。任何支持集外 token 都是“该序列不可能由这个精确核产生”的证书，不依赖似然方差或估计校准。

**支持覆盖与未知家族。** 若未知真实核 \(q_*\) 的支撑集包含于某个参考核 \(q_m\)，则该参考仍给出零 KSV。未知家族泛化因此取决于**采样支持覆盖**，而不是参考模型与目标模型参数相同。这与 SPIT 要求的完整分布匹配不同，也不要求条件分布 TV 距离很小。

**Neyman–Pearson 联系。** 在完全匹配的生成核与一般真实替代分布之间，截断归一化 GKL 是对应采样模型的正确对数似然；未归一化的 cond−uncond logit 差并不是完整采样对数似然。该最优性不自动跨模型成立，因此必须严格留出验证。

## 与已有方法区别

- PRADA：学习 cond/uncond GT-LLH 评分，不显式表示 top-k/top-p 零支持。
- SPIT：检验完整条件分布 PIT 的均匀性，不使用实际截断核。
- DAC：检查 VQ 解码不动点，不使用 AR 采样支持。
- Data Provenance：检查模型/分布来源，不是逐 token 采样支持证书。

## P0 预注册

严格排除 LlamaGen，64 real + 64 fake；参考 VAR-d20、VAR-d30、RAR-L。
GO：bank KSV AUROC≥0.75，KSV−PRADA≥0.05，KSV−条件对数似然≥0.02，且两个配对 95% CI 下界均为正。未通过则停止，不翻转、不调整 top-k/top-p、不挑选尺度。
