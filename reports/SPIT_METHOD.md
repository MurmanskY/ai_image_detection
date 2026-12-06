# SPIT：Sequential Probability Integral Transform

## 研究动机

已有 PRADA、DART、QS 和 Raw Residual 主要使用真实 token 的似然、量化误差或重建误差；CIGS 虽利用似然曲线形状，但七家族验证失败。它们都丢弃了条件类别分布的其余信息。SPIT 使用完整条件分布，将每个离散 token 转为具有明确零假设分布的随机化概率积分变量。

PIT 本身是经典统计工具，不能单独包装成新理论。本研究的候选贡献是：将其用于多尺度 VQ-AR 图像检测，以参考 bank 的最小序列偏离构造 generated-likeness，并给出模型覆盖和模型失配的显式边界。是否足以形成论文贡献仍由跨家族实验决定。

## 方法定义

对图像 token 序列 \(z_{1:L}\)、条件 \(c\) 和参考模型 \(Q_m\)，令

\[
F_{m,t}(k)=Q_m(z_t\le k\mid z_{<t},c),\qquad p_{m,t}(k)=Q_m(z_t=k\mid z_{<t},c).
\]

取独立 \(V_t\sim\mathrm{Uniform}[0,1)\)，定义

\[
U_{m,t}=F_{m,t}(z_t-)+V_t p_{m,t}(z_t).
\]

排序后计算标准化双侧重合偏离

\[
K_m=\sqrt L\sup_{u\in[0,1]}|\hat F_{U_m}(u)-u|.
\]

单张图像的 generated-likeness 为 \(S_{\rm SPIT}=-\min_m K_m\)，分数越大越像 fake。该定义在 P0 前固定，不使用测试标签选择均匀性统计量或参考模型。

## 命题 1：匹配模型的分布无关尾界

若 \(z_{1:L}\) 由参考模型的条件自回归分解产生，则 \(U_{1:L}\overset{iid}{\sim}\mathrm{Uniform}(0,1)\)，即使原始 token 之间存在复杂依赖。

证明采用链式条件化：给定前缀后，离散随机化 PIT 是均匀分布；其条件分布不依赖前缀，因此全序列独立同分布。由 DKW 不等式，

\[
\Pr(K_m\ge t)\le 2e^{-2t^2}.
\]

若 bank 中至少一个模型精确匹配，则 \(\min_jK_j\le K_m\)，所以同一尾界直接适用于 bank 最小值，无需假设不同参考模型独立。该结论约束生成样本被判为异常的概率，不直接保证 real/fake AUROC。

## 命题 2：失配覆盖误差

令真实生成分布为 \(P\)，参考为 \(Q\)，逐位置条件总变差为

\[
\delta_t=\tfrac12\sum_k|P_t(k\mid z_{<t})-Q_t(k\mid z_{<t})|.
\]

使用相同 \(V_t\) 耦合两个 PIT，则

\[
|U_{Q,t}-U_{P,t}|
\le |F_{Q,t}(z_t-)-F_{P,t}(z_t-)|+V_t|q_t-p_t|
\le 2\delta_t.
\]

因此，同一 token 序列的两个经验 CDF 的 KS 距离至多为 \(2\max_t\delta_t\)，并且

\[
K_Q\le K_P+2\sqrt L\max_t\delta_t.
\]

这把“参考 bank 为什么能泛化、何时失效”转化为可研究的条件分布覆盖问题，而不是对 ridge 或多指标拟合作过强解释。实际生成时的 CFG、top-k/top-p、tokenizer 和解码差异都包含在失配中，不能假设精确匹配。

## P0 预注册

- 目标：ARF validation 的 LlamaGen，严格排除 LlamaGen 参考。
- 64 real + 64 fake，与 CIGS P0 使用相同固定位置。
- 参考：VAR-d20、VAR-d30、RAR-L；仅使用条件 logits。
- 同图对照：原始 PRADA，单模型与三模型 bank 均报告。
- GO：bank AUROC >0.65、SPIT−PRADA >0.05，且逐图 paired bootstrap 95% CI 下界 >0。
- 未通过则停止；通过也只能进入独立多 seed P1，不能称为 SOTA。

后续若进入 P1，必须增加独立 real calibration 的 conformal 阈值，并在相同图像、相同参考信息和相同监督预算下比较 QS、D³QE、Data Provenance；DoU/IAPL 的发布权重结果需单独标注 transfer，不作等预算结论。
