# CTS：Conditional Tail Standardization

## Motivation

原始条件对数似然同时受到 token 内容难度、条件熵和模型置信度影响：同样 −5 的 log-likelihood，
在一个均匀分布中可能很异常，在高熵分布中却可能很正常。CTS 不用固定阈值衡量 surprise，
而是问观察 token 在其**自身条件分布的标准差尺度上**有多异常。

对 \(p_t(k)=Q(k\mid z_{<t},c)\)，令 \(\ell(k)=\log p_t(k)\)，定义

\[
\mu_t=\sum_kp_t(k)\ell(k),\quad
\sigma_t^2=\operatorname{Var}_{k\sim p_t}[\ell(k)],\quad
Z_t=\frac{\ell(z_t)-\mu_t}{\sqrt{\sigma_t^2+\epsilon}}.
\]

图像信号为 \(S_{\rm CTS}=L^{-1}\sum_tZ_t\)，bank 取最大值。低尾异常使分数偏负，典型生成样本应接近 0。

## 理论依据

在匹配条件模型下，由均值和方差定义立即有

\[
E[Z_t\mid z_{<t},c]=0,\qquad \operatorname{Var}(Z_t\mid z_{<t},c)\approx1.
\]

因此 token 难度和条件熵被逐位置归一化。若序列由该 AR 核产生，则各 \(Z_t\) 是条件均值为 0 的
鞅差，序列平均满足 \(E[S_{\rm CTS}]=0\)，并由条件二阶矩获得 \(O(1/L)\) 的方差控制。
这比“生成图像对数似然更高”更精确：它给出**以 0 为中心的条件标准化残差**。

未知家族假设是：某个参考核能把未知生成序列的 token 变为典型标准化残差，而真实图像产生
更多负尾异常。模型失配、CFG 和 top-k/top-p 会使零均值性质失效，所以仍需严格留出验证。

与 ICAS 的区别：ICAS 对 cond−uncond 似然差做 sigmoid 加权；CTS 使用完整条件分布的
逐 token 均值和方差进行 studentization，不计算 cond−uncond 差。

## P0 预注册

严格排除 LlamaGen，64 real + 64 fake，参考 VAR-d20、VAR-d30、RAR-L。
GO：bank CTS AUROC≥0.75；CTS−条件对数似然≥0.02、CTS−PRADA≥0.05，且两个配对 95% CI
下界均为正。未通过则停止，不取绝对值、不更换尾部统计量、不做事后融合。
