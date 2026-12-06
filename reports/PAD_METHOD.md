# PAD：Prefix-Adjusted Dependence

## Motivation

AR 因子分解不仅意味着条件 PIT 边际均匀，还意味着：**在正确条件模型下，随机化 PIT 序列独立同分布。**
此前 SPIT 只检验边际 KS 均匀性，无法区分“边际看似均匀但前缀后仍残留依赖”的图像。
真实图像的自然空间结构可能不能被参考 AR 核完全解释，生成图像则更接近其采样模型的条件独立残差。

对条件随机化 PIT \(U_{1:L}\)，定义

\[
\hat\rho=\left|\operatorname{Corr}(U_{1:L-1},U_{2:L})\right|,\qquad S_{\rm PAD}=-\hat\rho.
\]

bank 取最大 PAD，即最少前缀后序列相关。主统计量在实验前固定为 lag-1 Pearson，不扫描滞后、阶数或谱特征。

## 理论依据

若 \(Z_t\sim Q(\cdot\mid Z_{<t})\)，随机化 PIT \(U_t=F_Q(Z_t-)+V_tp_Q(Z_t)\) 在给定前缀时服从
Uniform(0,1)，且条件分布不依赖前缀，所以 \(U_{1:L}\overset{iid}{\sim}U(0,1)\)。
因此 lag-1 相关均值为 0，方差随 \(1/L\) 收敛；非零相关是条件模型未完全解释序列结构的证据。
这检验的是**序列独立性**，不是 SPIT 的边际均匀性，也不要求真实/生成分布的边际 PIT 不同。

跨家族假设是：某个参考 AR 核能充分解释未知生成序列的前缀依赖，而自然图像在不同参考核下
都保留更多残差相关。CFG、top-k/top-p 和模型失配会破坏精确独立命题，因此仍需严格未知验证。

## P0 预注册

复用 SPIT 完全相同的 64 real + 64 fake 条件 PIT 缓存，严格排除 LlamaGen。
GO：bank PAD AUROC≥0.75；PAD−PRADA≥0.05、PAD−SPIT≥0.02，且两个配对 95% CI 下界均为正。
未通过则停止，不改符号、不扫描滞后、不与 SPIT 事后融合。
