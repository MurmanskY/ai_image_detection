# SAFE-RW：独立源稳健 Log-Wealth 权重

## 从固定等权到可学习可预测权重

SAFE 的 e-value 凸合并允许权重依赖训练阶段可见的信息，但不要求专家独立。SAFE-RW 只使用非目标 DARG 源生成器学习权重，然后冻结到 ARF codec、七家族和 V2；目标测试图像和标签不参与选择。

设源生成器为 \(g=1,\dots,G\)，专家 e-value 为 \(e_{g,j,i}\)。对 DoU 权重 \(w\in\{0,0.01,\dots,1\}\)，定义源稳健财富：

\[
\hat R_g(w)=\frac1N\sum_{i=1}^N\log\left[w e_{g,1,i}+(1-w)e_{g,2,i}\right],
\qquad
\hat w=\arg\max_w\min_g\hat R_g(w).
\]

目标不是源集 pooled AUROC，而是最差源生成器的平均对数检测财富。平手时选择最接近 0.5 的网格点，避免无信息时偏向某一专家。

## Real 误报保证不因权重学习失效

源 fake 只决定固定权重。对新 real calibration 和测试 real，只要二者可交换，每个 split-conformal e-value 的期望至多为 1；固定后的任意 \(w\in[0,1]\) 仍满足

\[
E_{\rm real}[w e_{\rm DoU}+(1-w)e_{\rm QS}]\le1.
\]

因此无需对权重网格再做多重检验校正，real 的 Markov 误报界仍成立。该结论不适用于不可交换的原校准到新 codec/来源偏移。

## 源 Log-Wealth 泛化半径

由于 \(p\ge1/(n+1)\)，每个 \(e_j\in[1/2,\sqrt{n+1}/2]\)，凸合并也位于同一区间，故单样本 log wealth 的值域长度不超过 \(B=\frac12\log(n+1)\)。对固定 \(K=101\) 个权重、\(G\) 个源生成器、每生成器 \(N\) 个独立源样本，以 Hoeffding 和并集界得到：以至少 \(1-\delta\) 概率，所有网格权重和源生成器同时满足

\[
R_g(w)\ge\hat R_g(w)-B\sqrt{\frac{\log(2KG/\delta)}{2N}}.
\]

这也给所选权重的最差真实源 log wealth 一个保守下界。它是源分布内的 log-wealth 泛化界，不是跨家族 AUROC 或低 FPR 保证；跨家族性能仍必须由冻结后的独立实验验证。

## 预设 GO

- 五 codec：SAFE-RW 相对等权 SAFE 宏平均至少 +0.005，最差 codec 退化不超过 0.005。
- 七家族：相对等权 SAFE 退化不超过 0.005。
- V2 内校准：相对 DoU 退化不超过 0.005，且至少 4/5 seeds 的配对 CI 下界高于 −0.005。

未通过则说明独立源财富权重没有解决跨域优势反转，保留等权 SAFE，不在目标测试上重新调权。
