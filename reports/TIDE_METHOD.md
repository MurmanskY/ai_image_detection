# TIDE：Tokenizer-Invariant Dynamics Encoder

## Motivation

手工零样本信号连续失败的共同原因是：匹配参考模型的统计性质在未知生成器失配后消失。
TIDE 改为从多个非目标生成器学习“生成过程如何展开”，并显式处理 tokenizer 差异。

对每张图像和参考 tokenizer \(m\)，分别提取 cond/uncond GT-LLH 与量化误差。由于三者长度可以不同，
各自独立划分为 8 个等进度区间并取均值，得到 \(X_m\in R^{8\times3}\)。所有归一化均值和方差
仅由训练 real 估计。因此 token ID、词表大小和序列长度不直接作为模型输入。

共享 Transformer 对每个参考模型独立编码同一相对进度序列，再对可见参考做 masked mean pooling。
训练时以 p=0.5 随机丢弃参考模型，避免依赖单一 tokenizer；同一编码器在所有参考间共享。

## 源家族 GroupDRO

源 fake 来自 VAR-d16、RAR-B、HMAR-d16。对每个源家族风险 \(R_g(\theta)\)，训练近似

\[
\min_\theta\max_{q\in\Delta^G}\sum_g q_gR_g(\theta),
\]

通过指数更新源家族权重，而非只优化 pooled average。real 项与 fake 最坏家族项等权。
模型选择只使用源 validation AP，不使用目标 LlamaGen。

## 理论解释与限制

GroupDRO 给出的是源家族凸包内的最坏风险目标，而不是任意目标家族保证。若目标风险与源风险
之间满足 \(R_T\le\max_gR_g+\varepsilon_{\rm cover}\)，才有 \(R_T\le R_{\rm GroupDRO}+\varepsilon_{\rm cover}\)。
其中 coverage error 仍须通过 leave-family-out 和 model-bank 覆盖实验测量。

等进度分箱提供的是长度与 token ID 的机械不变性，不保证语义或生成动态完全对齐。
tokenizer dropout 是覆盖正则化，不是分布无关定理。ICML 价值必须由“动态序列优于同输入静态
表示、跨多个未知家族稳定、具有明确覆盖边界”共同支持。

## P0 预注册

严格 LlamaGen 留出，3 seeds；300 real train、200 real selection、2500 real test，每源生成器
100 train/50 val fake，目标 1000 fake。比较共享动态 Transformer、同输入静态 MLP、PRADA、
条件似然、QS 和 DoU。

GO：TIDE 平均 AUROC≥0.80；相对静态 MLP 至少 +0.02 且 ≥2/3 配对 CI 正向；相对 PRADA
至少 +0.05。QS/DoU 用于定位当前性能差距，不作为等预算宣称。
