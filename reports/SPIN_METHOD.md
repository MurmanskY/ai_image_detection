# SPIN：Semantic–Provenance Interaction Network

## Motivation

SAFE 合并最终分数，无法让一个分支修正另一个分支；TIDE 将 AR 动态压成 8 个均值区间，也没有语义
空间表示。SPIN 研究的是关键模块的联合：保留 DoU 的多层 patch 语义，并把 AR 似然/量化图与
patch 网格对齐后进行双向局部交互。

## 模块

1. **语义分支**：官方 DoU CLIP backbone 的 4 个中间层，使用其已训练 `layer_mu`，再用固定随机
   投影将每层 1024 维压到 8 维。每个图像得到 256×32 的 patch 表示。
2. **AR 分支**：VAR 多尺度 cond/uncond LLH 和量化图插值到 16×16；RAR 使用原始 16×16 token
   网格。没有采用 PRADA 或 D³QE 的最终评分函数。
3. **双向门控交互**：语义更新依赖局部 AR 动态，AR 更新依赖局部语义；先在参考模型维 mask
   聚合，再做空间池化和分类。
4. **监督与正则**：仅使用 VAR-d16、RAR-B、HMAR-d16 非目标生成器；参考 tokenizer dropout 0.5、
   源家族 GroupDRO，目标 LlamaGen 完全留出。

## 理论动机

语义与 AR 信号的价值不是简单边际相加，而是条件信息：

\[
I(Y;S,A)=I(Y;S)+I(Y;A\mid S).
\]

SPIN 的局部乘性门控用于近似学习 \(A\mid S\) 的增益。其低秩双线性交互也可由乘积核解释：

\[
K((s,a),(s',a'))=K_s(s,s')K_a(a,a'),
\]

对应联合 RKHS 中的张量积，而非两个独立分数的线性组合。GroupDRO 仅控制源家族凸包内风险；
未知家族风险仍需要额外的 coverage error，不能宣称无条件泛化。

## P0 预注册

严格 LlamaGen 留出、3 seeds；比较 SPIN、直接拼接、语义-only、AR-only，以及同图 PRADA、
条件似然、QS、DoU、SAFE。

GO：SPIN 平均 AUROC≥0.80；相对直接拼接和语义-only 均至少 +0.02；≥2/3 seeds 相对拼接的
paired CI 正向。未通过则停止，不通过增加容量或测试后改门控挽救。

## 创新性边界

门控、随机投影和 GroupDRO 都是已有工具。SPIN 能否成为 ICML 方法，取决于是否证明空间条件
交互带来稳定未知家族收益，并建立明确的 coverage 理论。单纯“并行特征 + MLP”不构成足够创新。
