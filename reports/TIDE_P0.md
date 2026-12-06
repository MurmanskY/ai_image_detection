# TIDE P0：跨 Tokenizer 动态监督未泛化到 LlamaGen

## 结果

严格 LlamaGen 留出，3 seeds；共享动态 Transformer、同输入静态 MLP、tokenizer dropout 和源家族
GroupDRO。模型选择仅用源 validation。

| Seed | TIDE | 静态 MLP | 源 validation AP（TIDE） |
|---|---:|---:|---:|
| 0 | 0.49426 | 0.45165 | 0.81257 |
| 1 | 0.47966 | 0.47827 | 0.83765 |
| 2 | 0.51199 | 0.47771 | 0.84603 |
| **均值** | **0.49531** | **0.46921** | — |

同图均值：PRADA 0.45745、条件似然 **0.71237**、QS **0.85337**、DoU **0.99985**。
TIDE−静态 MLP 为 +0.02610，2/3 seeds CI 正向；但 TIDE−PRADA 只有 +0.03785，且 TIDE 远低于
预设 0.80，GO=false。

## 解释

TIDE 在源验证集上能区分 real/fake，却在未知 LlamaGen 上接近随机，说明学习到的动态主要反映
源生成器与源训练条件，而非跨家族共享机制。等进度分箱和 GroupDRO 不能自动保证 tokenizer/
生成器覆盖；这与此前手工信号的失配失败一致。

**停止 TIDE，不进入七家族或增加网络容量。** 6 个训练分数归档、6 个配对区间和全部训练/验证/
测试位置隔离独立复核通过，AUROC 与差值误差为 0。方法定义见 `reports/TIDE_METHOD.md`。
