# Causal Directional Likelihood Asymmetry（CDLA）P0 停止记录

## 假设

AR 生成具有明确时间/空间方向，正向与反向 token 序列的条件似然差异可能区分真实与生成图像。

## 协议

- 64 real + 64 fake，固定随机子集，目标为 LlamaGen。
- 严格排除目标家族参考，使用 VAR-d20、VAR-d30、RAR-L。
- 比较 `mean(cond−uncond forward) − mean(cond−uncond backward)` 与原 PRADA。

## 结果

| 参考模型 | CDLA AUROC | PRADA AUROC |
|---|---:|---:|
| VAR-d20 | 0.45410 | 0.44019 |
| VAR-d30 | 0.44702 | 0.43579 |
| RAR-L | 0.54468 | 0.56812 |

VAR 两模型仅有约 0.01 增益，且总体接近随机；RAR-L 反而下降，未达到预设的稳定提升标准。
反向似然差异存在，但不能独立形成可靠检测信号，**CDLA 路线停止，不进入主方法。**
