# 未知生成器上的 D³QE、Data Provenance 与 QS-ACDD 对比

本报告严格区分 known-family、target-reference-available 与 strict unknown-family。
所有新实验均使用与 QS-ACDD 相同的真实 reference/selection/calibration/test、
目标 fake 训练排除、参考 bank 排除、5 seeds 和指标。

## 1. Data Provenance：目标依赖非常明显

实现：`analysis/dataprov_unknown_families.py`。使用原始 encoder，分别计算
Reconstruction、QuantLoss、EncLoss、EncLoss-uncalibrated 和 Combined，负号转换
为“越大越像 fake”。VAR 使用原始 greedy quantization，不是官方优化 token search。

严格未知家族时，使用与 QS 相同的非目标参考 bank；target-available 时只使用目标
家族参考模型。

### 1.1 Strict unknown-family

| 信号 | Macro AUROC | LlamaGen | RAR | VAR |
|---|---:|---:|---:|---:|
| Reconstruction | 0.64936 | 0.66595 | 0.67982 | 0.60230 |
| QuantLoss | 0.59115 | 0.66895 | 0.60833 | 0.49616 |
| EncLoss | 0.55474 | 0.62158 | 0.50724 | 0.53542 |
| Uncalibrated | 0.63188 | 0.66403 | 0.64796 | 0.58365 |
| **Combined** | **0.57457 ± 0.00352** | 0.65001 | 0.54474 | 0.52895 |

跨参考模型的 Data Provenance 明显弱于 QS-ACDD（0.91134）和语义主干（0.90147）。
这说明 provenance 不是天然 model-agnostic；目标 codebook 不匹配时，量化隶属关系
无法提供可靠通用信号。

### 1.2 Target-reference-available

| 信号 | Macro AUROC | LlamaGen | RAR | VAR |
|---|---:|---:|---:|---:|
| Reconstruction | 0.75487 | 0.93023 | 0.76660 | 0.56779 |
| QuantLoss | 0.79317 | 0.99819 | 0.79131 | 0.59002 |
| EncLoss | 0.75636 | 0.99752 | 0.67193 | 0.59964 |
| Uncalibrated | 0.67229 | 0.83356 | 0.62377 | 0.55952 |
| **Combined** | **0.80059 ± 0.00282** | **0.99976** | 0.77397 | 0.62804 |

目标模型可用时 LlamaGen 接近完美，但 RAR/VAR 远弱。原始 encoder 的强结果不能
外推为“Data Provenance 对所有 AR 生成器都最好”。RAR 官方文档也明确指出原始
encoder 的反演能力较差，通常需要 finetuned encoder；VAR 的优化量化也不是本实验
的 greedy 版本，因此当前数字应视为原始 encoder 的适配结果。

## 2. QS 改进思路验证

实现：`analysis/qs_provenance_improvements.py`。比较：

1. QS 基线；
2. 加入 Data Provenance EncLoss；
3. 加入 EncLoss 与 R/Q/Residual 的尺度 q10/q50/q90 分布统计；
4. 在相同特征上加入 masked learned attention。

全部保留分位数收缩，注意力只在源 validation 上学习，不能根据 test 选择。

| 方法 | Macro AUROC | 相对 QS 基线 | GO |
|---|---:|---:|---|
| QS 基线 | **0.91070 ± 0.00340** | — | — |
| + EncLoss | 0.91055 ± 0.00323 | −0.00015 | false |
| + EncLoss + 分布统计 | 0.91046 ± 0.00319 | −0.00024 | false |
| + EncLoss + 分布统计 + 注意力 | 0.91050 ± 0.00394 | −0.00020 | false |

EncLoss、更多分布特征和注意力均未带来至少 0.005 的增益，部分 seed 的置信区间
虽可为正，但平均差异可忽略。结论：**当前瓶颈不是特征数量，继续堆叠没有价值。**

75 个改进实验分数及全部修正尾部界独立复算通过。

## 3. D³QE 严格未知家族训练

实现：`analysis/d3qe_unknown_families.py`。不加载官方 D³QE 检测头，防止
LlamaGen 泄漏；只复用预训练 VQ/CLIP backbone。训练数据、真实 reference/selection、
非目标 fake、5 epochs、AdamW(lr=8e-5, weight_decay=0.01) 和 validation AP checkpoint
与 QS 协议一致。该小样本适配中 codebook frequency 分支未达到官方激活阈值，
因此不能把它解释为完整大规模 D³QE 训练结果。

| 方法 | Macro AUROC | LlamaGen | RAR | VAR |
|---|---:|---:|---:|---:|
| **D³QE 严格未知** | **0.63625 ± 0.00738** | 0.64002 | 0.65560 | 0.61313 |
| D³QE 官方 known-family | 0.90206 ± 0.00429 | — | — | — |

严格未知 D³QE 在所有 conformal 阈值工作点的 TPR@0.1%/1%/5%FPR 均为 0，
说明其校准工作点不可用，不只是 AUROC 较低。15 个 D³QE 分数及 150 个 Data
Provenance 分数均独立复算通过。

这并不意味着完整 D³QE 架构没有泛化能力，但明确说明：**官方高分依赖目标监督、
预训练检测头和大规模训练，不能直接外推到当前小样本严格未知协议。**

## 4. 当前结论

| 方法 | Macro AUROC | 任务设置 |
|---|---:|---|
| QS-ACDD | **0.91070** | strict unknown-family + quantile shrinkage |
| UnivFD 语义主干 | 0.90147 | 非目标 fake 监督 |
| D³QE 严格未知 | 0.63625 | 非目标 fake、从头训练检测头 |
| Data Provenance Combined | 0.57457 | 非目标参考模型 |
| Data Provenance Combined | 0.80059 | 目标参考可用 |
| Data Provenance Combined | **0.99976** | 仅目标 LlamaGen，其他家族明显较弱 |

- Data Provenance 的强项是目标 codebook，而非未知家族通用性。
- QS-ACDD 在当前 strict unknown-family 设置中明显优于跨模型 Data Provenance 和
  从头适配的 D³QE。
- EncLoss、分布统计和注意力都没有改进 QS，主方法应保持简洁。
- D³QE 的严格未知结果必须与其 known-family 官方高分分开解释。
- 后续应扩大非目标训练数据并重新评估 D³QE，但不得把官方目标监督结果混入
  strict unknown 主表。


## 5. D³QE 大预算复证

大预算设置仅针对 LlamaGen 严格未知目标：每个非目标生成器 2000 张 fake、12 epochs、
3 seeds，真实 calibration/test 与小预算一致，不加载官方检测头。

| 方法 | 目标 | AUROC | TPR@0.1%/1%/5%FPR |
|---|---|---:|---:|
| D³QE 小预算 | LlamaGen | 0.64002 | 0 / 0 / 0 |
| D³QE 大预算 | LlamaGen | **0.66776 ± 0.00715** | 0 / 0 / 0 |

增加预算带来一定提升，但没有解决外部校准工作点失效。该结果不是三家族 Macro，
也不与 QS 的小样本训练预算作等价比较。3 个大预算结果和 150 个 Data Provenance
结果独立复算误差均为 0。

## 6. QS 扩大真实 calibration 复证

在完全不改变训练参考、adapter 和默认参数的情况下，将真实 calibration/test 扩为
5000/5000，fake test=1000：

| 方法 | AUROC | TPR@0.1%/1%/5%FPR |
|---|---:|---:|
| 语义主干 | 0.83017 ± 0.00908 | 0.0548 / 0.1862 / 0.4154 |
| QS-ACDD | **0.84974 ± 0.00861** | **0.0656 / 0.2238 / 0.4718** |

提升 +0.01957，与小 calibration 结果一致；5/5 seeds 点估计均提高。10 个结果、
provenance 尺寸、独立划分及有限样本尾部界全部审计通过。
