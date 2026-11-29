# Raw Cycle Residual：独立验证、参考覆盖与条件偏移机制

本报告对应四项工作：原始 LQ/LQc 的直接外部验证、leave-one/two-family 覆盖、
同图公平 baseline 与大校准低 FPR，以及条件偏移理论分析。实验代码以
`analysis/cycle_arf_val_*.py` 和 `analysis/cycle_rar_bank_coverage*.py` 为准。

## 1. 统一协议与防泄漏设计

### 1.1 原始条件的 ARForensics 官方 validation

使用官方 validation 压缩包中的 6000 real/1000 fake。real 的 ImageNet 类别来自
ILSVRC2012 validation 标签映射，fake 使用生成文件名中的类别；不是 ResNet 伪条件。
每个 seed 将 real 完全互斥地划分为：

- 300 reference；
- 200 selection；
- 3000 calibration；
- 2500 test。

fake 1000 张仅用于测试。条件均值仍是 Ridge=1 + 真实 selection Global MAD，
Max bank aggregation 固定。严格协议排除 `llamagen_b256/llamagen_l256`，完整 bank
只作覆盖对照。DARG 不参与条件拟合或真实训练集，避免 DARG 与 ARF validation
共享 ImageNet 内容造成的泄漏。旧 ARF-trained UnivFD 权重也不使用。

### 1.2 RAR 覆盖实验

使用既有 `provenance_eval` 外部 real/fake，5 seeds、500/500 calibration/test。
枚举五个参考模型的全部 31 个非空 bank，比较 Raw R、Residual-Q 和 Residual-LpQ。
leave-one-family-out 表示排除目标家族，leave-two-family-out 后只剩另一个家族。
“加入模型”的增益全部在相同 seed、图像和阈值协议下配对计算，不能据 test 选择 bank。

## 2. RAR 与参考覆盖结果

### 2.1 完整 bank 与严格排除目标家族

下表为 5-seed 平均 AUROC。LpQ 使用统一伪条件，仅作敏感性分析；Q 与 Raw R
不需要类别条件。

| 目标 | 分数 | 完整 bank | 排除目标家族 |
|---|---|---:|---:|
| LlamaGen | Raw R | 0.7625 | 0.7626 |
|  | Residual-Q | 0.7387 | 0.7319 |
|  | Residual-LpQ | 0.7419 | 0.7353 |
| RAR | Raw R | 0.5403 | 0.4689 |
|  | Residual-Q | **0.9207** | 0.4456 |
|  | Residual-LpQ | **0.9289** | 0.4509 |
| VAR | Raw R | 0.9096 | 0.6256 |
|  | Residual-Q | 0.8971 | 0.6128 |
|  | Residual-LpQ | 0.8877 | 0.6235 |

RAR 的 Q-residual 增益几乎完全依赖 `rar_l`。VAR 的 Raw R 在同家族参考可用时
较强，加入条件残差反而不进一步提高。LlamaGen 的覆盖变化较小。

### 2.2 加入某个参考模型的配对增量

Residual-Q 相对原 bank 的平均 ΔAUROC：

| 目标 | 加入同家族模型 | base size=1 | base size=2 | 加入其他模型的典型结果 |
|---|---|---:|---:|---|
| RAR | `rar_l` | **+0.4745** | **+0.4749** | −0.0199 至 +0.0073 |
| VAR | `var_d20` | +0.2221 | +0.1428 | 多数为负或接近零 |
| VAR | `var_d30` | +0.2220 | +0.1427 | 同上 |
| LlamaGen | LlamaGen-B/L | +0.0118 | +0.0042 | 多数为负或接近零 |

单模型 bank 的 Residual-Q：

| 目标 | VAR reference | LlamaGen reference | RAR reference |
|---|---:|---:|---:|
| LlamaGen | 0.7327 | 0.7621 | 0.7271 |
| RAR | 0.4274 | 0.4783 | **0.9381** |
| VAR | **0.9317** | 0.6256 | 0.5889 |

同家族不同版本的 Q/R 在当前缓存中非常接近，LlamaGen-B/L 的 Q/R 逐图分数甚至
完全一致。因此增加同 tokenizer 的模型版本不等于增加独立参考信息。覆盖应按
**tokenizer/decoder 家族与条件关系覆盖**解释，而不是只数 bank size。

审计：5 seeds、1395 个 bank 配置、300 个模型分数数组及全部 paired-addition
均独立复算通过，最大 AUROC 误差为 0。

## 3. 条件偏移与覆盖失效的理论表述

设真实条件均值和噪声为：

\[
R=m_r(X)+\varepsilon_r,\qquad E_r[\varepsilon_r\mid X]=0.
\]

对目标生成图像：

\[
R=m_r(X)+\delta(X)+\varepsilon_f,
\]

其中 `δ(X)` 是目标相对真实参考的条件偏移。若使用另一个参考模型 `b` 的条件均值
`m_b(X)` 计算残差，则：

\[
E_b^{cycle}=R-m_b(X)=\delta(X)+[m_r(X)-m_b(X)]+\varepsilon_f.
\]

令 `η_b(X)=m_r(X)-m_b(X)` 表示参考条件失配。 residual 是否优于 Raw R，取决于
`δ+η_b` 相对残差噪声的可分离性，而不是由 Ridge 投影性质自动决定。

### 3.1 同家族覆盖何时有效

若同家族参考满足 `η_b(X)≈0`，且目标偏移 `|δ(X)|` 相对噪声足够大，则 residual
可以保留或放大条件偏移。RAR 的单模型结果与“加入 rar_l 约 +0.475”与这一情形一致。

### 3.2 覆盖不足何时失效

若 `|η_b|` 与 `|δ|` 同阶或更大，模型失配会成为主要残差来源，可能掩盖真实目标
偏移并降低 AUROC。跨家族 bank 的 Max 还会优先选择最大的失配分数，而不是选择
与目标最匹配的模型。RAR 在排除 `rar_l` 后低于 Raw R，正说明 residual 不能脱离
参考条件覆盖独立解释。

### 3.3 大 bank 不单调

若新增模型的失配方向与目标偏移不一致，Max 会提高真实图像尾部和阈值波动；
若新增模型只是同 tokenizer 的近似重复版本，则不会提供独立信息。因此 bank size
与泛化不应有单调承诺。coverage-aware aggregation 若想成为方法贡献，必须在独立
selection 上证明能估计 `η_b`，不能根据 test fake 选模型。

### 3.4 校准不能修复排序失败

在 real calibration/test 可交换时，split-conformal 可控制阈值工作点的名义 FPR，
Wilson 单侧上界描述有限样本不确定性。它不改变 AUROC，也不能消除 `η_b`、codec
偏移或目标家族缺失。大 calibration 的意义是降低阈值估计方差，而不是提高检测机制
本身的可分离性。

这些是可检验的条件假设，不是普遍检测定理。后续报告会将直接 LQ/LQc、PRADA 和
baseline 结果分别映射到 `δ`、`η_b` 与校准方差，避免过度理论化。

## 4. 直接 LQ/LQc 与统一 baseline

### 4.1 原始 LQ/LQc：独立未知家族 GO=false

6000 张 real 的类别映射经冻结 ResNet-50 独立核验，top-1=81.35%，排除标签错误。
严格排除 LlamaGen 参考模型后的 5-seed 结果：

| 方法 | AUROC | TPR@0.1%/1%/5%FPR | 最大 FPR 单侧95%上界 |
|---|---:|---:|---:|
| Raw R | **0.74848 ± 0.00348** | **0.0088 / 0.0858 / 0.2728** | 5.77% |
| Residual-Q | 0.71617 ± 0.00544 | 0.0066 / 0.0678 / 0.2316 | 6.19% |
| Residual-L | 0.74039 ± 0.00340 | 0.0090 / 0.0740 / 0.2376 | 5.94% |
| Residual-LQ | 0.71379 ± 0.00512 | 0.0084 / 0.0724 / 0.2344 | 5.85% |
| Residual-LQc | 0.71204 ± 0.00525 | 0.0084 / 0.0720 / 0.2340 | 5.94% |
| PRADA，同排除 bank | 0.46007 ± 0.00527 | 0.0000 / 0.0010 / 0.0178 | 6.45% |

Residual-L/Q/LQ/LQc 相对 Raw R 的差值为 −0.00809/−0.03231/−0.03468/−0.03644，
预注册 GO 全部 false。LQ/LQc 相对 Raw R 均没有 seed 的正向区间。完整 bank 也只
将 LQ/LQc 提高到 0.72594/0.72450，仍低于 Raw R 0.74839；PRADA 完整 bank 为
0.56954，不能把低分简单解释为缺少目标模型。

3000 张 calibration 的 FPR 点估计约为 4%–5%，单侧上界约 6%，说明校准有效，
但不能修复条件残差排序失效。LQ 的真实 selection R² 均值约为 VAR 0.09、
LlamaGen −0.04、RAR −0.04；条件关系的跨模型稳定性不足。LQ/LQc 虽然显著高于
同协议 PRADA，但 PRADA 在该设置接近或低于随机水平，不能据此主张方法有效。

主结果共 60 个分数及 30 个严格 bank 排除条目全部独立复算通过，AUROC 误差为 0。

### 4.2 统一外部图像上的 baseline

以下数字使用同一批 real/fake 和 calibration/test，但监督信息不同：

| 方法 | AUROC | 信息设置 |
|---|---:|---|
| D³QE 官方权重 | **0.90206 ± 0.00429** | 官方 ARF/LlamaGen 监督，known-family |
| UnivFD，严格留出 | **0.83275 ± 0.00330** | 外部互斥 real + DARG 非 LlamaGen fake 线性 probing |
| Raw R | 0.74848 | 仅真实 reference/selection 与 bank |
| Residual-LQ | 0.71379 | 同上，严格排除 LlamaGen bank |

D³QE 的 TPR@0.1%/1%/5%FPR 为 0.078/0.311/0.566。严格留出 UnivFD 对应为
0.042/0.187/0.415。known-family 的 D³QE 不能与严格未知家族 residual 直接排名；
UnivFD 则说明在明确留出训练家族后，监督语义表示仍显著优于当前 residual。
这不支持把 residual 作为通用检测器主线，也不支持为追求高分而事后融合。

Data Provenance 使用 LlamaGen 原始 encoder 的目标参考设置，不称为未知家族检测：

| 信号 | AUROC | TPR@0.1%/1%/5%FPR |
|---|---:|---:|
| Reconstruction | 0.92426 ± 0.00122 | 0.1884 / 0.4046 / 0.6742 |
| QuantLoss | 0.99483 ± 0.00086 | 0.3110 / 0.9566 / 0.9928 |
| EncLoss | 0.99761 ± 0.00023 | 0.3262 / 0.9784 / 0.9990 |
| Uncalibrated reconstruction | 0.82333 ± 0.00176 | 0.0326 / 0.1314 / 0.3348 |
| Combined | **0.99935 ± 0.00009** | **0.8544 / 0.9930 / 0.9990** |

这些分数使用与主实验完全相同的 6000 real/1000 fake、3000 calibration 和 2500
test。它们证明目标 tokenizer/decoder 专用证据可以非常强，但也说明 Raw R 与当前
条件残差并不等同于 Data Provenance 的重建、双重重建校准和 codebook 信号。
原始 encoder 已足够强，因此不能将 target-available 的 residual 增益包装成新通用
检测器。35 个 D³QE/Data Provenance/UnivFD 分数全部独立复算通过。

## 5. 最终科研判断

1. **原始 LQ/LQc 的直接独立验证失败。** 这回答了新指南中最关键的问题：L 不能
   补救 Q-only 的外部失效，metadata 仍无帮助。
2. **覆盖收益是真实但高度特异的。** RAR 加入同家族参考约 +0.475 AUROC，说明
   `η_b≈0` 时条件残差可能有效；跨家族时模型失配会掩盖目标偏移。
3. **目标参考可用时已有更强方法。** Data Provenance Combined 达到 0.99935，
   D³QE known-family 为 0.90206；严格未知家族 UnivFD 为 0.83275，仍高于 Raw R
   和 residual。当前 residual 没有性能或监督信息上的综合优势。
4. **大校准达到预期作用。** 3000 张 calibration 的 FPR 点估计接近 5%，Wilson
   单侧上界多在 6% 左右；但这只降低阈值方差，不解决条件关系偏移。
5. **ICML 定位。** 目前不应以 Raw Cycle Residual 作为通用新检测算法投稿。更可信
   的研究是条件偏移 `δ`、参考失配 `η_b` 和 tokenizer 覆盖的系统评测与失效机制。
   若坚持方法论文，需要先提出并预注册一个能估计或控制 `η_b` 的新统计方法，再在
   多个独立家族上超过 Raw R、UnivFD 和 target-specific provenance；本轮不启动
   事后融合调权或新网络堆叠。

复现入口：

- `analysis/cycle_arf_val_protocol.py` + `_audit.py`
- `analysis/cycle_arf_val_baselines.py`
- `analysis/cycle_arf_val_univfd.py`
- `analysis/cycle_arf_val_all_baselines_audit.py`
- `analysis/cycle_rar_bank_coverage.py` + `_audit.py`

全部主实验、覆盖实验、baseline 和 133 项单元测试均通过验证。
