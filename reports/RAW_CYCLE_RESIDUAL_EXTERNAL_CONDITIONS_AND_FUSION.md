# Raw Cycle Residual：外部条件消融与融合可行性分析

基于 `cf726df` 和 `Raw_Cycle_Residual_cf726df_ICML_optimization_guide.md`。
本轮目标是回答：在 P3 独立外部数据上，L 是否能补救 Q-only 的未知家族失效，
以及是否有依据继续与主流检测方法融合。

## 1. 结论先行

1. **严格未知家族下没有通过预注册标准。** Raw R 的 macro AUROC 为 0.61902；
   Residual-Lp/Q/LpQ/LpQc 分别为 0.61851/0.59677/0.60325/0.60213。
2. Lp 与 Raw R 的 AUROC 差异接近零且区间跨零，但低 FPR 更弱；LpQ、LpQc 相对
   Raw R 都是 5/5 seeds 负向逐图 CI，GO=false。
3. LpQ 相对 Q-only 提升 +0.00651，5/5 seeds 为正，说明 L 有局部补偿，但不足以
   修复外部失效。LpQc 相对 LpQ 又下降 −0.00112，5/5 seeds 为负，metadata 无外部价值。
4. 完整 bank 的 0.852–0.855 仍由目标 RAR 参考模型驱动，不能称为未知家族泛化。
5. **当前没有依据启动事后融合调权或新网络实验。** 与 PRADA/D³QE/Data Provenance
   融合大多复用相同 L/Q/R 信息；与 UnivFD 融合可能提高总分，但不能证明残差贡献，
   且此前 Full+residual 已失败。应把本轮作为停止盲目融合的证据。
6. 本轮使用统一伪条件，属于适配实验；原始真实类别条件 L/LQ/LQc 的直接外部验证
   仍需带可信标签的新数据。不能用本轮结果宣称原始 oracle-condition 方法已被完全否定。

## 2. 为什么不是直接 L/LQ/LQc？

P3 external real 来自 ImageNet test，本地没有可信类别条件。公开标签镜像未通过
图像内容一致性核查，直接使用会引入错误条件。因此本轮没有使用 fake 文件名标签，
也没有给 real/fake 使用不同标签来源。

适配方案使用同一个冻结的 torchvision ResNet-50 IMAGENET1K_V2，为原 DARG real
reference/selection 和所有 external real/fake 统一生成类别伪条件。记该 likelihood
为 `Lp`，相应模型为：

\[
E_{Lp}=R-\hat R(L_p),\quad
E_{LpQ}=R-\hat R(L_p,Q),\quad
E_{LpQc}=R-\hat R(L_p,Q,c).
\]

均值模型仍为 Ridge=1，真实 selection 全局 MAD，尺度均值后固定 bank Max。
这不是 oracle L 的等价替代，并额外引入了分类器知识。

伪条件诊断：

- 原 reference 与 ImageFolder 真值的 top-1 一致率：81.2%；
- 与 LlamaGen/RAR/VAR fake 文件名类别的一致率：94.33%/96.67%/96.67%；
- fake 文件名类别只用于诊断，未参与条件赋值、拟合或模型选择。

## 3. 严格实验协议

实现：`analysis/dart_cycle_external_conditions.py`。

- 5 seeds；
- 原 DARG real reference/selection，Q/R 与原 P3 完全相同；
- external real=1000，互斥 500 calibration/500 test；
- LlamaGen/RAR/VAR fake 各 300；
- 严格排除目标参考家族为主协议，完整 bank 只作 coverage 对照；
- Raw R、Residual-Q、Residual-Lp、Residual-LpQ、Residual-LpQc 同图配对；
- 固定 Max，不根据 test 选择方法或聚合；
- 逐图 paired bootstrap 2000 次，FPR 单侧 95% Wilson 上界；
- Raw/Q 对原 P3 的逐图复制误差为 0。

预注册 GO：候选相对 Raw R 平均 AUROC>0、至少 4/5 seeds CI 为正、TPR@5%
非劣 0.005、最大 FPR≤10%。主候选为 LpQ。

## 4. 严格排除目标参考家族的结果

| 方法 | Macro AUROC | TPR@0.1%/1%/5%FPR | 最大 FPR |
|---|---:|---:|---:|
| Raw R | **0.61902 ± 0.00688** | **0.0038 / 0.0333 / 0.1289** | 5.6% |
| Residual-Lp | 0.61851 ± 0.00852 | 0.0036 / 0.0291 / 0.1171 | 5.0% |
| Residual-Q | 0.59677 ± 0.00899 | 0.0040 / 0.0284 / 0.1107 | 5.2% |
| Residual-LpQ | 0.60325 ± 0.00976 | 0.0036 / 0.0291 / 0.1191 | 5.0% |
| Residual-LpQc | 0.60213 ± 0.01012 | 0.0036 / 0.0291 / 0.1184 | 5.0% |

逐家族：

| 家族 | Raw R | Lp | Q | LpQ | LpQc |
|---|---:|---:|---:|---:|---:|
| LlamaGen | **0.76257** | 0.75668 | 0.73195 | 0.73533 | 0.73391 |
| RAR | 0.46887 | **0.47533** | 0.44557 | 0.45091 | 0.44897 |
| VAR | **0.62562** | 0.62351 | 0.61278 | 0.62351 | 0.62351 |

配对结论：

- Lp−Raw R = −0.00051；0/5 seeds 严格为正、0/5 严格为负，AUROC 基本无差异，
  但 TPR@1%/5% 均下降。
- LpQ−Raw R = −0.01577，5/5 seeds 负向 CI。
- LpQc−Raw R = −0.01689，5/5 seeds 负向 CI。
- LpQ−Q = +0.00651，5/5 seeds 正向 CI。
- LpQc−LpQ = −0.00112，5/5 seeds 负向 CI。

真实 selection 平均 R²：Q 0.04245、Lp −0.01155、LpQ 0.05039、LpQc 0.05546。
条件解释力仍弱，R²增加也没有转化为外部检测增益。

## 5. 完整参考 bank：有增益但不是未知家族泛化

| 方法 | Macro AUROC | TPR@1%/5%FPR |
|---|---:|---:|
| Raw R | 0.73747 ± 0.02239 | 0.0413 / 0.2229 |
| Residual-Q | 0.85216 ± 0.00580 | 0.0738 / 0.3133 |
| Residual-Lp | **0.85472 ± 0.00453** | **0.1009** / 0.3264 |
| Residual-LpQ | 0.85282 ± 0.00777 | 0.1004 / **0.3360** |
| Residual-LpQc | 0.85277 ± 0.00843 | 0.1007 / 0.3351 |

Lp/LpQ/LpQc 相对 Raw R 都有约 +0.115 至 +0.117 的宏平均增益，5/5 seeds 为正。
但 Lp 的逐家族结果为 LlamaGen 0.76253→0.75604、RAR 0.54027→0.93418、VAR
0.90961→0.87395：只有 RAR 大幅获益。完整 bank 结论仍然是**参考覆盖依赖**。

## 6. 与主流方法融合的可行性判断

### 6.1 PRADA：当前缺少独立增量依据

PRADA 主要使用 token likelihood，而 Lp 单独没有超过 Raw R，LpQ 也仍低于 Raw R。
将 PRADA 与 LpQ 融合很可能复用高度相关的 L 信息，不能直接解决参考覆盖失效。
只有在相同外部数据上证明二者逐图错误互补、且融合在独立 selection 上固定权重后
仍改善严格未知家族低 FPR，才值得实验。

### 6.2 D³QE / Data Provenance：容易成为已有 Q/R 的再组合

D³QE、Data Provenance 与 Q/R 证据联系直接。把它们与 Q-conditioned residual 拼接，
创新上容易被认为是已有量化/decoder 特征的再组合。本轮 LpQ 已说明增加相关条件
并未解决外部问题，因此不建议为追求正结果继续堆叠。

### 6.3 UnivFD：可能提高总分，但贡献归因困难

UnivFD 提供独立语义表示，理论上最适合做互补性检验。但若融合提升主要来自 UnivFD，
不能据此宣称 residual 创新。必须预注册 UnivFD、UnivFD+residual、Raw R 和 residual
的同 seed 配对，并要求 residual 增量在未知家族和低 FPR 同时成立。此前
Full+residual 在 ARF 上已 GO=false，本轮又没有未知家族正增量，因此当前不启动。

### 6.4 简单 score-level 加权：不应事后救援

Raw R 与 residual 的凸组合总能通过把 residual 权重设为 0 回到 Raw R。若在 test 上
调权，只会掩盖负面结果。若独立 selection 学到接近 0 的权重，也只是再次证明 residual
在该域无效，不构成新方法贡献。

## 7. 后续真正值得优化的方向

当前比“与主流方法融合”更有依据的是：

1. **参考覆盖机制研究**：按同家族、同范式、不同 tokenizer、leave-two-family-out
   分解 residual 增益，解释 RAR 为什么特异。
2. **真实条件关系的可迁移性**：研究 reference 变化时条件系数、残差方向和 R²
   是否稳定，而不是增加条件变量。
3. **严格独立 LQ/LQc 复证**：换用带真实类别条件或文本条件的独立数据，避免伪条件
   适配偏差。
4. **低 FPR**：扩大真实 calibration；当前 500 张不能支持强 0.1% FPR 结论。
5. 若未来做 UnivFD 融合，先进行独立互补性 P0，未达到预注册增量即停止，不扩展网络。

## 8. ICML 定位

本轮强化了“参考模型覆盖决定残差适用边界”这一系统发现，但没有支持更强的通用
检测器主张。当前最可信的论文方向仍是条件残差的统计机制、覆盖依赖和跨域失效研究。
若坚持方法论文，必须先在新的独立数据上证明原始 LQ/LQc 或一个预注册新方法在严格
未知家族下稳定超过 Raw R 和强 baseline，而不是通过完整 bank 或 test 调权获得高分。

## 9. 审计与复现

- 150 个外部方法分数、150 组互斥 calibration/test、75 个家族排除条目全部复算通过；
- Raw/Q 对原 P3 最大复制误差为 0；
- 审计：`analysis/dart_cycle_external_conditions_audit.py`；
- 结果：`outputs/dart_cycle_external_conditions/external_conditions.json`；
- 本报告：`reports/RAW_CYCLE_RESIDUAL_EXTERNAL_CONDITIONS_AND_FUSION.md`。
