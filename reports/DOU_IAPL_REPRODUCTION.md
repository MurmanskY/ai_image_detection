# DoU 与 IAPL 官方复现及 QS 同协议对比

## 1. 实现来源与保真范围

### DoU

- 论文：He et al., *Diversity over Uniformity*, CVPR 2026。
- 官方代码：`https://github.com/Yanmou-Hui/DoU`，克隆提交 `54cd659`。
- 官方 SD1.4 权重：`pretrained/DoU/best.pth`，SHA256 与 Hugging Face 发布记录一致。
- 直接调用官方多层 CLIP CLS、逐层 CIB/随机重参数化、alpha 聚合和 class-specific prompts。
- 官方当前仅公开评估代码，因此本项目是官方权重 transfer 复现，不是本地重新训练。

### IAPL

- 论文：Li et al., *Towards Generalizable AI-Generated Image Detection via Image-Adaptive Prompt Learning*, CVPR 2026。
- 官方代码：`https://github.com/liyih/IAPL`，提交 `a173e77`。
- 官方 SD1.4 权重：ModelScope `checkpoint_best_acc_sd14.pth`，SHA256 与发布记录一致。
- 保留 32 views、6 个高置信视图、2 步 TTA、AdamW lr=0.005 和最优输入选择。
- 每图恢复初始 prompt 并重置优化器；公共 evaluator 外层 `no_grad` 不影响内部 TTA 梯度。

两种方法均使用 SD1.4 训练来源，与 QS 的非目标 AR fake 训练来源不同。以下比较是同图像、
同校准和同指标的比较，不是等训练预算或等监督信息比较。

## 2. 验证与协议

- DoU 直接前向与确定性 mu/logvar 缓存评分最大误差为 **0**。
- DoU 保留 5 个 VAE 采样 seeds；IAPL 使用 3 个 views/TTA seeds。
- DoU 使用与 QS 相同的全量协议；IAPL 使用固定随机种子的均匀子集，QS/DoU 在相同子集上重新计算。
- IAPL 子样本大小：主协议 300/200/200，三家族 150/150/100，七家族 100/100/50，
  codec 200/200/100，V2 原校准 300/150/150，V2 内校准 75/75/150（calibration/real test/fake test）。
- 早期顺序取样子集因类别排序偏差仅作为隔离探索输出，不进入本报告。
- 全部报告 AUROC、独立 conformal 校准 FPR、TPR@0.1%/1%/5%FPR 和 ACC@0.5。

## 3. 未压缩未知生成器结果

| 协议 | QS | DoU | IAPL（随机子集） |
|---|---:|---:|---:|
| 主 LlamaGen | 0.85015 | **0.99988** | 0.99947 |
| 三家族 Macro | 0.91134 | **0.99954** | 0.99796 |
| 七家族 Macro | 0.79161 | **0.99991** | 0.99888 |

IAPL 相对同子集 QS 的主协议配对增益为 +0.14494；三家族和七家族分别约 +0.07724
和 +0.20503。DoU 相对 QS 的对应全量配对增益为 +0.14969、+0.08816 和 +0.20840。

DoU 与 IAPL 在同一随机子集直接配对时，主协议 IAPL−DoU 仅为 −0.00030，三家族宏平均
−0.00189，七家族宏平均 −0.00102；均无稳定负向 CI 种子，未压缩差异很小。

**不能将近满分直接解释为通用 AR 机制学习。** ARF 原始 real 为 JPEG、fake 为 PNG，
格式与采集条件高度混杂；codec 实验进一步说明这种高分不能完整外推。

## 4. 跨 JPEG codec

DoU 使用 codec 内独立校准；IAPL 和 QS 在相同随机子集上重新计算。

| Codec | QS | DoU | IAPL | IAPL−DoU（负向 CI seeds） |
|---|---:|---:|---:|---:|
| 未压缩 | 0.74538 | **1.00000** | 0.99790 | −0.00210（1/3） |
| JPEG95 | 0.72132 | **0.93393** | 0.71339 | −0.21174（3/3） |
| JPEG85 | 0.75448 | **0.89896** | 0.59903 | −0.29367（3/3） |
| JPEG75 | 0.72236 | **0.78743** | 0.59124 | −0.20584（3/3） |
| JPEG50 | **0.68927** | 0.68275 | 0.58504 | −0.09598（2/3） |

结论：

1. DoU 在未压缩和中等压缩下显著优于 IAPL；IAPL 的 TTA 不能修复排序信号损失。
2. JPEG50 下 QS 略高于 DoU，且明显高于 IAPL，方法排名会随扰动改变。
3. IAPL 相对 QS 在 JPEG95 上差异不稳定，但在 JPEG85/75/50 上均明显更差。
4. 因而论文或主表不能只报告未压缩近满分，必须同时给出 codec 和格式控制结果。

## 5. ImageNetV2 真实来源迁移

| 方法 | 原校准 AUROC | 原校准 FPR | V2 内校准 AUROC | V2 内校准 FPR |
|---|---:|---:|---:|---:|
| QS | 0.82035 | 5.67%–7.33% | 0.82434 | 3.33%–6.67% |
| DoU | **0.99917** | **43.67%–50.33%** | **0.99932** | 1.33%–7.33% |
| IAPL | 0.99010 | 18.00%–19.33% | 0.99459 | 2.67%–9.33% |

DoU/IAPL 的 AUROC 很高，但原校准阈值在 V2 上明显失效。QS 的 AUROC 较低，却有更小的
原校准 FPR。该结果支持将 QS 定位为风险控制与校准稳定，而非绝对 AUROC SOTA。
V2 内再校准对三种方法均有必要；IAPL 子样本较小，FPR 区间仍需扩大样本复证。

## 6. 推理成本

- DoU 确定性多层特征缓存：17150 张图像共约 186.89 秒，约 **0.0109 秒/图**；
  不包括数据准备和很轻量的多 seed 聚合评分。
- IAPL 官方 32-view TTA：27150 张图像共约 6872.91 秒，约 **0.2531 秒/图**。
- QS 的三参考模型 bank 估算约 0.509 秒/图，另需 CLIP；轻量 VAR-d20 bank 可显著降低成本。

DoU 的官方实现在本硬件上具有明显推理优势；IAPL 的逐图 TTA 成本不能与一次 CLIP 前向等同。

## 7. 独立审计

- DoU：110 组指标、70 组 QS 配对比较、23 个数据集 17150 张图像、115 个分数数组；
  AUROC 复算误差为 0。
- IAPL：132 个 IAPL/QS 同子集指标、66 个配对比较，规范化原始路径和逐图分数身份通过；
  AUROC 复算误差为 0。
- DoU–IAPL：66 个相同随机子集配对区间，最大差值复算误差为 0。
- 项目测试：**152 passed, 1 warning**。

实现入口：`baselines/dou.py`、`baselines/iapl.py`、`analysis/dou_official.py`、
`analysis/dou_same_protocol.py`、`analysis/iapl_same_protocol.py`、`analysis/dou_iapl_paired.py`。
