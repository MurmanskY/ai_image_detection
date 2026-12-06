# IAPL 复现说明

- 论文：Li et al., *Towards Generalizable AI-Generated Image Detection via Image-Adaptive Prompt Learning*, CVPR 2026。
- 官方代码：`https://github.com/liyih/IAPL`，当前提交 `a173e77`。
- 官方权重：ModelScope `yihengli/IAPL_pretrain/checkpoint_best_acc_sd14.pth`，SHA256 为 `4f86a1e3e93bfa8c0cf1099413f872dccd34b6ec3f26dec2162bcf2430552018`。
- 官方 checkpoint 严格加载通过；两图 CPU 端到端 TTA smoke 通过，仅作流程验证。
- 使用与 DoU 相同的 SD v1.4 训练来源，不将发布权重误称为本地 AR 训练。

## 官方设置

CLIP ViT-L/14；6 个 MLP adapter 层（3/7/11/15/19/23）；prompt depth=9、每层 2 tokens；
DCT 条件信息学习器；32 views、选择 6 个高置信视图、2 步 TTA、AdamW lr=0.005；
最优输入选择；输出为 generated probability。图像预处理使用官方 GenImage 小图平铺、
随机局部 view 和 CLIP normalization。

`baselines/iapl.py` 直接加载官方 `CLIPModel`，仅将官方占位的 CLIP 路径改为使用已有
`args.clip_path`。批量接口为 `[B,32,3,224,224]`，内部逐图执行 TTA，且每图恢复初始
prompt 并新建空优化器，避免样本间状态泄漏。公共 evaluator 外层 `no_grad` 不影响内部
显式 `enable_grad` 的 TTA。

## 评估要求

除官方 ACC/AP 外，保存逐图概率并计算 AUROC、TPR@0.1%/1%/5%FPR、独立校准 FPR 和
跨 codec/真实来源性能。IAPL 的 TTA 涉及测试图自身无监督优化，推理成本与 DoU/QS
不可只按一次 CLIP 前向比较；报告中单独记录耗时。


## 多协议结果与审计

正式结果使用固定随机种子的均匀子集，并在相同子集上重算 QS/DoU；早期顺序取样子集
仅作为隔离探索，不进入报告。主/三家族/七家族 AUROC 为 0.99947/0.99796/0.99888。
JPEG95/85/75/50 为 0.71339/0.59903/0.59124/0.58504，TTA 未能恢复压缩造成的损失。

V2 原校准 AUROC=0.99010、FPR=18.00%–19.33%；V2 内校准 AUROC=0.99459、
FPR=2.67%–9.33%。实际官方 TTA 成本约 0.2531 秒/图。

IAPL/QS 共 132 个指标、66 个配对比较通过；DoU–IAPL 同子集另有 66 个配对区间通过。
规范化原始路径、逐图分数和全部汇总均独立复算，误差为 0。
