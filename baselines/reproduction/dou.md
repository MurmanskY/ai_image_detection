# DoU 复现说明

- 论文：He et al., *Diversity over Uniformity: Rethinking Representation in Generated Image Detection*, CVPR 2026。
- 官方代码：`https://github.com/Yanmou-Hui/DoU`，当前克隆提交 `54cd659eb5ab70f8f6cf4dad27d6afd414c1379a`。
- 官方权重：Hugging Face `Yanmou/DoU/best.pth`，本地 `pretrained/DoU/best.pth`。
- 权重 SHA256：`8c72da178616ed0405d027fd6375ff88e78cb66047667cf17000a5b5b6a6f6c1`，与发布记录一致。
- 官方权重来源记录的源仓库提交为 `230856fabd137e00580d5457b3b1ce7b664bcf99`；HF 权重是仅含 `model` 的 inference-only 重打包。
- OpenAI CLIP 固定提交依赖的安装命令：`pip install --no-build-isolation git+https://github.com/openai/CLIP.git@a1d071733d7111c9c014f024669f959182114e33`。
- 统一 `eval.py` 的 4 图 CPU smoke 已通过，checkpoint 无 missing/unexpected keys；结果为流程验证，不作为性能结论。

## 实现保真度

直接调用官方 `DoUNet`：冻结 OpenAI CLIP ViT-L/14，多阶段 CLS hooks、逐层
mu/logvar 与随机重参数化、可学习 alpha 聚合、class-specific prompts 和文本余弦分类。
Checkpoint 加载后强制要求无 missing/unexpected keys。预处理使用官方小图平铺、
224 CenterCrop 和 CLIP normalization，不改成语义主干的 Resize 预处理。

仅将 CLIP 下载目录改为可用 `CLIP_CACHE_DIR=pretrained/clip` 指定，不影响模型计算。

## 协议限制

官方当前只公开评估代码，没有训练脚本。因此本项目首先运行官方发布权重的
transfer/zero-shot 复现，不声称在 ARForensics 或 QS-ACDD 训练集上重新训练 DoU。
官方训练来源为 GenImage SD v1.4，因此 DoU 与本项目按非目标 AR fake 训练的 QS
存在训练数据与目标监督差异；所有对比必须保留该说明。

官方模型在 eval 中仍进行 VAE 随机采样。统一 smoke/eval 使用配置 seed；严格对比将保存
多 seed 逐图分数、AUROC/AP、TPR@0.1%/1%/5%FPR、独立校准 FPR 和成本，而非只报告 ACC。


## 多协议结果与验证

直接前向与缓存评分的最大误差为 0。主/三家族/七家族 AUROC 分别为
0.99988/0.99954/0.99991；JPEG95/85/75/50 为 0.93393/0.89896/0.78743/0.68275。
ImageNetV2 原校准 AUROC=0.99917，但 FPR=43.67%–50.33%；V2 内校准 AUROC=0.99932，
FPR=1.33%–7.33%。因此原始高分存在格式混杂和阈值来源偏移，不作 universal 宣称。

`analysis/dou_same_protocol_audit.py` 已通过 110 组指标、70 组 QS 配对比较、17150 张
缓存图像身份和全部汇总复算。实现过程中的异常缓存均已隔离或重建，最终缓存使用独立
NPZ 分片、原子写入、回读校验和规范化路径身份审计。
