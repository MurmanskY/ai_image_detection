# MGI: 生成图像鉴别实验框架

面向**自回归 (Autoregressive, AR) 生成图像鉴别**的统一 Benchmark 框架。
支持多种数据集与多种鉴别方法的统一训练/评估，目标是让任何研究者都能依据
仓库中的配置、数据清单和逐样本预测，独立重算并核验报告的实验结果。

冻结的实验结果总表见 **`reports/RESULTS.md`**；完整实验报告（实验设计、
方法差异、结果细节与可信度分层）见 **`docs/experiments.md`**；
自有方法 **DCA-Fuse**（双通道亲和力融合检测）的设计、动机、
实验与分析见 **`docs/method_dca_fuse.md`**；
各方法复现细节与协议偏差见 `baselines/reproduction/`；
数据审计报告见 `reports/dataset_audit/`。

## 目录结构

```
MGI/
├── train.py / eval.py        # 训练 / 评估入口 (eval 支持 --n_boot 输出 bootstrap CI)
├── configs/                  # 实验配置 (yaml)，一个文件对应一组实验
├── datasets/                 # 数据集层 (注册式)
│   ├── arforensics.py        # ARForensics (D³QE, ICCV 2025)，支持按 generator 过滤
│   ├── genimage.py           # GenImage (NeurIPS 2023)
│   ├── folder_dataset.py     # 通用 real/fake 文件夹数据集
│   ├── manifest.py           # 统一数据清单构建 (sha256/phash/generator 元数据)
│   └── audit.py              # 数据审计 CLI (跨 split 重复/标签/generator 校验)
├── models/                   # 骨干网络 (resnet/clip) 与分类头
├── baselines/                # baseline 方法 (注册式)
│   ├── registry.yaml         # 各方法论文/代码/实现状态/score 契约登记
│   ├── reproduction/         # 每方法一份复现说明 (协议、偏差、结果)
│   └── *.py                  # 方法实现
├── ours/                     # 我们的方法 (当前继承 CNNDetection 作为起点)
├── analysis/
│   └── token_stats.py        # VQ token 统计 v2 (2D transition/效应量/JS 散度/CI)
├── engine/                   # Trainer / evaluator / metrics
│                             # (Acc, F1, balanced Acc, AP, AUC, TPR@0.1/1/5%FPR,
│                             #  bootstrap 95% CI, Youden's J 阈值校准)
├── tests/                    # score 契约/指标/manifest/审计/bootstrap 单元测试
├── reports/
│   ├── RESULTS.md            # 冻结结果总表 (RUNNING 与 FROZEN 分开标注)
│   ├── dataset_audit/        # 数据审计报告
│   └── runs/<run_id>/        # 每次实验归档 (config/metrics/predictions.csv.gz/
│                             #  manifest.json/environment.json)
├── environment/              # system.json + pip_freeze.txt (环境锁定)
├── scripts/                  # 数据组织、manifest、归档、汇总脚本
├── third_party/              # 官方代码: D3QE / PRADA / DataProvenanceIAR
└── data/                     # 数据目录 (gitignore)
```

## 快速开始

```bash
pip install -r requirements.txt

# 训练 (以 ARForensics + CNNDetection 为例)
python train.py --config configs/cnn_detection_arforensics.yaml

# 评估 (输出 overall + per-generator 指标, 保存 results_<split>.json
#  与逐样本 predictions csv; --n_boot 1000 追加 bootstrap 95% CI)
python eval.py --config configs/cnn_detection_arforensics.yaml \
    --checkpoint outputs/cnn_detection_arforensics/best.pth --split test --n_boot 1000

# 运行单元测试
python -m pytest tests/ -q

# 生成数据清单并审计
python -m datasets.manifest --root data/ARForensics --dataset arforensics \
    --out data/manifests/arforensics.csv --with-hash
python -m datasets.audit --manifest data/manifests/arforensics.csv \
    --root data/ARForensics --check-split-overlap --check-exact-duplicates \
    --check-near-duplicates --check-labels --check-generator-metadata \
    --report reports/dataset_audit/arforensics.json

# 归档一次完成的实验
python scripts/archive_run.py --run_id <run_id> --config <cfg> \
    --results <results.json> --predictions <pred.csv> --method <m> --split <s>
```

## 如何扩展

**新增数据集**：在 `datasets/` 中新建文件，实现返回
`{"img", "label", "path", "generator"}` 的 Dataset，并用
`@DATASETS.register("名字")` 注册一个 build 函数，然后在配置的 `dataset.name` 中使用。

**新增方法**：在 `baselines/` 中新建文件，继承 `BaseMethod`，实现
`get_transform(train)` 与 `build_model()`，用 `@METHODS.register("名字")` 注册即可，
并在 `baselines/registry.yaml` 登记 score 契约与实现状态。

## 复现的 baseline（依据《调研自回归生成图像鉴别》）

| 方法 | 出处 | 状态 | 说明 |
|---|---|---|---|
| CNNDetection (ResNet-50) | CVPR 2020 | reimplemented | test acc 0.699 / AUC 0.819 |
| FreqSpec (log 幅度谱) | ICML 2020 | reimplemented | test acc 0.660 / AUC 0.786 |
| NPR (邻域像素关系) | CVPR 2024 | inspired 简化版 | test acc 0.748 / AUC 0.860 |
| UnivFD (CLIP ViT-L/14 + 线性头) | CVPR 2023 | reimplemented (架构忠实, 协议适配) | test acc 0.802 / AUC 0.913 |
| LGrad (梯度特征) | CVPR 2023 | reimplemented, GAN 迁移测试 | test acc 0.713 / AUC 0.834 |
| DIRE (DDIM 重建误差) | ICCV 2023 | reimplemented, Diffusion 迁移测试 | val acc 0.933; test sub500 acc 0.743 |
| RIGID (DINOv2 扰动敏感性) | 2024 | reimplemented, training-free | 校准阈值 acc 0.675 / AUC 0.741 |
| ZED (SReC NLL−Entropy) | ECCV 2024 | reimplemented, zero-shot | 每类 500 采样, acc 0.564 / AUC 0.581 |
| D³QE (离散分布差异+量化误差) | ICCV 2025 | 官方代码已跑 + lite 版 | 官方 avg acc 0.754 / AP 0.827, 含鲁棒性 |
| PRADA (条件/无条件概率比) | CVPR Findings 2026 | 官方代码已跑 | T2I tiny AUROC 0.99+; C2I tiny 0.64–0.82 |
| Data Provenance (Codebook 指纹) | ICLR 2026 | 官方代码已跑 | LlamaGen/VAR 各 1000 样本 |
| DoU (多层 CLIP + CIB/AFCL) | CVPR 2026 | 官方代码与发布权重, transfer | 无损 PNG 主/七家族 AUROC 0.99954/0.99993 |
| IAPL (图像自适应 prompt + TTA) | CVPR 2026 | 官方代码与 SD1.4 权重, transfer | 无损 PNG 主/七家族 AUROC 0.99946/0.99890 |

各方法的结果均为 ARForensics test（7 生成器 × 6000 real + 6000 fake），
详细数字、per-generator 指标与协议偏差见 `reports/RESULTS.md` 与
`baselines/reproduction/*.md`。

## 实验数据

- **ARForensics** (D³QE, ICCV 2025): 首个 AR 生成图像检测基准，含 LlamaGen、VAR、
  Infinity、Janus-Pro、RAR、Switti、Open-MAGVIT2 共 7 种 AR 模型。
  **注意**: 当前 train/val 由官方 validation 重划分而来（协议名
  `ARForensics-small-val-derived-v1`，6k train + 1k val 每类），并非官方
  100k/100k 训练分卷，本仓库训练指标与 D³QE 论文数字不直接可比。
- **DARG** (PRADA, CVPR Findings 2026): 155,000 张、20 种 AR 生成器；
  官方代码与预训练评分函数位于 `third_party/PRADA`。
  协议偏差：T2I real 用 ARForensics real 替代 RAISE-1k；C2I real 为 HF ImageNet
  镜像子集（非官方逐张子集）。PRADA 全量评估计算量大，当前结果为 tiny-50 示例
  （每目录 50 张，特征缓存保留可续跑全量）。
- 数据清单：`data/manifests/`（ARForensics 98k 行、DARG t2i/c2i，含 sha256/phash）；
  审计发现 3 组跨 train/test 的 ImageNet 内容重复（3/98000，已在报告中声明）。

## 评估约定 (score contract)

- 进入公共 evaluator 的分数统一为"**越大越像 fake**"：
  训练式方法 (`score_type="logit"`) 经 sigmoid；training-free 方法
  (`score_type="anomaly"`, 如 RIGID/ZED) 直接用 raw score，不做 sigmoid。
- Acc/F1 等阈值指标：logit 方法用 0.5；anomaly 方法在**验证集**上以
  Youden's J 校准阈值后冻结（`eval.py` 自动执行），绝不在 test 上调阈值。
- 排序指标（AUROC/AP/TPR@FPR/FPR@95%TPR）一律基于连续分数（离散 ROC，不插值）；
  `--n_boot` 输出**分层 bootstrap** 95% CI（保持类别比例）。
- 每次评估同时输出 `results_<split>.json` 与 `results_<split>_predictions.csv`
  （逐样本 path/label/generator/score/prediction），任意指标可离线重算。
- `dataset.{train,val,test}_generators` 可按 generator 过滤样本，
  用于 leave-one-generator-out 协议。

## 数据完整性与格式混杂控制

- **clean manifest**：审计发现 3 组跨 train/test 的 sha256 精确重复
  （ImageNet 内容重复），已剔除并生成 `data/manifests/arforensics_clean.csv`；
  正式结果必须基于 clean manifest。
- **格式混杂**：ARForensics real 100% JPEG、fake 100% PNG。统一 JPEG95
  重编码对照（`scripts/format_bias_report.py` + `data/ARForensics_reencode`）
  显示 UnivFD AUC 0.953→0.889——约 6 个 AUC 点来自格式捷径，主表须同时
  报告原始与重编码两组结果（详见 `reports/RESULTS.md` §8.1）。

## 复现 taxonomy

每个 baseline 在 `baselines/registry.yaml` 中以四个正交字段标注：

- `code_origin`: official | reimplementation | inspired
- `architecture_fidelity`: exact | faithful | approximate
- `protocol_fidelity`: official | adapted | partial | transfer
- `verification_status`: unverified | runs | matched_reference

架构对齐 ≠ 论文复现；协议有偏差的结果一律标注 adapted/transfer。

## 当前研究结论摘要

- 通用检测器 (UnivFD/NPR) 对 LlamaGen/Janus 检测较好，但对 RAR/Open-MAGVIT2/
  Infinity 普遍失效，跨生成器泛化仍是核心难点。
- PRADA 官方代码在 DARG 上 T2I 复现成功（AUROC 0.99+），与论文一致。
- token 统计分析 (`analysis/token_stats.py` v2): 单变量 token 统计
  （entropy/gini/transition/q-error）无法跨生成器稳定区分 real/fake
  （AUC 0.37–0.63 且方向跨生成器翻转），说明 bag-of-tokens 统计受
  tokenizer affinity 影响，不能单独作为通用 AR 指纹。
- **DART / Generation-Cycle Residual**：Full DART 保留为监督式 L/Q/R 融合基线；
  Raw Cycle Residual 研究真实参考条件关系 `R−E[R|L,Q,c]`。统一 9-seed 七家族
  示例配对中，Raw Residual macro AUROC 为 **0.87684 ± 0.00479**，Full DART 为
  0.84070 ± 0.01195，平均配对增益 +0.03614，9/9 seeds 的逐图 CI 为正。
  Q 是主要条件变量；scale metadata、条件方差和非线性扩展均无稳定增益。
  该结果仍是固定示例协议，Infinity/Switti、极低 FPR、DARG 和 JPEG 下存在失效边界。
- 独立 P3 的 Q-only 验证未通过未知家族泛化：排除目标家族时 Raw R/Residual-Q
  macro AUROC 为 0.61677/0.59344，3/3 seeds 配对 CI 为负；完整 bank 的正增益
  主要由 RAR 目标参考模型驱动。当前优先研究参考覆盖与失效机制，不宣称通用检测。
- 外部统一伪条件 Lp/LpQ/LpQc 的 5-seed 适配实验也未通过未知家族 GO；Lp 只能
  局部补偿 Q，metadata 外部无益。当前不启动事后融合调权，协议限制与融合条件见
  `reports/RAW_CYCLE_RESIDUAL_EXTERNAL_CONDITIONS_AND_FUSION.md`。
- 原始真实条件 LQ/LQc 的独立 ARF validation 仍未通过：严格排除 LlamaGen 时
  Raw R/Residual-LQ 为 0.74848/0.71379；严格留出 UnivFD 为 0.83275，目标模型
  Data Provenance Combined 为 0.99935。覆盖分析表明 RAR 增益高度依赖 `rar_l`，
  不能按 bank size 推断泛化。完整协议、baseline 与理论见
  `reports/RAW_CYCLE_RESIDUAL_MECHANISM_VALIDATION.md`。
- **ACDD（语义锚定覆盖丢弃）**是当前新的候选方法：冻结 UnivFD，仅在源验证集有
  收益时学习 R/Q/Residual 修正项，并以 p=0.5 随机缺失参考模型抑制覆盖过拟合。
  严格 LlamaGen 留出下 ACDD=0.85807，语义主干=0.83094、普通融合=0.82037，
  配对增益 +0.02713，5/5 seeds CI 为正，GO=true。方法和审计见
  `reports/ACDD_METHOD_AND_VALIDATION.md`；仍需独立三家族复证。
- 三家族复测中，原 ACDD 宏平均 0.87471，低于语义 0.90147。最终
  **Calibrated-Gate ACDD** 通过真实 selection 漂移门槛在 RAR 上回退语义主干，
  宏平均提高到 **0.90759**，LlamaGen/RAR/VAR 分别为 0.82332/0.97065/0.92881。
  但仅 2/5 seeds 配对 CI 为正，严格 GO=false，暂不能宣称稳定 universal 增益。
- **QS-ACDD（分位数收缩）**进一步把门槛改为 `κ=min(1, 0.5σ_S/q_{0.95})`，输出 `S+κΔ`，
  提供 DKW 有限样本修正尾部界。主协议/三家族 AUROC 为 **0.85011/0.91134**，
  相对语义提高 +0.01917/+0.00986，均 5/5 seeds CI 为正、GO=true；实测尾部全部满足
  理论界。定理、证明与实验见 `reports/QS_ACDD_THEORY_AND_VALIDATION.md`。
- 统一未知协议下，严格适配 D³QE 的 Macro AUROC 为 0.63625、跨模型 Data
  Provenance Combined 为 0.57457，均远低于 QS-ACDD 的 0.91070；目标参考可用的
  Data Provenance 仅在 LlamaGen 上接近 1.0，RAR/VAR 明显较弱。EncLoss、分布统计和
  注意力改进均未通过增益标准，详见 `reports/UNKNOWN_FAMILY_BASELINES_AND_QS.md`。
- QS 在 ARF 七家族严格留出中相对语义提高 +0.02814（5/5 CI 为正），但普通融合
  0.81938 高于 QS 的 0.79161，不能宣称 QS 总是最优。扩大为 5000/5000 真实
  calibration/test 后，QS/语义 AUROC 为 **0.84974/0.83017**，TPR@1%FPR 为
  **0.2238/0.1862**，增益保持稳定。
- D³QE 大预算 LlamaGen 严格未知实验（2000 fake/非目标生成器、12 epochs、3 seeds）
  AUROC 为 0.66776，较低预算有所改善，但低 FPR 工作点仍不可用；预算与 QS 不同，
  不作等价比较。计算成本、敏感性和新增审计见 `reports/QS_ACDD_THEORY_AND_VALIDATION.md`。
- 同图 codec 对照中，QS 在未压缩/JPEG95/85/75/50 上均为 5/5 seeds 正向，AUROC 分别为
  0.74538/0.72132/0.75448/0.72236/0.68927，均高于对应语义主干；JPEG50 仍明显退化。
  原图校准到压缩测试不满足可交换假设，不宣称有限样本界覆盖该偏移。90 个结果及
  real/fake 路径身份均审计通过。
- 新增全阈值 FPR 风险包络：七家族 QS/普通融合平均包络宽度为 0.3583/0.5947，
  105 个包络观测全部覆盖。QS 相对语义的 TPR@1%/5%FPR 配对 CI 分别 4/5、5/5 正向，
  但 QS−普通融合 AUROC 为 −0.02777，论文定位是风险控制而非 AUROC SOTA。
- 主协议穷举 7 个参考 bank 均 5/5 CI 优于语义；单 VAR-d20 与完整 bank AUROC 为
  0.85047/0.85015，估算 AR 成本约降低 4.78 倍。ImageNetV2 外部复证中完整/轻量 QS
  的 V2 内校准 AUROC 为 0.82434/0.82419，均 5/5 CI 优于语义，支持轻量 bank 基本无损。
- 方法定义见 `docs/method_cycle_residual.md`；P0–P3 实验设计、完整负面结果、
  审计入口和 ICML 风险见 `reports/RAW_CYCLE_RESIDUAL_ICML_VALIDATION.md`。
- 新高创新信号探索中，CDLA 和 CCRS 已因无稳定增益停止；CIGS 条件似然曲率虽在
  P0/P1 局部协议优于 PRADA，但七家族 P2 宏平均 AUROC 仅 **0.58055**，低于 PRADA
  0.61461 和 QS 0.79448，预设 GO=false。已按预注册停止，不作为主方法或 ICML 性能
  宣称。完整负面结果与独立审计见 `reports/CIGS_P2_VALIDATION.md`。
- SPIT 将完整 AR 条件分布转为随机化概率积分变量，并给出匹配模型指数尾界和失配
  总变差覆盖界；但严格 LlamaGen P0 的 bank AUROC 仅 **0.41626**，低于 PRADA 的
  0.45068，GO=false。分布校准性质没有转化为未知家族可分性，已停止，不做测试后符号
  翻转或统计量筛选。见 `reports/SPIT_METHOD.md` 和 `reports/SPIT_P0.md`。
- **SAFE（split-conformal forensic e-values）**将 DoU 与 QS 转为上尾 e-value 后固定等权
  合并，在 real 可交换条件下对任意专家依赖保持 \(E[e]\le1\)。五 codec 宏平均 AUROC 为
  **0.86878**，高于 DoU 0.86061；JPEG50 为 **0.73807**，相对单专家最好最差值提高
  0.04879，P0 GO=true。七家族为 **0.99955**，相对 DoU 仅 −0.00037，P1 GO=true。
  ImageNetV2 内校准为 0.99774，但非劣区间仅 3/5 seeds，P2 GO=false。当前是稳健候选，
  不宣称 universal SOTA；理论、完整结果与公平性边界见 `reports/SAFE_EVIDENCE_VALIDATION.md`。
  严格同图下 SAFE 的五 codec 宏平均比 IAPL 高 +0.16698（3/3 CI 正向），七家族仅低
  0.00103 但非劣区间 2/3 seeds；低 FPR 略低于 DoU，详见 `reports/SAFE_IAPL_AND_LOW_FPR.md`。
  SAFE-RW 进一步只用非目标 DARG 源数据学习最差源 log-wealth 权重，但 5/5 seeds 均退化为
  DoU，codec 宏平均降至 0.86034、JPEG50 降至 0.68278，GO=false；保留等权 SAFE，不在目标
  测试集重新调权。见 `reports/SAFE_RW_VALIDATION.md`。
  大 calibration Markov 判决中，名义 α=0.05/0.10/0.20 的平均 FPR 为
  0.00008/0.00120/0.00616、TPR 为 0.0518/0.9476/0.9976；误报控制成立但固定指数在
  5% 水平过于保守，见 `reports/SAFE_MARKOV_VALIDATION.md`。
  **SAFE-α**进一步只由名义 α 和 calibration 大小最大化 p-value 拒绝域，主协议 α=0.05 的
  FPR/TPR 为 **0.00248/0.97140**，AUROC 保持 0.99962，codec/七家族 AUROC 非劣；小 calibration
  仍存在低 TPR 或阈值不可达。公式、证明和事后扩展边界见 `reports/SAFE_ALPHA_VALIDATION.md`。
  在 2000 张未使用 V2 real 上，SAFE-α AUROC=0.99740 且相对 DoU 非劣，但 α=0.05 的
  FPR/TPR=0.00160/0.60400，未达到预设 TPR≥0.90，外部 GO=false；不宣称统一 5% 工作点
  SOTA。专家分解为 DoU-only 0.8464、QS-only 0.0816、SAFE-α 0.6040，说明来源偏移与
  等权尾部稀释并存，不做测试后调权。见 `reports/SAFE_ALPHA_V2_LARGE.md`。
- 新信号 DAC（decode–reencode token 不动点残差）在严格 LlamaGen P0 的 bank AUROC 仅
  0.44519，显著低于连续重建 0.72656，GO=false；未知家族不动点假设不成立，已停止。
  见 `reports/DAC_P0.md`。
- 实际采样核 KSV 在 VAR 上约 0.63，但 RAR 无 top-k/top-p、所有图像支持违反均为 0，
  bank AUROC=0.50000；完整 GKL=0.60474，低于条件似然 0.71338，GO=false，已停止。
  见 `reports/KSV_P0.md`。
- PAD 前缀条件 PIT lag-1 相关的 bank AUROC=0.47803，未知家族不呈现更少残差相关，
  GO=false，已停止；见 `reports/PAD_P0.md`。
- CTS 条件标准化 surprise 的 bank AUROC=0.36499，显著低于条件似然 0.71338，
  GO=false，已停止；见 `reports/CTS_P0.md`。
- TIDE 跨 tokenizer 动态监督在源验证 AP 达 0.81–0.85，但严格 LlamaGen AUROC 仅
  **0.49531**，远低于 QS/DoU，GO=false，已停止。见 `reports/TIDE_P0.md`。
- SPIN 空间双向交互 AUROC=0.77380，比直接拼接高 0.04676（3/3 CI 正向），但低于 QS/DoU/SAFE，
  且语义消融增益和绝对 AUROC 未达门槛，GO=false。见 `reports/SPIN_P0.md`。
- SQA-ACDD 尝试以独立源 Brier 风险证书决定是否启用 QS，但 P0 与风险对齐 P1 均 5/5
  回退，证书半径 0.08113 远大于源收益，GO=false；保留原 QS，不扩展。见
  `reports/SQA_ACDD_P0_P1.md`。
