# DAC：Discrete Attractor Certificate

## Motivation

已有连续重建误差回答“图像能否被重建”，PRADA 回答“token 序列是否像参考模型样本”。DAC 问一个不同的离散问题：**图像是否位于 VQ 解码—编码映射的吸引子上？**

AR 图像通常由离散 token 经解码器产生，因此理想情况下是 \(x=D(z)\)。真实图像不位于该生成分支上。对参考 tokenizer 定义 \(T=E\circ D\) 和归一化 Hamming 残差

\[
\Delta_m(x)=\frac1L\sum_{i=1}^L\mathbf1\{E(x)_i\ne E(D(E(x)))_i\},\qquad S_{\rm DAC}=-\Delta_m(x).
\]

多参考 bank 使用 \(\max_m S_{\rm DAC,m}\)，即最像离散不动点的分数。它不运行 AR Transformer，也不使用类别条件或文本条件。

## 理论依据与适用边界

**不动点命题。** 若 \(x=D(z)\) 且重编码精确，即 \(E(D(z))=z\)，则 \(\Delta(x)=0\)；任何 token 翻转都给出图像不在该精确不动点上的离散证书。

**量化 margin 稳定性。** 对最近邻 codebook 编码器，若 token \(i\) 的最近/次近 codebook 距离差为 \(2m_i\)，且解码—重编码前 latent 扰动满足 \(\|\delta h_i\|<m_i\)，则该 token 的离散索引不变。因而 DAC 对小连续扰动具有分段常数稳定性，而连续 MSE 会始终变化。

**跨家族假设。** 不同 AR 生成器虽使用不同 tokenizer，但其图像都可能接近某些 VQ 解码器的低维生成分支，真实图像则落在分支外。该“共享吸引域”只是可证伪假设，不是理论保证；tokenizer 差异、后处理和真实图像自身位于 VQ 流形上都会削弱信号。

## 与已有方法的本质区别

- D³QE/量化误差：连续 latent 距离，不测量离散索引翻转。
- Raw Cycle Residual/Data Provenance：连续像素或编码重建误差，不是不动点证书。
- PRADA/CIGS/SPIT：使用 AR 条件分布或似然；DAC 不运行 AR 模型。

文献初查未发现直接把 decode–reencode 的 token Hamming 不动点残差用于 AR 图像检测的明确方法，但这不等于完成系统查新，投稿前必须继续核对 VQ cycle consistency、compression forensics 和 generated-image detection 文献。

## P0 预注册

严格排除 LlamaGen，64 real + 64 fake，参考 VAR-d20、VAR-d30、RAR-L。
GO：bank AUROC≥0.75；相对 PRADA 增益≥0.05、相对连续重建误差增益≥0.02，且两个逐图 paired 95% CI 下界均为正。未通过则停止，不翻转分数、不挑选尺度或事后融合。
