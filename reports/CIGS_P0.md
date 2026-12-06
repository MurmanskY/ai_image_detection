# CIGS P0：前缀条件信息增益曲率

## 动机与定义

PRADA 汇总整段序列的条件/无条件似然差，可能丢失不同生成阶段的信息。CIGS（Causal Information Gain Spectrum）改为研究该差值沿 AR 前缀和尺度的变化形状。这里的“causal”指自回归条件链，不代表已识别因果效应。

对参考模型 \(m\) 和尺度 \(s\)，定义平均条件信息增益：

\[
g_{m,s}(x)=\frac{1}{|T_s|}\sum_{t\in T_s}
[\log p_m(z_t\mid z_{<t},c)-\log p_m(z_t\mid z_{<t})].
\]

以累计 token 比例确定尺度中心 \(u_s\)，拟合 \(g_m(u)\approx a_mu^2+b_mu+c_m\)，二次系数 \(a_m\) 即曲率。P0 分别评估斜率、晚减早差值和曲率；P2 使用参考 bank 的最大曲率作为 fake 分数。

## 协议

- 固定 64 real + 64 fake，目标 LlamaGen，严格排除 LlamaGen 参考模型。
- 使用已有同图、真实类别条件的 VAR-d20、VAR-d30、RAR-L 似然缓存，不重新训练。
- 与同图原始 PRADA 比较；指标为 AUROC，越大越像 fake。
- 输出：`outputs/causal_information_gain_p0/causal_information_gain_p0.json`。

## 结果

| 参考模型 | 晚减早 | 斜率 | 曲率 | PRADA |
|---|---:|---:|---:|---:|
| VAR-d20 | 0.31787 | 0.31714 | **0.67480** | 0.44019 |
| VAR-d30 | 0.35620 | 0.36206 | **0.66528** | 0.43579 |
| RAR-L | 0.50000 | 0.56421 | 0.56421 | 0.56812 |

## 判断

曲率在两个 VAR 参考模型上明显高于 PRADA，但 RAR-L 没有增益；简单斜率和晚减早并不成立。因此只保留曲率进入独立子集 P1，不把 P0 视为方法成立证据，也不在 P0 上继续挑选更多统计量。
