# 被淘汰候选

本文件按 scientific kill-chain 记录每个候选遇到的第一个致命原因。评分不覆盖致命淘汰条件。

| ID | 候选 | 首个致命原因 |
|---|---|---|
| C03 | Corrected Six-Group Dense DWT-DFM | 硬预算失败：代码解析下限约 22.52M，超过 S1 的 20.57M 参数上限；关闭 `.item()` 监控不能减少参数。 |
| C04 | Parallel Frequency-Selection Mamba Branch | 文献重复：FMSR 已在同一 RSISR 场景组合 Frequency Selection、VSSM、Hybrid Gate 和多级融合。 |
| C05 | Deformable Sparse Frequency Sampler | 依赖不可用：需要额外可变形采样 CUDA 扩展，违反标准算子部署约束，当前 Windows 环境也不能直接验证。 |
| C06 | Width-Reduced MambaIRv2-Light Substitution | 基线重复：仓库已有 `MambaIRv2Light` 和 x4 配置，直接缩宽不是项目创新，且仍依赖 Mamba 算子。 |
| C07 | SAFMN Plus Wavelet Texture Gate | 机制重复：只是把公开 SAFMN 与项目现有 DWT 三门控串联，没有新的数据流或交互假设。 |
| C08 | Global Cross-Scale Transformer SR | 硬约束失败：`(HW)^2` 全局注意力违反 S2 禁止 quadratic global attention 的部署要求。 |
| C09 | GAN Texture Hallucination Head | 协议冲突：需要 perceptual/GAN loss，违反正式结构比较固定 `L1-only`。 |
| C10 | Trainable Frequency Loss Revival | 协议冲突：启用 `freq_opt` 会同时改变训练配方与结构变量，不符合 `L1-only` 结构比较。 |
| C11 | Bicubic Residual Reparameterization Only | 基线重复：该重建方式已存在于当前 `MambaIR.forward`，只能作为 matched reconstruction control。 |
| C12 | Rep-Mamba Reparameterized Scan Replacement | 证据与许可缺失：未核验论文 URL/DOI 与 LICENSE，不能用于创新性证明或安全复制。 |

保留候选只有 `C01` 和 `C02`。它们仍是待实验否证的假设，不代表已经取得性能增益。
