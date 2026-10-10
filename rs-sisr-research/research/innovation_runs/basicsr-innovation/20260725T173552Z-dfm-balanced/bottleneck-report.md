# DFM-Mamba 瓶颈报告

## 总结

当前模型的主要问题不是“频率建模完全无效”，而是收益、成本和论文叙事没有形成足够强的交换关系。AID 的报告增益只有 +0.0148 dB，六组 DFM 却增加约 2.10M 参数；同时 MambaIR 自身依赖专用扫描算子，部署和真实延迟不理想。下一阶段应从“继续叠加模块”转向“重分配固定计算预算并重构数据流”。

## B01：质量增益低于结构改动幅度

- 症状：论文报告 AID/DIOR/DOTA 的 PSNR 增益分别为 +0.0148/+0.0100/+0.0189 dB。
- 证据：论文表 1；AID 的完整 DFM 相对匹配控制仅 +0.0123 dB。
- 可能机制：DFM 对六个组均进行近似同构的高频补偿，缺少对真正困难组、通道和样本的预算选择；IDWT 候选包含原状态更新的 LL 与高频信息，调制对象仍较宽。
- 影响：PSNR、SSIM、论文创新性。
- 不确定性：缺少多种子结果；当前增益可能受 checkpoint 和训练长度影响。

## B02：三子带全通道混合导致参数效率低

- 症状：参数从 20.57M 增至 22.67M。
- 证据：`DetailFrequencyEnhance` 的 `hf_pw` 为 `3C→3C`；六组独立实例。
- 可能机制：`9C²` 参数在六组重复，且所有子带和通道都被同等赋予混合容量。
- 影响：Params、FLOPs、VRAM、训练速度。
- 置信度：高。

## B03：频率分支部署过密

- 症状：`freq_layers='all'`。
- 证据：当前 RDFM 配置第 69 行与 `MambaIR.__init__`。
- 可能机制：早期组主要建模浅层/低层特征，六组全部配置 DFM 可能产生低利用率重复计算。
- 影响：Params、latency、FLOPs。
- 不确定性：论文只有 `all` 的最终结果，缺少严格的 `last_one/last_half/all` 同协议消融日志。

## B04：监控代码污染真实延迟

- 症状：每个 DFM forward 执行四次 `.item()`。
- 证据：`mambair_6_my/basicsr/archs/mambair_arch.py:248-252`。
- 可能机制：CUDA 主机同步破坏流水执行。
- 影响：训练吞吐、median latency、p95 latency。
- 置信度：高。

## B05：MambaIR 的实际部署成本高

- 症状：论文表中 MambaIR 在 RTX 4090、`1×3×120×120` 输入上的报告延迟为 106.71 ms；本机 Windows 环境无法直接导入 `mamba_ssm`。
- 证据：论文表 5；本机环境检查。
- 可能机制：选择性扫描依赖专用 CUDA 扩展，FLOPs 不能反映 kernel launch、内存访问和平台兼容成本。
- 影响：latency、工程落地、复现风险。
- 置信度：中高；需要统一 profiler 重新测量。

## B06：实验协议与 checkpoint 不一致

- 症状：论文 500k、基线配置 480k、RDFM 配置 420k，实际基线权重为 295k。
- 证据：论文第 4.2 节、两个 YAML、用户确认。
- 可能机制：多次续训和配置沿用导致“计划迭代数”与“结果 checkpoint”混淆。
- 影响：结果可信度、可复现性、公平比较。
- 置信度：高。

## B07：LPIPS 协议不一致

- 症状：论文声明 LPIPS 裁边 4，测试 YAML 配置裁边 2。
- 证据：论文第 4.3 节与测试配置第 72–75 行。
- 影响：LPIPS 可比性。
- 处理原则：正式协议固定 RGB、crop 4；旧结果若无法重算则不得与新结果混用。

## B08：当前 profiler 不满足计划验收

- 症状：只报告平均 latency，没有 median/p95；DFM 内建 FLOPs 公式低估 `3C→3C` pointwise。
- 证据：`sr_model_profiler.py` 与 `ResidualGroup.flops`。
- 影响：FLOPs、latency、VRAM 结论。
- 处理原则：计划中建立独立 profile 命令，固定输入、dtype、warm-up、同步和重复次数。

## B09：结构比较存在重建参数化混杂

- 症状：原 MambaIR 直接输出 SR；当前 DFM-Mamba 同时改为 bicubic residual 输出。
- 证据：原始与当前 `MambaIR.forward`。
- 影响：不能把全部增益归因于 DFM。
- 处理原则：第一轮代理实验一次只改变一个变量；MambaIR 候选和 matched baseline 使用同一种输出参数化。

## B10：创新边界与既有频率 Mamba 工作重叠

- 症状：FMSR 已经在 RSISR 中结合 Frequency Selection、VSSM、Hybrid Gate 和多级融合。
- 已验证来源：
  - DOI：https://doi.org/10.1109/TMM.2024.3521798
  - 官方代码：https://github.com/XY-boy/FreMamba
- 风险：继续采用“空间 Mamba + 频率分支 + gate + fusion”的一般叙述，难以体现实质差异。
- 处理原则：核心差异必须落在“固定预算下的状态更新选择/路由”或“无 Mamba 的部署型主干”，不能只更换频域算子。

## B11：Rep-Mamba 只能作为风险提示

- 现状：https://github.com/meigeni0929/Rep-Mamba 提供 README 和少量代码，但仓库没有可见论文 DOI/URL，也没有 LICENSE。
- 证据等级：`[unverified]`。
- 处理原则：不把它用于创新性证明，不直接复制代码；仅提醒“重参数化 Mamba + 轻量 RSISR”方向已有人公开宣称。

## B12：非 Mamba 路线缺少当前仓库内的强轻量主干

- 症状：现有对比包含 EDSR、RDN、FAT、RGT，但没有以真实延迟为设计目标的现代轻量 CNN 主干。
- 已验证可参考证据：
  - PLKSR：https://arxiv.org/abs/2404.11848 ，官方 MIT 代码 https://github.com/dslisleedh/PLKSR
  - SAFMN：https://arxiv.org/abs/2302.13800 ，官方代码 https://github.com/sunny2109/SAFMN
- 影响：自建路线需要先建立一个可部署、可在 Windows/RTX 4060 上运行的 BasicSR 基线。
- 处理原则：优先采用 partial large-kernel CNN 作为架构参照，避免依赖 Mamba/Transformer 专用算子。

