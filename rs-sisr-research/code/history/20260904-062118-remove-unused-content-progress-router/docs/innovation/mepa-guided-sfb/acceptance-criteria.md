# MG-SFB 验收标准

## 结构验收

- Full 模型严格包含 30 个 `MoEPreAttention`、六个
  `MEPAGuidedSpatialFrequencyBlock`、零个
  `FourierDynamicWindowAttention`。
- `conv` 和 `sfb` 模式保持原返回合同、模块类型与 state-dict key。
- MEPA plain/guided 两种调用输出严格相同，每个专家每次 forward 只执行一次。
- 单 MEPA telemetry 为 `[B,6]`，组描述符为 `[B,12]`，所有值有限。
- `embed_dim` 必须可被 `mepa_sfb_num_channel_groups` 整除；非法 tail、mode
  和 group 数必须产生明确 `ValueError`。
- MG-SFB 在共享 SFB 权重和零初始化控制器下与 SFB-only 数值等价。
- `detach_guidance=false` 允许额外指导梯度进入 Gate/专家；
  `detach_guidance=true` 只移除该额外路径，不冻结 MEPA 主路径。

## 工程验收

- `python -m py_compile basicsr/archs/efmsr_arch.py basicsr/archs/sfb.py` 退出 0。
- MG-SFB 和原 SFB 测试全部通过；仓库完整 pytest 不产生新增失败。
- CPU float32 前向/反向有限；有 CUDA 时 AMP 前向/反向有限。
- Full MG-SFB 参数增量不超过 SFB-only 的 1%。
- 同 GPU、同输入、同 dtype 和同计时协议下，推理延迟和峰值显存增量各不超过 15%。
- 不新增 requirements、专家卷积或 FFT 调用。

## 实验验收

- SFB-only、Gate-only、Contribution-only、Full、Full-Detach 使用相同 AID
  数据、裁剪、增强、batch、优化器、scheduler、L1、420k、EMA 和 checkpoint
  选择规则。
- PSNR/SSIM 均使用 crop border 4 和 Y 通道。
- LPIPS 仅在所有模型共用同一官方外部 evaluator 版本和权重时报告；若该
  evaluator 不可用，明确记录缺失并禁止 LPIPS 结论。
- 代理训练结果只用于淘汰，完整匹配训练完成前不得声称质量提升。
- Full MG-SFB 只有在完整实验中稳定优于 SFB-only 且效率代价满足结构门槛
  后，才可进入与 DF-CGAF 的组合实验。

## 版本验收

- 根 README 顶部只有一个有效 `CODEX_VERSION_README` 托管区块。
- README 记录完整分支、基线、实现提交、结构、配置、验证、限制和回滚。
- README validator 返回 `VALID`。
- 最终工作树除 `.codex-isolation.json` 外无未提交文件。
- server handoff 返回 `READY` 并列出必须上传、建议上传、本地专用、
  服务器需删除、训练配置、命令、提交号和依赖变化。
- 默认只交付清单，不执行服务器上传、同步或删除。
