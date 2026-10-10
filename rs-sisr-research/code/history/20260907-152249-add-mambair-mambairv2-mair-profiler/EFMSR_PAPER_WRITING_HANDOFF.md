# 遥感图像超分辨率论文写作会话交接

> 这是下一次论文专用对话的首要入口。论文名称、最终模块名称和目标期刊尚未确定，应在新会话讨论，不要沿用历史名称直接定稿。

## 1. 当前任务状态

- 代码清理分支：`codex/20260904-062118-remove-unused-content-progress-router`
- 隔离基线：`490147d31bf6cfc3906247bc73d3816da6d22fb6`
- 当前工作区：`C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-paper-staging-20260808-worktrees\20260904-062118-remove-unused-content-progress-router`
- 分支用途：在保留最终 14,800,503 参数结构的前提下，删除未采用的恢复进度 Router、无效组锚点路径及重复配置，并保留论文事实和证据边界。
- 当前最终选择：三个异构条件专家 + 轻量 GAP 内容 Router + MEPA 外围结构 + EG-SFB。
- 明确排除：恢复进度 Router。作者已完成实验并确认其没有贡献。
- 已确认有效：SFB、MG-SFB；作者确认 MG-SFB 在 AID、DIOR、DOTA 均有正向效果；作者确认异构专家贡献有效。
- 已确认无效：Spatial-MoE Last3、恢复进度 Router。
- 证据边界：跨数据集精确指标和最终异构专家匹配日志仍需归档，当前不得虚构 PSNR、SSIM 或 LPIPS。

## 2. 新会话必须先读

1. `docs/paper-preparation/model-facts.md`：最终架构、数据流、参数量、成本、创新主线和写作风险。
2. `docs/paper-preparation/version-and-ablation-index.md`：全部版本地址、commit、配置、消融关系和已发现日志。
3. `docs/superpowers/specs/2026-08-04-simplified-h-mepa-eg-sfb-design.md`：精简 H-MEPA 的原设计规格。注意其中把恢复进度 Router 设为正式候选，这一结论已被后续实验推翻。
4. `docs/superpowers/specs/2026-08-01-efmsrv2-mepa-guided-sfb-design.md`：MG-SFB 机制规格。
5. `planning-evidence/MG-SFB-FULL/structural-verification.md`：MG-SFB 结构与成本证据。
6. `planning-evidence/H-MEPA-EG-SFB/structural-verification.md`：含恢复进度 Router 的历史结构/成本证据，不代表最终选择。

## 3. 最终模型的准确表述

最终模型不是“原 MEPA 专家 + 新异构专家”的双套并联结构。准确说法是：

- 保留 MEPA 位于 PFA attention 之前的宏观位置和残差混合范式；
- 将原 3x3/5x5/7x7 式同质专家替换为方向细节、低秩上下文、多尺度结构三个异构专家；
- 使用 GAP 内容 Router 产生三路 dense Softmax 权重；
- 保留 PFA、ConvFFN 和六组骨干；
- 复用专家路由概率和响应能量形成 `[p,q]` telemetry；
- 在每个组尾通过 EG-SFB 让组级专家描述和组残差共同控制空间/频率分支融合。

最终候选的唯一配置入口是：

```text
options/train/train_HMEPAEGSFBSR_AID_x4.yml
options/test/test_HMEPAEGSFBSR_AID_x4.yml
```

运行时代码只保留全局内容 Router，不再提供 `legacy_gap` / `content_progress` 枚举。其参数键仍保持 `router.gate.*` 布局，以兼容最终 GAP Router 权重。

## 4. 建议的论文逻辑

问题链可以组织为：

1. 遥感图像包含方向边缘、重复地物、多尺度结构和密集小目标，单一或仅按卷积核大小区分的专家容易功能重叠。
2. 已验证的空间—频率组尾有助于高频结构恢复，但普通串联无法感知前序专家实际处理了什么。
3. 用职责明确的异构专家提高特征处理分工。
4. 用轻量内容 Router 保持稳定、低成本的自适应融合；恢复进度 Router 的负结果支持最终精简选择。
5. 用专家 telemetry 显式指导 EG-SFB，在专家建模与空间—频率恢复之间建立跨模块交互。

建议将论文贡献压缩为两个主要机制：

- 职责分化的轻量异构专家预注意力模块；
- 专家行为指导的空间—频率组尾交互。

轻量参数增长、恒等/小尺度残差初始化属于方法优势，不必再拆成独立贡献点。

## 5. 推荐主消融

| 比较 | 解释 |
| --- | --- |
| EFMSRv2 -> SFB-only | 空间—频率组尾价值。 |
| SFB-only -> MG-SFB | 专家 telemetry 与组残差指导价值。 |
| MG-SFB -> 异构专家 + GAP Router + EG-SFB | 异构专家贡献。 |
| 最终候选 -> 恢复进度 Router 版本 | 说明进度 Router 无收益，支持选择更简单模型。 |

Gate-only、Contribution-only、Detach 配置可以作为 MG-SFB 内部机制补充，但只有实际结果归档后才能写入表格。Spatial-MoE 与 DF-CGAF 不应挤占主消融篇幅。

## 6. 当前参数与效率事实

- MG-SFB：14,785,083 参数。
- 最终候选：14,800,503 参数。
- 增量：15,420，约 0.104294%。
- 含恢复进度 Router 的历史版本：14,941,563 参数。
- 一次预备同机 FP32 测量显示最终候选相对 MG-SFB median latency 约增加 3.03%、峰值显存约增加 0.55%。该原始 JSON 尚未纳入分支，正式论文效率表必须重新生成。
- 精确整网 MAC/FLOP 仍不可得，因为当前工具漏计 SMM 和 FFT。

## 7. 结果证据状态

仓库与本机已定位的内容：

- AID SFB-only、Spatial-MoE、MG-SFB 和恢复进度 Router 训练日志；路径见版本/消融索引。
- MG-SFB AID 测试重建图。
- MG-SFB 与 H-MEPA 的结构、参数和本地性能验证文档。
- AID 日志中 MG-SFB 最佳记录达到 PSNR 31.2638、SSIM 0.8252 @215k；这是日志事实，不应在未统一协议前直接作为最终论文对比表。

仍待作者导入或确认：

- 最终异构专家 + GAP Router 的完整日志和 checkpoint；
- DIOR、DOTA 的最终日志、配置、checkpoint 和原始评估输出；
- LPIPS 的统一 evaluator；
- 所有最终表格的随机种子和 checkpoint 选择规则。

## 8. 新会话禁止直接做的事

- 不要在没有原始结果时补写精确指标。
- 不要把恢复进度 Router 写成最终创新。
- 不要把 SFB 基本双分支或六组骨干写成原创。
- 不要仅通过换名声称模型与 EFMSR 无关。
- 不要在没有检测实验时声称提高遥感目标检测性能。
- 不要先写完整论文，再回头补方法和结果证据。

## 9. 新会话建议开场任务

可以直接向新会话发送：

```text
请先读取根目录 EFMSR_PAPER_WRITING_HANDOFF.md，以及
docs/paper-preparation/model-facts.md 和
docs/paper-preparation/version-and-ablation-index.md。
当前最终选择为异构专家 + GAP 内容 Router + MEPA 外围结构 + EG-SFB，
恢复进度 Router 已被实验否定。请不要重新做环境或架构排查。
我们先讨论论文名称、最终模块命名、两条核心贡献和整篇论文叙事，
在确认结果证据表之前不要虚构 PSNR/SSIM/LPIPS。
```

## 10. 回滚与历史保护

- 论文分支隔离基线：`c6804d3c3e3c98b9c181322f1ba3cf2852f1d8da`。
- 原精简 H-MEPA 工作树已在用户确认后移除；对应 Git 提交仍可追溯。
- 已验证 MG-SFB 保留在 `83464be21d731610e444a94fbf9c09ae2fcfd8fa`。
- SFB-only 保留在 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`。
- 当前清理版本位于独立工作树，未合并或覆盖历史提交。
