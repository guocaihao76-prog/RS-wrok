# 版本、实验与消融索引

> 本文件记录“在哪里、做过什么、证据到什么程度”。它不是最终结果表。

## 1. 版本与存储位置

| 阶段 | 分支 / HEAD | 工作目录 | 状态与论文角色 |
| --- | --- | --- | --- |
| 30-MEPA 基线快照 | `main` / `c61165251f25aa64094eaf291e93f54f3988e67b` | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main` | 原始工程参照；原 EFMSR 日志不能替代匹配的 EFMSRv2 对照。 |
| SFB-only | `codex/20260728-142736-sfb-group-tail-aid-x4` / `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` | `...\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4` | 第一阶段，作者已验证有效；MG-SFB 的直接基线。 |
| SFB + Spatial-MoE Last3 | `codex/20260729-030016-sfb-spatial-moe-last3-aid-x4` / `50b404347934f2ee1d9c852debf59f95066941d4` | `...\EFMSR-main-worktrees\20260729-030016-sfb-spatial-moe-last3-aid-x4` | 仅最后三组、18 个 MEPA 使用空间路由；作者已验证无效。 |
| DF-CGAF 早期设计 | `codex/20260729-140031-df-cgaf-dwt-aid-x4` / `7142c7b258ea8e4c8c14096691aff3123b38ba27` | `...\20260729-030016-sfb-spatial-moe-last3-aid-x4-worktrees\20260729-140031-df-cgaf-dwt-aid-x4` | 基于含 Spatial-MoE 的设计记录，不作为最终公平基线。 |
| 独立 SFB + DF-CGAF | `codex/20260729-164052-sfb-df-cgaf-aid-x4` / `b406c7a5ff9e461da203a3e47e82851a04566156` | `...\20260728-142736-sfb-group-tail-aid-x4-worktrees\20260729-164052-sfb-df-cgaf-aid-x4` | 3+3 两阶段聚合，含 uniform/channel/dwt Gate；独立历史路线，不进入最终模型。 |
| MG-SFB | `codex/20260801-100722-mepa-guided-sfb-aid-x4` / `83464be21d731610e444a94fbf9c09ae2fcfd8fa` | `...\20260728-142736-sfb-group-tail-aid-x4-worktrees\20260801-100722-mepa-guided-sfb-aid-x4` | MEPA telemetry 与组残差指导 SFB；作者确认在 AID、DIOR、DOTA 有效。 |
| 完整 RS-HEM 探索 | `codex/20260804-081626-rs-hem-eg-sfb-design` / `905648eae6bfa2ed04afd61bbd6d021da2bac4ff` | `...\EFMSR-main-worktrees\20260804-081626-rs-hem-eg-sfb` | 包含更多 Router/Top-k/高频设计；创新点过多，已转向精简 H-MEPA。 |
| 精简 H-MEPA + EG-SFB | `codex/20260804-111337-simplified-h-mepa-eg-sfb` / `c6804d3c3e3c98b9c181322f1ba3cf2852f1d8da` | `...\20260804-191306-simplified-h-mepa-base-staging-worktrees\20260804-111337-simplified-h-mepa-eg-sfb` | 同时提供恢复进度 Router 和 GAP Router；实验选择异构专家有效、恢复进度 Router 无效。 |
| 当前论文准备分支 | `codex/20260807-165101-paper-writing-evidence-hmepa-eg-sfb` | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-paper-staging-20260808-worktrees\20260807-165101-paper-writing-evidence-hmepa-eg-sfb` | 论文事实、版本索引和会话交接；不在本轮确定论文标题。 |

表中以 `...` 省略的共同前缀为：

```text
C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)
```

## 2. 最小因果消融矩阵

| ID | 专家 | Router | 组尾 | 已有入口 | 当前证据与用途 |
| --- | --- | --- | --- | --- | --- |
| A | 原 MEPA | 原 GAP Gate | 普通卷积 | `train_EFMSRv2_AID_x4.yml` | 30-MEPA 基线。 |
| B | 原 MEPA | 原 GAP Gate | SFB | `train_EFMSRv2_SFB_AID_x4.yml` | SFB 贡献；作者已验证有效。 |
| C | 原 MEPA | 原 GAP Gate | EG-SFB | `train_EFMSRv2_MGSFB_AID_x4.yml` | EG-SFB/跨模块指导贡献；AID、DIOR、DOTA 作者确认有效。 |
| D | 三个异构专家 | GAP 内容 Router | EG-SFB | `train_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml` | **最终候选**；隔离异构专家贡献。 |
| E | 三个异构专家 | 内容 + 恢复进度 Router | EG-SFB | `train_HMEPAEGSFBSR_AID_x4.yml` | Router 增量消融；作者确认无贡献，排除出最终模型。 |

论文主消融应优先使用 `B -> C -> D`，并用 `D -> E` 说明为何最终采用更简单 Router。A 可作为完整骨干参照。不要把所有历史失败路线都塞入主表。

## 3. MG-SFB 内部配置入口

| 配置 | 改变因素 | 证据状态 |
| --- | --- | --- |
| `options/train/train_EFMSRv2_MGSFB_AID_x4.yml` | `p + q + group residual`，允许指导梯度回传 | 正式 MG-SFB。 |
| `options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml` | 只使用路由概率 `p` | 配置存在；精确结果待归档。 |
| `options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml` | 只使用实际贡献 `q` | 配置存在；精确结果待归档。 |
| `options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml` | Full 结构但切断指导分支梯度 | 配置存在；精确结果待归档。 |

对应测试入口位于 `options/test/` 下同名文件。没有日志或表格前，不得把“配置存在”写成“消融已经证明”。

## 4. 已发现的本地实验记录

### 4.1 AID 日志

| 版本 | 日志路径 | 日志中已观察到的最佳值 | 解释边界 |
| --- | --- | --- | --- |
| SFB-only | `C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\efmsrv3-sfb\train_Train_EFMSRv2_SFB_AID_x4_n1b6_20260728_225938.log` | PSNR 31.2341 @100k；SSIM 0.8241 @115k | 日志末段记录，不自动等于完整统一协议最终表。 |
| Spatial-MoE Last3 | `C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\efmsrv3.5-sfb+moe\train_Train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4_n1b6_20260729_114001.log` | PSNR 31.2075；SSIM 0.8233 @80k | 支持该路线未优于 SFB 的判断，但需注意训练进度。 |
| MG-SFB 第一段 | `C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\efmsrv4-mgsfb\train_Train_EFMSRv2_MGSFB_AID_x4_n1b6_20260802_082135.log` | PSNR 31.2634 @180k；SSIM 0.8251 | 与续训日志共同归档。 |
| MG-SFB 续训段 | `C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\efmsrv4-mgsfb\train_Train_EFMSRv2_MGSFB_AID_x4_n1b6_20260803_094648.log` | PSNR 31.2638；SSIM 0.8252 @215k | 215k 后未继续刷新最佳值。 |
| 恢复进度 Router 版本 | `C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\efmsrv5\train_Train_HMEPAEGSFBSR_AID_x4_n1b6_20260804_175745.log` | 已发现部分日志至 65k：PSNR 31.2005、SSIM 0.8230 | 不足以单独形成最终 Router 因果结论；应结合最终匹配实验。 |

### 4.2 配置与可视化

- H-MEPA 实验使用过的服务器配置副本：`C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\efmsrv5\train_HMEPAEGSFBSR_AID_x4.yml`。
- MG-SFB AID 重建图目录：`C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\efmsrv4-mgsfb\AID-test\AID`。
- 当前桌面归档根目录：`C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr`。

### 4.3 尚未定位的证据

- DIOR 与 DOTA 的完整训练/测试日志、checkpoint、原始指标输出和可视化目录。
- 最终 GAP Router 异构专家版本的完整匹配日志和评估输出。
- LPIPS 统一 evaluator 的版本、权重和输出。
- MG-SFB Gate-only、Contribution-only、Detach 的实际结果。

这些内容应在新会话开始写结果章节前补入。本索引只记录“作者已确认有效/无效”，不代替原始证据。

## 5. 历史路线在论文中的位置

- SFB-only：必须保留为关键直接基线。
- MG-SFB：最终模型的已验证主体和主要机制来源。
- 异构专家 + GAP Router：最终新增结构。
- 恢复进度 Router：最小负消融，可解释精简选择。
- Spatial-MoE：可在补充材料或设计讨论中简短说明，不应成为主贡献。
- DF-CGAF：独立历史候选；除非使用其正式实验结果，否则不进入最终论文结构图或贡献列表。
- RS-HEM 完整方案：设计收敛过程的内部记录，不建议在正文展开。

## 6. 下一会话的优先核对项

1. 确定最终模型、模块和论文名称。
2. 决定论文如何透明表述 EFMSR/SwinIR 式来源和真正新增结构。
3. 导入 AID、DIOR、DOTA 最终数值并建立可复现结果表。
4. 确认最终候选使用的 checkpoint、日志和配置是否严格匹配。
5. 决定主消融表保留 A/B/C/D/E 中的哪些行。
6. 再开始摘要、引言、方法和实验章节写作。
