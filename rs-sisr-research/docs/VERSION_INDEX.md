# 源码版本索引

本次保存 1 份当前工作副本和 10 份历史源码快照。提交号仅来自原 README，未在失效 Git 对象库中核验。每个快照的源码和配置以文件哈希识别。

| 版本 / 作用 | 入口 | 本次收录文件数 | 原 README 提及的提交 |
|---|---|---:|---|
| 现存自用工程；两种 Router；含 ours_train 服务器配置 | [current-working-copy](../code/current/) | 121 | 见原文档；本次未恢复提交历史 |
| 原工程/30-MEPA 基线参照 | [EFMSR-main](../code/history/EFMSR-main/) | 76 | 见原文档；本次未恢复提交历史 |
| SFB-only 组尾空间—频率基线 | [20260728-142736-sfb-group-tail-aid-x4](../code/history/20260728-142736-sfb-group-tail-aid-x4/) | 81 | 见原文档；本次未恢复提交历史 |
| 独立 SFB 基线上的 3+3 跨组残差聚合 | [20260729-164052-sfb-df-cgaf-aid-x4](../code/history/20260729-164052-sfb-df-cgaf-aid-x4/) | 91 | `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`<br>`b39c6035306351d15d65df32f91efd3627f00be5`<br>`de772f54a31e85317d96f9951a35c77d6eeb220d`<br>`2bce87adb12fe80eaa9f255ef0a73e03fe49fc09` |
| MG-SFB：专家统计与组变化指导 SFB | [20260801-100722-mepa-guided-sfb-aid-x4](../code/history/20260801-100722-mepa-guided-sfb-aid-x4/) | 95 | `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`<br>`05da742b6671da997d2f663825067e2c1ec04f63` |
| 最后三组空间路由历史试验 | [20260729-030016-sfb-spatial-moe-last3-aid-x4](../code/history/20260729-030016-sfb-spatial-moe-last3-aid-x4/) | 87 | `c61165251f25aa64094eaf291e93f54f3988e67b`<br>`b46d72bed32579ed249b549cba71ead4f9d9cf91`<br>`9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` |
| 论文事实、方法与消融整理；保留两个 Router | [20260807-165101-paper-writing-evidence-hmepa-eg-sfb](../code/history/20260807-165101-paper-writing-evidence-hmepa-eg-sfb/) | 140 | `c6804d3c3e3c98b9c181322f1ba3cf2852f1d8da`<br>`dee76e44f8b675befc3904ee7e4d21ac5016a01a`<br>`83464be21d731610e444a94fbf9c09ae2fcfd8fa`<br>`9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` |
| ERF/可视化分析工作版本 | [20260812-141951-sr-effective-receptive-field-analysis](../code/history/20260812-141951-sr-effective-receptive-field-analysis/) | 135 | `490147d31bf6cfc3906247bc73d3816da6d22fb6`<br>`5c025c23bdadab304dabc90ad378413cb5ede11a` |
| GAP/14.80M 清理版；删除累计变化路由 | [20260904-062118-remove-unused-content-progress-router](../code/history/20260904-062118-remove-unused-content-progress-router/) | 120 | `490147d31bf6cfc3906247bc73d3816da6d22fb6`<br>`4b614b29da62a09bcbd7df6aa396175f54c2039b`<br>`83464be21d731610e444a94fbf9c09ae2fcfd8fa`<br>`9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` |
| 统一服务器模型成本测量工具 | [20260907-093700-unified-server-model-profiler](../code/history/20260907-093700-unified-server-model-profiler/) | 101 | `eafce5974407788b53f3522003b09c9e5e78b2fa`<br>`7b91ba31dcebbf3d6b7872f984fd5e02dfe9f035` |
| 增加 Mamba 系列比较成本测量工具 | [20260907-152249-add-mambair-mambairv2-mair-profiler](../code/history/20260907-152249-add-mambair-mambairv2-mair-profiler/) | 79 | `eafce5974407788b53f3522003b09c9e5e78b2fa`<br>`8f35fa37d4cad6df1af7cbff176949f942fb19d7` |

## 只有记录、未找到独立源码快照

- `20260729-140031-df-cgaf-dwt-aid-x4`：含 Spatial-MoE 的早期 DF-CGAF 方案。
- `20260804-081626-rs-hem-eg-sfb`：完整 RS-HEM 探索。
- `20260804-111337-simplified-h-mepa-eg-sfb` / base staging：早期精简 H-MEPA 开发快照，其结构在后续论文准备代码中有保留，但未恢复该独立目录。

这些版本的提交线索在 [原版本与消融索引](../code/current/docs/paper-preparation/version-and-ablation-index.md)。后续代码不能冒充当时的精确快照。

## 快照与基线保留方法

原工程的 19 份 `.gitignore` 已改名为 `gitignore.upstream.txt`，内容未改，避免历史忽略规则把本档案材料隐藏。真正生效的归档规则是仓库根 `.gitignore`。
原 `.git` 指针没有复制到源码快照；各历史源码的说明、配置、测试与许可证原样保留。具体来源目录在 `version_inventory.json` 和旁边本地源文件映射中。
