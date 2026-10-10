# 单帧遥感图像超分辨率 · 个人研究档案

整理日期：2026-10-10。本目录用于个人保存和上传 GitHub，收录现存研究过程、代码快照、论文内容与实验资料。它是研究档案，当前没有认定为已经闭合精度证据的正式模型发布版。

## 从哪里开始

- [研究经过与时间线](docs/RESEARCH_HISTORY.md)：各阶段为什么尝试、留下什么、证据到哪一步。
- [当前代码和论文](docs/CURRENT_STATE.md)：当前工作副本、旧清理版和论文之间的对应与差异。
- [历史版本索引](docs/VERSION_INDEX.md)：各源码快照、变更、配置和历史提交记录。
- [本地材料说明](docs/LOCAL_ASSETS.md)：数据集、权重、论文 PDF、Word 和大型文件在哪里。
- [GitHub 使用说明](docs/GITHUB_GUIDE.md)：上传范围、忽略规则、验证和维护方法。
- [归档验证](docs/ARCHIVE_CHECK.md)：本次收录统计、完整性检查和未覆盖事项。

## 目录

```text
code/
  current/                 当前工作副本，保留原代码和服务器配置
  history/                 每个历史版本的独立源码快照
  references/              已有基线、第三方实现和早期频率/Mamba 工程
research/
  designs_and_plans/       工作区设计与修改计划
  innovation_runs/         候选、瓶颈、实验矩阵、淘汰记录
  ideation/                原有研究构思资料
  workspace_records/       效率原始 JSON、报告、中文回译、修订意见
papers/
  current/source/          当前找到的 MDPI 投稿论文源文件、bib、模板及必需图片
  current/submission_notes/投稿包的原始说明和作者信息
  history/                 中文初稿记录、方法修订、历史图片说明
  templates/               原有 LaTeX 模板
experiments/figure_metadata/ 图片元数据、脚本输入和历史记录
data_protocol/             已找到的数据处理脚本、划分/分层说明和清单
tools/                    工作区辅助脚本和测试
docs/                     本次导航、版本索引、历史交接文档
archive_manifest_sha256.csv 收录文件的路径、大小和 SHA-256
```

核心源码入口：`code/current/basicsr/archs/h_mepa.py`、`efmsr_arch.py` 和 `sfb.py`。当前工作副本保留 GAP 和 content-progress 两个路由器；`options/train/ours_train_HMEPAEGSFBSR_AID_x4.yml` 使用 content-progress 和 EMA。论文主源文件是 [EBSFFormer.tex](papers/current/source/EBSFFormer.tex)。

原研究材料没有被移动、改写或删除。代码、配置和历史 README 原样保留，新的解释放在本档案导航文档中。历史 README 的“当前/最终/已验证”只表示写作当时的状态，阅读时以本次索引说明区分。

## 保存范围

收录已找到的源码、配置、测试、笔记、设计、实验原始指标和论文源文件。数据集、权重、编译产物、参考论文库、压缩包及多数原始图片/文档保留本地；论文独立编译需要的模板图片属于例外，收录小于 10 MiB 的必要资源。10 MiB 是本次归档策略，不是 GitHub 平台限制声明。

本仓库不含原来的 Git 对象历史。现存 worktree `.git` 文件指向已不存在的旧目录，不能在另一台机器直接使用；历史提交号按原文档保留，标明没有在本次验证或重建提交历史。部分仅有记录、未找到源码的版本也列入索引。

## 实验状态

论文中的表格数值来自原稿；本次只核对文件与来源，不重新训练、测试精度或编译论文。新找到的 9 月 8 日审计记录已关联 CPR/14.94M 主模型与严格加载过的 checkpoint 哈希；GAP/14.80M 是单独的历史清理版。EMA 开关、最终评测和各消融的完整证据仍需核对。不能把 `code/current` 的命名当成全部论文实验已经复现。

本档案没有整体重新授权第三方源码；各项目已有 LICENSE、NOTICE 与引用说明保留。自己新写的导航文档与原论文、第三方工程分别看待。
