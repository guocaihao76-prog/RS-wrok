# 当前状态与恢复入口

## 当前工作代码

本次以 `交接包1007/04_code_参考代码/ours-paper-staging-20260808` 作为现存“当前工作副本”，复制到 `code/current/`。它保留 `ours_train_HMEPAEGSFBSR_AID_x4.yml` 服务器路径配置、完整网络源码及 9 月 8 日主模型参数/权重审计记录。后者提供比旧候选 README 更直接的 CPR 模型身份依据；完整最终训练、测试及消融证据仍需关联。

已核查的 `h_mepa.py` 包含 `LegacyGAPRouter` 和 `ContentProgressRouter`。`ours_train_HMEPAEGSFBSR_AID_x4.yml` 选择 `content_progress`，种子 10、batch 6、L1、420k 迭代、EMA 0.999，数据路径为 `/mnt/sdb/train_val_data_20250212_final/AID/`。这些是配置事实，不等于服务器实际执行记录。

该目录 README 仍保留较早的 GAP/14.80M 论文候选说明。因此 README 与现在保留的不同训练 YAML 不完全一致；归档时没有改动历史文字，也没有替换 Router。

## 另外保留的代码

`code/history/20260904-062118-remove-unused-content-progress-router/` 是删除 content-progress、仅保留 GAP 的清理版。其 README 和本机 9 月 7 日效率记录对应 14,800,503 参数。

`code/history/20260807-165101-paper-writing-evidence-hmepa-eg-sfb/` 保留两种 Router 和论文准备记录。它与当前目录的具体文件差异见 `docs/CURRENT_VS_HISTORY_DIFF.md`，不要因为相似名字就认定为完全相同。

两套 9 月 7 日 profiler 工具分支若仍存在源码，按版本索引收录；它们属于效率工具迭代，不能凭日期指定为最终精度模型。

## 后来找到的主权重审计

[2026-09-08 参数审计](../code/current/docs/paper-preparation/parameter-audit-20260908.md) 与 [机器可读结果](../code/current/docs/paper-preparation/parameter-audit-results.json) 记录：主 checkpoint `net_g_180000.pth` 曾以 `params_ema` 严格加载到 Content–Cumulative-Change 模型，missing/unexpected keys 均为零，模型参数为 14,941,563。记录的权重 SHA-256 是 `1ba86d5eb2f914c14914f37e0c454e10a9c90ded20c411122257a296f5ee0a25`，并注明与 RTX 4090 效率测量中的权重一致。

这是已找到的历史执行记录，本次没有重新加载或复测该权重。它把 CPR/14.94M 主模型与特定 checkpoint 联系起来，不能继续把“主权重完全没有身份依据”当成最新状态；也不能由该记录认定所有消融结果已经复现。审计同时指出早期参数表和内部主干消融存在错配，并附公平消融重设计方案。

## 当前论文内容

`papers/current/source/EBSFFormer.tex` 来自 `submission_packages/EBSFFormer/EBSFFormer_20260909_author_revision/`。采用 MDPI Remote Sensing 模板，论文描述内容＋累计变化 CPR，参数量约 14.94M，声明训练不使用 EMA。源包所需 `.bib`、定义文件和图片一起保留。

这份是本机当前找到的修订稿，不自动等同于最终上传稿。最终投递期刊、稿件编号、日期和实际上传 PDF 应从投稿系统记录补充；现存文件不代替投稿回执。

## 必须继续核对的内容

| 项目 | 现状 | 下一步依据 |
|---|---|---|
| 论文模型身份 | 9 月 8 日审计记录已关联 CPR/14.94M 与主权重；GAP/14.80M 是另一历史版本 | 找回具有所记 SHA-256 的权重，复核最终评测和源码快照 |
| EMA | 论文不使用，现有配置使用 0.999 | 启动时配置快照、日志与评测权重键 |
| 精度证据 | 稿件有 AID/DIOR/DOTA 数值 | 最终权重、固定划分、逐图指标与评测日志 |
| 效率证据 | 9 月 7 日本机 JSON 为 GAP/14.80M、无 checkpoint | 论文实际效率表对应的模型和设备记录 |
| 当前提交 | worktree 指针指向缺失目录 | 找回 Git 对象库/服务器仓库；现阶段用文件哈希识别快照 |
| 投稿身份 | 存在 9 月 9 日修订源目录 | 实际上传文件及投稿回执 |

恢复时先核对上述项目，再严格加载权重、进行单图和全量评测。现有训练入口可在对应工程根目录运行，但使用前要恢复环境和数据路径；本档案没有承诺未修改的 YAML 能直接复现论文。

```bash
torchrun --nproc-per-node=1 --master-port=4321 basicsr/train.py -opt options/train/ours_train_HMEPAEGSFBSR_AID_x4.yml --launcher pytorch
python basicsr/test.py -opt options/test/test_HMEPAEGSFBSR_AID_x4.yml
```

以上为入口定位示例，训练与测试的 Router、权重和 `params`/`params_ema` 必须先对齐。`code/current/README.md` 原来的环境与 upstream 示例也应与实际训练环境区分。
