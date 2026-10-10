# 留在本地的材料

本仓库与旁边的 `local_only/` 配合使用。上传 GitHub 时只上传 `rs-sisr-research/`；`local_only/` 存完整本机路径、源文件映射、排除清单、读取错误和统计。

原文件保持原位，没有执行迁移或删除。代码/笔记复制到 GitHub 目录，数据和二进制通常不复制；必要的论文源图片例外。

## 已知位置

工作区根目录：`C:/Users/64867/Documents/rs_work`。

| 材料 | 相对工作区位置 | 本次处理 |
|---|---|---|
| 数据集合集 | `handoff/单帧遥感超分_学习与研究交接包_20261004/01_data_数据集合集/` | 保留本地；可上传的数据处理脚本/说明复制到 `data_protocol/` |
| 已补充参考论文 | `handoff/单帧遥感超分_学习与研究交接包_20261004/交接包1007/03_paper_参考论文/` | PDF 留本地 |
| 交接压缩包 | 上述交接根下 `交接包1007.zip` | 保留本地，仓库收录展开后的有用内容 |
| 当前论文 PDF/投稿 ZIP | `submission_packages/EBSFFormer/EBSFFormer_20260909_author_revision/` | 编译 PDF 和 ZIP 留本地，源文件与必需资源在仓库 |
| 中文 Word/PDF 初稿、参考批注稿 | `.codex-paper-draft/` 及代码快照的 `docs/paper-preparation/` | Word/PDF 留本地，Markdown 修订、脚本和相关记录收录 |
| 原始方法图与图像分析产物 | `EBSFFormer_JSTARS_figures/`、`figures/` 及各工程输出目录 | 大部分媒体留本地，生成代码和元数据收录 |
| checkpoint、训练状态与扩展二进制 | 各原工程的 `experiments/`、模型目录与构建目录 | 原位保留，按排除清单定位 |

数据集数量与大小见旁边 `local_only/build_report.json`。完整排除清单在 `local_only/excluded_files_and_directories.csv`；被整体排除的缓存/数据/临时目录只登记目录，不逐个列出内部文件。源文件到仓库文件的映射在 `local_only/source_to_archive.csv`。

本次不从失效旧路径猜测或生成权重。原文档记载的桌面实验目录和服务器路径若本机不存在，维持“历史线索”。服务器数据、最终权重与日志需要另行备份和记录实际位置。

## 在另一台机器恢复

先获取仓库代码和文档，再从本地/服务器备份拿到相同数据与权重，按真实环境重新编译 CUDA 扩展，修改路径。仓库里的历史清单不保证旧盘符或服务器路径在新机器可用。

建议今后记录 `资产名称、版本、存储位置、SHA-256、对应实验/代码版本、备份位置`。现有资料不够确定的字段留空，不从文件名推断。
