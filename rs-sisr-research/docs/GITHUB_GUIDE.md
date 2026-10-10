# 上传 GitHub 和后续维护

## 本次上传的范围

只上传 `rs-sisr-research/` 目录内容，不上传其父目录或旁边 `local_only/`。仓库里已经带有 `.gitignore`，防止之后误加入数据集、权重、压缩包、缓存和编译结果。论文源码必需的小型图片与少量 LMDB 测试样例的 `meta_info.txt` 元信息保留；实际 LMDB 二进制留在本地。

本次没有创建远程仓库、初始化 Git、提交、推送或设置公开权限。旧工作区 Git 状态也没有改动。可以先把本目录复制到自己的 GitHub 项目目录，再通过 GitHub Desktop 或终端创建独立仓库。

在 PowerShell 中初始化本目录的示例：

```powershell
Set-Location -LiteralPath 'C:\Users\64867\Documents\rs_work\personal_research_archive_20261010\rs-sisr-research'
git init -b main
git status --short
git add .
git commit -m "Archive remote sensing SISR research materials"
```

远程地址使用你自己创建仓库的真实地址，不使用占位地址直接推送。不要复用任何历史源码目录中的 `.git` worktree 指针；这些指针指向已不存在的旧对象目录。

## 版本历史怎么理解

`code/history/` 是文件快照合集，不是原 Git 分支历史。每份代码独立保存 README、配置与测试，来源和历史文档记载的提交在版本索引中。若以后找回 Git 对象库，应另行验证/导出历史，不替这些快照编造旧日期的提交。

## 内容与授权

这是自用档案，包含研究内部记录、论文源内容和作者资料。公开或私有由你在 GitHub 创建时决定；本次没有发布。原项目 LICENSE/NOTICE 与引用说明保留，根目录没有新增覆盖全部第三方源码的许可证。

## 后续更新

新实验优先更新研究记录和 `docs/CURRENT_STATE.md`。结构大改前另存明确版本并记录参数/配置；长训练输出写到本地或服务器，并在实验表记录位置。上传前运行 `python tools/validate_archive.py` 检查清单与文件；修改内容后，旧哈希不再有效，应按验证器说明显式刷新。

普通更新无需反复复制所有第三方工程，记录你实际采用的版本即可。本次为保留现存研究材料收录较宽的源码范围，后续可以在保持来源和许可证的前提下按自己的用途精简。

根 `.gitattributes` 关闭自动行尾转换，保留历史文件原字节；这样从 GitHub 克隆后仍可使用 SHA-256 清单验证。清单是内容基准，后续有意修改文件后应显式刷新。
