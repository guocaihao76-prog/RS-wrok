# RS-wrok 总项目 README Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在仓库根目录创建一份面向个人论文实验归档的纯中文总项目 README。

**Architecture:** 使用单一根目录 `README.md` 作为导航层，概述研究定位、顶层目录、主模型入口、对比模型、研究代码、数据、工具和实验工作流。保留各子项目原始 README 作为模型级细节来源，根 README 不复制其长篇内容。

**Tech Stack:** Markdown、Git、PowerShell 路径检查。

## Global Constraints

- 使用简洁、自然的中文。
- 使用相对路径链接。
- 不覆盖任何子项目原有 README。
- 不写未经仓库内容确认的性能指标、依赖版本或可复现承诺。
- 主模型目录名称使用 `mambair_6_my`。

---

### Task 1: 创建并验证根目录 README

**Files:**
- Create: `README.md`
- Reference: `docs/superpowers/specs/2026-07-26-project-readme-design.md`

**Interfaces:**
- Consumes: 仓库现有顶层目录、子项目 README、训练与测试配置路径。
- Produces: 仓库级中文导航文档 `README.md`。

- [x] **Step 1: 编写 README**

  写入项目简介、目录结构、主模型入口、对比实验、研究代码、数据集、工具、工作流和维护注意事项。

- [x] **Step 2: 检查文档结构**

  Run: `rg -n "^#|^##|^###" README.md`

  Expected: 标题层级依次覆盖项目简介、目录结构、主模型、对比实验、研究代码、数据、工具、工作流和注意事项。

- [x] **Step 3: 检查相对路径**

  对 README 中每个本地 Markdown 链接解析目标路径，并确认目标存在。

  Expected: 所有本地链接均存在，不包含指向缺失文件的链接。

- [x] **Step 4: 检查写作约束**

  Run: `rg -n "TBD|TODO|待补充|占位" README.md`

  Expected: 无匹配结果。

- [x] **Step 5: 检查 Git 差异**

  Run: `git diff --check -- README.md`

  Expected: 无空白错误。
