<!-- CODEX_VERSION_README:START -->

## 版本概览

- 分支：`master`
- 隔离基线：`207da148056c74f8de5833b568cd4cf56290248a`
- 实现提交：`207da148056c74f8de5833b568cd4cf56290248a`
- 隔离方式：目录副本。自动 worktree 隔离因上层 `rs_work` Git 工作区存在大量与本论文无关的未提交文件而被拒绝。
- 原始目录：`C:/Users/64867/Documents/rs_work/submission_packages/EBSFFormer/EBSFFormer_20260909`
- 当前目录：`C:/Users/64867/Documents/rs_work/submission_packages/EBSFFormer/EBSFFormer_20260909_author_revision`

## 原有结构

- `EBSFFormer_source/EBSFFormer.tex`：主论文源文件。
- `EBSFFormer_source/references.bib`：参考文献数据库。
- `EBSFFormer_source/Definitions/`：MDPI 类文件和资源。
- `EBSFFormer_source/EBSFFormer_figures/`：8 幅论文图片。
- `EBSFFormer.pdf`：基准目录中的已编译 PDF。

## 本次修改

- 作者顺序更新为 Guangqi Xie、Caihao Guo、Shenggu Yuan、Siquan Yang、Heyi Zhang、Wenbo Wu。
- Shenggu Yuan 设为通讯作者。
- 保留 National Institute of Natural Hazards，删除 Hubei Luojia Laboratory，并更新六位作者的单位对应关系和邮箱。
- 当前版本仅保留六位作者，并同步清理已移除作者的邮箱、单位映射和贡献角色。
- 按相关性更新 Remote Sensing 领域参考文献，并补充真实退化、遥感 Transformer、空间--频率协同、状态空间模型和任意尺度研究的机制对比。
- 修正基准源文件中 8 处已失效的旧图片目录引用，使投稿源文件能够独立编译。

## 当前结构

- `EBSFFormer_source/`：可独立编译的工作源目录。
- `EBSFFormer_20260909_citations_revised.pdf`：由当前源文件编译得到的最新版 PDF。
- `EBSFFormer_source.zip`：只包含投稿编译所需文件的精简 ZIP。
- `AUTHOR_INFORMATION.md`：六位作者的排序、单位、邮箱和简介记录。
- `audit_qc/`：本地版面核查图片，不包含在投稿 ZIP 中。

## 关键文件

- `EBSFFormer_source/EBSFFormer.tex`
- `EBSFFormer_source/references.bib`
- `EBSFFormer_source/Definitions/mdpi.cls`
- `EBSFFormer_source/Definitions/mdpi.bst`
- `EBSFFormer_source/Definitions/journalnames.tex`
- `EBSFFormer_source/Definitions/logo-mdpi.eps`
- `EBSFFormer_source/Definitions/logo-mdpi-eps-converted-to.pdf`
- `EBSFFormer_source/EBSFFormer_figures/fig1.png`
- `EBSFFormer_source/EBSFFormer_figures/fig2.PNG`
- `EBSFFormer_source/EBSFFormer_figures/fig3.PNG`
- `EBSFFormer_source/EBSFFormer_figures/fig4.PNG`
- `EBSFFormer_source/EBSFFormer_figures/fig_5.png`
- `EBSFFormer_source/EBSFFormer_figures/fig6.png`
- `EBSFFormer_source/EBSFFormer_figures/fig7.png`
- `EBSFFormer_source/EBSFFormer_figures/fig8.png`
- `AUTHOR_INFORMATION.md`
- `.codex-isolation.json`

## 训练与测试

- 本版本仅更新投稿元数据和源文件可编译性，没有更改实验数据、训练代码、训练设置或论文结果。
- 编译命令：在 `EBSFFormer_source/` 中运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error EBSFFormer.tex`。

## 验证结果

- LaTeX/BibTeX 多轮编译成功。
- 输出为 A4、22 页，未发现未定义引用、未定义文献、Overfull/Underfull 或 LaTeX 错误。
- 已人工核查第一页作者和单位排版，以及第 19 页文末声明和参考文献起始位置。
- 投稿 ZIP 仅包含主源文件、参考文献、MDPI 定义文件和 8 幅实际使用的图片。

## 服务器交接

- 本任务是论文投稿包更新，不涉及模型训练服务器、权重、数据集或部署环境。
- 如需在另一台机器编译，只需上传 `EBSFFormer_source.zip` 并运行上述 `latexmk` 命令。

## 已知限制与回退

- Shenggu Yuan 使用缩写 `S.Y.`，Siquan Yang 使用 `S.Q.Y.`，以避免 Author Contributions 和邮箱标签中的作者缩写歧义。
- 根目录旧文件 `EBSFFormer.pdf` 在更新时被外部 PDF 查看程序占用，无法覆盖；请以 `EBSFFormer_20260909_seven_authors.pdf` 为准。
- 如需回退，原始目录保持未修改，可直接使用上方“原始目录”中的版本。

<!-- CODEX_VERSION_README:END -->
