# RS-wrok：遥感图像超分辨率论文实验项目

本仓库用于归档遥感图像超分辨率论文相关的代码、数据、对比实验、模型研究过程、评价工具和论文可视化材料。

项目以 [`mambair_6_my`](mambair_6_my/) 为作者的主模型代码目录，主要围绕图像超分辨率，尤其是 ×4 超分辨率任务开展实验。仓库同时保留多个对比模型及研究阶段参考代码，便于复现实验过程、分析不同方法，并整理论文中的定量和定性结果。

> 本 README 主要服务于个人论文实验归档。各模型的详细依赖、配置格式和原始使用方法，请继续参考对应子目录中的 README 与配置文件。

## 目录结构

```text
RS-wrok/
├── comparative experiment/  # 正式对比实验代码与实验产物
├── mambair_6_my/            # 作者的主模型代码
├── research/                # 研究、阅读、改造和原型验证代码
├── tools/                   # 评价、数据处理、结果分析和论文可视化工具
├── data/                    # 仓库内保存的数据与测试集
├── 小论文-720版.docx         # 论文文稿
└── README.md                # 总项目说明
```

各目录的职责如下：

| 目录 | 用途 | 使用原则 |
| --- | --- | --- |
| [`mambair_6_my/`](mambair_6_my/) | 作者的主模型实现、训练和测试配置 | 论文方法开发及主要实验入口 |
| [`comparative experiment/`](<comparative experiment/>) | 各类基线模型和对比方法 | 用于论文表格中的公平对比实验 |
| [`research/`](research/) | 参考模型、论文代码和研究原型 | 用于阅读、结构分析、模块移植与可行性验证 |
| [`tools/`](tools/) | 数据处理、指标评价、统计分析和论文制图 | 用于统一实验后处理和论文材料生成 |
| [`data/`](data/) | AID、DIOR、DOTA 等本地数据 | 实际数据不上传，使用路径以各实验 YAML 配置为准 |

## 主模型：`mambair_6_my`

[`mambair_6_my/`](mambair_6_my/) 是本论文的主要代码目录。该目录基于 MambaIR/BasicSR 风格的工程结构，包含作者在遥感图像超分辨率方向上的模型修改、消融配置和实验入口。

主要内容：

| 路径 | 说明 |
| --- | --- |
| [`mambair_6_my/basicsr/`](mambair_6_my/basicsr/) | 网络结构、模型封装、数据集、损失函数和训练测试逻辑 |
| [`mambair_6_my/options/`](mambair_6_my/options/) | 训练、测试及各类消融实验的 YAML 配置 |
| [`mambair_6_my/analysis/`](mambair_6_my/analysis/) | 模型复杂度、特征或结构分析相关代码 |
| [`mambair_6_my/sr_model_profiler.py`](mambair_6_my/sr_model_profiler.py) | 超分辨率模型参数量、计算量等分析入口 |
| [`mambair_6_my/environment.yaml`](mambair_6_my/environment.yaml) | Conda 环境参考配置 |
| [`mambair_6_my/requirements.txt`](mambair_6_my/requirements.txt) | Python 依赖参考 |
| [`mambair_6_my/README.md`](mambair_6_my/README.md) | 上游项目说明及基础使用方法 |

### 当前主要配置

- ×4 测试配置：
  - [`test_MambaIR_SR_x4.yml`](mambair_6_my/options/test_MambaIR_SR_x4.yml)
  - [`test_MambaIR_SR_x4_real.yml`](mambair_6_my/options/test_MambaIR_SR_x4_real.yml)
- 主模型和消融训练配置位于 [`mambair_6_my/options/`](mambair_6_my/options/)，包括方向建模、小波或频域模块、损失函数、轻量化结构及继续训练等实验。
- 上游 MambaIR 和 MambaIRv2 的标准训练、测试配置分别保存在：
  - [`options/train/mambair/`](mambair_6_my/options/train/mambair/)
  - [`options/train/mambairv2/`](mambair_6_my/options/train/mambairv2/)
  - [`options/test/mambair/`](mambair_6_my/options/test/mambair/)
  - [`options/test/mambairv2/`](mambair_6_my/options/test/mambairv2/)

训练或测试前，应先检查 YAML 文件中的数据集路径、预训练权重路径、输出目录、放大倍率和 GPU 设置。不同阶段生成的日志、权重和结果应与配置文件名称对应保存，避免混淆正式实验与消融实验。

## 对比实验

[`comparative experiment/`](<comparative experiment/>) 保存论文正式对比实验使用的模型代码、配置和部分实验产物。

| 目录 | 方法 |
| --- | --- |
| [`EDSR,RDN/`](<comparative experiment/EDSR,RDN/>) | EDSR、RDN |
| [`VDSR/`](<comparative experiment/VDSR/>) | VDSR |
| [`RGT/`](<comparative experiment/RGT/>) | RGT |
| [`FAT/`](<comparative experiment/FAT/>) | FAT |
| [`MaIR/`](<comparative experiment/MaIR/>) | MaIR |
| [`mambair,mambairv2/`](<comparative experiment/mambair,mambairv2/>) | MambaIR、MambaIRv2 |

该目录用于保留基线模型的独立工程结构。进行对比时，应尽量统一以下设置：

- 训练集、验证集和测试集划分；
- 超分辨率退化方式及放大倍率；
- RGB 或 Y 通道评价方式；
- 图像边界裁剪规则；
- PSNR、SSIM 等指标的实现；
- 输入输出文件命名和结果保存格式；
- 参数量、FLOPs、显存占用和推理速度的统计口径。

不同模型可能依赖不同版本的 Python、PyTorch、CUDA 或第三方算子，因此不建议强行使用同一个环境覆盖全部对比方法。应优先保留各子项目可正常运行的独立环境，并记录最终论文结果所使用的实际配置。

## 研究代码

[`research/`](research/) 用于存放阅读、研究和原型验证过程中使用的代码与论文资料。这里的内容不一定直接进入最终对比实验，也不应默认视为论文最终实现。

当前包含：

| 目录 | 主要用途 |
| --- | --- |
| [`BasicSR-master/`](research/BasicSR-master/) | 熟悉和修改 BasicSR 训练框架 |
| [`HAT/`](research/HAT/) | 研究基于注意力的图像超分辨率结构 |
| [`SwinIR/`](research/SwinIR/) | 研究 Swin Transformer 图像恢复方法 |
| [`MSDAN/`](research/MSDAN/) | 研究多尺度或相关超分辨率结构 |
| [`MaIR/`](research/MaIR/) | 研究 Mamba 类图像恢复方法 |
| [`EFMSR-codeandpaper/`](research/EFMSR-codeandpaper/) | 频域或高效超分辨率方向的代码与论文材料 |

研究代码可以用于：

1. 阅读已有方法的网络结构和训练流程；
2. 验证模块是否适合迁移到主模型；
3. 比较不同特征提取、频域建模和重建策略；
4. 开展小规模原型实验；
5. 为论文方法设计和消融实验提供依据。

验证有效且需要进入正式实验的修改，应整理到 [`mambair_6_my/`](mambair_6_my/) 中，并使用独立配置记录，避免直接在研究仓库中形成无法追踪的最终结果。

## 数据

[`data/`](data/) 用于在本地保存以下数据：

| 数据目录 | 说明 |
| --- | --- |
| `data/AID/` | AID 遥感场景数据 |
| `data/DIOR_test/` | DIOR 相关测试数据 |
| `data/DOTA_test/` | DOTA 相关测试数据 |

数据目录中可能包含 HR、LR、裁剪图像或特定实验生成的数据版本。实际数据不上传到 GitHub，说明见 [`data/README.md`](data/README.md)。运行实验前，以所用 YAML 配置中的 `dataroot_gt`、`dataroot_lq` 等字段为准，不要仅根据目录名称推断训练或测试用途。

建议记录每个正式实验的数据版本、划分方式、退化方式和随机种子。若后续加入较大的原始数据集，应优先在仓库外统一保存，并在配置文件中引用，避免 Git 仓库持续膨胀。

## 研究与论文工具

[`tools/`](tools/) 用于连接模型实验与论文写作流程。

### 指标评价与数据处理

- [`evaluate_sr_y.py`](tools/evaluate_sr_y.py)：在 Y 通道等统一设置下评价超分辨率结果。
- [`paired_image_dataset_fix.py`](tools/paired_image_dataset_fix.py)：处理或修复成对图像数据读取问题。
- [`image read fault.md`](<tools/image read fault.md>)：记录图像读取故障及相关处理信息。

### Q1/Q2/Q3 分析

[`tools/Q1Q2Q3analysis/`](tools/Q1Q2Q3analysis/) 保存面向论文研究问题的分析脚本，包括：

- AID 数据频率分组；
- 保真度与感知质量评价；
- 不同频率组增益分析；
- 统计工作簿生成；
- 研究问题和分析流程说明。

详细说明见 [`Q1Q2Q3analysis.md`](tools/Q1Q2Q3analysis/Q1Q2Q3analysis.md)。

### 论文可视化

[`tools/visualization/`](tools/visualization/) 保存定性对比和论文图表材料，包括：

- 局部区域放大对比；
- 真实遥感图像局部对比；
- 频域及功率谱密度分析；
- 高频残差与 Sobel 误差图；
- 统计 CSV、接触表和论文候选图片。

可视化材料的总说明见 [`DFM-Mamba_实验可视化与论文材料说明.md`](<tools/visualization/DFM-Mamba_实验可视化与论文材料说明.md>)。

## 推荐实验工作流

### 1. 确定实验目的

先区分实验类型：

- 主模型实验：验证最终方法的整体性能；
- 消融实验：验证具体模块、方向、损失或频域设计；
- 对比实验：与已有方法在统一设置下比较；
- 研究实验：快速验证尚未进入主模型的想法；
- 论文分析：生成分组指标、定性图和频域分析材料。

### 2. 检查数据与配置

确认数据路径、放大倍率、训练裁剪尺寸、验证频率、预训练权重和输出路径。正式运行前，将本次实验目的写入配置文件名或实验名称中。

### 3. 训练或测试

- 主模型从 [`mambair_6_my/`](mambair_6_my/) 运行；
- 基线模型从 [`comparative experiment/`](<comparative experiment/>) 中对应的独立目录运行；
- 尚未确定的结构先在 [`research/`](research/) 中验证。

具体命令应以各工程 README 和实际配置为准。运行后保留配置、日志、权重、结果图和指标文件之间的对应关系。

### 4. 统一评价

使用一致的颜色空间、裁边规则和指标实现重新评价各模型结果。必要时使用 [`evaluate_sr_y.py`](tools/evaluate_sr_y.py) 对输出进行统一处理，避免直接混用不同上游仓库报告的指标。

### 5. 结果分析与论文制图

使用 [`tools/Q1Q2Q3analysis/`](tools/Q1Q2Q3analysis/) 开展分组和研究问题分析，使用 [`tools/visualization/`](tools/visualization/) 生成局部对比、真实场景对比、频域图和高频残差图。

### 6. 归档实验

每个需要进入论文的实验至少应保留：

- 使用的代码版本；
- 完整 YAML 配置；
- 数据集及划分说明；
- 随机种子和运行环境；
- 训练或测试日志；
- 模型权重；
- 原始输出图像；
- 统一评价结果；
- 对应的论文表格或图编号。

## 维护注意事项

1. **区分三个代码层级。** `mambair_6_my` 是主模型，`comparative experiment` 是正式对比，`research` 是研究与原型代码。
2. **不要随意覆盖上游 README。** 子项目原始说明包含各自的安装方法、许可证和引用信息。
3. **配置文件是实验记录的一部分。** 修改重要配置时应另存新文件，并使用可辨识的实验名称。
4. **统一评价口径。** 论文表格中的结果应由相同的数据、颜色空间、裁边和指标代码产生。
5. **谨慎管理大文件。** 数据集、权重、日志和结果图会快速增大仓库体积，后续可考虑使用仓库外数据目录或 Git LFS。
6. **保留来源与引用。** 使用或修改外部模型时，应保留其许可证、原始仓库信息和论文引用。

## 文稿

当前论文文稿保存在仓库根目录的 [`小论文-720版.docx`](小论文-720版.docx)。论文中的表格、图像和结论应能够追溯到本仓库中的实验配置、评价结果与可视化材料。
