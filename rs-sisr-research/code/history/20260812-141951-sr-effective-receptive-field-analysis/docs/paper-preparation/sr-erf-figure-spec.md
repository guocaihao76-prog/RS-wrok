# SR 有效感受野对比图规范

## Purpose

- Reader takeaway：在相同输入样本、中心输出目标和归一化协议下，不同超分辨率模型呈现不同的输入梯度能量分布。
- Paper claim supported：最终模型能够利用更广泛或更结构化的输入上下文；该图只提供行为证据，不单独证明性能提升或因果机制。
- Figure type：quantitative analysis / heatmap comparison。
- Final placement and format：实验分析章节，双栏横向图；PDF/SVG 为主，PNG 仅作预览。

## Evidence and scope

- Verified sources：用户提供的参考图；当前仓库模型配置与 checkpoint；固定数据清单；本任务生成的 `.npz`、`.json`、`.csv`。
- Reference implementation：RepLKNet 官方 ERF 工具的中心输出梯度聚合思想，MIT License；本项目重新实现 SR 专用协议。
- Not shown：理论感受野、注意力权重、频谱能量或目标检测性能。
- Open decisions：`[AUTHOR: 最终比较模型、checkpoint、遥感测试图目录、图编号和期刊版式]`。

## Panels and content

| Panel | Message | Verified elements | Source | Labels/caption text |
| --- | --- | --- | --- | --- |
| 每个模型热图 | 输入像素对中心 SR 输出块的归一化梯度贡献 | 聚合 ERF 矩阵、统一色标 | `.npz` + `.json` | 热图下方的粗体模型名 |
| 共享 colorbar | 所有模型使用同一显示范围 | 跨模型共享 robust maximum | 绘图脚本 | Normalized gradient energy |
| 指标表/CSV | 避免仅凭颜色判断 | ERF50/80/90/95 radius、center-square side、entropy、RMS radius | 汇总 JSON/CSV | 同协议统计 |

## Visual grammar

- Reading order：left-to-right。
- Color meaning：低梯度能量为浅黄，高梯度能量为蓝绿；所有面板共享色标。
- Shape meaning：热图不叠加轮廓或边框，避免遮挡真实梯度分布；ERF90 等定量值保留在配套 CSV/JSON。
- Typography：Times New Roman 优先，缺失时使用 DejaVu Serif；最终字号不低于 8 pt。
- Accessibility：模型名不依赖颜色；色条带数值刻度，定量指标另存于 CSV/JSON。

## Reproducibility

- Figure generator：`scripts/sr_erf.py`。
- Model manifest：YAML，逐模型记录 label、config、checkpoint、param key 和 strict load。
- Data source：图像文件夹或显式文本清单，排序后截取；每个模型必须使用相同清单。
- Random seed：默认 10；输入使用确定性的中心裁剪，seed 同时固定模型运行中的随机源。
- Raw outputs：每模型 `.npz` 与 `.json`，汇总 `summary.csv`、`summary.json`。
- Export：`erf_comparison.pdf`、`erf_comparison.svg`、`erf_comparison.png`。

## Caption draft

不同超分辨率模型的有效感受野可视化。对相同的低分辨率遥感图像，计算中心高分辨率输出块关于输入像素的绝对梯度，逐图 L1 归一化后求平均。所有模型采用相同输入尺寸、样本清单、中心目标与共享色标。更宽的分布表示中心重建对更大输入范围保持梯度敏感性，但不单独等同于更高的重建质量。

## QA

- [ ] 每个模型严格加载对应 checkpoint，missing/unexpected keys 为零或有显式记录。
- [ ] 同一数据清单、裁剪、输入尺寸、色彩范围和目标定义。
- [ ] 每张图先归一化再平均，避免高梯度样本主导。
- [ ] 原始矩阵和全部协议字段随图保存。
- [ ] PDF/SVG/PNG 均由同一命令生成。
- [ ] 图注不把 ERF 分布写成性能因果证明。
