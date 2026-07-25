# DFM-Mamba 实验可视化与论文材料说明

本文档整理当前 DFM-Mamba 论文实验、可视化结果、表格修订和后续待确认事项，便于后续继续写作、复现实验或交接给其他线程使用。所有数值和结论均来自当前已生成的脚本、CSV 或文档修订过程，不额外补写未验证结果。

## 1. 已生成的主要脚本

当前工作区：

```text
C:\Users\64867\Documents\超分论文
```

已生成或使用的关键脚本如下：

```text
generate_true_remote_sensing_local_visuals.py
generate_frequency_domain_visuals.py
generate_highfreq_residual_visuals.py
revise_docx_tables.py
```

其中：

- `generate_true_remote_sensing_local_visuals.py` 用于真实世界 NWPU-RESISC45 无参考评价与局部可视化。
- `generate_frequency_domain_visuals.py` 用于合成退化样本的 PSD 频域可视化。
- `generate_highfreq_residual_visuals.py` 用于 detail residual map 与 Sobel edge error map。
- `revise_docx_tables.py` 用于统一 Word 论文中的表格格式、修正表格数据和表后解释。

## 2. 真实世界无参考评价与局部可视化

输入目录：

```text
C:\Users\64867\Desktop\实验结果最新\NWPU-RESISC45图片对比
```

已确认方法文件夹：

```text
SR_Bicubic
edsr
rdn
swinir
rgt
mambair
mair
ours
LQ
```

该真实世界数据没有 HR 文件夹，因此不能计算 PSNR、SSIM 或 edge error to HR，也不能在最终图中放真正 HR。LQ 只作为真实低质输入参照，图中标注为 `LQ Input`。

输出目录：

```text
C:\Users\64867\Desktop\实验结果最新\图片对比_真实遥感局部可视化
```

主要输出文件：

```text
common_samples.csv
nriqa_per_image.csv
nriqa_summary.csv
metric_status.json
true_crop_stats.csv
true_top9.csv
selected_top9_contact_sheet.png
figures/
```

已确认结果：

- 严格共同样本数为 27。
- `pyiqa` 在 `basicsr` 环境中可用。
- NIQE 使用 CPU 计算。
- CLIPIQA 和 MANIQA 使用 CUDA 计算。
- `metric_status.json` 中三项指标均可用，缺失指标为空。

真实世界表格中的 DFM-Mamba 结果来自 `nriqa_summary.csv`：

| Method | NIQE↓ | CLIPIQA↑ | MANIQA↑ |
|---|---:|---:|---:|
| DFM-Mamba | 7.431 | 0.465 | 0.234 |

对应论文说明应强调：

真实世界数据无 HR/GT，因此本文不使用全参考指标，而采用 NIQE、CLIPIQA 和 MANIQA 进行无参考评价，并结合局部可视化判断结构连续性、纹理自然度和伪纹理风险。

## 3. 真实世界可视化版式

最终局部对比图采用 3×3 排列：

```text
Bicubic | EDSR  | RDN
SwinIR  | RGT   | MambaIR
MaIR    | Ours  | LQ Input
```

版式要求：

- 左侧放 Ours overview，并用红框标出 crop。
- 右侧放 3×3 局部放大图。
- Ours 使用红色边框突出。
- LQ 使用深灰边框，并标注为 `LQ Input`，避免被误认为 HR。
- LQ 为 128×128，可视化前 bicubic 放大到 512×512 后再裁剪。

## 4. 频域 PSD 可视化

输入目录：

```text
C:\Users\64867\Desktop\实验结果最新\图片对比
C:\Users\64867\Desktop\实验结果最新\图片对比_局部可视化
```

输出目录：

```text
C:\Users\64867\Desktop\实验结果最新\图片对比_频域可视化
```

主要输出：

```text
mean_selected_crop_psd.png
mean_selected_crop_psd_highfreq.png
mean_selected_full_image_psd.png
frequency_overview_contact_sheet.png
frequency_psd_stats.csv
psd_curves_crop/
psd_curves_full/
fft_spectrum_grids/
overview_psd_panels/
```

PSD 计算逻辑：

```text
1. 对灰度图或局部 crop 计算 2D FFT。
2. 使用 fftshift 将零频移到中心。
3. 计算功率谱密度：abs(F)^2 / 图像像素数。
4. 对 2D PSD 做径向平均，得到一维 PSD 曲线。
5. 使用 10 * log10 转为 dB。
```

注意事项：

示例代码中使用 `xlim(400, 600)`，但当前局部 crop 尺寸为 48 或 64，512×512 整图的最大径向频率也不到 400，因此已改为更合理的归一化频率轴。`mean_selected_crop_psd_highfreq.png` 是更适合论文展示的高频段放大图。

论文可写：

频域 PSD 曲线用于比较不同方法在局部高频区域的能量恢复情况。DFM-Mamba 的曲线在中高频段相对 Bicubic 和部分基线保持更高响应，说明其细节频域调制能够增强局部边缘与纹理频率成分。但需要避免写成“完全恢复 HR 频谱”，因为 HR 高频能量在部分区域仍明显更高。

## 5. 高频残差与 Sobel 边缘误差可视化

输出目录：

```text
C:\Users\64867\Desktop\实验结果最新\图片对比_高频残差可视化
```

主要输出：

```text
detail_residual_maps/
sobel_error_maps/
detail_residual_contact_sheet.png
sobel_error_contact_sheet.png
highfreq_residual_stats.csv
highfreq_residual_summary.csv
```

Detail residual map 使用最终输出层面的代理定义：

```text
M_R = mean(|I_SR - I_Bicubic|)
```

这不是网络中间层真实的：

```text
D_i = S_i - X_i^{2D}
```

因为当前文件夹中没有保存中间层特征。当前图只能说明最终输出相对于 Bicubic 输入补偿了哪些细节区域。

Sobel edge error 使用：

```text
E_edge = |Sobel(I_SR) - Sobel(I_HR)|
```

已统计结果：

| 指标 | MambaIR | DFM-Mamba |
|---|---:|---:|
| 平均 Sobel edge error | 67.14 | 59.66 |

平均降低约：

```text
11.88%
```

论文可写：

DFM-Mamba 在选中局部区域上取得更低的 Sobel 边缘误差，说明其高频补偿并非单纯增加锐度，而是在道路细线、建筑边缘、飞机轮廓等结构区域中更接近 HR 的边缘响应。Detail residual map 进一步显示，DFM-Mamba 的残差响应主要集中在真实边缘和纹理区域，而不是平滑区域的随机增强。

## 6. LAM / 感受野可视化建议

是否需要做：

建议做一张作为解释性补充，但不是主实验必需。

当前已有较完整证据链：

```text
定量指标
局部可视化
PSD 频域曲线
detail residual map
Sobel edge error map
```

LAM 或有效感受野图适合补充说明：

- DFM-Mamba 是否利用更广的上下文信息。
- DFM-Mamba 是否关注道路、建筑边缘、纹理等结构相关区域。
- 频域细节补偿是否与上下文建模能力有关。

建议图形式：

```text
HR crop | MambaIR attribution | DFM-Mamba attribution | Difference / DI
```

或：

```text
LR/Bicubic crop | HR crop | MambaIR LAM | DFM-Mamba LAM | DI
```

论文定位：

LAM / ERF 不建议作为主实验，只作为可解释性补充。主论证仍以定量指标、局部对比、PSD、残差图和 Sobel error 为核心。

## 7. Word 论文表格修订

原始文档：

```text
C:\Users\64867\Desktop\研究\小论文2\小论文_方法优化润色版_标题优化版.docx
```

修订版文档：

```text
C:\Users\64867\Desktop\研究\小论文2\小论文_方法优化润色版_表格统一修订版.docx
```

表格修订内容：

- 统一表格样式为 `Table Grid`。
- 统一表头底色、字体、字号、边框、内边距和列宽。
- 原文实际有 7 个 Word 表格，但题名只有 6 个；已将连续出现的两个“表 5”合并为一个表。
- 修正真实世界表中的 SwinIR、DFM-Mamba 数值。
- 修正 `LIPIQA` 为 `CLIPIQA`。
- 为真实世界表补充注释：真实世界无参考评价基于 27 个严格共同样本计算；NIQE 越低越好，CLIPIQA 和 MANIQA 越高越好。
- 修改表 4、表 5、表 6 后续解释，使其与表中数据一致。

已发现并处理的问题：

- 表 5 第一列过窄，导致 `MambaIR` 和 `freq_layers` 被拆行过多。后续已将方法名改短，例如 `Full-feature`、`Detail-residual`、`last_one`、`last_half`、`all`。
- 已设置表格固定布局、取消单元格间距，并设置表头跨页重复。

待进一步复查：

- 最后一次重新生成 DOCX 和 PDF 后，需要继续检查第 13 到第 18 页页面 PNG，确认表 5 修改后的渲染效果是否完全正常。

## 8. 待确认风险项

以下内容不应在论文中写成最终确定结论，除非进一步核验：

1. 表 5 中 `Full-feature DWT`、`last_one`、`last_half` 的 PSNR 均为 `30.2058`，该数值看起来可能是占位或复用，需要确认真实实验来源。

2. `freq_layers=last_half` 的 FLOPs 原文为 `29.66`，已按明显漏位修正为 `293.66`，但最好使用复杂度脚本或原始实验记录重新确认。

3. 高频残差图中的 `Detail residual` 是最终图像输出层面的代理可视化，不是中间层真实 `D_i`。论文中必须明确其定义为：

```text
mean(|I_SR - I_Bicubic|)
```

4. 真实世界评价没有 HR，因此不能使用 PSNR、SSIM、Sobel error to HR，也不能把 LQ 写成 HR。

## 9. 推荐论文叙述主线

建议实验和可视化部分形成如下逻辑：

```text
1. 合成退化定量结果证明 DFM-Mamba 在 PSNR 和 SSIM 上优于强 Mamba 基线。
2. 复杂度表说明性能提升不是依赖显著增加参数量或 FLOPs。
3. 消融实验说明 detail-residual DWT 比 full-feature DWT 更符合低扰动细节补偿目标。
4. PSD 曲线说明 DFM-Mamba 在中高频段具有更充分的频率响应。
5. Detail residual map 说明 DFM-Mamba 的细节补偿集中在真实边缘和纹理区域。
6. Sobel error map 说明 DFM-Mamba 降低了与 HR 的边缘结构误差。
7. 真实世界无参考评价说明 DFM-Mamba 在无 HR 场景下仍保持较好的感知质量与结构连续性。
8. LAM / ERF 可作为补充，说明模型是否利用更合理的上下文区域。
```

这一主线可以支撑论文核心观点：

DFM-Mamba 的收益不是简单锐化或堆叠参数，而是通过细节残差级频域调制，在较小额外计算代价下更有针对性地补偿遥感图像中的高频边缘、细线和纹理结构。
