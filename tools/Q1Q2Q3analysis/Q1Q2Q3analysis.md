## 3. AID 保真度与感知质量结果

在 900 张严格配对的 AID 图像上，结果如下：

| 指标 | MambaIR | Ours6 | 变化与判断 |
|---|---:|---:|---|
| PSNR ↑ | 31.192284 | 31.207143 | +0.014859 dB |
| SSIM ↑ | 0.823486 | 0.824019 | +0.000533 |
| LPIPS ↓ | 0.292913 | 0.293264 | Ours6 略差 |
| DISTS ↓ | 0.171782 | 0.171882 | 基本相当 |
| NIQE ↓ | 6.522593 | 6.510253 | 略好，但置信区间跨零 |
| CLIPIQA ↑ | 0.375020 | 0.366795 | Ours6 变差 |
| MUSIQ ↑ | 49.226395 | 49.650683 | Ours6 改善 |
| MANIQA ↑ | 0.300481 | 0.300027 | Ours6 略差 |

当前证据支持：

> DFM-Mamba 略微改善了像素保真度，但感知质量结果混合，不能声称全面改善感知质量。

需要注意：

- 旧测试日志使用 BGR 张量计算 LPIPS，得到 MambaIR `0.293494`、Ours6 `0.293864`。
- 按正确 RGB 协议计算的 LPIPS 为表中数值。
- MANIQA 当前采用整图缩放至 \(224\times224\)、`test_sample=1`，不能直接与 FiDeSR 默认多裁剪协议横向比较。

## 4. Q1/Q2/Q3 频率复杂度分析

Q1、Q2、Q3 由 HR 图像的 Sobel 高频复杂度独立确定，数量为：

| 分组 | 数量 | 含义 |
|---|---:|---|
| Q1 | 225 | 低频复杂度最低 |
| Q2 | 450 | 中等频率复杂度 |
| Q3 | 225 | 高频复杂度最高 |

平均逐图 PSNR 增益为：

| 分组 | 平均 ΔPSNR | 正收益比例 | Grad/HF reduction |
|---|---:|---:|---:|
| Q1 | +0.0085 dB | 62.7% | -0.11 / +0.57 ×10⁻⁵ |
| Q2 | +0.0137 dB | 60.9% | +0.65 / +1.61 ×10⁻⁵ |
| Q3 | +0.0236 dB | 69.8% | +3.92 / +5.78 ×10⁻⁵ |
| Overall | +0.0149 dB | 63.6% | +1.28 / +2.39 ×10⁻⁵ |

配对 bootstrap 95% 置信区间：

- Q1：\([-0.0059,+0.0225]\) dB；
- Q2：\([+0.0053,+0.0217]\) dB；
- Q3：\([+0.0114,+0.0362]\) dB；
- Overall：\([+0.0086,+0.0212]\) dB。

连续相关分析结果为：

\[
\rho=0.0645,\qquad p=0.0530.
\]

控制 AID 场景类别后的结果为：

\[
\rho=0.0604,\qquad p=0.0757.
\]

严格结论为：

> DFM-Mamba 在高频复杂组上取得了更大的平均收益，但频率复杂度不足以预测逐图收益，不支持“复杂度越高、收益必然越大”的单调关系。

采用“细节残差”还是“组级增量”不会改变 Sobel 相关性。更直接的机制证据应来自：

- 组级增量与完整特征的高频能量比例比较；
- 完整特征与组级增量调制的同配置消融；
- Grad-MAE 和 HF-MAE；
- 高频区域细节缺失误差 \(E_{\mathrm{miss}}\)；
- 平滑区域伪高频误差 \(E_{\mathrm{over}}\)；
- 空间权重在高、低梯度区域中的分布差异。


### 9.2 Q-only 分析

路径：

`D:\data\AID_dataset\val_quartiles_sobel\analysis_ours6_vs_mambair_q_only`

主要内容：

- `data/q_per_image_metrics.csv`
- `data/q_group_summary.csv`
- `data/q_statistics.csv`
- `data/q_frequency_results.xlsx`
- `figures/q_frequency_analysis.png/.pdf`
- `qualitative/q_objective_crops.png/.pdf`
- `report/analysis_report.md`
