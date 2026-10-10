# AID x4 超分辨率模型有效感受野对比（2026-08-14）

## 实验结论与适用范围

EDSR、RDN、SwinIR、RGT、FAT 已在完全相同的 AID x4 协议下完成有效感受野（ERF）测量。五个 checkpoint 均严格加载，missing keys 与 unexpected keys 均为 0；每个模型均使用同一组 900 张 AID 验证集 LR 图像。

当前合成图中的 `Ours` 来自 `net_g_115000.pth` 和 `train_EFMSRv2_SFB_AID_x4.yml`，即此前的 SFB-only 实验版本。若论文最终模型改为“异构专家 + EG-SFB + MEPA”，必须用最终 checkpoint 重测 `Ours`，再替换论文图；不能把当前 Ours 面板宣称为最终模型结果。

## 固定协议

- 数据：`D:/data/AID_dataset/val/LR`，递归排序后的全部 900 张图。
- 输入：每张图确定性中心裁剪为 64×64 LR；模型输出为 256×256 HR。
- 目标：中心 4×4 HR 输出块在 batch、通道和空间维求均值。
- 梯度：目标对 RGB 输入的绝对梯度，通道求和。
- 聚合：每张梯度图先做单位 L1 归一化，再对 900 张图求算术平均。
- 随机种子：10；设备：NVIDIA GeForce RTX 4060 Laptop GPU。
- 软件：Python 3.10.16，PyTorch 2.5.1+cu121，NumPy 1.25.2。
- 可视化：六个面板共享 YlGn 色标与显示范围；热图不叠加边框或轮廓。

FAT 的窗口尺度要求输入尺寸为 12 的倍数，因此其适配器复用了仓库推理逻辑：RGB `[0,1]` 先变换至 `[-1,1]`，64×64 LR 在右侧与下侧可微反射补边至 72×72，输出再裁回 256×256。该处理不改变外部 ERF 输入域，但论文方法说明中必须披露。

## 定量结果

| 模型 | 参数量 | ERF50 半径 | ERF80 半径 | ERF90 半径 | ERF95 半径 | RMS 半径 | 归一化熵 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EDSR | 1,517,595 | 2.915 | 6.519 | 8.746 | 10.794 | 5.254 | 0.620 |
| RDN | 22,271,107 | 4.301 | 8.515 | 10.977 | 13.509 | 6.639 | 0.680 |
| SwinIR | 11,900,199 | 2.915 | 8.746 | 14.230 | 20.012 | 8.571 | 0.663 |
| RGT | 13,365,543 | 2.915 | 15.890 | 25.894 | 30.602 | 12.880 | 0.703 |
| FAT | 19,590,992 | 2.915 | 28.609 | 32.627 | 36.201 | 18.840 | 0.740 |
| Ours（当前 SFB-only） | 14,757,819 | 4.301 | 16.325 | 24.910 | 30.635 | 13.147 | 0.750 |

半径单位均为 LR 像素。更大的 ERF 表示中心重建对更广输入区域保持梯度敏感，不等价于更高 PSNR、SSIM、LPIPS，也不能单独证明性能提升或模块因果性。

## 权重与严格加载记录

| 模型 | checkpoint | SHA-256 |
| --- | --- | --- |
| EDSR | `EDSR,RDN/experiments/edsr_x4_aid/model/model_best.pt` | `1F02B84C20E77B9ABDDA3670AB0FB5A32D408F71A6856A0F81FFA5BE69BE82AB` |
| RDN | `EDSR,RDN/experiments/rdn_x4_aid/model/model_best.pt` | `C455A547C70C627730DCA8F4C0593E8610EA18F446F3EDBE75382D38671C3AB0` |
| SwinIR | `SwinIR/.../experiments/swinir_models/420000_E.pth` | `B21B9995DE1DAAA54206100C1D256A644AB678B38C76495971A4A0EDB40E6173` |
| RGT | `RGT/experiments/models/net_g_245000.pth` (`params`) | `9FFF0D73232BB2165147D554FC576AE8BF48D36C8E2A298F63D5807D9C22E5B9` |
| FAT | `FAT/experiments/best.pth` | `37F8C4DADB9A887F604A5A181372345E9A9D44E4D5776D654921CA0B194F566D` |

所有相对路径均以 `C:/Users/64867/Documents/GitHub/RS-wrok/comparative experiment` 为根目录。

## 论文产物

结果目录：`C:/Users/64867/Desktop/results/sr_erf_aid_x4`

- `erf_comparison.pdf`：论文优先使用的矢量图。
- `erf_comparison.svg`：可编辑矢量图。
- `erf_comparison.png`：预览图。
- `summary.csv`、`summary.json`：定量汇总。
- `<model>.npz`：聚合梯度图和全部 900 张逐样本梯度图。
- `<model>.json`：模型、checkpoint 哈希、图像清单、协议、环境、命令与指标。

## 复现命令

每个外部仓库应独立启动进程，以避免不同项目的同名 Python 包相互污染：

```powershell
$models = @('EDSR', 'RDN', 'SwinIR', 'RGT', 'FAT')
foreach ($model in $models) {
  C:/ProgramData/anaconda3/envs/resshift/python.exe scripts/sr_erf.py measure `
    --manifest options/analysis/sr_erf_models.yml `
    --model-label $model `
    --output-dir C:/Users/64867/Desktop/results/sr_erf_aid_x4 `
    --device cuda
}
```

合成图：

```powershell
C:/ProgramData/anaconda3/envs/resshift/python.exe scripts/sr_erf.py plot `
  --measurements `
    C:/Users/64867/Desktop/results/sr_erf_aid_x4/edsr.json `
    C:/Users/64867/Desktop/results/sr_erf_aid_x4/rdn.json `
    C:/Users/64867/Desktop/results/sr_erf_aid_x4/swinir.json `
    C:/Users/64867/Desktop/results/sr_erf_aid_x4/rgt.json `
    C:/Users/64867/Desktop/results/sr_erf_aid_x4/fat.json `
    C:/Users/64867/Desktop/results/sr_erf_aid_x4/ours.json `
  --output-dir C:/Users/64867/Desktop/results/sr_erf_aid_x4 `
  --cmap YlGn
```

