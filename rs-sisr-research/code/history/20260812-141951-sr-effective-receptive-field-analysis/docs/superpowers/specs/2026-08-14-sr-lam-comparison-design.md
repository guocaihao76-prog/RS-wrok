# SwinIR、RGT、FAT 与 SFB-only 模型的 LAM 对比设计

## 目标

在完全一致的 AID x4 输入、局部输出区域和 LAM 参数下，对 SwinIR、RGT、FAT 与当前 SFB-only 模型进行局部归因分析。实验输出必须包含可复算的 Local Attribution Map、KDE Area of Contribution、Diffusion Index、SR 输出和完整来源记录，供论文分析章节使用。

本实验属于模型行为诊断。LAM 和 DI 描述模型对指定局部重建任务所利用输入像素的空间分布，不单独证明 PSNR、SSIM、LPIPS 提升，也不构成模块性能的因果证据。

## 科学定义

实现以 Gu 和 Dong 的 CVPR 2021 论文及官方 Demo 为准：

- 论文：https://arxiv.org/abs/2011.11036
- 官方 Demo：https://github.com/X-Lowlevel-Vision/LAM_Demo
- 官方路径积分实现：https://raw.githubusercontent.com/X-Lowlevel-Vision/LAM_Demo/main/SaliencyModel/BackProp.py
- 官方局部高频目标：https://raw.githubusercontent.com/X-Lowlevel-Vision/LAM_Demo/main/SaliencyModel/attributes.py

非官方现代 PyTorch 重构仅用于兼容性参考，不作为公式来源：https://github.com/fengyanzi/Local-Attribution-Map-for-Super-Resolution

对于 RGB LR 输入 `x`，渐进高斯路径使用 `fold=50` 个积分点。高斯标准差从 `sigma=1.2` 线性下降至 0，离散核尺寸为 `5×5`。第 `i` 个路径图像及其路径导数分别为：

```text
lambda_i(x)  = K(sigma_i) * x
dlambda_i/dα = fold × [K(sigma_i) - K(sigma_{i-1})] * x
```

其中 `*` 表示逐通道二维卷积。每个路径点执行一次模型前向与反向，局部归因结果为：

```text
A = mean_i [ (∂T(f(lambda_i(x))) / ∂lambda_i) ⊙ (dlambda_i/dα) ]
```

目标 `T` 不是 ROI 内像素强度，而是 ROI 内 SR 输出的局部高频幅值之和：

```text
dy = (y[:, :, :-1, :] - y[:, :, 1:, :])²
dx = (y[:, :, :, :-1] - y[:, :, :, 1:])²
T(y) = sum_ROI sqrt(dy[:, :, :, :-1] + dx[:, :, :-1, :])
```

可视化归因强度使用 `abs(sum_channels(A))`，并仅为显示缩放到 `[0,1]`。原始有符号三通道归因必须保存在 NPZ 中，DI 不得从着色图、KDE 图或经过平方根增强的显示图计算。

令 `g_i` 为原始二维绝对归因图的第 `i` 个像素，`n` 为像素数，`ḡ` 为均值，则：

```text
G  = sum_i sum_j |g_i - g_j| / (2 n² ḡ)
DI = (1 - G) × 100
```

实现可使用与双重求和严格等价的排序公式降低复杂度，但测试必须与直接公式在小数组上数值一致。零总归因、NaN 或 Inf 属于实验失败，不得输出伪 DI。

## 数据与固定 ROI

所有模型共享由同一 HR 图像生成的同一 Bicubic LR。HR 首先裁剪至宽高可被 4 整除，再使用 Pillow Bicubic 一次性降采样。严禁直接复用来源不明的 LR 或对已有 LR 再次降采样。

| 图像 | HR 路径 | HR ROI `(x,y,w,h)` | LR 等价区域 | 内容 |
| --- | --- | --- | --- | --- |
| airport_102 | `D:/data/AID_dataset/val/HR/airport_102.png` | `(360,180,32,32)` | `(90,45,8,8)` | 飞机机身、机翼与停机坪边缘 |
| parking_104 | `D:/data/AID_dataset/val/HR/parking_104.png` | `(108,328,32,32)` | `(27,82,8,8)` | 小车辆、停车线与阴影 |
| playground_104 | `D:/data/AID_dataset/val/HR/playground_104.png` | `(216,200,32,32)` | `(54,50,8,8)` | 球场中心圆与规则线条 |

ROI 坐标为 HR/SR 输出坐标，采用左闭右开范围 `[x,x+w) × [y,y+h)`。三组坐标和边长均能被 4 整除。

## 模型与预处理

模型构造和 checkpoint 复用 `scripts/sr_erf_comparative_models.py` 与 `options/analysis/sr_erf_models.yml` 中已经验证的条目，仅选择：

- SwinIR：`420000_E.pth`。
- RGT：`net_g_245000.pth` 的 `params`。
- FAT：`best.pth`，保留仓库推理阶段的 `[0,1] → [-1,1]` 归一化、补边和输出反归一化。
- Ours：当前 SFB-only 的 `net_g_115000.pth` 与 `train_EFMSRv2_SFB_AID_x4.yml`。

每个模型必须 `strict=True` 加载，missing keys 和 unexpected keys 均为 0。模型使用 `eval()`，不使用 AMP，不改变权重或 MeanShift，不对梯度做后处理补救。四个模型分别在独立 Python 进程执行，避免 `models`、`basicsr` 等同名包缓存污染。

FAT 对 128×128 LR 输入无需额外补边，因为 128 不能被其 12 倍数窗口整除。其现有可微适配器会反射补边至 132×132，并把 SR 输出裁回 512×512。归因变量仍是原始 128×128 LR；补边属于模型推理映射的一部分，必须记录在证据中。

## 软件结构

新增三个相互独立的单元：

1. `scripts/sr_lam_core.py`：只包含高斯核、渐进模糊路径、局部高频目标、路径积分、Gini/DI、KDE 与数值校验。它不负责模型导入或命令行。
2. `scripts/sr_lam.py`：读取 YAML，准备 HR/LR，调用现有模型构造器，运行单模型 LAM，保存证据，并从已有结果生成比较图和表格。
3. `options/analysis/sr_lam_models.yml`：记录四个模型、三个 HR/ROI、LAM 参数、设备和输出目录。路径允许命令行覆盖，但正式结果必须保存最终解析值。

测试集中在 `tests/test_sr_lam.py`。LAM 不修改模型代码、训练配置、checkpoint 或现有 ERF 数值。

## 命令行与数据流

测量命令每次只接收一个模型标签：

```powershell
python scripts/sr_lam.py measure `
  --manifest options/analysis/sr_lam_models.yml `
  --model-label SwinIR `
  --device cuda
```

程序依次执行：

```text
YAML → 校验 HR/ROI → HR Bicubic x4 生成 LR
     → strict 模型加载 → 50 点 Gaussian Blur Path
     → ROI 高频目标前向/反向 → 原始 LAM
     → abs channel-sum → DI + KDE
     → NPZ/JSON/PNG
```

绘图命令只读取已经完成的 JSON/NPZ，不重新运行模型：

```powershell
python scripts/sr_lam.py plot `
  --manifest options/analysis/sr_lam_models.yml `
  --output-dir C:/Users/64867/Desktop/results/sr_lam_aid_x4
```

若任一模型、任一路径点或任一 ROI 出现加载不兼容、错误输出尺寸、非有限输出、非有限梯度、零归因或路径数量不足，当前模型测量整体失败并返回非零退出码。已有其他模型结果不删除，也不将失败模型画入正式图。

## 原始证据与输出

每个“模型 × 图像”产生：

- `<model>/<image>.npz`：`attribution_chw`、`attribution_abs`、`kde_density`、`lr_rgb`、`sr_rgb` 与路径端点摘要。
- `<model>/<image>.json`：模型构造、checkpoint SHA-256、strict load 结果、HR SHA-256、Bicubic 设置、ROI、LAM 参数、DI、环境、运行命令、脚本/manifest SHA-256。
- `<model>/<image>_lam.png`：原始归因热图。
- `<model>/<image>_kde.png`：Area of Contribution。
- `<model>/<image>_sr.png`：模型 SR 输出。

汇总输出：

- `lam_comparison.pdf` 与 `lam_comparison.svg`：论文矢量图。
- `lam_comparison.png`：高分辨率预览。
- `di_summary.csv` 与 `di_summary.json`：三张图分别列出四模型 DI；不得把不同 ROI 的 DI 合成未经定义的总分。
- `lam_run_manifest.json`：本次所有输入、输出及其 SHA-256。

## 论文图规格

读者应从图中看到：针对相同遥感局部结构，不同 SR 模型利用 LR 输入信息的空间分布存在差异；DI 量化分布扩散程度，但不直接等于重建质量。

主图采用三组图像块，每组包含：HR 红框定位、LR 输入，以及按 `SwinIR → RGT → FAT → Ours (SFB-only)` 排列的 KDE Area of Contribution。每个模型面板下标注该 ROI 的 DI。四模型共享同一颜色映射和同一 KDE 显示范围；同一组中的定位图、LR 和模型面板严格空间对应。原始 LAM 可放入补充材料，避免主图信息过密。

正式导出 PDF/SVG。字体优先 Times New Roman，最终双栏宽度下文字不小于 8 pt。红框仅表示目标 ROI，颜色深浅只表示归因密度，不使用“attention”标签。

建议图注：

> 不同超分辨率模型在 AID x4 图像上的局部归因图比较。对于每张 HR 图像中的相同红框区域，我们使用相同的 Bicubic LR 输入以及 50 点渐进高斯模糊路径，计算该区域高频重建目标关于 LR 输入的局部归因。KDE 图显示贡献区域，DI 表示归因分布的扩散程度，较大的 DI 代表更多输入像素参与该局部重建，但不单独等价于更高的重建质量。当前 Ours 为 SFB-only checkpoint。

## 验证门槛

实现进入正式运行前必须通过：

1. 高斯核每一步和为 1，路径形状为 `50×3×H×W`，路径导数有限。
2. 高频目标的 ROI 坐标、边界和通道求和与手算张量一致。
3. 线性可解析玩具模型上的路径积分与数值预期一致。
4. 排序版 Gini 与直接双重求和版本一致，常量正数组 DI=100，单像素集中分布 DI 接近 `100/n`。
5. 四模型 checkpoint 严格加载，单个 ROI 的 50 次 CUDA 前后向输出与归因均有限。
6. 四模型对每张图使用相同的 HR 哈希、LR 哈希、ROI、路径参数和目标定义。
7. JSON 中的 DI 能从配套 NPZ 独立复算；PDF、SVG、PNG、CSV 与 JSON 由同一绘图命令生成。
8. 图注不把 LAM/DI 写成性能因果证明，不把 KDE 图称为 attention map。

## 当前限制与后续替换

当前 `Ours` 是 SFB-only checkpoint，因此本次结果只能用于当前版本的对比或作为论文制作流程验证。最终论文若采用“异构专家 + EG-SFB + MEPA”，必须用最终 checkpoint 在相同 YAML 和 ROI 下重新运行 Ours，保留其他三个模型的原始结果，并重新生成汇总图和 DI 表。

