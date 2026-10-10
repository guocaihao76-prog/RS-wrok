# 超分辨率模型有效感受野测试说明

## 1. 测量的是什么

本工具测量有效感受野（Effective Receptive Field, ERF），即一个中心超分辨率输出目标对低分辨率输入各像素的梯度敏感性。它不是由网络层数和卷积核推导出的理论感受野。

默认协议为：

```text
target = mean(center scale x scale block of SR output)
gradient = d target / d LR input
energy = sum(abs(gradient), RGB channels)
per-image map = energy / sum(energy)
model ERF = mean(per-image maps), then unit-L1 normalize
```

使用完整 `scale x scale` 中心输出块而不是一个 HR 像素，可以降低 PixelShuffle 子像素相位对模型比较的影响。工具也提供 `center_pixel` 与 RepLKNet 风格的 `positive` 梯度模式，但主论文比较必须只选定一套协议。

## 2. 公平比较要求

所有模型必须同时满足：

- 使用各自正式训练完成的 checkpoint，并以 `eval()` 模式运行；
- 使用同一批 LR 图像、相同文件哈希和排序；
- 使用相同 `input_size`、scale、RGB 范围 `[0,1]`、中心目标和梯度模式；
- 每张图先归一化再跨图平均；
- checkpoint 严格加载，除非论文明确披露所有 missing/unexpected keys；
- 不能用随机初始化模型与训练模型比较；
- 热图使用共享色标，且同时报告 ERF 半径/面积等数值。

建议从 AID/DIOR/DOTA 的固定测试集选择至少 50 张，正式版本优先使用 100 张或完整测试集。使用显式 `image-list.txt` 固定样本最稳妥：

```text
airport/airport_101.png
bridge/bridge_104.png
...
```

列表路径相对于 `--data-root`，工具会保存每张图的 SHA-256。

默认 `input_size=64` 适合先做预实验。如果 ERF90 已接近图像半对角线，或热图在边界仍有明显能量，说明裁剪窗口可能截断感受野；此时应将所有模型统一改为 96、128 或更大尺寸后重测，并在论文中报告最终尺寸。

## 3. 模型清单

复制并编辑：

```text
options/analysis/sr_erf_models.example.yml
```

数据、输出和默认运行模型也可以全部写进同一个 YAML：

```yaml
runtime:
  data_root: /mnt/sdb/train_val_data_20250212_final/AID/val/LR
  image_list: null
  output_dir: /path/to/project/results/sr_erf_aid_x4
  num_images: 100
  device: cuda
  model_labels: [Ours]
```

`image_list: null` 表示递归扫描 `data_root` 下的所有支持图像，按完整路径排序后取前 `num_images` 张。实际使用的相对路径和 SHA-256 仍会写入结果 JSON，因此不需要手工建立列表也能追溯样本。YAML 中的相对路径以项目根目录为基准；服务器路径建议使用绝对路径。

EFMSR/BasicSR 模型条目：

```yaml
- label: Ours
  slug: ours
  config: options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml
  checkpoint: C:/checkpoints/HMEPAEGSFBSR_LegacyRouter_AID_x4.pth
  param_key: params_ema
  strict: true
  smm_extension_dir: C:/compiled/smm_cuda
```

`config` 相对于项目根目录；相对 `checkpoint` 路径则相对于 manifest 所在目录。`smm_extension_dir` 仅在环境未安装项目 PFA 所需扩展时填写。

其他仓库模型通过小型 factory 适配。factory 必须无参数或接受 YAML 中的 `factory_kwargs`，并返回尚未加载权重的 `torch.nn.Module`：

```python
# C:/adapters/erf_adapters/swinir.py
from models.network_swinir import SwinIR

def build_model(scale=4):
    return SwinIR(
        upscale=scale,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )
```

清单条目：

```yaml
- label: SwinIR
  slug: swinir
  python_paths:
    - C:/adapters
    - C:/repositories/SwinIR
  factory: erf_adapters.swinir:build_model
  factory_kwargs: {scale: 4}
  checkpoint: C:/checkpoints/swinir_x4.pth
  param_key: params_ema
  strict: true
```

RCAN、SRFormer 或其他模型采用同样方式。factory 的构造参数必须与 checkpoint 完全匹配，不能为了让权重加载成功而使用 `strict: false` 隐藏错误。

## 4. 运行命令

正式 YAML 已填写 `runtime` 时，只需：

```bash
python scripts/sr_erf.py measure \
  --manifest options/analysis/sr_erf_models.yml
```

一次完成测量与绘图：

```bash
python scripts/sr_erf.py run \
  --manifest options/analysis/sr_erf_models.yml
```

命令行参数仍可临时覆盖 YAML。例如：

```bash
python scripts/sr_erf.py run \
  --manifest options/analysis/sr_erf_models.yml \
  --data-root /path/to/fixed/LR/images \
  --image-list /path/to/image-list.txt \
  --output-dir results/sr_erf_aid_x4 \
  --num-images 100 \
  --device cuda
```

也可以将昂贵的反向测量和绘图分开：

```bash
python scripts/sr_erf.py measure \
  --manifest options/analysis/sr_erf_models.yml \
  --data-root /path/to/LR \
  --image-list /path/to/image-list.txt \
  --output-dir results/sr_erf_aid_x4 \
  --num-images 100 --device cuda

python scripts/sr_erf.py plot \
  --measurements \
    results/sr_erf_aid_x4/rcan.json \
    results/sr_erf_aid_x4/swinir.json \
    results/sr_erf_aid_x4/srformer.json \
    results/sr_erf_aid_x4/ours.json \
  --output-dir results/sr_erf_aid_x4/figure
```

如果不同仓库存在同名 Python 包（例如都使用 `models`），建议每个模型单独启动一个进程，避免模块缓存互相污染。`--model-label` 必须与 manifest 中的 `label` 完全一致：

```bash
python scripts/sr_erf.py measure \
  --manifest options/analysis/sr_erf_models.yml \
  --model-label SwinIR \
  --data-root /path/to/LR \
  --image-list /path/to/image-list.txt \
  --output-dir results/sr_erf_aid_x4 \
  --num-images 100 --device cuda
```

对 RCAN、SRFormer、Ours 分别执行同一命令后，再统一运行 `plot`。这样仍使用同一 manifest、图像列表、哈希和协议，同时隔离各仓库的导入环境。

## 5. 输出文件

每个模型产生：

- `<slug>.npz`：`energy` 聚合矩阵和 `per_sample_energy` 单图矩阵；
- `<slug>.json`：模型、checkpoint 哈希、配置哈希、图像清单、协议、环境、命令与指标。

绘图产生：

- `erf_comparison.pdf`：论文优先使用的矢量图；
- `erf_comparison.svg`：可编辑矢量源；
- `erf_comparison.png`：400 dpi 预览；
- `summary.csv` 和 `summary.json`：ERF50/80/90/95 半径、中心方形边长、归一化熵和 RMS 半径。为保持论文图简洁，这些数值不叠加在热图上。

ERF90 radius 表示以输入几何中心为圆心、累计包含 90% 梯度能量所需的最小半径。center-square side 是包含相同比例能量的最小中心正方形边长。归一化熵与 RMS radius 可以辅助描述分布扩散程度。

主论文比较默认测量最终 SR 输出，因此模型中的全局残差、双三次或其他直接重建路径也属于被测映射的一部分。不要只为某个模型任意改测中间层；若确需分析中间特征，应作为另一个明确命名的辅助实验，并对所有模型定义可比的目标。需要额外输入归一化的模型，应在 factory 返回的包装模块内部实现，使外部协议仍固定为 RGB `[0,1]`。

## 6. 论文解释边界

可以写：

> 在统一 ERF 协议下，该模型的中心重建对更广范围的输入区域保持梯度敏感性。

不能仅凭此图写：

- 更大的 ERF 必然带来更高 PSNR/SSIM；
- ERF 图证明某个专家具有确定语义；
- ERF 图证明小目标检测性能提高；
- 颜色更深等于绝对梯度更大。图中矩阵经过逐样本 L1 归一化和对数显示。

参考方法来自 RepLKNet 官方 ERF 工具的中心输出梯度聚合思想：

- https://github.com/DingXiaoH/RepLKNet-pytorch/tree/main/erf
- https://github.com/DingXiaoH/RepLKNet-pytorch/blob/main/LICENSE

本项目代码为面向 SR 的独立实现，并在文件头和图规范中保留来源说明。
