
## 2. 实验协议

### 2.1 合成退化

- 数据集：AID、DIOR、DOTA。
- 放大倍率：×4。
- 指标：Y 通道 PSNR/SSIM。
- 边界裁剪：`crop_border=4`。
- 所有模型最终应通过同一离线评价脚本重新计算指标，避免 BasicSR、KAIR、EDSR 等框架的评价实现差异。

### 2.2 严格对照

MambaIR 和 DFM-Mamba 采用严格单变量控制：

- `embed_dim=180`
- 相同网络深度和重建头
- Adam + L1
- batch size 6
- 420k iterations
- 相同 scheduler、seed、数据和 checkpoint 选择规则

两者的差异只应来自 DFM/DWT 细节建模和相应门控。

### 2.3 真实世界泛化

- 数据来源：NWPU-RESISC45。
- 类别均衡抽取 360 张图像。
- 每张裁剪为 `128×128` patch。
- 不存在配对 HR，采用 NIQE↓、CLIPIQA↑、MANIQA↑。
- 同时比较建筑边缘、道路细线、机场小目标、农田和地表纹理的视觉连续性。

## 3. VDSR 工作

### 3.1 VDSR Pilot

原始 H5 训练设置：

- 50 epochs；
- SGD + MSE；
- H5 上限为 200k patches；
- 实际仅覆盖约前 750/3000 张训练图像。

测试结果：

| Checkpoint | PSNR-Y (dB) | SSIM-Y |
|---|---:|---:|
| Epoch 10 | 30.2489 | 0.794608 |
| Epoch 20 | 30.2994 | 0.797477 |
| Epoch 40 | 30.3153 | 0.797685 |
| Epoch 50 | 30.3152 | 0.797684 |

该模型已经基本收敛，但由于训练数据覆盖不完整，只标记为 `VDSR-pilot`，不进入最终主表。

### 3.2 VDSR* 统一训练

保留 VDSR 原始架构属性：

- 20 层卷积；
- 64 个中间通道；
- bicubic-upsampled Y 输入；
- Y 通道残差预测。

统一训练设置：

- 全部 3000 张 AID 图像；
- LR `48×48` / HR `192×192` 对齐裁剪；
- batch size 6；
- L1 mean；
- Adam，betas `(0.9, 0.99)`；
- 初始学习率 `2e-4`；
- 420k iterations；
- milestones：230k、320k、380k、400k；
- seed 10；
- 每 5k iterations 保存和验证。

服务器训练已成功启动，至少运行到 1400 iterations。loss 从约 `0.0272` 降至 `0.0233`，CUDA 正常，cuDNN 因旧环境兼容问题关闭。

### 3.3 已生成的 VDSR 文件

- `D:\Code\Research Code\pytorch-vdsr-master\paired_vdsr_dataset.py`
  - 动态读取全部训练对；
  - 对齐随机裁剪和数据增强；
  - bicubic 放大及 BT.601 Y 转换。
- `D:\Code\Research Code\pytorch-vdsr-master\train_vdsr_controlled.py`
  - 实现 420k 迭代训练；
  - 使用 Adam + L1；
  - 支持验证、最佳模型保存和完整 training state 恢复。
- `D:\Code\Research Code\pytorch-vdsr-master\evaluate_sr_y.py`
  - 公共 Y 通道 PSNR/SSIM 离线评价脚本。
- `D:\Code\Research Code\pytorch-vdsr-master\README.md`
  - 已补充 VDSR* 训练、恢复和测试说明。

这些文件已经完成语法、数据形状、有限梯度、固定种子复现、短训练、断点恢复和学习率节点检查。

## 4. MambaIRv2 图片读取修复

原错误：

```text
libpng error: IDAT: CRC error
AttributeError: 'NoneType' object has no attribute 'astype'
```

已修改文件：

```text
D:\Code\Research Code\mamba\MambaIR-main1_711\MambaIR-main\basicsr\data\paired_image_dataset.py
```

新增行为：

- 单张图片最多重试 8 次；
- 重试间隔默认 0.05 秒；
- 验证文件字节和解码结果；
- 仅训练阶段允许跳过持续读取失败的样本；
- 最多连续跳过 20 对；
- 输出完整 HR/LQ 路径警告；
- 验证和测试阶段默认不跳过，保证评价集完整。

本地模拟损坏样本测试已经通过。需要将该文件同步到服务器实际运行的 MambaIRv2 仓库，并从 `25000.state` 恢复训练，而不是只加载 `.pth`。

可选 YAML 设置：

```yaml
datasets:
  train:
    io_retry: 8
    io_retry_sleep: 0.05
    max_skip: 20
    skip_on_error: true

  val:
    io_retry: 8
    io_retry_sleep: 0.05
    skip_on_error: false
```

## 5. 研究证据管理原则

- 所有结果应区分为：
  - `measured`：有真实日志、checkpoint 或评价文件支持；
  - `provisional`：论文草稿占位数据；
  - `missing`：尚未完成或缺少来源。
- 拟真或占位结果只能用于草稿，不能进入投稿版本。
- 所有论文表格数值都应能够由固定 seed 的脚本从原始结果重新生成。
- MambaIR 与 DFM-Mamba 是最严格的单变量对照；其他模型需要明确披露是否使用官方训练方式或统一重训练协议。
- 不应根据 AID、DIOR、DOTA 分别挑选不同 checkpoint。应使用 AID validation 确定唯一模型，再固定测试其他数据集。


## 7. 当前注意事项

- 关闭 cuDNN 通常不会改变 VDSR 的目标函数或模型结构，但会降低训练速度，并可能造成轻微数值轨迹差异。
- VDSR* 是统一训练协议下的受控比较，不是原始 VDSR 官方训练配方复现，论文中必须使用星号和脚注明确说明。
- VDSR 保留 64 通道和 Y-channel residual architecture；不能改成 180 通道，否则会改变模型身份和容量。
- 当前工作目录向上未发现 `CLAUDE.superpapers.md`。
- 本说明只记录已经确认的工作，不将尚未验证的预期提升视为正式实验结论。
