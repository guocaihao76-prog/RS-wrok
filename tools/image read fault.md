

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


## 7. 当前注意事项

- 关闭 cuDNN 通常不会改变 VDSR 的目标函数或模型结构，但会降低训练速度，并可能造成轻微数值轨迹差异。
- VDSR* 是统一训练协议下的受控比较，不是原始 VDSR 官方训练配方复现，论文中必须使用星号和脚注明确说明。
- VDSR 保留 64 通道和 Y-channel residual architecture；不能改成 180 通道，否则会改变模型身份和容量。
- 当前工作目录向上未发现 `CLAUDE.superpapers.md`。
- 本说明只记录已经确认的工作，不将尚未验证的预期提升视为正式实验结论。
