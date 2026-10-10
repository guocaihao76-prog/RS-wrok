# EFMSRv2 SFB + DF-CGAF 设计规格

## 目标与证据边界

本版本从提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` 分叉。该基线含30个MEPA和6个 `SpatialFrequencyBlock` group tail，不含Spatial-MoE。依据用户提供的实验结论，SFB作为已验证阶段保留，Spatial-MoE作为无效阶段退出正式模型。当前仓库没有服务器训练日志，所以该实验结论只用于选择工程基线，不写成论文中的可复现数值结果。

本阶段新增3+3两阶段 Cross-Group Adaptive Feature Aggregation，提供 `uniform`、`channel`、`dwt` 三种Gate，默认和正式候选为 `dwt`。目标是验证显式跨group residual-increment复用是否改善PSNR、SSIM、LPIPS和小目标恢复。未经匹配训练，不宣称指标已经提高。

## 冻结结构

以下部分保持第一阶段不变：

- 六个 `AllMEPAGroup`，深度 `[4,4,4,6,6,6]`，共30个MEPA。
- 六个SFB group tail。
- 所有MEPA现有global MoE逻辑。
- `conv_first`、`conv_after_body`、PixelShuffle重建头和x4输出合同。
- AID split、GT crop 192、batch 6、seed 10、L1-only、Adam、scheduler、420k iterations和EMA 0.999。

新版本不得新增或复制：

- `SpatialMoERouter`、`spatial_moe.py`或 `spatial_moe_groups`。
- SFB + Spatial-MoE训练配置、测试配置或测试文件。
- DWT/SWT/UWT辅助loss。
- IDWT或频率子带重建分支。

## 3+3 residual-increment数据流

设 `X0` 是 `PatchEmbed` 输出，`Xi` 是第i个 `AllMEPAGroup` 的输出。因为每个group满足 `Xi = X(i-1) + Fi(X(i-1))`，定义：

`Ri = Xi - X(i-1)`。

第一阶段：

```text
X0 -> Group1 -> X1, R1
X1 -> Group2 -> X2, R2
X2 -> Group3 -> X3, R3
Y3 = X3 + gamma_A * CGAF_A(R1, R2, R3)
```

第二阶段必须以校正后的 `Y3` 作为Group 4输入：

```text
Y3 -> Group4 -> X4, R4 = X4 - Y3
X4 -> Group5 -> X5, R5
X5 -> Group6 -> X6, R6
Y6 = X6 + gamma_B * CGAF_B(R4, R5, R6)
```

`Y6`进入原有 `self.norm`、`PatchUnEmbed`和重建路径。两个聚合器不共享参数。3+3边界不再解释为不同MoE路由制度，而解释为前三组12个MEPA与后三组18个更深MEPA的平衡分段；第一次校正可进入后三组，第二次校正负责最终跨深度融合。

## 新模块与接口

新增 `basicsr/archs/cross_group_aggregation.py`。

### `FixedHaarDirectionalEnergy`

```python
class FixedHaarDirectionalEnergy(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None: ...
    def forward(self, x: Tensor) -> Tensor:
        """[B,C,H,W] -> [B,5,C] float32 directional statistics."""
```

实现要求：

- 只使用PyTorch tensor slicing、padding和逐元素运算，不增加第三方wavelet依赖。
- H或W为奇数时，只在描述器内部对右侧或下侧 replicate padding，不改变主特征尺寸。
- 对2×2样本 `a=x00,b=x01,c=x10,d=x11` 使用：
  - `LL=(a+b+c+d)/2`
  - `LH=(-a+b-c+d)/2`
  - `HL=(-a-b+c+d)/2`
  - `HH=(a-b-c+d)/2`
- 在关闭autocast的float32区域计算mean-square energy。
- 返回 `log1p(E_LL)`、`log1p(E_LH)`、`log1p(E_HL)`、`log1p(E_HH)`、`log1p((E_LH+E_HL+E_HH)/(E_LL+1e-6))`。
- 所有输出必须有限；H、W不得小于1。

### `DirectionalFrequencyCrossGroupAggregation`

```python
class DirectionalFrequencyCrossGroupAggregation(nn.Module):
    def __init__(
        self,
        dim: int,
        gate_type: str = "dwt",
        reduction: int = 8,
        gate_groups: int = 6,
        residual_scale_init: float = 1e-3,
    ) -> None: ...

    def routing_weights(
        self,
        residuals: Sequence[Tensor],
        x_size: tuple[int, int],
    ) -> Tensor:
        """Return [B,3,gate_groups], normalized over depth."""

    def forward(
        self,
        stage_output: Tensor,
        residuals: Sequence[Tensor],
        x_size: tuple[int, int],
    ) -> Tensor:
        """[B,HW,C] plus three [B,HW,C] residuals -> [B,HW,C]."""
```

构造约束：

- `gate_type`只能是 `uniform`、`channel`、`dwt`。
- `dim`、`reduction`、`gate_groups`必须为正数。
- `dim % gate_groups == 0`；正式模型为180通道、6组、每组30通道。
- `hidden_dim=max(dim//reduction,1)`；正式模型为22。

运行约束：

- residual数量严格为3。
- `stage_output`和residual必须具有相同shape、dtype和device。
- token shape必须为 `[B,H*W,dim]`。
- 违反合同必须抛出包含参数名和实际值的 `ValueError`。

## 三种Gate

所有模式最终都对完整C通道residual加权，而不是只融合压缩特征。路由权重 `[B,3,6]` 沿depth维Softmax，再按连续通道组扩展为 `[B,3,C,1,1]`。加权和经 `1×1 C→C` 输出投影后乘以独立标量 `gamma`。

### `uniform`

- 权重严格为 `1/3`。
- 不实例化路由描述器和MLP。
- 用于判断跨组聚合本身是否有效。

### `channel`

- 每个residual经共享 `1×1 C→hidden_dim` 投影。
- 生成mean、standard deviation、absolute mean、root-mean-square、maximum absolute value五类统计。
- `[B,5,hidden_dim]`展平后进入 `LayerNorm(5*hidden_dim)` 和共享MLP：`5*hidden_dim→hidden_dim→gate_groups`。
- 三个logits堆叠后沿depth维Softmax。

### `dwt`

- 与channel使用相同的共享压缩层、LayerNorm和MLP宽度。
- 五类输入改为固定Haar的四个方向能量和HF/LL比例。
- `dwt`是构造函数默认值、正式配置值和论文候选。

Gate MLP最后一层权重和偏置零初始化，使channel和dwt初始权重均为 `1/3`。`gamma_A`、`gamma_B`均初始化为 `1e-3`。频率与channel统计使用float32，融合结果转换回stage dtype。

## EFMSR配置

`EFMSR.__init__()`新增：

```python
cross_group_aggregation: str = "none"
cross_group_gate_type: str = "dwt"
cross_group_reduction: int = 8
cross_group_gate_groups: int = 6
```

规则：

- `cross_group_aggregation`只允许 `none`或 `df_cgaf`。
- `df_cgaf`要求 `all_mepa=True`且group数量严格为6。
- 边界固定为Group 3和Group 6，不开放任意stage列表。
- `none`模式不构造聚合器，必须保持第一阶段state dict keys和forward行为。
- `cross_group_gate_type`始终验证合法性，避免无效配置被静默忽略。

正式DWT配置：

```yaml
network_g:
  all_mepa: true
  all_mepa_group_tail: sfb
  cross_group_aggregation: df_cgaf
  cross_group_gate_type: dwt
  cross_group_reduction: 8
  cross_group_gate_groups: 6
```

配置中不得出现 `spatial_moe_groups`。

## 文件范围

创建：

- `basicsr/archs/cross_group_aggregation.py`
- `tests/test_efmsrv2_cross_group_aggregation.py`
- `options/train/train_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml`
- `options/train/train_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml`
- `options/train/train_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml`
- `options/test/test_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml`
- `options/test/test_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml`
- `options/test/test_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml`

修改：

- `basicsr/archs/efmsr_arch.py`
- 根目录 `README.md`，但只在实现和测试形成稳定提交后更新。

不创建、不修改Spatial-MoE相关文件，不修改依赖清单。

## 测试合同

模块测试必须覆盖：

- Haar descriptor在偶数、奇数、1×1空间尺寸上输出 `[B,5,C]`且有限。
- 常量输入高频能量接近零；水平与垂直模式产生可区分的LH/HL响应。
- 三种Gate输出 `[B,3,6]`、权重非负且depth sum为1。
- uniform严格等于 `1/3`，channel/dwt零初始化时等于均匀权重。
- 无效Gate、非3 residual、错误token数、错误通道数和不可整除channel groups均被拒绝。
- CPU float32 forward/backward有限；有CUDA时执行float16 autocast测试。
- `gamma`、路由投影、MLP和输出投影获得有限梯度。

集成测试必须覆盖：

- `none`的隐式默认和显式配置state dict完全兼容。
- 启用DF-CGAF后只有两个聚合器，仍是30个MEPA和6个SFB。
- 源代码和配置不包含 `SpatialMoERouter`或 `spatial_moe_groups`。
- Group 4输入确实是Group 3校正后的输出。
- 小模型x4输出 `[B,3,4H,4W]`且有限。
- 第一阶段checkpoint用 `strict=False`加载时，unexpected keys为空，missing keys只属于两个聚合器。

配置测试必须证明三个训练配置相对 `train_EFMSRv2_SFB_AID_x4.yml`只改变实验名和CGAF字段，并保持420k、L1-only、seed 10、batch 6和EMA 0.999。

## 成本预算

以 `C=180`、`hidden_dim=22`计算，每个channel/dwt聚合器包含：

- 描述压缩卷积：3,982参数。
- `LayerNorm(110)`：220参数。
- Gate MLP：2,580参数。
- 输出投影：32,580参数。
- `gamma`：1参数。

每个39,363参数，两个增加78,726参数。SFB-only基线参数量暂按组合模型已测参数减去18个Spatial-MoE router的精确结构参数推算为14,757,819；预计SFB + DWT-CGAF为14,836,545，增幅约0.533%。这些数字是可复核预算，不是最终实测；实现后必须由模型实例重新生成Params、FLOPs、VRAM、throughput、median latency和p95 latency。

## 实验协议与证伪

从iter 0执行：

1. `EFMSRv2 + SFB` baseline。
2. `EFMSRv2 + SFB + CGAF(uniform)`。
3. `EFMSRv2 + SFB + CGAF(channel)`。
4. `EFMSRv2 + SFB + CGAF(dwt)`。

四组必须固定数据、crop、增强、loss、优化器、scheduler、420k、EMA、checkpoint选择和计时硬件。LPIPS和小目标评价可以补充验证，但不得改变训练目标。

停止规则：

- uniform不优于SFB baseline，则停止更复杂Gate的正式升级。
- channel不优于uniform，则普通自适应统计缺少支持。
- dwt不优于uniform，或其质量收益不能抵消LPIPS、显存或延迟退化，则取消DWT正式候选。
- 不凭单一seed或主观图像宣布有效。

## 完成定义

- 三种Gate、3+3拓扑和 `none`兼容路径均有自动测试。
- 新分支不含Spatial-MoE运行代码、配置或测试。
- CPU测试通过；CUDA/AMP结果明确记录为通过或因无CUDA跳过。
- 形成实现提交后更新并验证根目录README。
- 生成只读服务器训练交接清单，包含上传、删除、依赖、配置、命令、提交号和未提交文件。
- 未训练前不宣称PSNR、SSIM、LPIPS或小目标恢复改善。
