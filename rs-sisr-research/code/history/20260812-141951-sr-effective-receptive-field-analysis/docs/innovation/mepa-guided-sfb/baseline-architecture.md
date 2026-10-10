# EFMSRv2 SFB-only 基线架构映射

## 可复现指纹

- Git 基线：`9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`
- `basicsr/archs/efmsr_arch.py` Git blob：`af32cbf5d7b59efc28d3f273259d8746299909fa`
- `basicsr/archs/sfb.py` Git blob：`54ec5ff48b0d902807de101825c9b43094043327`
- `options/train/train_EFMSRv2_SFB_AID_x4.yml` Git blob：`ce0b17b9d1b32e3eae0e38bf9c5826ef6ee49d2e`
- `tests/test_efmsrv2_sfb.py` Git blob：`25b76c393268c15190b62d03ddbe2cc23ca382ad`

## 主干拓扑

`EFMSR.forward_features` 将 BCHW 特征转换为 BNC token，依次执行六个
`AllMEPAGroup`，最后归一化并恢复为 BCHW。六组深度为
`[4,4,4,6,6,6]`，总计 30 个 `MEPAOnlyBlock`；每个 block 包含一个
`MoEPreAttention`，不存在 `FourierDynamicWindowAttention`。

每个 `AllMEPAGroup` 的当前计算为：

```text
X -> D 个 MEPAOnlyBlock -> Z -> PatchUnEmbed -> SFB -> PatchEmbed -> + X
```

## MEPA 路径

`MultiScaleMoEBlock` 使用全局池化 Gate 产生三个 softmax 权重，三个专家
分别采用有效 3x3、5x5、7x7 感受野。加权专家输出乘以可学习
`out_scale`，其初始化值为 0.001，然后与 MoE 输入残差相加。

`MoEPreAttention` 随后执行 QKV、窗口注意力、LePE 和 ConvFFN。
当前 `MultiScaleMoEBlock.forward` 只返回特征，Gate 权重和专家响应不会
向组尾暴露。

## SFB 路径

`SpatialFrequencyBlock` 位于 `basicsr/archs/sfb.py`，包含：

- `SpatialResidualBranch`：两个 3x3 卷积和局部残差；
- `SpectralTransform`：`C -> C/2`、一个 `rfft2/irfft2` FourierUnit、
  `C/2 -> C`；
- `fusion`：拼接空间与频率分支后执行 `1x1 (2C -> C)`。

当前融合完全静态，不知道当前组使用了哪些 MEPA 专家，也不知道组内
特征增量 `Z-X`。这就是 MG-SFB 的精确插入缺口。

## 必须保持的合同

- `conv`、`sfb` 默认构造和 state-dict key 不变；
- MEPA 的 Gate、专家、加权和、`out_scale`、注意力及 FFN 方程不变；
- BNC/BCHW 转换位置和组外残差不变；
- x4 重建路径、AID 数据协议和 L1-only 训练配方不变；
- MG-SFB 只作为新的显式 `all_mepa_group_tail` 值启用。
