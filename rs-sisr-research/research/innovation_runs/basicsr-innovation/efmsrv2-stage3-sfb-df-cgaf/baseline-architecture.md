# EFMSRv2 SFB-only 第三阶段基线

正式基线是提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`，不是后续的 SFB + Spatial-MoE组合版本。

输入 LR 为 `B×3×H×W`。`forward()` 将空间尺寸镜像补齐到window size 16的整数倍，`conv_first`产生 `B×180×H×W`。`forward_features()` 经 `PatchEmbed` 得到 `B×HW×180`，依次运行六个 `AllMEPAGroup`，再由 `LayerNorm` 与 `PatchUnEmbed`恢复空间特征。`conv_after_body`与浅层特征形成主干残差，PixelShuffle路径输出 `B×3×4H×4W`。

六个group深度为 `[4,4,4,6,6,6]`，共30个MEPA。每个group尾部均为 `SpatialFrequencyBlock`。所有MEPA继续使用原有global MoE gate；该提交没有 `SpatialMoERouter`、`spatial_moe_groups`或Spatial-MoE配置。

`AllMEPAGroup.forward()`满足 `Xi = X(i-1) + Fi(X(i-1))`，所以可在不修改group内部的前提下计算 `Ri = Xi - X(i-1)`。这是CGAF唯一需要截取的数据。

训练配置固定AID x4、seed 10、batch 6、GT crop 192、L1-only、420k iterations与EMA 0.999。验证只配置Y通道PSNR/SSIM与crop border 4，LPIPS和小目标分区指标尚未接入。

用户报告SFB有效、Spatial-MoE无效，但当前代码树未包含对应服务器日志。该结论用于选择工程基线，不作为可复现的论文数值证据。
