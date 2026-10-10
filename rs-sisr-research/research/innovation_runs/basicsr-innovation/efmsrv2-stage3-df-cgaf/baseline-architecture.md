# EFMSRv2 第三阶段基线架构

## 证据范围

- Run ID：`20260729T132608Z-6ce3343f`
- 代码版本：`git:50b404347934f2ee1d9c852debf59f95066941d4:worktree:cbbdd270a15fe296`
- 正式配置：`options/train/train_EFMSRv2_SFB_SpatialMoE_Last3_AID_x4.yml`
- 参考文档：`swinir-directional-frequency-rfa-idea-brief.md`
- 当前没有第三阶段训练结果，所有质量方向均为 `analysis_hypothesis`。

## 当前模型数据流

输入 LR 为 `B×3×H×W`。`forward()` 先把 H、W 镜像补齐到 window size 16 的整数倍，再经过 `conv_first` 得到 `B×180×H×W`。`forward_features()` 使用 `PatchEmbed` 转成 `B×HW×180`，依次通过六个 `AllMEPAGroup`，最后经 `LayerNorm` 和 `PatchUnEmbed` 返回 `B×180×H×W`。主干输出再经过 `conv_after_body` 并与浅层特征相加，随后进入 `pixel_shuffle` 重建头得到 `B×3×4H×4W`。

六组深度为 `[4,4,4,6,6,6]`，共 30 个 MEPA。所有 group tail 都是 SFB。Group 1–3 的 12 个 MEPA 使用原 global MoE gate；Group 4–6 的 18 个 MEPA 使用 global logits 与四尺度 spatial logits 的组合。

`AllMEPAGroup.forward()` 保持 token 形状不变。设组输入为 `X_{i-1}`，MEPA 和 SFB 组尾得到的分支为 `F_i(X_{i-1})`，组输出为：

`X_i = X_{i-1} + F_i(X_{i-1})`。

因此无需修改 `AllMEPAGroup` 即可在 `forward_features()` 精确定义组残差增量：

`R_i = X_i - X_{i-1} = F_i(X_{i-1})`。

这比聚合完整的 `X_i` 更合适，因为完整输出重复包含 identity component。

## 第三阶段可改动边界

- 保留 `MEPAOnlyBlock`、`MultiScaleMoEBlock`、`SpatialMoERouter` 和 `SpatialFrequencyBlock` 原样。
- 保留 `forward()`、`forward_features()` 的外部签名和最终 `B×C×H×W` 返回合同。
- 只在 `EFMSR.__init__` 增加跨组聚合配置和两个聚合器实例。
- 只在 `forward_features()` 的 group 循环中记录残差增量，并在 Group 3、Group 6 后注入聚合校正。
- 不修改 L1-only、AID split、420k schedule、EMA、PixelShuffle 或 PSNR/SSIM 协议。

## 缺失证据

- 尚无三个现有版本从 iter 0 的完整训练结果。
- 尚无 group residual 的相关性、频带能量或门控分布统计。
- 当前仓库没有固定的 LPIPS evaluator，不能声称 LPIPS 已改善。
- 尚无统一硬件上的 Params、FLOPs、VRAM、throughput、median/p95 latency 结果。
