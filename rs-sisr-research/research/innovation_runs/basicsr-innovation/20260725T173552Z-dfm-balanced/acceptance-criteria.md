# 验收标准

所有 predicted gain 都是待验证假设。只有由固定脚本、固定 seed 和 resolved configuration 生成的 confirmatory JSON 可以进入论文主表。

## 1. 全局硬门槛

任一条件触发即停止当前候选，不进入下一层实验：

1. 输出不是 `B×3×4H×4W`，或 dtype/device 与输入不一致。
2. forward、loss、gradient 或 metric 出现 NaN/Inf。
3. RTX 4060 8GB structural/proxy 或 RTX 4090 正式运行发生 CUDA OOM。
4. 正式 YAML 出现 `freq_opt`、perceptual loss、GAN loss，或 `pixel_opt` 不是权重 1.0 的 mean `L1Loss`。
5. AID/DIOR/DOTA split、HR 192/LR 48 crop、augmentation、RGB/Y 口径或 crop border 被静默改变。
6. LPIPS 不是 RGB `crop_border=4`。
7. profiler 不是 float32、`1×3×120×120`、warm-up 30、repeat 200、逐 sample synchronize，或只报告平均延迟。
8. 日志缺少 actual iteration、seed、commit、config hash、dataset manifest hash、PyTorch/CUDA/device 信息。

## 2. C01 `RoutedFrequencyMambaIR`

### Structural gate

- `route_topk=2` 时 eval mask 恰好两个 1，其他四个为 0。
- eval forward 只调用两次共享 adapter；模型中只有一个 `SharedHaarDetailAdapter` 参数实例。
- 共享 adapter 对常量输入的纯高频输出绝对值最大值 `<1e-5`。
- checkpoint migration 的 dropped keys 只来自两个声明的尾部 VSSBlock；missing keys 只来自 `route_logits` 和 `shared_adapter.*`。
- 无 `.item()`、forward print 或 host synchronization。
- Params `<=20.57M`。

### Proxy go gate

- seed 42、同一 600/180 manifest、相同 50k fine-tune 下，candidate 对 `DepthMatchedMambaIR` 的 AID PSNR `>=+0.03 dB`。
- RTX 4090 median latency `<=1.00×` matched baseline。
- p95 latency `<=1.05×` matched baseline。
- LPIPS 不比 matched baseline 高 `0.002` 以上。

若 proxy 未全部通过，C01 停止，不通过增加 DFM 数量、修改 loss 或延长单个候选训练来追分。

### Confirmatory pass gate

- seeds 42/43/44 的 AID PSNR mean delta `>=+0.03 dB`。
- 三个 seed 中至少两个 seed 的 delta 为正。
- AID SSIM mean delta `>=0`。
- AID LPIPS mean delta `<=+0.002`。
- DIOR 和 DOTA 的 PSNR mean delta 均 `>=0`；若其中一个为负但绝对值 `<0.01 dB`，只能作为 limitation 报告，不能宣称跨数据集全面提升。
- Params `<=20.57M`，median `<=1.00×`，p95 `<=1.05×`，peak VRAM `<=1.05×` matched baseline。

## 3. C02 `DetailStatePLKSR`

### Structural gate

- 本地无 `mamba_ssm` 时 `ARCH_REGISTRY['DetailStatePLKSR']` 仍可构建；其他 import error 不得被吞掉。
- candidate 和 matched PLK baseline 均通过奇数 H/W 的 ×4 shape、finite backward 和 seed 42 determinism。
- ONNX opset 17 图只含标准 Conv、AveragePool、Sigmoid、Add、Mul、DepthToSpace、Resize、Concat、Slice 和常量节点。
- Params `<=5.0M`。
- planning prototype 已通过 shape/backward；实测 1.608816M 只作为结构证据。

### Proxy go gate

- seed 42、相同 600/180 manifest、从头 50k 下，candidate 对 matched PLK baseline 的 AID PSNR `>=+0.02 dB`。
- state channel 中 `|state|` 超过训练集 running 99.9 percentile 的比例 `<10%`，sigmoid(alpha/beta) 不得有超过 90% 通道落入 `<0.01` 或 `>0.99`。
- Params `<=5.0M`。
- 本机或服务器 matched profile 中 detail state 的 median overhead `<=20%`；planning prototype 为 `16.17%`，已通过此 planning gate。

### Confirmatory pass gate

- seeds 42/43/44 的 AID PSNR mean `>=31.15 dB`。
- 三个 seed 的最低 AID PSNR `>=31.10 dB`。
- 对 matched PLK baseline 的 AID PSNR mean delta `>=+0.02 dB`，SSIM mean delta `>=0`，LPIPS mean delta `<=+0.002`。
- DIOR、DOTA 相对 matched PLK baseline 的 PSNR mean delta 均 `>=0`。
- Params `<=5.0M`。
- 同一 RTX 4090 上 median latency `<=0.40×` 原 MambaIR，p95 latency `<=0.45×`，peak VRAM `<=0.50×`。
- 不依赖 `mamba_ssm`、custom selective-scan CUDA、deformable CUDA extension 或 global quadratic attention。

## 4. 论文路线选择

在两个候选都通过各自 confirmatory gate 时，按以下固定顺序选主模型：

1. 先排除任一硬门槛失败者。
2. 计算质量效率分：`0.55*z(AID_PSNR) + 0.15*z(mean_cross_dataset_PSNR) - 0.15*z(log_Params) - 0.15*z(log_median_latency)`；z-score 只在通过者和各自 matched baseline 上计算。
3. 分数更高者作为论文主模型；另一条路线作为补充实验或 future work。
4. 若两者分数差 `<0.10`，优先选择 C02，因为它的依赖更少、复现和部署路径更清晰。

如果只有一个候选通过，该候选进入论文；如果两个都失败，保留完整 kill report，并回到 design stage 修改约束或证据，不启用已淘汰的 S3 叠加方案来凑结果。

## 5. 证据和复现验收

- 每个表格数字都有生成脚本和原始 JSON。
- 论文不引用 planning prototype 的 1.608816M、12.2342ms、14.8121ms 作为正式结果。
- 所有论文引用都有已验证 DOI 或 URL；Rep-Mamba 保持 `[unverified]` 并排除出创新性论证。
- 结果表明确写 seeds、mean、sample standard deviation、crop border、Y/RGB 口径和 checkpoint selection。
- 旧的 `500k/480k/420k/295k` 冲突在方法与实验设置中改写为真实执行协议：C01 为同一 295k checkpoint 上的 equal-budget 50k fine-tune；C02 为从头 295k，所有日志记录实际迭代数。
