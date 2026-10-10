# DFM-Mamba / MambaIR ×4 基线架构图

## 1. 证据范围

- Run ID：`20260725T173552Z-dfm-balanced`
- 目标仓库：`C:/Users/64867/Documents/GitHub/RS-wrok`
- 原始 MambaIR 基线工程：`comparative experiment/mambair,mambairv2`
- 当前论文模型工程：`mambair_6_my`
- 基线训练配置：`comparative experiment/mambair,mambairv2/options/train_MambaIR_SR_x4.yml`
- 基线测试配置：`comparative experiment/mambair,mambairv2/options/test_MambaIR_SR_x4.yml`
- 基线权重：`comparative experiment/mambair,mambairv2/experiments/MambaIR_SR_x4_AID/net_g_295000.pth`
- 当前结构配置：`mambair_6_my/options/train_MambaIR_SR_x4_rdfm.yml`
- 论文初稿：`小论文-720版.docx`
- 上游 MambaIR 论文与代码：
  - https://arxiv.org/abs/2402.15648
  - https://github.com/csguoh/MambaIR/tree/mambair

本文档严格区分 `code_fact`、`paper_claim`、`measured_result` 与 `analysis_hypothesis`。论文表格中的性能和复杂度数字是 `paper_claim`；本设计阶段没有重新训练或测速。

## 2. 已解析的实验协议

| 项目 | 当前事实 | 证据 |
|---|---|---|
| 任务 | paired synthetic SR，固定 `scale=4` | 基线配置第 12 行 |
| 训练集 | AID，3000 对 HR/LR | 本地文件计数与论文第 4.1 节 |
| 验证集 | AID，900 对 HR/LR | 本地文件计数与配置 |
| 跨数据集测试 | DIOR 900 对、DOTA 900 对 | 本地文件计数 |
| 训练裁剪 | HR `192×192`，对应 LR `48×48` | 配置 `gt_size: 192`；`paired_random_crop` 按 scale 换算 |
| 数据增强 | 随机水平翻转、随机旋转 | 训练配置与 `augment` |
| batch | 单卡 6 | 基线配置第 37 行 |
| 优化器 | Adam，`lr=2e-4`，`betas=[0.9,0.99]` | 基线配置 |
| 主损失 | 实际执行路径为 `L1Loss` | `SRModel.init_training_settings` 只构建 `pixel_opt` 与 `perceptual_opt` |
| PSNR/SSIM | Y 通道，`crop_border=4` | 测试配置与 `psnr_ssim.py` |
| LPIPS | RGB；论文声明裁边 4，但现测试配置为 2 | 论文第 4.3 节与测试配置第 72–75 行 |
| EMA/AMP | 当前主配置未启用 EMA，论文声明未用 AMP | 配置与论文第 4.2 节 |
| 基线 checkpoint | `net_g_295000.pth` | 用户明确确认；本地文件存在 |

### 协议不一致

1. 论文写 `500k iterations`，原始基线配置写 `480k`，当前 RDFM 配置写 `420k`，实际论文基线权重为 `295k`。
2. 原始基线配置包含 `freq_opt: FrequencyLoss`，但 `SRModel` 从未读取 `freq_opt`，因此它是死配置；实际损失仍是 `pixel_opt: L1Loss`。
3. 论文规定 LPIPS 与 PSNR/SSIM 一样裁边 4，现测试配置为 `crop_border=2`。
4. 正式新实验必须以生成日志记录真实迭代数，不再用计划总迭代数代替 checkpoint 迭代数。

## 3. 原始 MambaIR 数据流

令 LR 输入为 `I_LR ∈ R^{B×3×H×W}`，通道数 `C=180`，组数 `G=6`，每组 VSSBlock 深度为 6。

| 顺序 | 文件与符号 | 输入 | 输出 | 作用 |
|---:|---|---|---|---|
| 1 | `mambair_arch.py::MambaIR.forward` | `B,3,H,W` | `B,3,H,W` | mean/range 归一化 |
| 2 | `MambaIR.conv_first` | `B,3,H,W` | `B,180,H,W` | 3×3 浅层特征 |
| 3 | `PatchEmbed.forward` | `B,180,H,W` | `B,HW,180` | 只重排，不下采样 |
| 4 | 6× `ResidualGroup` | `B,HW,180` | `B,HW,180` | 每组 6 个 VSSBlock、组尾 3×3 卷积、组残差 |
| 5 | `LayerNorm + PatchUnEmbed` | `B,HW,180` | `B,180,H,W` | 深层特征恢复为空间布局 |
| 6 | `conv_after_body + global residual` | `B,180,H,W` | `B,180,H,W` | 深层与浅层特征残差 |
| 7 | `conv_before_upsample` | `B,180,H,W` | `B,64,H,W` | 上采样前压缩 |
| 8 | 两级 `Conv + PixelShuffle(2)` | `B,64,H,W` | `B,64,4H,4W` | 唯一的 ×4 空间放大 |
| 9 | `conv_last` | `B,64,4H,4W` | `B,3,4H,4W` | RGB 重建 |

原始基线 `MambaIR.forward` 直接输出网络重建结果，不加 bicubic 图像基底。当前 `mambair_6_my` 在 ×4 分支中改为预测相对 bicubic 的图像残差，这是与 DFM 独立的第二个结构变化。

## 4. VSSBlock 与 ResidualGroup

`VSSBlock` 保持 `B,HW,C` 形状：

1. `LayerNorm → SS2D → DropPath` 与输入形成第一阶段残差。
2. `LayerNorm → CAB` 与第一阶段结果形成第二阶段残差。
3. `BasicLayer` 顺序堆叠 6 个 `VSSBlock`。
4. 原始 `ResidualGroup.forward` 将 token 恢复为 `B,C,H,W`，执行一个 `3×3 C→C` 卷积，再嵌回 token，并与组输入相加。

主要计算热点是 36 个 SS2D/VSSBlock、6 个组尾 `3×3 180→180` 卷积和 PixelShuffle 前后的卷积。选择性扫描具有线性序列复杂度，但依赖专用 `mamba_ssm`/CUDA 算子，实际延迟和部署难度不能由 FLOPs 单独推断。

## 5. 当前 DFM 数据流

当前 `ResidualGroup.forward`：

1. `spatial_out_seq = BasicLayer(x)`，形状 `B,HW,C`。
2. `space_spatial = PatchUnEmbed(spatial_out_seq)`，形状 `B,C,H,W`。
3. `token_spatial = PatchUnEmbed(shortcut)`，形状 `B,C,H,W`。
4. `detail = space_spatial - token_spatial`，形状 `B,C,H,W`。
5. `enhanced_detail = DetailFrequencyEnhance(detail)`。
6. `enhanced = space_spatial + enhanced_detail`。
7. `PatchEmbed(conv(enhanced)) + shortcut`。

当 `freq_mode='dwt'` 时：

- 反射补齐保证 H、W 为偶数。
- Haar DWT 得到 `LL/LH/HL/HH ∈ R^{B×C×H/2×W/2}`。
- 三个高频子带拼接为 `HF ∈ R^{B×3C×H/2×W/2}`。
- `HF` 经过 `depthwise 3×3` 和 `pointwise 1×1 3C→3C`。
- 细化后的三个高频子带与未经学习修改的 `LL` 做 IDWT，回到 `B,C,H,W`。
- 组级标量、通道门控和空间门控相乘，再经 `1×1 C→C out_proj` 写回主路。

`freq_layers='all'` 会在六个组中各自实例化一套 DFM，参数不共享。

## 6. 参数与延迟热点

### 6.1 DFM 参数热点

在 `C=180` 的 DWT 模式中，每个 DFM 的主要可学习参数近似为：

- `hf_pw 3C→3C`：`9C² = 291,600`
- `out_proj C→C`：`C² = 32,400`
- channel gate 两层：约 `2C²/4 = 16,200`
- depthwise 高频卷积与空间门控：约 9,720

每组约 0.35M，六组约 2.10M，与论文表中从 20.57M 到 22.67M 的增量一致。DWT 本身无参数，主要参数成本来自重复的全子带通道混合。

### 6.2 强制 GPU 同步

`DetailFrequencyEnhance.forward` 每个组都对 scalar、channel mean、spatial mean 和 enhanced norm 调用 `.item()`。CUDA 上 `.item()` 会触发主机与设备同步。六组共可产生 24 次同步，即使每 200 iteration 才打印一次，当前实现仍在每次 forward 采集数值。正式 profiling 和训练版本必须将监控改为显式 debug 开关，默认关闭。

### 6.3 FLOPs 统计缺口

`ResidualGroup.flops` 把实际 `3C→3C` 的 `hf_pw` 近似为 `3C→C`，低估该层约三倍。`sr_model_profiler.py` 只报告平均延迟，不生成 median/p95；CPU 与 CUDA 路径也不完全对等。正式计划必须使用同一 forward 路径、warm-up、同步、重复次数和统计口径。

## 7. 训练与测试分支

- `SRModel` 从 `network_g` 构建 `ARCH_REGISTRY['MambaIR']`。
- 训练时仅调用 `pixel_opt` 和可选 `perceptual_opt`；当前正式设计固定为 L1-only。
- 当前配置未启用 EMA。
- `MambaIRModel.test` 对大图进行 overlap chop；网络 profiling 直接调用 `net_g(x)`，两者不是同一个延迟口径。
- checkpoint `strict_load_g=true` 用于原始基线。新结构从原始 checkpoint 初始化时必须记录新增键，并用显式迁移策略加载，不能把 `strict=false` 当作静默忽略。

## 8. 保持张量合同的可改动表面

1. `ResidualGroup` 内部：保持 `B,HW,C → B,HW,C`，可替换状态更新之后、组尾卷积之前的调制机制。
2. 组深度分配：可改变 `depths`，但必须把深度变化作为单独因子，并重新测 Params/FLOPs/latency。
3. DFM 子带混合：可在 `B,3C,H/2,W/2` 内压缩、共享或分组，IDWT 后必须恢复 `B,C,H,W`。
4. 非 Mamba 新主干：保持 BasicSR 的 `B,3,H,W → B,3,4H,4W` 接口，采用单一 PixelShuffle ×4 重建头。
5. 评测与 profiler：允许修正死配置、LPIPS 裁边、同步监控和统计口径；这些工程修正不得伪装成模型创新。

## 9. 当前证据限制

- 本机是 RTX 4060 Laptop 8GB；`basicsr-lab` 未安装 `mamba_ssm`，因此设计阶段没有本地构造 MambaIR。
- Linux RTX 4090 服务器默认不访问；任何远程连接都需要用户针对具体操作再次批准。
- 论文复杂度表和 31.1923/31.2071 dB 等结果尚无同目录生成日志，当前仅作为论文报告值。
- 本机缺少 LibreOffice，论文完成了结构化正文/表格读取，但未完成逐页版面渲染。

