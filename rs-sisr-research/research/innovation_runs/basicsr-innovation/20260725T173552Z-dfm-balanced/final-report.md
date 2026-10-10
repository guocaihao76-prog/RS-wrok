# BasicSR ×4 遥感超分模型创新分析报告

生成时间：`2026-07-25T18:09:51Z`

## 基线结构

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

## 论文—代码映射

```json
{
  "schema_version": "1.0",
  "run_id": "20260725T173552Z-dfm-balanced",
  "created_at": "2026-07-25T17:41:56Z",
  "source_fingerprints": {
    "repository": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89",
    "baseline_config": "sha256:aa2e0f05d961c3cf8df09042a5d97adf22fbb42e82fce52a3b1aac4a8349f9d1",
    "paper": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
  },
  "input_artifacts": [
    "C:/Users/64867/Documents/GitHub/RS-wrok/小论文-720版.docx",
    "C:/Users/64867/Documents/GitHub/RS-wrok/comparative experiment/mambair,mambairv2/options/train_MambaIR_SR_x4.yml",
    "C:/Users/64867/Documents/GitHub/RS-wrok/mambair_6_my/options/train_MambaIR_SR_x4_rdfm.yml"
  ],
  "output_artifacts": [
    "paper-code-map.json"
  ],
  "status": "draft",
  "warnings": [
    "论文未完成 DOCX 页面渲染，仅完成结构化正文与表格读取。",
    "论文性能与复杂度数字缺少同目录生成日志，不能升级为本地复现实测结果。"
  ],
  "claims": [
    {
      "claim_id": "C01",
      "paper_anchor": "Section 3.1",
      "claim": "DFM-Mamba 由六个 DFSG 组成，每个 DFSG 包含六个 VSSBlock。",
      "evidence_class": "paper_claim",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "MambaIR.__init__",
          "lines": "809-838"
        }
      ],
      "config_locations": [
        "mambair_6_my/options/train_MambaIR_SR_x4_rdfm.yml:63"
      ],
      "match_status": "exact",
      "difference": "",
      "metric_link": [
        "PSNR",
        "Params",
        "latency"
      ],
      "source": {
        "type": "local_paper",
        "fingerprint": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
      }
    },
    {
      "claim_id": "C02",
      "paper_anchor": "Section 3.2",
      "claim": "状态更新细节残差定义为空间状态传播输出减去组输入。",
      "evidence_class": "code_fact",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "ResidualGroup.forward",
          "lines": "614-637"
        }
      ],
      "config_locations": [],
      "match_status": "exact",
      "difference": "",
      "metric_link": [
        "PSNR",
        "SSIM",
        "LPIPS"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    },
    {
      "claim_id": "C03",
      "paper_anchor": "Section 3.3",
      "claim": "DFM 保持 LL 不变，只学习细化 LH、HL、HH。",
      "evidence_class": "code_fact",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "DetailFrequencyEnhance.forward",
          "lines": "209-226"
        }
      ],
      "config_locations": [
        "mambair_6_my/options/train_MambaIR_SR_x4_rdfm.yml:68"
      ],
      "match_status": "exact",
      "difference": "IDWT 候选仍包含未经修改的 LL，因此最终写回增量不是纯高频残差；论文正文已经说明这一点。",
      "metric_link": [
        "PSNR",
        "HF-MAE"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    },
    {
      "claim_id": "C04",
      "paper_anchor": "Section 3.4",
      "claim": "候选更新使用组级、通道级和空间级三类权重调制。",
      "evidence_class": "code_fact",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "DetailFrequencyEnhance.__init__/forward",
          "lines": "99-112,234-245"
        }
      ],
      "config_locations": [],
      "match_status": "exact",
      "difference": "",
      "metric_link": [
        "PSNR",
        "SSIM",
        "Params"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    },
    {
      "claim_id": "C05",
      "paper_anchor": "Section 3.4",
      "claim": "输出投影采用近零初始化。",
      "evidence_class": "code_fact",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "DetailFrequencyEnhance.__init__",
          "lines": "109-112"
        }
      ],
      "config_locations": [],
      "match_status": "exact",
      "difference": "标准差为 0.001，不是严格零初始化。",
      "metric_link": [
        "PSNR"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    },
    {
      "claim_id": "C06",
      "paper_anchor": "Section 3.1",
      "claim": "六个残差组全部启用 DFM。",
      "evidence_class": "code_fact",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "MambaIR.__init__",
          "lines": "809-838"
        }
      ],
      "config_locations": [
        "mambair_6_my/options/train_MambaIR_SR_x4_rdfm.yml:69"
      ],
      "match_status": "exact",
      "difference": "",
      "metric_link": [
        "Params",
        "FLOPs",
        "latency"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    },
    {
      "claim_id": "C07",
      "paper_anchor": "Section 3.1 and 3.5",
      "claim": "DFM-Mamba 预测相对于 bicubic 基底的图像残差。",
      "evidence_class": "code_fact",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "MambaIR.forward",
          "lines": "922-955"
        }
      ],
      "config_locations": [],
      "match_status": "partial",
      "difference": "当前实现与论文一致，但原始 MambaIR baseline 不含 bicubic base；结构消融必须使用 matched reconstruction control。",
      "metric_link": [
        "PSNR",
        "SSIM"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    },
    {
      "claim_id": "C08",
      "paper_anchor": "Section 3.5",
      "claim": "正式结构比较使用 L1-only。",
      "evidence_class": "code_fact",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/models/sr_model.py",
          "symbol": "SRModel.init_training_settings/optimize_parameters",
          "lines": "35-67,92-122"
        }
      ],
      "config_locations": [
        "mambair_6_my/options/train_MambaIR_SR_x4_rdfm.yml:98-102",
        "comparative experiment/mambair,mambairv2/options/train_MambaIR_SR_x4.yml:91-102"
      ],
      "match_status": "partial",
      "difference": "原始 baseline YAML 保留了 freq_opt，但 SRModel 不读取该字段，因此实际执行仍为 L1-only；该死配置必须清理。",
      "metric_link": [
        "PSNR",
        "SSIM",
        "LPIPS"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    },
    {
      "claim_id": "C09",
      "paper_anchor": "Section 4.2",
      "claim": "模型训练 500k iterations。",
      "evidence_class": "paper_claim",
      "code_locations": [],
      "config_locations": [
        "comparative experiment/mambair,mambairv2/options/train_MambaIR_SR_x4.yml:87",
        "mambair_6_my/options/train_MambaIR_SR_x4_rdfm.yml:94"
      ],
      "match_status": "absent",
      "difference": "基线配置为 480k，RDFM 配置为 420k，实际基线结果来自 295k checkpoint。",
      "metric_link": [
        "PSNR",
        "SSIM",
        "LPIPS"
      ],
      "source": {
        "type": "local_paper",
        "fingerprint": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
      }
    },
    {
      "claim_id": "C10",
      "paper_anchor": "Table 1",
      "claim": "MambaIR 在 AID ×4 上为 31.1923 dB，DFM-Mamba 为 31.2071 dB。",
      "evidence_class": "paper_claim",
      "code_locations": [],
      "config_locations": [
        "comparative experiment/mambair,mambairv2/options/test_MambaIR_SR_x4.yml:54"
      ],
      "match_status": "uncertain",
      "difference": "用户确认 31.1923 对应本地 net_g_295000.pth；DFM 结果缺少同目录训练/评测日志，不能标记为本地复现。",
      "metric_link": [
        "PSNR"
      ],
      "source": {
        "type": "local_paper",
        "fingerprint": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
      }
    },
    {
      "claim_id": "C11",
      "paper_anchor": "Section 4.3",
      "claim": "LPIPS 使用 RGB 且与 PSNR/SSIM 一样裁边 4。",
      "evidence_class": "paper_claim",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/metrics/psnr_ssim.py",
          "symbol": "calculate_lpips",
          "lines": "176-222"
        }
      ],
      "config_locations": [
        "comparative experiment/mambair,mambairv2/options/test_MambaIR_SR_x4.yml:72-75"
      ],
      "match_status": "partial",
      "difference": "代码强制 RGB，但 YAML 使用 crop_border=2。",
      "metric_link": [
        "LPIPS"
      ],
      "source": {
        "type": "local_paper",
        "fingerprint": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
      }
    },
    {
      "claim_id": "C12",
      "paper_anchor": "Table 5",
      "claim": "DFM-Mamba 为 22.67M Params、298.32G FLOPs、110.76 ms，MambaIR 为 20.57M、288.99G、106.71 ms。",
      "evidence_class": "paper_claim",
      "code_locations": [
        {
          "path": "mambair_6_my/sr_model_profiler.py",
          "symbol": "measure_flops/measure_runtime_memory",
          "lines": "resolved-at-runtime"
        },
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "ResidualGroup.flops",
          "lines": "639-664"
        }
      ],
      "config_locations": [],
      "match_status": "uncertain",
      "difference": "未找到生成表 5 的原始输出；内建 DWT hf_pw FLOPs 公式把实际 3C→3C 近似为 3C→C；profiler 只报告平均延迟。",
      "metric_link": [
        "Params",
        "FLOPs",
        "VRAM",
        "latency"
      ],
      "source": {
        "type": "local_paper",
        "fingerprint": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
      }
    },
    {
      "claim_id": "C13",
      "paper_anchor": "Related Work, MambaIR",
      "claim": "MambaIR 通过状态空间模型、局部增强和通道注意力构建图像恢复基线。",
      "evidence_class": "paper_claim",
      "code_locations": [
        {
          "path": "comparative experiment/mambair,mambairv2/basicsr/archs/mambair_arch.py",
          "symbol": "VSSBlock/CAB/SS2D",
          "lines": "resolved-at-runtime"
        }
      ],
      "config_locations": [],
      "match_status": "exact",
      "difference": "",
      "metric_link": [
        "PSNR",
        "latency"
      ],
      "source": {
        "doi_or_url": "https://arxiv.org/abs/2402.15648",
        "verified": true
      }
    },
    {
      "claim_id": "C14",
      "paper_anchor": "Not documented",
      "claim": "DFM forward 的门控监控不影响模型推理效率。",
      "evidence_class": "analysis_hypothesis",
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "DetailFrequencyEnhance.forward",
          "lines": "248-252"
        }
      ],
      "config_locations": [],
      "match_status": "absent",
      "difference": "每组四次 .item() 会导致 CUDA 同步，必须在统一 profiling 前默认关闭。",
      "metric_link": [
        "latency"
      ],
      "source": {
        "type": "local_code",
        "fingerprint": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89"
      }
    }
  ]
}
```

## 瓶颈诊断

# DFM-Mamba 瓶颈报告

## 总结

当前模型的主要问题不是“频率建模完全无效”，而是收益、成本和论文叙事没有形成足够强的交换关系。AID 的报告增益只有 +0.0148 dB，六组 DFM 却增加约 2.10M 参数；同时 MambaIR 自身依赖专用扫描算子，部署和真实延迟不理想。下一阶段应从“继续叠加模块”转向“重分配固定计算预算并重构数据流”。

## B01：质量增益低于结构改动幅度

- 症状：论文报告 AID/DIOR/DOTA 的 PSNR 增益分别为 +0.0148/+0.0100/+0.0189 dB。
- 证据：论文表 1；AID 的完整 DFM 相对匹配控制仅 +0.0123 dB。
- 可能机制：DFM 对六个组均进行近似同构的高频补偿，缺少对真正困难组、通道和样本的预算选择；IDWT 候选包含原状态更新的 LL 与高频信息，调制对象仍较宽。
- 影响：PSNR、SSIM、论文创新性。
- 不确定性：缺少多种子结果；当前增益可能受 checkpoint 和训练长度影响。

## B02：三子带全通道混合导致参数效率低

- 症状：参数从 20.57M 增至 22.67M。
- 证据：`DetailFrequencyEnhance` 的 `hf_pw` 为 `3C→3C`；六组独立实例。
- 可能机制：`9C²` 参数在六组重复，且所有子带和通道都被同等赋予混合容量。
- 影响：Params、FLOPs、VRAM、训练速度。
- 置信度：高。

## B03：频率分支部署过密

- 症状：`freq_layers='all'`。
- 证据：当前 RDFM 配置第 69 行与 `MambaIR.__init__`。
- 可能机制：早期组主要建模浅层/低层特征，六组全部配置 DFM 可能产生低利用率重复计算。
- 影响：Params、latency、FLOPs。
- 不确定性：论文只有 `all` 的最终结果，缺少严格的 `last_one/last_half/all` 同协议消融日志。

## B04：监控代码污染真实延迟

- 症状：每个 DFM forward 执行四次 `.item()`。
- 证据：`mambair_6_my/basicsr/archs/mambair_arch.py:248-252`。
- 可能机制：CUDA 主机同步破坏流水执行。
- 影响：训练吞吐、median latency、p95 latency。
- 置信度：高。

## B05：MambaIR 的实际部署成本高

- 症状：论文表中 MambaIR 在 RTX 4090、`1×3×120×120` 输入上的报告延迟为 106.71 ms；本机 Windows 环境无法直接导入 `mamba_ssm`。
- 证据：论文表 5；本机环境检查。
- 可能机制：选择性扫描依赖专用 CUDA 扩展，FLOPs 不能反映 kernel launch、内存访问和平台兼容成本。
- 影响：latency、工程落地、复现风险。
- 置信度：中高；需要统一 profiler 重新测量。

## B06：实验协议与 checkpoint 不一致

- 症状：论文 500k、基线配置 480k、RDFM 配置 420k，实际基线权重为 295k。
- 证据：论文第 4.2 节、两个 YAML、用户确认。
- 可能机制：多次续训和配置沿用导致“计划迭代数”与“结果 checkpoint”混淆。
- 影响：结果可信度、可复现性、公平比较。
- 置信度：高。

## B07：LPIPS 协议不一致

- 症状：论文声明 LPIPS 裁边 4，测试 YAML 配置裁边 2。
- 证据：论文第 4.3 节与测试配置第 72–75 行。
- 影响：LPIPS 可比性。
- 处理原则：正式协议固定 RGB、crop 4；旧结果若无法重算则不得与新结果混用。

## B08：当前 profiler 不满足计划验收

- 症状：只报告平均 latency，没有 median/p95；DFM 内建 FLOPs 公式低估 `3C→3C` pointwise。
- 证据：`sr_model_profiler.py` 与 `ResidualGroup.flops`。
- 影响：FLOPs、latency、VRAM 结论。
- 处理原则：计划中建立独立 profile 命令，固定输入、dtype、warm-up、同步和重复次数。

## B09：结构比较存在重建参数化混杂

- 症状：原 MambaIR 直接输出 SR；当前 DFM-Mamba 同时改为 bicubic residual 输出。
- 证据：原始与当前 `MambaIR.forward`。
- 影响：不能把全部增益归因于 DFM。
- 处理原则：第一轮代理实验一次只改变一个变量；MambaIR 候选和 matched baseline 使用同一种输出参数化。

## B10：创新边界与既有频率 Mamba 工作重叠

- 症状：FMSR 已经在 RSISR 中结合 Frequency Selection、VSSM、Hybrid Gate 和多级融合。
- 已验证来源：
  - DOI：https://doi.org/10.1109/TMM.2024.3521798
  - 官方代码：https://github.com/XY-boy/FreMamba
- 风险：继续采用“空间 Mamba + 频率分支 + gate + fusion”的一般叙述，难以体现实质差异。
- 处理原则：核心差异必须落在“固定预算下的状态更新选择/路由”或“无 Mamba 的部署型主干”，不能只更换频域算子。

## B11：Rep-Mamba 只能作为风险提示

- 现状：https://github.com/meigeni0929/Rep-Mamba 提供 README 和少量代码，但仓库没有可见论文 DOI/URL，也没有 LICENSE。
- 证据等级：`[unverified]`。
- 处理原则：不把它用于创新性证明，不直接复制代码；仅提醒“重参数化 Mamba + 轻量 RSISR”方向已有人公开宣称。

## B12：非 Mamba 路线缺少当前仓库内的强轻量主干

- 症状：现有对比包含 EDSR、RDN、FAT、RGT，但没有以真实延迟为设计目标的现代轻量 CNN 主干。
- 已验证可参考证据：
  - PLKSR：https://arxiv.org/abs/2404.11848 ，官方 MIT 代码 https://github.com/dslisleedh/PLKSR
  - SAFMN：https://arxiv.org/abs/2302.13800 ，官方代码 https://github.com/sunny2109/SAFMN
- 影响：自建路线需要先建立一个可部署、可在 Windows/RTX 4060 上运行的 BasicSR 基线。
- 处理原则：优先采用 partial large-kernel CNN 作为架构参照，避免依赖 Mamba/Transformer 专用算子。

## 候选创新点

```json
{
  "schema_version": "1.0",
  "run_id": "20260725T173552Z-dfm-balanced",
  "created_at": "2026-07-25T17:54:31Z",
  "source_fingerprints": {
    "repository": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89",
    "baseline_config": "sha256:aa2e0f05d961c3cf8df09042a5d97adf22fbb42e82fce52a3b1aac4a8349f9d1",
    "paper": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
  },
  "input_artifacts": [
    "design-brief.json",
    "baseline-architecture.md",
    "paper-code-map.json",
    "bottleneck-report.md"
  ],
  "output_artifacts": [
    "candidate-ledger.json",
    "evidence-index.json",
    "killed-candidates.md",
    "ranked-survivors.json"
  ],
  "status": "screening",
  "warnings": [
    "所有质量变化均为待验证假设，不能写入论文结果表。",
    "S1 的延迟硬门槛必须在 Linux RTX 4090 上按 matched MambaIR 协议确认；本地 RTX 4060 只能做结构与相对趋势检查。",
    "S2 的 31.15 dB 是目标门槛，不是预测结果。"
  ],
  "weights": {
    "quality": 0.4,
    "novelty": 0.2,
    "feasibility": 0.15,
    "compute": 0.15,
    "inference": 0.1
  },
  "budgets": {
    "params_pct": 15.0,
    "flops_pct": 15.0,
    "vram_pct": 15.0,
    "latency_pct": 15.0
  },
  "hard_limits": {},
  "track_hard_limits": {
    "S1": {
      "params_m_max": 20.57,
      "latency_relative_max": 1.0,
      "aid_psnr_delta_db_goal": 0.03
    },
    "S2": {
      "params_m_max": 5.0,
      "latency_relative_max": 0.4,
      "aid_psnr_db_goal": 31.15
    }
  },
  "candidates": [
    {
      "id": "C01",
      "title": "Frozen-Route Shared Haar Adapter MambaIR",
      "direction": "architecture",
      "strategy_track": "S1",
      "novelty_label": "known_combination",
      "hypothesis": "在六个残差组之间学习固定 top-2 频率写回位置，并共享一个低秩 Haar 细节适配器，同时把两个被选组各削减一个 VSSBlock，可在不高于原 MambaIR 参数和延迟的前提下把频率容量集中到最有效的深层状态更新。",
      "mechanism": "训练阶段以 straight-through top-k 组掩码评估共享适配器，评估和部署阶段冻结两个组索引；适配器仅处理 group state update 的 detail residual，使用 3C→48→3C 的低秩子带混合并近零写回。深度从 [6,6,6,6,6,6] 改为 [6,6,6,6,5,5] 形成固定预算。",
      "bottleneck_ids": [
        "B01",
        "B02",
        "B03",
        "B05",
        "B10"
      ],
      "evidence": [
        {
          "ref": "E01",
          "claim": "MambaIR 的状态空间主干与局部增强基线。"
        },
        {
          "ref": "E03",
          "claim": "已有 FMSR 覆盖一般性的 Mamba+频率选择，因此本候选必须以固定预算、跨组共享和冻结路由形成差异。"
        },
        {
          "ref": "local:bottleneck-report.md#B02-B03",
          "claim": "六组独立 3C→3C 混合是参数和部署过密的直接瓶颈。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "SharedHaarDetailAdapter.__init__/forward",
          "insertion": "新建共享低秩 Haar 适配器；由 RoutedFrequencyMambaIR 持有唯一实例。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "RoutedResidualGroup.forward",
          "insertion": "复用 mambair_arch.py:614-637 的 group state update 位置，在 self.conv 前写回 detail adapter 输出。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "ARCH_REGISTRY['RoutedFrequencyMambaIR']",
          "insertion": "新架构入口，加载 net_g_295000.pth 时执行显式迁移。"
        }
      ],
      "tensor_contract": {
        "network": "float32 B×3×H×W -> float32 B×3×4H×4W",
        "group": "B×(H·W)×180 -> B×(H·W)×180",
        "adapter": "detail B×180×H×W -> delta B×180×H×W；奇数 H/W 反射补齐后精确裁回",
        "residual": "delta 近零初始化；未路由组严格等价于无频率支路",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "AID 相对 matched MambaIR 的目标为 >= +0.03 dB；未测。",
        "SSIM": "不低于 matched MambaIR 的三种子均值；未测。",
        "LPIPS": "不劣于 matched MambaIR 超过 0.002；未测。",
        "Params": "绝对值 18.9M-20.3M，必须 <=20.57M。",
        "latency": "RTX 4090 median 相对值 0.90-1.00，必须 <=1.00。"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -8.0,
          "max": -1.3
        },
        "flops_pct": {
          "min": -8.0,
          "max": -1.0
        },
        "vram_pct": {
          "min": -8.0,
          "max": 0.0
        },
        "latency_pct": {
          "min": -10.0,
          "max": 0.0
        },
        "basis": "删除 2/36 个 VSSBlock，新增一个共享 3C→48→3C 低秩适配器和 6 个标量路由 logit；最终以 profile_network.py 实测为准。"
      },
      "implementation_risks": [
        "训练态 soft/straight-through 路由与冻结部署图必须输出一致的 top-2 索引。",
        "原 checkpoint 的两个尾部 VSSBlock 需要显式丢弃清单，不能用未记录的 strict=False。",
        "mamba_ssm 在本机不可用，完整结构构造和测速需服务器再次授权后执行。"
      ],
      "training_risks": [
        "静态路由 logit 可能早期塌缩到同一深层模式。",
        "削减两块可能抵消频率适配器带来的质量收益。"
      ],
      "falsifying_experiment": {
        "factor": "仅改变 fixed-budget routed shared adapter；损失、数据、重建方式和预算保持一致。",
        "proxy": "seed=42，固定 AID 子集，baseline/candidate 各 50k iterations。",
        "kill_if": "AID PSNR 增量 <+0.03 dB，Params >20.57M，或 RTX 4090 median latency >1.00× matched MambaIR；任一即淘汰。"
      },
      "scores": {
        "quality": 4.5,
        "novelty": 4.2,
        "feasibility": 3.8,
        "compute": 4.8,
        "inference": 4.3
      },
      "confidence": "medium",
      "status": "active",
      "kill_reason": ""
    },
    {
      "id": "C02",
      "title": "Partial Large-Kernel Recurrent Detail-State SR",
      "direction": "architecture",
      "strategy_track": "S2",
      "novelty_label": "known_combination",
      "hypothesis": "纯 CNN 主干若只在 1/4 通道上执行大核空间混合，并把跨块高频新增量压缩成显式 detail state 递推，可在 5M 参数和 0.4× MambaIR 延迟内保留遥感小目标与边缘恢复能力。",
      "mechanism": "每个 PDLK block 接收 feature 和 16 通道 detail state；partial depthwise 17×17 建模较大局部上下文，3×3 depthwise high-pass 提取本块新增细节，sigmoid 有界的 alpha/beta 更新 state，1×1 投影写回 feature。十六个块后只使用一次 Conv2d(64,48,3)+PixelShuffle(4)。",
      "bottleneck_ids": [
        "B01",
        "B05",
        "B10",
        "B12"
      ],
      "evidence": [
        {
          "ref": "E05",
          "claim": "PLKSR 证明 partial large-kernel 是高效 SR 的可行算子基线。"
        },
        {
          "ref": "E06",
          "claim": "PLKSR 官方 MIT 代码提供可核验的工程参考，但本候选不复制代码。"
        },
        {
          "ref": "local:paper-code-map.json#C02",
          "claim": "当前论文的 detail residual 定义可重构为跨块状态，而不是外挂频率模块。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "PartialLargeKernelMixer.forward",
          "insertion": "新建 partial 17×17 depthwise mixer；输入输出均为 B×64×H×W。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "DetailStateBlock.forward",
          "insertion": "实现 (feature,state)->(feature,state) 的十六块递推。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "ARCH_REGISTRY['DetailStatePLKSR']",
          "insertion": "新建 x4 纯 CNN 网络入口。"
        }
      ],
      "tensor_contract": {
        "network": "float32 B×3×H×W -> float32 B×3×4H×4W",
        "feature": "每块 B×64×H×W -> B×64×H×W",
        "state": "首块零状态 B×16×H×W；每块输出同形状和 dtype/device",
        "update": "state_next = sigmoid(beta)·state + sigmoid(alpha)·highpass(feature_partial)",
        "reconstruction": "单一 Conv2d(64,48,3,1,1)+PixelShuffle(4)，与 bicubic residual 的 matched control 分开消融",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "AID 目标 >=31.15 dB；未测。",
        "SSIM": "相对选定轻量 CNN matched baseline 不下降；未测。",
        "LPIPS": "相对选定轻量 CNN matched baseline 不劣于 0.002；未测。",
        "Params": "规划期结构原型实测 1.608816M；正式实现必须 <=5.0M。",
        "latency": "RTX 4090 median 相对 MambaIR 0.15-0.40，必须 <=0.40。"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -92.2,
          "max": -76.7
        },
        "flops_pct": {
          "min": -90.0,
          "max": -70.0
        },
        "vram_pct": {
          "min": -85.0,
          "max": -55.0
        },
        "latency_pct": {
          "min": -85.0,
          "max": -60.0
        },
        "basis": "相对 20.57M MambaIR；规划期独立原型 64 通道、16 blocks、partial_ratio=0.25、state_channels=16、单 PixelShuffle x4 实测 1.608816M；正式 BasicSR 实现仍需统一 profiler 复测。"
      },
      "implementation_risks": [
        "17×17 depthwise 在不同 CUDA/cuDNN 版本上的真实延迟可能非单调。",
        "显式 tuple state 不应传入 nn.Sequential，需在网络 loop 中管理。",
        "必须验证 ONNX 导出只含标准 Conv/Pool/Sigmoid/PixelShuffle 算子。"
      ],
      "training_risks": [
        "从头训练 50k 的早期排名方差高。",
        "state 更新若长期饱和会退化成普通残差 CNN。"
      ],
      "falsifying_experiment": {
        "factor": "在同一个 64通道/16块 CNN matched baseline 上，只加入 recurrent detail state；partial large-kernel 先固定。",
        "proxy": "seed=42，固定 AID 子集，baseline/candidate 各 50k iterations。",
        "kill_if": "AID PSNR <31.15 dB，Params >5.0M，RTX 4090 median latency >0.40× MambaIR，或 50k 内出现 state 饱和比例 >90%。"
      },
      "scores": {
        "quality": 4.3,
        "novelty": 4.2,
        "feasibility": 4.4,
        "compute": 4.7,
        "inference": 4.8
      },
      "confidence": "medium",
      "status": "active",
      "kill_reason": ""
    },
    {
      "id": "C03",
      "title": "Corrected Six-Group Dense DWT-DFM",
      "direction": "frequency",
      "strategy_track": "S1",
      "novelty_label": "project_new",
      "hypothesis": "保留六组 DWT-DFM，仅修正 FLOPs 公式和监控同步即可维持当前质量。",
      "mechanism": "继续在每个 ResidualGroup 使用独立 3C→3C pointwise 子带混合，只关闭 .item() 监控。",
      "bottleneck_ids": [
        "B04",
        "B08"
      ],
      "evidence": [
        {
          "ref": "local:mambair_arch.py:93-95",
          "claim": "当前实现确实为每组 3C→3C。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "DetailFrequencyEnhance.forward/ResidualGroup.flops",
          "insertion": "修正监控和 FLOPs 公式。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×180×H×W -> B×180×H×W",
        "residual": "沿用当前写回",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "近似当前 DFM-Mamba",
        "SSIM": "近似不变",
        "LPIPS": "近似不变",
        "Params": "约22.67M",
        "latency": "关闭同步后下降"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 9.5,
          "max": 10.5
        },
        "flops_pct": {
          "min": 3.0,
          "max": 8.0
        },
        "vram_pct": {
          "min": 2.0,
          "max": 10.0
        },
        "latency_pct": {
          "min": 0.0,
          "max": 10.0
        },
        "basis": "当前论文表值和代码参数解析。"
      },
      "implementation_risks": [
        "只能修复测量污染，不能消除模型本身重复容量。"
      ],
      "training_risks": [
        "质量收益仍可能只有约+0.015 dB。"
      ],
      "falsifying_experiment": {
        "factor": "只关闭监控同步",
        "proxy": "统一 profiler",
        "kill_if": "参数仍高于20.57M"
      },
      "scores": {
        "quality": 2.0,
        "novelty": 1.0,
        "feasibility": 5.0,
        "compute": 1.5,
        "inference": 2.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是硬预算失败：代码解析下限约22.52M，已高于 S1 的20.57M参数上限；关闭监控只能降延迟，不能降参数。"
    },
    {
      "id": "C04",
      "title": "Parallel Frequency-Selection Mamba Branch",
      "direction": "frequency",
      "strategy_track": "S1",
      "novelty_label": "domain_adaptation",
      "hypothesis": "并行频率选择分支与 VSSM 融合可增强遥感纹理。",
      "mechanism": "在每个 stage 并行执行 frequency selection、VSSM 和 hybrid gate 后融合。",
      "bottleneck_ids": [
        "B01",
        "B10"
      ],
      "evidence": [
        {
          "ref": "E03",
          "claim": "FMSR 已在 RSISR 实现 Frequency Selection、VSSM、Hybrid Gate 和多级融合。"
        },
        {
          "ref": "E04",
          "claim": "官方代码公开了对应实现。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "ResidualGroup.forward",
          "insertion": "在 mambair_arch.py:618-631 添加并行频率路径。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×180×H×W -> B×180×H×W",
        "residual": "并行融合后组残差",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能上升",
        "SSIM": "可能上升",
        "LPIPS": "不确定",
        "Params": "上升",
        "latency": "上升"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 8.0,
          "max": 25.0
        },
        "flops_pct": {
          "min": 10.0,
          "max": 35.0
        },
        "vram_pct": {
          "min": 8.0,
          "max": 25.0
        },
        "latency_pct": {
          "min": 10.0,
          "max": 40.0
        },
        "basis": "并行分支和多级融合的结构下界。"
      },
      "implementation_risks": [
        "与现有 FMSR 结构边界难以区分。"
      ],
      "training_risks": [
        "分支竞争导致门控塌缩。"
      ],
      "falsifying_experiment": {
        "factor": "单组频率并行分支",
        "proxy": "20k exploratory",
        "kill_if": "无法形成不同于 FMSR 的机制与消融"
      },
      "scores": {
        "quality": 3.5,
        "novelty": 0.8,
        "feasibility": 3.0,
        "compute": 1.5,
        "inference": 1.0
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是文献重复：FMSR 已在同一 RSISR 场景组合 Frequency Selection、VSSM、Hybrid Gate 与多级融合，本候选没有实质机制差异。"
    },
    {
      "id": "C05",
      "title": "Deformable Sparse Frequency Sampler",
      "direction": "new_module",
      "strategy_track": "S1",
      "novelty_label": "possible_literature_novelty",
      "hypothesis": "可变形采样只计算显著高频位置能减少频率分支算力。",
      "mechanism": "预测 offset 和 mask 后调用 DCNv4 风格稀疏采样处理 detail residual。",
      "bottleneck_ids": [
        "B02",
        "B03",
        "B05"
      ],
      "evidence": [
        {
          "ref": "local:design-brief.json",
          "claim": "部署版不得依赖额外 custom CUDA operator。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "ResidualGroup.forward",
          "insertion": "替换 mambair_arch.py:628 的 freq_enhance 调用。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×180×H×W -> B×180×H×W",
        "residual": "稀疏采样后散射回原网格",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "不确定",
        "SSIM": "不确定",
        "LPIPS": "可能改善",
        "Params": "小幅增加",
        "latency": "依赖自定义核"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.0,
          "max": 5.0
        },
        "flops_pct": {
          "min": -5.0,
          "max": 5.0
        },
        "vram_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "latency_pct": {
          "min": -5.0,
          "max": 30.0
        },
        "basis": "offset/mask 网络加稀疏采样；无当前硬件实测。"
      },
      "implementation_risks": [
        "Windows、本地 ONNX 和 TensorRT 需要额外扩展。"
      ],
      "training_risks": [
        "offset 早期不稳定。"
      ],
      "falsifying_experiment": {
        "factor": "DCN稀疏采样",
        "proxy": "结构与导出测试",
        "kill_if": "依赖 custom CUDA extension"
      },
      "scores": {
        "quality": 3.0,
        "novelty": 3.5,
        "feasibility": 1.0,
        "compute": 2.5,
        "inference": 1.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "首个致命原因是依赖不可用：候选需要额外可变形采样 CUDA 扩展，违反 S2 的标准算子部署约束，也无法在当前 Windows 环境直接验证。"
    },
    {
      "id": "C06",
      "title": "Width-Reduced MambaIRv2-Light Substitution",
      "direction": "module_refinement",
      "strategy_track": "S2",
      "novelty_label": "project_new",
      "hypothesis": "直接把主干换成 MambaIRv2-Light 并缩窄通道可降低参数。",
      "mechanism": "使用现有 ARCH_REGISTRY['MambaIRv2Light']，embed_dim=48、depths=[5,5,5,5]。",
      "bottleneck_ids": [
        "B05",
        "B12"
      ],
      "evidence": [
        {
          "ref": "local:options/train/mambairv2/train_MambaIRv2_lightSR_x4.yml",
          "claim": "仓库已有该配置和架构。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambairv2light_arch.py",
          "symbol": "ARCH_REGISTRY['MambaIRv2Light']",
          "insertion": "直接复用现有入口。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "保持现有 MambaIRv2Light 合同",
        "residual": "现有实现",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "未知",
        "SSIM": "未知",
        "LPIPS": "未知",
        "Params": "下降",
        "latency": "仍依赖Mamba核"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -90.0,
          "max": -50.0
        },
        "flops_pct": {
          "min": -90.0,
          "max": -40.0
        },
        "vram_pct": {
          "min": -80.0,
          "max": -30.0
        },
        "latency_pct": {
          "min": -70.0,
          "max": -10.0
        },
        "basis": "现有 light 配置相对 full MambaIR 的宽深缩减。"
      },
      "implementation_risks": [
        "仍依赖 mamba_ssm/scan 路径。"
      ],
      "training_risks": [
        "缩宽可能带来显著质量下降。"
      ],
      "falsifying_experiment": {
        "factor": "只换现有轻量基线",
        "proxy": "50k",
        "kill_if": "仍依赖专用Mamba算子"
      },
      "scores": {
        "quality": 2.8,
        "novelty": 0.5,
        "feasibility": 4.0,
        "compute": 4.0,
        "inference": 2.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是基线重复：仓库已包含同名 MambaIRv2Light 架构与 x4 配置，直接缩宽没有项目创新，且仍未解决专用 Mamba 算子依赖。"
    },
    {
      "id": "C07",
      "title": "SAFMN Plus Wavelet Texture Gate",
      "direction": "detail_texture",
      "strategy_track": "S3",
      "novelty_label": "known_combination",
      "hypothesis": "SAFMN 的多尺度调制叠加 DWT 纹理门控可提升细节。",
      "mechanism": "在 SAFMN block 后加入与当前 DFM 同类的三门控 Haar 高频写回。",
      "bottleneck_ids": [
        "B01",
        "B12"
      ],
      "evidence": [
        {
          "ref": "E07",
          "claim": "SAFMN 已实现高效多尺度特征调制。"
        },
        {
          "ref": "E08",
          "claim": "官方实现可用作工程参考。"
        },
        {
          "ref": "local:mambair_arch.py:209-245",
          "claim": "当前项目已有 DWT 三门控写回。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/safmn_wavelet_arch.py",
          "symbol": "SAFMNWaveletBlock.forward",
          "insertion": "新建 SAFMN 后置 DWT 门控。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×C×H×W -> B×C×H×W",
        "residual": "SAFMN输出加DWT增量",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能小幅上升",
        "SSIM": "可能上升",
        "LPIPS": "不确定",
        "Params": "上升",
        "latency": "上升"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -90.0,
          "max": -60.0
        },
        "flops_pct": {
          "min": -90.0,
          "max": -50.0
        },
        "vram_pct": {
          "min": -85.0,
          "max": -40.0
        },
        "latency_pct": {
          "min": -80.0,
          "max": -40.0
        },
        "basis": "相对 full MambaIR，但相对 SAFMN 基线是正开销。"
      },
      "implementation_risks": [
        "容易退化成模块堆叠。"
      ],
      "training_risks": [
        "多尺度调制和波门控功能重叠。"
      ],
      "falsifying_experiment": {
        "factor": "SAFMN后加DWT",
        "proxy": "50k",
        "kill_if": "无法隔离出区别于当前DFM的机制"
      },
      "scores": {
        "quality": 3.3,
        "novelty": 1.5,
        "feasibility": 4.0,
        "compute": 4.0,
        "inference": 4.0
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "首个致命原因是基线机制重复：候选只是把已公开 SAFMN 与本项目现有 DWT 三门控串联，没有新的数据流或交互假设，属于原问题中的模块堆叠。"
    },
    {
      "id": "C08",
      "title": "Global Cross-Scale Transformer SR",
      "direction": "architecture",
      "strategy_track": "S2",
      "novelty_label": "domain_adaptation",
      "hypothesis": "全局跨尺度注意力能改善大场景一致性。",
      "mechanism": "在全分辨率 LR 特征上执行全局 self-attention 和跨尺度 token fusion。",
      "bottleneck_ids": [
        "B01",
        "B12"
      ],
      "evidence": [
        {
          "ref": "local:design-brief.json",
          "claim": "S2 明确禁止全局二次注意力。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/global_transformer_sr_arch.py",
          "symbol": "GlobalCrossScaleAttention.forward",
          "insertion": "拟新增全局注意力主干。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×HW×C -> B×HW×C",
        "residual": "token residual",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能上升",
        "SSIM": "可能上升",
        "LPIPS": "不确定",
        "Params": "可控",
        "latency": "随HW二次增长"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -85.0,
          "max": -50.0
        },
        "flops_pct": {
          "min": -20.0,
          "max": 200.0
        },
        "vram_pct": {
          "min": 10.0,
          "max": 300.0
        },
        "latency_pct": {
          "min": -20.0,
          "max": 200.0
        },
        "basis": "注意力矩阵为 (HW)²。"
      },
      "implementation_risks": [
        "120×120输入已产生大注意力矩阵。"
      ],
      "training_risks": [
        "8GB 本地显存易 OOM。"
      ],
      "falsifying_experiment": {
        "factor": "全局注意力",
        "proxy": "shape/VRAM",
        "kill_if": "出现二次复杂度"
      },
      "scores": {
        "quality": 3.5,
        "novelty": 2.0,
        "feasibility": 1.5,
        "compute": 0.5,
        "inference": 0.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是硬约束失败：全局注意力的 (HW)² 复杂度直接违反 S2 禁止 quadratic global attention 的部署要求。"
    },
    {
      "id": "C09",
      "title": "GAN Texture Hallucination Head",
      "direction": "detail_texture",
      "strategy_track": "S2",
      "novelty_label": "project_new",
      "hypothesis": "对抗纹理头能改善视觉纹理和 LPIPS。",
      "mechanism": "增加判别器、VGG perceptual loss 和纹理生成头。",
      "bottleneck_ids": [
        "B01",
        "B07"
      ],
      "evidence": [
        {
          "ref": "local:design-brief.json",
          "claim": "正式结构比较固定 L1-only。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/models/sr_model.py",
          "symbol": "SRModel.init_training_settings/optimize_parameters",
          "insertion": "增加判别器和 perceptual/GAN loss。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "RGB纹理残差",
        "residual": "生成头写回RGB",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能下降",
        "SSIM": "可能下降",
        "LPIPS": "可能改善",
        "Params": "增加",
        "latency": "增加"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.0,
          "max": 30.0
        },
        "flops_pct": {
          "min": 1.0,
          "max": 30.0
        },
        "vram_pct": {
          "min": 20.0,
          "max": 100.0
        },
        "latency_pct": {
          "min": 1.0,
          "max": 20.0
        },
        "basis": "生成头与训练判别器。"
      },
      "implementation_risks": [
        "需要新增模型和损失注册。"
      ],
      "training_risks": [
        "遥感小目标可能产生幻觉。"
      ],
      "falsifying_experiment": {
        "factor": "GAN/perceptual loss",
        "proxy": "不执行",
        "kill_if": "改变L1-only协议"
      },
      "scores": {
        "quality": 1.5,
        "novelty": 1.0,
        "feasibility": 2.0,
        "compute": 1.5,
        "inference": 2.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是实验协议冲突：候选必须加入 perceptual/GAN loss，违反用户已确认的正式结构比较 L1-only。"
    },
    {
      "id": "C10",
      "title": "Trainable Frequency Loss Revival",
      "direction": "frequency",
      "strategy_track": "S1",
      "novelty_label": "project_new",
      "hypothesis": "启用 YAML 中的 freq_opt 可直接提高高频质量。",
      "mechanism": "让 SRModel 读取 freq_opt 并把 FrequencyLoss 加到总损失。",
      "bottleneck_ids": [
        "B01",
        "B06"
      ],
      "evidence": [
        {
          "ref": "local:paper-code-map.json#C08",
          "claim": "当前 freq_opt 是死配置，实际训练为 L1-only。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/models/sr_model.py",
          "symbol": "SRModel.init_training_settings/optimize_parameters",
          "insertion": "读取并累加 freq_opt。"
        }
      ],
      "tensor_contract": {
        "network": "输出形状不变",
        "module": "loss scalar",
        "residual": "不适用",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "不确定",
        "SSIM": "不确定",
        "LPIPS": "不确定",
        "Params": "不变",
        "latency": "推理不变"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "flops_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "vram_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "latency_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "basis": "仅训练损失改变，推理图不变。"
      },
      "implementation_risks": [
        "会把历史死配置误当成既有实验。"
      ],
      "training_risks": [
        "结构与训练变量混杂。"
      ],
      "falsifying_experiment": {
        "factor": "FrequencyLoss",
        "proxy": "只可作为独立附加实验",
        "kill_if": "进入正式结构比较"
      },
      "scores": {
        "quality": 2.5,
        "novelty": 0.5,
        "feasibility": 4.5,
        "compute": 5.0,
        "inference": 5.0
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是正式协议冲突：启用 FrequencyLoss 会把训练配方与结构变量同时改变，不符合 L1-only 结构比较。"
    },
    {
      "id": "C11",
      "title": "Bicubic Residual Reparameterization Only",
      "direction": "module_refinement",
      "strategy_track": "S1",
      "novelty_label": "project_new",
      "hypothesis": "只把原 MambaIR 改成预测 bicubic residual 即可提高 PSNR。",
      "mechanism": "网络输出加 bicubic(x)，其余主干完全不变。",
      "bottleneck_ids": [
        "B09"
      ],
      "evidence": [
        {
          "ref": "local:mambair_arch.py:922-955",
          "claim": "当前 DFM-Mamba 已包含该重建方式。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "MambaIR.forward",
          "insertion": "沿用 mambair_arch.py:923-951。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "RGB residual",
        "residual": "out + bicubic(x)",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能小幅变化",
        "SSIM": "可能小幅变化",
        "LPIPS": "不确定",
        "Params": "不变",
        "latency": "小幅增加"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "flops_pct": {
          "min": 0.0,
          "max": 0.5
        },
        "vram_pct": {
          "min": 0.0,
          "max": 2.0
        },
        "latency_pct": {
          "min": 0.0,
          "max": 3.0
        },
        "basis": "只增加一次 bicubic 插值和加法。"
      },
      "implementation_risks": [
        "若未设 matched control 会继续污染归因。"
      ],
      "training_risks": [
        "checkpoint 直接迁移时输出分布改变。"
      ],
      "falsifying_experiment": {
        "factor": "仅重建参数化",
        "proxy": "matched control",
        "kill_if": "机制已存在于当前代码"
      },
      "scores": {
        "quality": 2.5,
        "novelty": 0.0,
        "feasibility": 5.0,
        "compute": 5.0,
        "inference": 4.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是基线重复：bicubic residual 已存在于当前 mambair_arch.py:922-955，单独采用它不是新候选，只能作为 matched reconstruction control。"
    },
    {
      "id": "C12",
      "title": "Rep-Mamba Reparameterized Scan Replacement",
      "direction": "module_refinement",
      "strategy_track": "S1",
      "novelty_label": "possible_literature_novelty",
      "hypothesis": "训练时多分支、部署时折叠的 Mamba block 可同时改善精度与延迟。",
      "mechanism": "参考 Rep-Mamba 仓库把 VSSBlock 改成训练多分支并在部署前重参数化。",
      "bottleneck_ids": [
        "B05",
        "B11"
      ],
      "evidence": [
        {
          "ref": "E09",
          "claim": "公开仓库可访问，但论文与许可证未核验。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "VSSBlock.forward",
          "insertion": "替换 mambair_arch.py:492 的 block 数据流。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×HW×180 -> B×HW×180",
        "residual": "训练/部署输出需数值等价",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "未知",
        "SSIM": "未知",
        "LPIPS": "未知",
        "Params": "部署态未知",
        "latency": "未知"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.0,
          "max": 30.0
        },
        "flops_pct": {
          "min": 0.0,
          "max": 30.0
        },
        "vram_pct": {
          "min": 0.0,
          "max": 40.0
        },
        "latency_pct": {
          "min": -10.0,
          "max": 20.0
        },
        "basis": "缺少经核验论文、许可证和统一 profiler，区间可信度低。"
      },
      "implementation_risks": [
        "无可核验 LICENSE，不得复制代码。"
      ],
      "training_risks": [
        "折叠等价性和 selective scan 兼容性未知。"
      ],
      "falsifying_experiment": {
        "factor": "重参数化block",
        "proxy": "不执行代码复制",
        "kill_if": "论文或许可证无法核验"
      },
      "scores": {
        "quality": 2.5,
        "novelty": 2.0,
        "feasibility": 1.0,
        "compute": 2.0,
        "inference": 2.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "首个致命原因是可用证据与许可缺失：Rep-Mamba 仓库未核验到论文 URL/DOI 和 LICENSE，不能据此证明创新性，也不能安全复制实现。"
    }
  ]
}
```

## 淘汰记录

# 被淘汰候选

本文件按 scientific kill-chain 记录每个候选遇到的第一个致命原因。评分不覆盖致命淘汰条件。

| ID | 候选 | 首个致命原因 |
|---|---|---|
| C03 | Corrected Six-Group Dense DWT-DFM | 硬预算失败：代码解析下限约 22.52M，超过 S1 的 20.57M 参数上限；关闭 `.item()` 监控不能减少参数。 |
| C04 | Parallel Frequency-Selection Mamba Branch | 文献重复：FMSR 已在同一 RSISR 场景组合 Frequency Selection、VSSM、Hybrid Gate 和多级融合。 |
| C05 | Deformable Sparse Frequency Sampler | 依赖不可用：需要额外可变形采样 CUDA 扩展，违反标准算子部署约束，当前 Windows 环境也不能直接验证。 |
| C06 | Width-Reduced MambaIRv2-Light Substitution | 基线重复：仓库已有 `MambaIRv2Light` 和 x4 配置，直接缩宽不是项目创新，且仍依赖 Mamba 算子。 |
| C07 | SAFMN Plus Wavelet Texture Gate | 机制重复：只是把公开 SAFMN 与项目现有 DWT 三门控串联，没有新的数据流或交互假设。 |
| C08 | Global Cross-Scale Transformer SR | 硬约束失败：`(HW)^2` 全局注意力违反 S2 禁止 quadratic global attention 的部署要求。 |
| C09 | GAN Texture Hallucination Head | 协议冲突：需要 perceptual/GAN loss，违反正式结构比较固定 `L1-only`。 |
| C10 | Trainable Frequency Loss Revival | 协议冲突：启用 `freq_opt` 会同时改变训练配方与结构变量，不符合 `L1-only` 结构比较。 |
| C11 | Bicubic Residual Reparameterization Only | 基线重复：该重建方式已存在于当前 `MambaIR.forward`，只能作为 matched reconstruction control。 |
| C12 | Rep-Mamba Reparameterized Scan Replacement | 证据与许可缺失：未核验论文 URL/DOI 与 LICENSE，不能用于创新性证明或安全复制。 |

保留候选只有 `C01` 和 `C02`。它们仍是待实验否证的假设，不代表已经取得性能增益。

## 幸存方案排名

```json
{
  "schema_version": "1.0",
  "run_id": "20260725T173552Z-dfm-balanced",
  "created_at": "2026-07-25T18:00:32Z",
  "source_fingerprints": {
    "repository": "git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89",
    "baseline_config": "sha256:aa2e0f05d961c3cf8df09042a5d97adf22fbb42e82fce52a3b1aac4a8349f9d1",
    "paper": "sha256:fe70ee5742db6192a208d1b655704c46be215085f0a5db96be3d586dcbbf1ddb"
  },
  "input_artifacts": [
    "C:\\Users\\64867\\Documents\\rs_work\\work\\basicsr-innovation\\20260725T173552Z-dfm-balanced\\candidate-ledger.json"
  ],
  "output_artifacts": [
    "C:\\Users\\64867\\Documents\\rs_work\\work\\basicsr-innovation\\20260725T173552Z-dfm-balanced\\ranked-survivors.json"
  ],
  "status": "screening-complete",
  "warnings": [
    "所有质量变化均为待验证假设，不能写入论文结果表。",
    "S1 的延迟硬门槛必须在 Linux RTX 4090 上按 matched MambaIR 协议确认；本地 RTX 4060 只能做结构与相对趋势检查。",
    "S2 的 31.15 dB 是目标门槛，不是预测结果。"
  ],
  "weights": {
    "quality": 0.4,
    "novelty": 0.2,
    "feasibility": 0.15,
    "compute": 0.15,
    "inference": 0.1
  },
  "budgets": {
    "params_pct": 15.0,
    "flops_pct": 15.0,
    "vram_pct": 15.0,
    "latency_pct": 15.0
  },
  "hard_limits": {},
  "threshold": 65.0,
  "ranked_candidates": [
    {
      "id": "C02",
      "title": "Partial Large-Kernel Recurrent Detail-State SR",
      "direction": "architecture",
      "strategy_track": "S2",
      "novelty_label": "known_combination",
      "hypothesis": "纯 CNN 主干若只在 1/4 通道上执行大核空间混合，并把跨块高频新增量压缩成显式 detail state 递推，可在 5M 参数和 0.4× MambaIR 延迟内保留遥感小目标与边缘恢复能力。",
      "mechanism": "每个 PDLK block 接收 feature 和 16 通道 detail state；partial depthwise 17×17 建模较大局部上下文，3×3 depthwise high-pass 提取本块新增细节，sigmoid 有界的 alpha/beta 更新 state，1×1 投影写回 feature。十六个块后只使用一次 Conv2d(64,48,3)+PixelShuffle(4)。",
      "bottleneck_ids": [
        "B01",
        "B05",
        "B10",
        "B12"
      ],
      "evidence": [
        {
          "ref": "E05",
          "claim": "PLKSR 证明 partial large-kernel 是高效 SR 的可行算子基线。"
        },
        {
          "ref": "E06",
          "claim": "PLKSR 官方 MIT 代码提供可核验的工程参考，但本候选不复制代码。"
        },
        {
          "ref": "local:paper-code-map.json#C02",
          "claim": "当前论文的 detail residual 定义可重构为跨块状态，而不是外挂频率模块。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "PartialLargeKernelMixer.forward",
          "insertion": "新建 partial 17×17 depthwise mixer；输入输出均为 B×64×H×W。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "DetailStateBlock.forward",
          "insertion": "实现 (feature,state)->(feature,state) 的十六块递推。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "ARCH_REGISTRY['DetailStatePLKSR']",
          "insertion": "新建 x4 纯 CNN 网络入口。"
        }
      ],
      "tensor_contract": {
        "network": "float32 B×3×H×W -> float32 B×3×4H×4W",
        "feature": "每块 B×64×H×W -> B×64×H×W",
        "state": "首块零状态 B×16×H×W；每块输出同形状和 dtype/device",
        "update": "state_next = sigmoid(beta)·state + sigmoid(alpha)·highpass(feature_partial)",
        "reconstruction": "单一 Conv2d(64,48,3,1,1)+PixelShuffle(4)，与 bicubic residual 的 matched control 分开消融",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "AID 目标 >=31.15 dB；未测。",
        "SSIM": "相对选定轻量 CNN matched baseline 不下降；未测。",
        "LPIPS": "相对选定轻量 CNN matched baseline 不劣于 0.002；未测。",
        "Params": "绝对值 2.0M-4.8M，必须 <=5.0M。",
        "latency": "RTX 4090 median 相对 MambaIR 0.15-0.40，必须 <=0.40。"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -90.0,
          "max": -76.7
        },
        "flops_pct": {
          "min": -90.0,
          "max": -70.0
        },
        "vram_pct": {
          "min": -85.0,
          "max": -55.0
        },
        "latency_pct": {
          "min": -85.0,
          "max": -60.0
        },
        "basis": "相对 20.57M MambaIR；64 通道、16 blocks、partial_ratio=0.25、state_channels=16、单 PixelShuffle x4，最终以统一 profiler 实测。"
      },
      "implementation_risks": [
        "17×17 depthwise 在不同 CUDA/cuDNN 版本上的真实延迟可能非单调。",
        "显式 tuple state 不应传入 nn.Sequential，需在网络 loop 中管理。",
        "必须验证 ONNX 导出只含标准 Conv/Pool/Sigmoid/PixelShuffle 算子。"
      ],
      "training_risks": [
        "从头训练 50k 的早期排名方差高。",
        "state 更新若长期饱和会退化成普通残差 CNN。"
      ],
      "falsifying_experiment": {
        "factor": "在同一个 64通道/16块 CNN matched baseline 上，只加入 recurrent detail state；partial large-kernel 先固定。",
        "proxy": "seed=42，固定 AID 子集，baseline/candidate 各 50k iterations。",
        "kill_if": "AID PSNR <31.15 dB，Params >5.0M，RTX 4090 median latency >0.40× MambaIR，或 50k 内出现 state 饱和比例 >90%。"
      },
      "scores": {
        "quality": 4.3,
        "novelty": 4.2,
        "feasibility": 4.4,
        "compute": 4.7,
        "inference": 4.8
      },
      "confidence": "medium",
      "status": "active",
      "kill_reason": "",
      "base_score": 88.1,
      "confidence_factor": 0.85,
      "final_score": 74.885,
      "budget_warnings": []
    },
    {
      "id": "C01",
      "title": "Frozen-Route Shared Haar Adapter MambaIR",
      "direction": "architecture",
      "strategy_track": "S1",
      "novelty_label": "known_combination",
      "hypothesis": "在六个残差组之间学习固定 top-2 频率写回位置，并共享一个低秩 Haar 细节适配器，同时把两个被选组各削减一个 VSSBlock，可在不高于原 MambaIR 参数和延迟的前提下把频率容量集中到最有效的深层状态更新。",
      "mechanism": "训练阶段以 straight-through top-k 组掩码评估共享适配器，评估和部署阶段冻结两个组索引；适配器仅处理 group state update 的 detail residual，使用 3C→48→3C 的低秩子带混合并近零写回。深度从 [6,6,6,6,6,6] 改为 [6,6,6,6,5,5] 形成固定预算。",
      "bottleneck_ids": [
        "B01",
        "B02",
        "B03",
        "B05",
        "B10"
      ],
      "evidence": [
        {
          "ref": "E01",
          "claim": "MambaIR 的状态空间主干与局部增强基线。"
        },
        {
          "ref": "E03",
          "claim": "已有 FMSR 覆盖一般性的 Mamba+频率选择，因此本候选必须以固定预算、跨组共享和冻结路由形成差异。"
        },
        {
          "ref": "local:bottleneck-report.md#B02-B03",
          "claim": "六组独立 3C→3C 混合是参数和部署过密的直接瓶颈。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "SharedHaarDetailAdapter.__init__/forward",
          "insertion": "新建共享低秩 Haar 适配器；由 RoutedFrequencyMambaIR 持有唯一实例。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "RoutedResidualGroup.forward",
          "insertion": "复用 mambair_arch.py:614-637 的 group state update 位置，在 self.conv 前写回 detail adapter 输出。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "ARCH_REGISTRY['RoutedFrequencyMambaIR']",
          "insertion": "新架构入口，加载 net_g_295000.pth 时执行显式迁移。"
        }
      ],
      "tensor_contract": {
        "network": "float32 B×3×H×W -> float32 B×3×4H×4W",
        "group": "B×(H·W)×180 -> B×(H·W)×180",
        "adapter": "detail B×180×H×W -> delta B×180×H×W；奇数 H/W 反射补齐后精确裁回",
        "residual": "delta 近零初始化；未路由组严格等价于无频率支路",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "AID 相对 matched MambaIR 的目标为 >= +0.03 dB；未测。",
        "SSIM": "不低于 matched MambaIR 的三种子均值；未测。",
        "LPIPS": "不劣于 matched MambaIR 超过 0.002；未测。",
        "Params": "绝对值 18.9M-20.3M，必须 <=20.57M。",
        "latency": "RTX 4090 median 相对值 0.90-1.00，必须 <=1.00。"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -8.0,
          "max": -1.3
        },
        "flops_pct": {
          "min": -8.0,
          "max": -1.0
        },
        "vram_pct": {
          "min": -8.0,
          "max": 0.0
        },
        "latency_pct": {
          "min": -10.0,
          "max": 0.0
        },
        "basis": "删除 2/36 个 VSSBlock，新增一个共享 3C→48→3C 低秩适配器和 6 个标量路由 logit；最终以 profile_network.py 实测为准。"
      },
      "implementation_risks": [
        "训练态 soft/straight-through 路由与冻结部署图必须输出一致的 top-2 索引。",
        "原 checkpoint 的两个尾部 VSSBlock 需要显式丢弃清单，不能用未记录的 strict=False。",
        "mamba_ssm 在本机不可用，完整结构构造和测速需服务器再次授权后执行。"
      ],
      "training_risks": [
        "静态路由 logit 可能早期塌缩到同一深层模式。",
        "削减两块可能抵消频率适配器带来的质量收益。"
      ],
      "falsifying_experiment": {
        "factor": "仅改变 fixed-budget routed shared adapter；损失、数据、重建方式和预算保持一致。",
        "proxy": "seed=42，固定 AID 子集，baseline/candidate 各 50k iterations。",
        "kill_if": "AID PSNR 增量 <+0.03 dB，Params >20.57M，或 RTX 4090 median latency >1.00× matched MambaIR；任一即淘汰。"
      },
      "scores": {
        "quality": 4.5,
        "novelty": 4.2,
        "feasibility": 3.8,
        "compute": 4.8,
        "inference": 4.3
      },
      "confidence": "medium",
      "status": "active",
      "kill_reason": "",
      "base_score": 87.2,
      "confidence_factor": 0.85,
      "final_score": 74.12,
      "budget_warnings": []
    },
    {
      "id": "C10",
      "title": "Trainable Frequency Loss Revival",
      "direction": "frequency",
      "strategy_track": "S1",
      "novelty_label": "project_new",
      "hypothesis": "启用 YAML 中的 freq_opt 可直接提高高频质量。",
      "mechanism": "让 SRModel 读取 freq_opt 并把 FrequencyLoss 加到总损失。",
      "bottleneck_ids": [
        "B01",
        "B06"
      ],
      "evidence": [
        {
          "ref": "local:paper-code-map.json#C08",
          "claim": "当前 freq_opt 是死配置，实际训练为 L1-only。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/models/sr_model.py",
          "symbol": "SRModel.init_training_settings/optimize_parameters",
          "insertion": "读取并累加 freq_opt。"
        }
      ],
      "tensor_contract": {
        "network": "输出形状不变",
        "module": "loss scalar",
        "residual": "不适用",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "不确定",
        "SSIM": "不确定",
        "LPIPS": "不确定",
        "Params": "不变",
        "latency": "推理不变"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "flops_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "vram_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "latency_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "basis": "仅训练损失改变，推理图不变。"
      },
      "implementation_risks": [
        "会把历史死配置误当成既有实验。"
      ],
      "training_risks": [
        "结构与训练变量混杂。"
      ],
      "falsifying_experiment": {
        "factor": "FrequencyLoss",
        "proxy": "只可作为独立附加实验",
        "kill_if": "进入正式结构比较"
      },
      "scores": {
        "quality": 2.5,
        "novelty": 0.5,
        "feasibility": 4.5,
        "compute": 5.0,
        "inference": 5.0
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是正式协议冲突：启用 FrequencyLoss 会把训练配方与结构变量同时改变，不符合 L1-only 结构比较。",
      "base_score": 60.5,
      "confidence_factor": 1.0,
      "final_score": 60.5,
      "budget_warnings": []
    },
    {
      "id": "C11",
      "title": "Bicubic Residual Reparameterization Only",
      "direction": "module_refinement",
      "strategy_track": "S1",
      "novelty_label": "project_new",
      "hypothesis": "只把原 MambaIR 改成预测 bicubic residual 即可提高 PSNR。",
      "mechanism": "网络输出加 bicubic(x)，其余主干完全不变。",
      "bottleneck_ids": [
        "B09"
      ],
      "evidence": [
        {
          "ref": "local:mambair_arch.py:922-955",
          "claim": "当前 DFM-Mamba 已包含该重建方式。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "MambaIR.forward",
          "insertion": "沿用 mambair_arch.py:923-951。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "RGB residual",
        "residual": "out + bicubic(x)",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能小幅变化",
        "SSIM": "可能小幅变化",
        "LPIPS": "不确定",
        "Params": "不变",
        "latency": "小幅增加"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.0,
          "max": 0.0
        },
        "flops_pct": {
          "min": 0.0,
          "max": 0.5
        },
        "vram_pct": {
          "min": 0.0,
          "max": 2.0
        },
        "latency_pct": {
          "min": 0.0,
          "max": 3.0
        },
        "basis": "只增加一次 bicubic 插值和加法。"
      },
      "implementation_risks": [
        "若未设 matched control 会继续污染归因。"
      ],
      "training_risks": [
        "checkpoint 直接迁移时输出分布改变。"
      ],
      "falsifying_experiment": {
        "factor": "仅重建参数化",
        "proxy": "matched control",
        "kill_if": "机制已存在于当前代码"
      },
      "scores": {
        "quality": 2.5,
        "novelty": 0.0,
        "feasibility": 5.0,
        "compute": 5.0,
        "inference": 4.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是基线重复：bicubic residual 已存在于当前 mambair_arch.py:922-955，单独采用它不是新候选，只能作为 matched reconstruction control。",
      "base_score": 59.0,
      "confidence_factor": 1.0,
      "final_score": 59.0,
      "budget_warnings": []
    },
    {
      "id": "C07",
      "title": "SAFMN Plus Wavelet Texture Gate",
      "direction": "detail_texture",
      "strategy_track": "S3",
      "novelty_label": "known_combination",
      "hypothesis": "SAFMN 的多尺度调制叠加 DWT 纹理门控可提升细节。",
      "mechanism": "在 SAFMN block 后加入与当前 DFM 同类的三门控 Haar 高频写回。",
      "bottleneck_ids": [
        "B01",
        "B12"
      ],
      "evidence": [
        {
          "ref": "E07",
          "claim": "SAFMN 已实现高效多尺度特征调制。"
        },
        {
          "ref": "E08",
          "claim": "官方实现可用作工程参考。"
        },
        {
          "ref": "local:mambair_arch.py:209-245",
          "claim": "当前项目已有 DWT 三门控写回。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/safmn_wavelet_arch.py",
          "symbol": "SAFMNWaveletBlock.forward",
          "insertion": "新建 SAFMN 后置 DWT 门控。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×C×H×W -> B×C×H×W",
        "residual": "SAFMN输出加DWT增量",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能小幅上升",
        "SSIM": "可能上升",
        "LPIPS": "不确定",
        "Params": "上升",
        "latency": "上升"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -90.0,
          "max": -60.0
        },
        "flops_pct": {
          "min": -90.0,
          "max": -50.0
        },
        "vram_pct": {
          "min": -85.0,
          "max": -40.0
        },
        "latency_pct": {
          "min": -80.0,
          "max": -40.0
        },
        "basis": "相对 full MambaIR，但相对 SAFMN 基线是正开销。"
      },
      "implementation_risks": [
        "容易退化成模块堆叠。"
      ],
      "training_risks": [
        "多尺度调制和波门控功能重叠。"
      ],
      "falsifying_experiment": {
        "factor": "SAFMN后加DWT",
        "proxy": "50k",
        "kill_if": "无法隔离出区别于当前DFM的机制"
      },
      "scores": {
        "quality": 3.3,
        "novelty": 1.5,
        "feasibility": 4.0,
        "compute": 4.0,
        "inference": 4.0
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "首个致命原因是基线机制重复：候选只是把已公开 SAFMN 与本项目现有 DWT 三门控串联，没有新的数据流或交互假设，属于原问题中的模块堆叠。",
      "base_score": 64.4,
      "confidence_factor": 0.85,
      "final_score": 54.74,
      "budget_warnings": []
    },
    {
      "id": "C06",
      "title": "Width-Reduced MambaIRv2-Light Substitution",
      "direction": "module_refinement",
      "strategy_track": "S2",
      "novelty_label": "project_new",
      "hypothesis": "直接把主干换成 MambaIRv2-Light 并缩窄通道可降低参数。",
      "mechanism": "使用现有 ARCH_REGISTRY['MambaIRv2Light']，embed_dim=48、depths=[5,5,5,5]。",
      "bottleneck_ids": [
        "B05",
        "B12"
      ],
      "evidence": [
        {
          "ref": "local:options/train/mambairv2/train_MambaIRv2_lightSR_x4.yml",
          "claim": "仓库已有该配置和架构。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambairv2light_arch.py",
          "symbol": "ARCH_REGISTRY['MambaIRv2Light']",
          "insertion": "直接复用现有入口。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "保持现有 MambaIRv2Light 合同",
        "residual": "现有实现",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "未知",
        "SSIM": "未知",
        "LPIPS": "未知",
        "Params": "下降",
        "latency": "仍依赖Mamba核"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -90.0,
          "max": -50.0
        },
        "flops_pct": {
          "min": -90.0,
          "max": -40.0
        },
        "vram_pct": {
          "min": -80.0,
          "max": -30.0
        },
        "latency_pct": {
          "min": -70.0,
          "max": -10.0
        },
        "basis": "现有 light 配置相对 full MambaIR 的宽深缩减。"
      },
      "implementation_risks": [
        "仍依赖 mamba_ssm/scan 路径。"
      ],
      "training_risks": [
        "缩宽可能带来显著质量下降。"
      ],
      "falsifying_experiment": {
        "factor": "只换现有轻量基线",
        "proxy": "50k",
        "kill_if": "仍依赖专用Mamba算子"
      },
      "scores": {
        "quality": 2.8,
        "novelty": 0.5,
        "feasibility": 4.0,
        "compute": 4.0,
        "inference": 2.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是基线重复：仓库已包含同名 MambaIRv2Light 架构与 x4 配置，直接缩宽没有项目创新，且仍未解决专用 Mamba 算子依赖。",
      "base_score": 53.4,
      "confidence_factor": 1.0,
      "final_score": 53.4,
      "budget_warnings": []
    },
    {
      "id": "C04",
      "title": "Parallel Frequency-Selection Mamba Branch",
      "direction": "frequency",
      "strategy_track": "S1",
      "novelty_label": "domain_adaptation",
      "hypothesis": "并行频率选择分支与 VSSM 融合可增强遥感纹理。",
      "mechanism": "在每个 stage 并行执行 frequency selection、VSSM 和 hybrid gate 后融合。",
      "bottleneck_ids": [
        "B01",
        "B10"
      ],
      "evidence": [
        {
          "ref": "E03",
          "claim": "FMSR 已在 RSISR 实现 Frequency Selection、VSSM、Hybrid Gate 和多级融合。"
        },
        {
          "ref": "E04",
          "claim": "官方代码公开了对应实现。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "ResidualGroup.forward",
          "insertion": "在 mambair_arch.py:618-631 添加并行频率路径。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×180×H×W -> B×180×H×W",
        "residual": "并行融合后组残差",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能上升",
        "SSIM": "可能上升",
        "LPIPS": "不确定",
        "Params": "上升",
        "latency": "上升"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 8.0,
          "max": 25.0
        },
        "flops_pct": {
          "min": 10.0,
          "max": 35.0
        },
        "vram_pct": {
          "min": 8.0,
          "max": 25.0
        },
        "latency_pct": {
          "min": 10.0,
          "max": 40.0
        },
        "basis": "并行分支和多级融合的结构下界。"
      },
      "implementation_risks": [
        "与现有 FMSR 结构边界难以区分。"
      ],
      "training_risks": [
        "分支竞争导致门控塌缩。"
      ],
      "falsifying_experiment": {
        "factor": "单组频率并行分支",
        "proxy": "20k exploratory",
        "kill_if": "无法形成不同于 FMSR 的机制与消融"
      },
      "scores": {
        "quality": 3.5,
        "novelty": 0.8,
        "feasibility": 3.0,
        "compute": 1.5,
        "inference": 1.0
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是文献重复：FMSR 已在同一 RSISR 场景组合 Frequency Selection、VSSM、Hybrid Gate 与多级融合，本候选没有实质机制差异。",
      "base_score": 46.7,
      "confidence_factor": 1.0,
      "final_score": 46.7,
      "budget_warnings": [
        "flops_pct upper-bound overhead 35.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 40.00% exceeds advisory budget 15.00%",
        "params_pct upper-bound overhead 25.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 25.00% exceeds advisory budget 15.00%"
      ]
    },
    {
      "id": "C03",
      "title": "Corrected Six-Group Dense DWT-DFM",
      "direction": "frequency",
      "strategy_track": "S1",
      "novelty_label": "project_new",
      "hypothesis": "保留六组 DWT-DFM，仅修正 FLOPs 公式和监控同步即可维持当前质量。",
      "mechanism": "继续在每个 ResidualGroup 使用独立 3C→3C pointwise 子带混合，只关闭 .item() 监控。",
      "bottleneck_ids": [
        "B04",
        "B08"
      ],
      "evidence": [
        {
          "ref": "local:mambair_arch.py:93-95",
          "claim": "当前实现确实为每组 3C→3C。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "DetailFrequencyEnhance.forward/ResidualGroup.flops",
          "insertion": "修正监控和 FLOPs 公式。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×180×H×W -> B×180×H×W",
        "residual": "沿用当前写回",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "近似当前 DFM-Mamba",
        "SSIM": "近似不变",
        "LPIPS": "近似不变",
        "Params": "约22.67M",
        "latency": "关闭同步后下降"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 9.5,
          "max": 10.5
        },
        "flops_pct": {
          "min": 3.0,
          "max": 8.0
        },
        "vram_pct": {
          "min": 2.0,
          "max": 10.0
        },
        "latency_pct": {
          "min": 0.0,
          "max": 10.0
        },
        "basis": "当前论文表值和代码参数解析。"
      },
      "implementation_risks": [
        "只能修复测量污染，不能消除模型本身重复容量。"
      ],
      "training_risks": [
        "质量收益仍可能只有约+0.015 dB。"
      ],
      "falsifying_experiment": {
        "factor": "只关闭监控同步",
        "proxy": "统一 profiler",
        "kill_if": "参数仍高于20.57M"
      },
      "scores": {
        "quality": 2.0,
        "novelty": 1.0,
        "feasibility": 5.0,
        "compute": 1.5,
        "inference": 2.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是硬预算失败：代码解析下限约22.52M，已高于 S1 的20.57M参数上限；关闭监控只能降延迟，不能降参数。",
      "base_score": 44.5,
      "confidence_factor": 1.0,
      "final_score": 44.5,
      "budget_warnings": []
    },
    {
      "id": "C08",
      "title": "Global Cross-Scale Transformer SR",
      "direction": "architecture",
      "strategy_track": "S2",
      "novelty_label": "domain_adaptation",
      "hypothesis": "全局跨尺度注意力能改善大场景一致性。",
      "mechanism": "在全分辨率 LR 特征上执行全局 self-attention 和跨尺度 token fusion。",
      "bottleneck_ids": [
        "B01",
        "B12"
      ],
      "evidence": [
        {
          "ref": "local:design-brief.json",
          "claim": "S2 明确禁止全局二次注意力。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/global_transformer_sr_arch.py",
          "symbol": "GlobalCrossScaleAttention.forward",
          "insertion": "拟新增全局注意力主干。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×HW×C -> B×HW×C",
        "residual": "token residual",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能上升",
        "SSIM": "可能上升",
        "LPIPS": "不确定",
        "Params": "可控",
        "latency": "随HW二次增长"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -85.0,
          "max": -50.0
        },
        "flops_pct": {
          "min": -20.0,
          "max": 200.0
        },
        "vram_pct": {
          "min": 10.0,
          "max": 300.0
        },
        "latency_pct": {
          "min": -20.0,
          "max": 200.0
        },
        "basis": "注意力矩阵为 (HW)²。"
      },
      "implementation_risks": [
        "120×120输入已产生大注意力矩阵。"
      ],
      "training_risks": [
        "8GB 本地显存易 OOM。"
      ],
      "falsifying_experiment": {
        "factor": "全局注意力",
        "proxy": "shape/VRAM",
        "kill_if": "出现二次复杂度"
      },
      "scores": {
        "quality": 3.5,
        "novelty": 2.0,
        "feasibility": 1.5,
        "compute": 0.5,
        "inference": 0.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是硬约束失败：全局注意力的 (HW)² 复杂度直接违反 S2 禁止 quadratic global attention 的部署要求。",
      "base_score": 43.0,
      "confidence_factor": 1.0,
      "final_score": 43.0,
      "budget_warnings": [
        "flops_pct upper-bound overhead 200.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 200.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 300.00% exceeds advisory budget 15.00%"
      ]
    },
    {
      "id": "C05",
      "title": "Deformable Sparse Frequency Sampler",
      "direction": "new_module",
      "strategy_track": "S1",
      "novelty_label": "possible_literature_novelty",
      "hypothesis": "可变形采样只计算显著高频位置能减少频率分支算力。",
      "mechanism": "预测 offset 和 mask 后调用 DCNv4 风格稀疏采样处理 detail residual。",
      "bottleneck_ids": [
        "B02",
        "B03",
        "B05"
      ],
      "evidence": [
        {
          "ref": "local:design-brief.json",
          "claim": "部署版不得依赖额外 custom CUDA operator。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "ResidualGroup.forward",
          "insertion": "替换 mambair_arch.py:628 的 freq_enhance 调用。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×180×H×W -> B×180×H×W",
        "residual": "稀疏采样后散射回原网格",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "不确定",
        "SSIM": "不确定",
        "LPIPS": "可能改善",
        "Params": "小幅增加",
        "latency": "依赖自定义核"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.0,
          "max": 5.0
        },
        "flops_pct": {
          "min": -5.0,
          "max": 5.0
        },
        "vram_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "latency_pct": {
          "min": -5.0,
          "max": 30.0
        },
        "basis": "offset/mask 网络加稀疏采样；无当前硬件实测。"
      },
      "implementation_risks": [
        "Windows、本地 ONNX 和 TensorRT 需要额外扩展。"
      ],
      "training_risks": [
        "offset 早期不稳定。"
      ],
      "falsifying_experiment": {
        "factor": "DCN稀疏采样",
        "proxy": "结构与导出测试",
        "kill_if": "依赖 custom CUDA extension"
      },
      "scores": {
        "quality": 3.0,
        "novelty": 3.5,
        "feasibility": 1.0,
        "compute": 2.5,
        "inference": 1.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "首个致命原因是依赖不可用：候选需要额外可变形采样 CUDA 扩展，违反 S2 的标准算子部署约束，也无法在当前 Windows 环境直接验证。",
      "base_score": 50.5,
      "confidence_factor": 0.7,
      "final_score": 35.35,
      "budget_warnings": [
        "latency_pct upper-bound overhead 30.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 20.00% exceeds advisory budget 15.00%"
      ]
    },
    {
      "id": "C09",
      "title": "GAN Texture Hallucination Head",
      "direction": "detail_texture",
      "strategy_track": "S2",
      "novelty_label": "project_new",
      "hypothesis": "对抗纹理头能改善视觉纹理和 LPIPS。",
      "mechanism": "增加判别器、VGG perceptual loss 和纹理生成头。",
      "bottleneck_ids": [
        "B01",
        "B07"
      ],
      "evidence": [
        {
          "ref": "local:design-brief.json",
          "claim": "正式结构比较固定 L1-only。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/models/sr_model.py",
          "symbol": "SRModel.init_training_settings/optimize_parameters",
          "insertion": "增加判别器和 perceptual/GAN loss。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "RGB纹理残差",
        "residual": "生成头写回RGB",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "可能下降",
        "SSIM": "可能下降",
        "LPIPS": "可能改善",
        "Params": "增加",
        "latency": "增加"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.0,
          "max": 30.0
        },
        "flops_pct": {
          "min": 1.0,
          "max": 30.0
        },
        "vram_pct": {
          "min": 20.0,
          "max": 100.0
        },
        "latency_pct": {
          "min": 1.0,
          "max": 20.0
        },
        "basis": "生成头与训练判别器。"
      },
      "implementation_risks": [
        "需要新增模型和损失注册。"
      ],
      "training_risks": [
        "遥感小目标可能产生幻觉。"
      ],
      "falsifying_experiment": {
        "factor": "GAN/perceptual loss",
        "proxy": "不执行",
        "kill_if": "改变L1-only协议"
      },
      "scores": {
        "quality": 1.5,
        "novelty": 1.0,
        "feasibility": 2.0,
        "compute": 1.5,
        "inference": 2.5
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "首个致命原因是实验协议冲突：候选必须加入 perceptual/GAN loss，违反用户已确认的正式结构比较 L1-only。",
      "base_score": 31.5,
      "confidence_factor": 1.0,
      "final_score": 31.5,
      "budget_warnings": [
        "flops_pct upper-bound overhead 30.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 20.00% exceeds advisory budget 15.00%",
        "params_pct upper-bound overhead 30.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 100.00% exceeds advisory budget 15.00%"
      ]
    },
    {
      "id": "C12",
      "title": "Rep-Mamba Reparameterized Scan Replacement",
      "direction": "module_refinement",
      "strategy_track": "S1",
      "novelty_label": "possible_literature_novelty",
      "hypothesis": "训练时多分支、部署时折叠的 Mamba block 可同时改善精度与延迟。",
      "mechanism": "参考 Rep-Mamba 仓库把 VSSBlock 改成训练多分支并在部署前重参数化。",
      "bottleneck_ids": [
        "B05",
        "B11"
      ],
      "evidence": [
        {
          "ref": "E09",
          "claim": "公开仓库可访问，但论文与许可证未核验。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/mambair_arch.py",
          "symbol": "VSSBlock.forward",
          "insertion": "替换 mambair_arch.py:492 的 block 数据流。"
        }
      ],
      "tensor_contract": {
        "network": "B×3×H×W -> B×3×4H×4W",
        "module": "B×HW×180 -> B×HW×180",
        "residual": "训练/部署输出需数值等价",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "未知",
        "SSIM": "未知",
        "LPIPS": "未知",
        "Params": "部署态未知",
        "latency": "未知"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.0,
          "max": 30.0
        },
        "flops_pct": {
          "min": 0.0,
          "max": 30.0
        },
        "vram_pct": {
          "min": 0.0,
          "max": 40.0
        },
        "latency_pct": {
          "min": -10.0,
          "max": 20.0
        },
        "basis": "缺少经核验论文、许可证和统一 profiler，区间可信度低。"
      },
      "implementation_risks": [
        "无可核验 LICENSE，不得复制代码。"
      ],
      "training_risks": [
        "折叠等价性和 selective scan 兼容性未知。"
      ],
      "falsifying_experiment": {
        "factor": "重参数化block",
        "proxy": "不执行代码复制",
        "kill_if": "论文或许可证无法核验"
      },
      "scores": {
        "quality": 2.5,
        "novelty": 2.0,
        "feasibility": 1.0,
        "compute": 2.0,
        "inference": 2.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "首个致命原因是可用证据与许可缺失：Rep-Mamba 仓库未核验到论文 URL/DOI 和 LICENSE，不能据此证明创新性，也不能安全复制实现。",
      "base_score": 41.0,
      "confidence_factor": 0.7,
      "final_score": 28.7,
      "budget_warnings": [
        "flops_pct upper-bound overhead 30.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 20.00% exceeds advisory budget 15.00%",
        "params_pct upper-bound overhead 30.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 40.00% exceeds advisory budget 15.00%"
      ]
    }
  ],
  "survivors": [
    {
      "id": "C02",
      "title": "Partial Large-Kernel Recurrent Detail-State SR",
      "direction": "architecture",
      "strategy_track": "S2",
      "novelty_label": "known_combination",
      "hypothesis": "纯 CNN 主干若只在 1/4 通道上执行大核空间混合，并把跨块高频新增量压缩成显式 detail state 递推，可在 5M 参数和 0.4× MambaIR 延迟内保留遥感小目标与边缘恢复能力。",
      "mechanism": "每个 PDLK block 接收 feature 和 16 通道 detail state；partial depthwise 17×17 建模较大局部上下文，3×3 depthwise high-pass 提取本块新增细节，sigmoid 有界的 alpha/beta 更新 state，1×1 投影写回 feature。十六个块后只使用一次 Conv2d(64,48,3)+PixelShuffle(4)。",
      "bottleneck_ids": [
        "B01",
        "B05",
        "B10",
        "B12"
      ],
      "evidence": [
        {
          "ref": "E05",
          "claim": "PLKSR 证明 partial large-kernel 是高效 SR 的可行算子基线。"
        },
        {
          "ref": "E06",
          "claim": "PLKSR 官方 MIT 代码提供可核验的工程参考，但本候选不复制代码。"
        },
        {
          "ref": "local:paper-code-map.json#C02",
          "claim": "当前论文的 detail residual 定义可重构为跨块状态，而不是外挂频率模块。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "PartialLargeKernelMixer.forward",
          "insertion": "新建 partial 17×17 depthwise mixer；输入输出均为 B×64×H×W。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "DetailStateBlock.forward",
          "insertion": "实现 (feature,state)->(feature,state) 的十六块递推。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/detail_state_plksr_arch.py",
          "symbol": "ARCH_REGISTRY['DetailStatePLKSR']",
          "insertion": "新建 x4 纯 CNN 网络入口。"
        }
      ],
      "tensor_contract": {
        "network": "float32 B×3×H×W -> float32 B×3×4H×4W",
        "feature": "每块 B×64×H×W -> B×64×H×W",
        "state": "首块零状态 B×16×H×W；每块输出同形状和 dtype/device",
        "update": "state_next = sigmoid(beta)·state + sigmoid(alpha)·highpass(feature_partial)",
        "reconstruction": "单一 Conv2d(64,48,3,1,1)+PixelShuffle(4)，与 bicubic residual 的 matched control 分开消融",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "AID 目标 >=31.15 dB；未测。",
        "SSIM": "相对选定轻量 CNN matched baseline 不下降；未测。",
        "LPIPS": "相对选定轻量 CNN matched baseline 不劣于 0.002；未测。",
        "Params": "绝对值 2.0M-4.8M，必须 <=5.0M。",
        "latency": "RTX 4090 median 相对 MambaIR 0.15-0.40，必须 <=0.40。"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -90.0,
          "max": -76.7
        },
        "flops_pct": {
          "min": -90.0,
          "max": -70.0
        },
        "vram_pct": {
          "min": -85.0,
          "max": -55.0
        },
        "latency_pct": {
          "min": -85.0,
          "max": -60.0
        },
        "basis": "相对 20.57M MambaIR；64 通道、16 blocks、partial_ratio=0.25、state_channels=16、单 PixelShuffle x4，最终以统一 profiler 实测。"
      },
      "implementation_risks": [
        "17×17 depthwise 在不同 CUDA/cuDNN 版本上的真实延迟可能非单调。",
        "显式 tuple state 不应传入 nn.Sequential，需在网络 loop 中管理。",
        "必须验证 ONNX 导出只含标准 Conv/Pool/Sigmoid/PixelShuffle 算子。"
      ],
      "training_risks": [
        "从头训练 50k 的早期排名方差高。",
        "state 更新若长期饱和会退化成普通残差 CNN。"
      ],
      "falsifying_experiment": {
        "factor": "在同一个 64通道/16块 CNN matched baseline 上，只加入 recurrent detail state；partial large-kernel 先固定。",
        "proxy": "seed=42，固定 AID 子集，baseline/candidate 各 50k iterations。",
        "kill_if": "AID PSNR <31.15 dB，Params >5.0M，RTX 4090 median latency >0.40× MambaIR，或 50k 内出现 state 饱和比例 >90%。"
      },
      "scores": {
        "quality": 4.3,
        "novelty": 4.2,
        "feasibility": 4.4,
        "compute": 4.7,
        "inference": 4.8
      },
      "confidence": "medium",
      "status": "active",
      "kill_reason": "",
      "base_score": 88.1,
      "confidence_factor": 0.85,
      "final_score": 74.885,
      "budget_warnings": []
    },
    {
      "id": "C01",
      "title": "Frozen-Route Shared Haar Adapter MambaIR",
      "direction": "architecture",
      "strategy_track": "S1",
      "novelty_label": "known_combination",
      "hypothesis": "在六个残差组之间学习固定 top-2 频率写回位置，并共享一个低秩 Haar 细节适配器，同时把两个被选组各削减一个 VSSBlock，可在不高于原 MambaIR 参数和延迟的前提下把频率容量集中到最有效的深层状态更新。",
      "mechanism": "训练阶段以 straight-through top-k 组掩码评估共享适配器，评估和部署阶段冻结两个组索引；适配器仅处理 group state update 的 detail residual，使用 3C→48→3C 的低秩子带混合并近零写回。深度从 [6,6,6,6,6,6] 改为 [6,6,6,6,5,5] 形成固定预算。",
      "bottleneck_ids": [
        "B01",
        "B02",
        "B03",
        "B05",
        "B10"
      ],
      "evidence": [
        {
          "ref": "E01",
          "claim": "MambaIR 的状态空间主干与局部增强基线。"
        },
        {
          "ref": "E03",
          "claim": "已有 FMSR 覆盖一般性的 Mamba+频率选择，因此本候选必须以固定预算、跨组共享和冻结路由形成差异。"
        },
        {
          "ref": "local:bottleneck-report.md#B02-B03",
          "claim": "六组独立 3C→3C 混合是参数和部署过密的直接瓶颈。"
        }
      ],
      "code_locations": [
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "SharedHaarDetailAdapter.__init__/forward",
          "insertion": "新建共享低秩 Haar 适配器；由 RoutedFrequencyMambaIR 持有唯一实例。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "RoutedResidualGroup.forward",
          "insertion": "复用 mambair_arch.py:614-637 的 group state update 位置，在 self.conv 前写回 detail adapter 输出。"
        },
        {
          "path": "mambair_6_my/basicsr/archs/routed_frequency_mambair_arch.py",
          "symbol": "ARCH_REGISTRY['RoutedFrequencyMambaIR']",
          "insertion": "新架构入口，加载 net_g_295000.pth 时执行显式迁移。"
        }
      ],
      "tensor_contract": {
        "network": "float32 B×3×H×W -> float32 B×3×4H×4W",
        "group": "B×(H·W)×180 -> B×(H·W)×180",
        "adapter": "detail B×180×H×W -> delta B×180×H×W；奇数 H/W 反射补齐后精确裁回",
        "residual": "delta 近零初始化；未路由组严格等价于无频率支路",
        "scale": 4
      },
      "metric_hypotheses": {
        "PSNR": "AID 相对 matched MambaIR 的目标为 >= +0.03 dB；未测。",
        "SSIM": "不低于 matched MambaIR 的三种子均值；未测。",
        "LPIPS": "不劣于 matched MambaIR 超过 0.002；未测。",
        "Params": "绝对值 18.9M-20.3M，必须 <=20.57M。",
        "latency": "RTX 4090 median 相对值 0.90-1.00，必须 <=1.00。"
      },
      "cost_estimates": {
        "params_pct": {
          "min": -8.0,
          "max": -1.3
        },
        "flops_pct": {
          "min": -8.0,
          "max": -1.0
        },
        "vram_pct": {
          "min": -8.0,
          "max": 0.0
        },
        "latency_pct": {
          "min": -10.0,
          "max": 0.0
        },
        "basis": "删除 2/36 个 VSSBlock，新增一个共享 3C→48→3C 低秩适配器和 6 个标量路由 logit；最终以 profile_network.py 实测为准。"
      },
      "implementation_risks": [
        "训练态 soft/straight-through 路由与冻结部署图必须输出一致的 top-2 索引。",
        "原 checkpoint 的两个尾部 VSSBlock 需要显式丢弃清单，不能用未记录的 strict=False。",
        "mamba_ssm 在本机不可用，完整结构构造和测速需服务器再次授权后执行。"
      ],
      "training_risks": [
        "静态路由 logit 可能早期塌缩到同一深层模式。",
        "削减两块可能抵消频率适配器带来的质量收益。"
      ],
      "falsifying_experiment": {
        "factor": "仅改变 fixed-budget routed shared adapter；损失、数据、重建方式和预算保持一致。",
        "proxy": "seed=42，固定 AID 子集，baseline/candidate 各 50k iterations。",
        "kill_if": "AID PSNR 增量 <+0.03 dB，Params >20.57M，或 RTX 4090 median latency >1.00× matched MambaIR；任一即淘汰。"
      },
      "scores": {
        "quality": 4.5,
        "novelty": 4.2,
        "feasibility": 3.8,
        "compute": 4.8,
        "inference": 4.3
      },
      "confidence": "medium",
      "status": "active",
      "kill_reason": "",
      "base_score": 87.2,
      "confidence_factor": 0.85,
      "final_score": 74.12,
      "budget_warnings": []
    }
  ],
  "preferred_experiment_id": "C02"
}
```

## 实施计划

# RSISR 双路线模型改进 Implementation Plan

> **For agentic workers:** 按任务顺序实现并在每个任务结束后执行独立测试；实现阶段若可用，优先使用 `superpowers:subagent-driven-development`，否则在当前任务中逐项执行并保留检查点。

**Goal:** 在 AID/DIOR/DOTA ×4 遥感图像超分辨率中实现两个可落地版本：`RoutedFrequencyMambaIR` 和 `DetailStatePLKSR`，正式结构比较保持 `L1-only`，并同时满足质量、参数和延迟硬门槛。

**Selected survivors:** `C02 Partial Large-Kernel Recurrent Detail-State SR`，`final_score=74.885`；`C01 Frozen-Route Shared Haar Adapter MambaIR`，`final_score=74.12`。

**Repository:** `C:/Users/64867/Documents/GitHub/RS-wrok/mambair_6_my`

**Baseline fingerprint:** repository `git:2e656cec3438dabaaa84e6668b8f71d80b9f4bf1:worktree:5d3c74b362042f89`；baseline config `sha256:aa2e0f05d961c3cf8df09042a5d97adf22fbb42e82fce52a3b1aac4a8349f9d1`。

**Architecture:** C01 保留 MambaIR 主干，但把六组独立 DWT-DFM 改为跨组共享的低秩纯高频适配器，通过可冻结的 static top-2 route 分配频率预算，并削减两个 VSSBlock 抵消新增成本。C02 使用标准 CNN 算子，在部分通道上执行 17×17 depthwise large-kernel mixing，并用 16 通道 recurrent detail state 跨 16 个 block 传递新增高频，最后使用单一 PixelShuffle ×4。

**Tech stack:** Python 3.10、PyTorch 2.1.2、CUDA 11.8、BasicSR registry、pytest、fvcore、LPIPS；C02 不依赖 `mamba_ssm`，C01 仅在已安装 `mamba_ssm` 的 Linux 环境运行。

## Global Constraints

- 任务固定 `scale=4`；输入输出合同为 `B×3×H×W -> B×3×4H×4W`。
- 正式结构比较只用 `L1Loss(loss_weight=1.0, reduction='mean')`；`DG-BRH-WLoss` 只允许作为结构定型后的独立附加实验。
- 数据固定为 AID train 3000、AID val 900、DIOR test 900、DOTA test 900；训练 crop 为 HR 192、LR 48。
- PSNR/SSIM 使用 BT.601 Y channel、`crop_border=4`；LPIPS 使用 RGB、`crop_border=4`。
- 参数、FLOPs、VRAM、throughput、median latency 和 p95 latency统一使用 `N=1,C=3,H=120,W=120` LR、float32、direct `net_g` forward、warm-up 30、repeat 200。
- C01 硬门槛：Params `<=20.57M`、RTX 4090 median latency `<=1.00×` matched MambaIR、AID 三种子均值增量 `>=+0.03 dB`。
- C02 硬门槛：Params `<=5.0M`、RTX 4090 median latency `<=0.40×` MambaIR、AID 三种子均值 `>=31.15 dB`。
- exploratory proxy 固定 `seed=42`、每个 baseline/candidate 各 50k iterations；confirmatory seeds 固定 `42/43/44`。
- 本地没有训练数据，也没有 `mamba_ssm`。任何 Linux RTX 4090 或 Xshell 访问必须在实际访问前说明具体命令和目的，并再次取得用户明确批准。
- planning-time C02 独立原型已经通过 shape/backward；1.608816M Params、本机 median 12.2342ms、p95 14.8121ms 仅为 exploratory evidence，不能写入论文最终结果。

---

## File Map

| 文件 | 操作 | 单一职责 |
|---|---|---|
| `basicsr/archs/__init__.py` | Modify | 缺少 `mamba_ssm` 时只跳过 Mamba 架构，使纯 CNN 架构仍可被 registry 构建；其余 import error 原样抛出。 |
| `basicsr/archs/detail_state_plksr_arch.py` | Create | 定义 `PartialLargeKernelMixer`、`DetailStateBlock`、`ARCH_REGISTRY['DetailStatePLKSR']`。 |
| `basicsr/archs/routed_frequency_mambair_arch.py` | Create | 定义共享 Haar adapter、路由残差组和 `ARCH_REGISTRY['RoutedFrequencyMambaIR']`。 |
| `analysis/make_aid_proxy_manifest.py` | Create | 从 3000/900 对中按 seed 42 生成固定 600/180 proxy manifest。 |
| `analysis/migrate_mambair_checkpoint.py` | Create | 从 `net_g_295000.pth` 显式迁移 C01 权重并输出 missing/dropped key 报告。 |
| `analysis/profile_sr_percentiles.py` | Create | 统一测 Params/FLOPs/VRAM/throughput/median/p95。 |
| `tests/test_optional_arch_import.py` | Create | 验证本地无 `mamba_ssm` 时 C02 registry 可用且 Mamba 缺依赖被明确记录。 |
| `tests/test_detail_state_plksr.py` | Create | 验证 C02 shape、gradient、determinism、state 和参数门槛。 |
| `tests/test_routed_frequency_mambair.py` | Create | 验证 C01 route、adapter、冻结图、checkpoint migration 和参数门槛。 |
| `tests/test_protocol_configs.py` | Create | 验证所有正式 YAML 的 L1-only、crop border、seed、split 和 scale。 |
| `options/train_DetailStatePLKSR_x4_AID_proxy.yml` | Create | C02 50k proxy candidate。 |
| `options/train_PLKMatched_x4_AID_proxy.yml` | Create | C02 50k proxy matched baseline，唯一差异为 `use_detail_state:false`。 |
| `options/train_DetailStatePLKSR_x4_AID_full.yml` | Create | C02 295k confirmatory 模板；运行时只改 `manual_seed` 和实验名。 |
| `options/train_PLKMatched_x4_AID_full.yml` | Create | C02 matched baseline confirmatory 模板。 |
| `options/train_RoutedFrequencyMambaIR_x4_AID_proxy.yml` | Create | C01 50k proxy candidate，从本地指定 checkpoint 初始化。 |
| `options/train_DepthMatchedMambaIR_x4_AID_proxy.yml` | Create | C01 proxy matched baseline，深度相同且 `route_topk=0`。 |
| `options/train_RoutedFrequencyMambaIR_x4_AID_full.yml` | Create | C01 confirmatory 50k fine-tune 模板。 |
| `options/train_DepthMatchedMambaIR_x4_AID_full.yml` | Create | C01 matched baseline confirmatory 50k fine-tune 模板。 |
| `options/test_RSISR_x4_protocol.yml` | Create | AID/DIOR/DOTA 统一评估模板，三指标 crop 均为 4。 |

## Part A — C02 `DetailStatePLKSR`

### Task 1: 让纯 CNN registry 与 Mamba 可选依赖解耦

**Files:**

- Modify: `basicsr/archs/__init__.py`
- Create: `tests/test_optional_arch_import.py`

**Interfaces:**

- Consumes: `scandir(arch_folder)` 产生的 `*_arch.py` 模块名。
- Produces: `ARCH_IMPORT_ERRORS: dict[str,str]`；仅当 `ModuleNotFoundError.name` 的首段为 `mamba_ssm` 时记录并跳过对应 Mamba 文件。

- [ ] **Step 1: 写失败测试**

```python
def test_non_mamba_arch_registry_survives_missing_mamba(monkeypatch):
    monkeypatch.setitem(sys.modules, "mamba_ssm", None)
    module = importlib.reload(importlib.import_module("basicsr.archs"))
    assert "detail_state_plksr_arch" not in module.ARCH_IMPORT_ERRORS
    assert module.ARCH_REGISTRY.get("DetailStatePLKSR") is not None
    assert any("mamba" in name for name in module.ARCH_IMPORT_ERRORS)
```

- [ ] **Step 2: 运行并确认失败**

Run:

```powershell
conda run -n basicsr-lab python -m pytest tests/test_optional_arch_import.py -q
```

Expected: FAIL，当前 `basicsr.archs` 在导入 `mambair_arch.py` 时抛出 `ModuleNotFoundError: mamba_ssm`。

- [ ] **Step 3: 最小实现**

把当前列表推导式改为显式 import loop。只捕获 `mamba_ssm` 缺失；`einops`、`timm`、语法错误和其他模块错误继续抛出。logger message 必须包含被跳过的 module 和原异常。

- [ ] **Step 4: 运行并确认通过**

Run 与 Step 2 相同。

Expected: PASS；`DetailStatePLKSR` 可构建，Mamba 文件列在 `ARCH_IMPORT_ERRORS`。

- [ ] **Step 5: 回滚**

只恢复 `basicsr/archs/__init__.py` 并删除 `tests/test_optional_arch_import.py`；不得使用 `git reset --hard`。

### Task 2: 实现 matched PLK backbone

**Files:**

- Create: `basicsr/archs/detail_state_plksr_arch.py`
- Create: `tests/test_detail_state_plksr.py`

**Interfaces:**

- `PartialLargeKernelMixer(channels:int=64, partial_ratio:float=0.25, kernel_size:int=17)`.
- `PartialLargeKernelMixer.forward(feature:Tensor[B,64,H,W]) -> Tensor[B,64,H,W]`.
- `DetailStateBlock(channels:int=64, state_channels:int=16, partial_ratio:float=0.25, kernel_size:int=17, use_detail_state:bool=True)`.
- `DetailStateBlock.forward(feature:Tensor[B,64,H,W], state:Tensor[B,16,H,W]) -> tuple[Tensor[B,64,H,W],Tensor[B,16,H,W]]`.
- `DetailStatePLKSR(upscale:int=4, in_chans:int=3, channels:int=64, num_blocks:int=16, state_channels:int=16, partial_ratio:float=0.25, kernel_size:int=17, use_detail_state:bool=True, residual_mode:str='bicubic')`.

- [ ] **Step 1: 写失败测试**

```python
def test_detail_state_plksr_x4_contract_and_params():
    torch.manual_seed(42)
    net = DetailStatePLKSR(use_detail_state=False)
    x = torch.randn(2, 3, 47, 53, requires_grad=True)
    y = net(x)
    assert y.shape == (2, 3, 188, 212)
    y.abs().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
    assert sum(p.numel() for p in net.parameters()) <= 5_000_000
```

- [ ] **Step 2: 运行并确认失败**

```powershell
conda run -n basicsr-lab python -m pytest tests/test_detail_state_plksr.py::test_detail_state_plksr_x4_contract_and_params -q
```

Expected: FAIL with import error，因为 `detail_state_plksr_arch.py` 尚不存在。

- [ ] **Step 3: 实现 backbone**

实现 stem `Conv2d(3,64,3,1,1)`、16 个 block、body tail `Conv2d(64,64,3,1,1)`、reconstruction `Conv2d(64,48,3,1,1)+PixelShuffle(4)`。`use_detail_state=false` 时 block 只执行 partial 17×17 depthwise、两层 3×3 local mixer 和 1×1 channel mixer；输出使用 `bicubic(x)+residual`。

- [ ] **Step 4: 运行并确认通过**

Run 与 Step 2 相同。

Expected: PASS；奇数 H/W 不改变 ×4 输出合同；Params `<=5M`。

- [ ] **Step 5: 独立提交**

提交范围只包含 `detail_state_plksr_arch.py` 和 `test_detail_state_plksr.py`，commit message `feat: add matched partial-large-kernel sr backbone`。

### Task 3: 加入 recurrent detail state

**Files:**

- Modify: `basicsr/archs/detail_state_plksr_arch.py`
- Modify: `tests/test_detail_state_plksr.py`

**Interfaces:**

- `state_0=zeros(B,16,H,W,dtype=feature.dtype,device=feature.device)`.
- `highpass = depthwise3x3(feature[:,:16]) - avg_pool2d(feature[:,:16],3,1,1)`.
- `state_next = sigmoid(beta)*state + sigmoid(alpha)*highpass`.
- `feature_next = feature + feature_scale*(mixed + Conv1x1(state_next))`.
- Initial values: `alpha=-2.0`、`beta=1.0`、`feature_scale=1e-2`。

- [ ] **Step 1: 写失败测试**

```python
def test_detail_state_is_bounded_and_changes_feature():
    torch.manual_seed(42)
    block = DetailStateBlock(use_detail_state=True)
    feature = torch.randn(1, 64, 24, 24)
    state = torch.zeros(1, 16, 24, 24)
    next_feature, next_state = block(feature, state)
    assert next_state.shape == state.shape
    assert torch.isfinite(next_state).all()
    assert not torch.equal(next_state, state)
    assert not torch.equal(next_feature, feature)
```

- [ ] **Step 2: 运行并确认失败**

```powershell
conda run -n basicsr-lab python -m pytest tests/test_detail_state_plksr.py::test_detail_state_is_bounded_and_changes_feature -q
```

Expected: FAIL，matched backbone 尚未产生 detail state 更新。

- [ ] **Step 3: 实现状态更新**

只用 `Conv2d`、`avg_pool2d`、`sigmoid`、逐元素算术和 PixelShuffle。不得加入 deformable conv、attention matrix、FFT custom op 或新 loss。

- [ ] **Step 4: 运行完整 C02 测试**

```powershell
conda run -n basicsr-lab python -m pytest tests/test_detail_state_plksr.py -q
```

Expected: 全部 PASS；candidate 和 matched baseline 均 finite；candidate Params `<=5M`。

- [ ] **Step 5: ONNX 标准算子检查**

```powershell
conda run -n basicsr-lab python -m torch.onnx --model basicsr.archs.detail_state_plksr_arch.DetailStatePLKSR --opset-version 17
```

若当前 PyTorch CLI 不支持 class path，则由测试使用 `torch.onnx.export(net, x, output_path, opset_version=17)`；expected operators 只允许 Conv、AveragePool、Sigmoid、Add、Mul、DepthToSpace、Resize、Concat、Slice 和常量节点。

### Task 4: 建立 C02 proxy/full 配置

**Files:**

- Create: `analysis/make_aid_proxy_manifest.py`
- Create: `options/train_PLKMatched_x4_AID_proxy.yml`
- Create: `options/train_DetailStatePLKSR_x4_AID_proxy.yml`
- Create: `options/train_PLKMatched_x4_AID_full.yml`
- Create: `options/train_DetailStatePLKSR_x4_AID_full.yml`
- Create: `tests/test_protocol_configs.py`

**Interfaces:**

- `make_manifest(gt_root:Path,lq_root:Path,seed:int=42,train_count:int=600,val_count:int=180) -> dict`.
- 文件名排序后使用 `sha256(f"{seed}:{relative_name}")` 排序；取前 600/180，保证跨平台确定性。
- Proxy candidate 与 matched baseline 唯一配置差异为 `network_g.use_detail_state: true|false` 和实验名。

- [ ] **Step 1: 写配置合同测试**

```python
@pytest.mark.parametrize("path", C02_CONFIGS)
def test_c02_config_protocol(path):
    opt = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert opt["scale"] == 4
    assert opt["manual_seed"] == 42
    assert opt["train"]["pixel_opt"] == {
        "type": "L1Loss", "loss_weight": 1.0, "reduction": "mean"
    }
    assert "freq_opt" not in opt["train"]
    assert opt["datasets"]["train"]["gt_size"] == 192
    assert opt["val"]["metrics"]["lpips"]["crop_border"] == 4
```

- [ ] **Step 2: 运行并确认失败**

```powershell
conda run -n basicsr-lab python -m pytest tests/test_protocol_configs.py -q
```

Expected: FAIL，因为配置尚未创建。

- [ ] **Step 3: 创建配置**

Proxy 固定 `total_iter: 50000`、`manual_seed: 42`、Adam `lr=2e-4, betas=[0.9,0.99]`、MultiStep milestones `[25000,40000,45000]`、validation 每 5000。Full 固定从头训练 `total_iter: 295000`，milestones `[150000,240000,275000]`；三种子运行时复制模板并只改变 `name` 与 `manual_seed`。

- [ ] **Step 4: 运行并确认通过**

Run 与 Step 2 相同。

Expected: 全部 PASS，且 baseline/candidate 除允许字段外的 normalized YAML diff 为空。

- [ ] **Step 5: 训练前停止点**

本地不存在 AID 数据。执行 manifest 或 50k proxy 前，先向用户列出拟访问服务器的数据目录、命令和预计时长，并取得该次明确批准；未批准时本任务停在已验证配置，不启动 Xshell。

## Part B — C01 `RoutedFrequencyMambaIR`

### Task 5: 建立显式 checkpoint migration

**Files:**

- Create: `analysis/migrate_mambair_checkpoint.py`
- Create: `tests/test_routed_frequency_mambair.py`

**Interfaces:**

- `extract_state_dict(checkpoint:dict) -> dict[str,Tensor]`，按 `params_ema, params, state_dict, net_g` 顺序解析。
- `migrate_mambair_state(source:dict,target:nn.Module) -> tuple[dict,list[str],list[str]]`.
- 允许丢弃的 key 前缀仅为 `layers.4.residual_group.blocks.5.` 与 `layers.5.residual_group.blocks.5.`。
- 允许新增的 key 仅为 `route_logits` 与 `shared_adapter.`。

- [ ] **Step 1: 写失败测试**

```python
def test_migration_reports_only_declared_differences():
    migrated, dropped, missing = migrate_mambair_state(source_state, target)
    assert all(k.startswith(ALLOWED_DROPPED_PREFIXES) for k in dropped)
    assert all(k == "route_logits" or k.startswith("shared_adapter.") for k in missing)
    assert not (set(migrated) & set(dropped))
```

- [ ] **Step 2: 运行并确认失败**

```powershell
python -m pytest tests/test_routed_frequency_mambair.py::test_migration_reports_only_declared_differences -q
```

Expected: FAIL，因为 migration script 尚不存在。

- [ ] **Step 3: 实现 migration**

从 `C:/Users/64867/Documents/GitHub/RS-wrok/comparative experiment/mambair,mambairv2/experiments/MambaIR_SR_x4_AID/net_g_295000.pth` 读取权重，保存迁移后的 state dict 和 JSON 审计报告。任何额外 missing/unexpected key 使脚本 exit code 为 2。

- [ ] **Step 4: 服务器执行前停止点**

本地缺 `mamba_ssm`，不能构造 target Mamba model。实际 migration 构造测试必须在用户针对该次服务器访问批准后运行；计划内不启动远程连接。

### Task 6: 实现共享纯高频 Haar adapter

**Files:**

- Create: `basicsr/archs/routed_frequency_mambair_arch.py`
- Modify: `tests/test_routed_frequency_mambair.py`

**Interfaces:**

- `SharedHaarDetailAdapter(dim:int=180,bottleneck:int=48,out_scale_init:float=1e-3)`.
- `forward(detail:Tensor[B,180,H,W]) -> Tensor[B,180,H,W]`.
- Haar 分解输出 `LL,LH,HL,HH`；adapter 只把 `cat(LH,HL,HH)` 送入 `Conv2d(540,48,1)`、GELU、`Conv2d(48,540,1)`。
- IDWT 的 LL 输入固定为 `zeros_like(LL)`，保证写回是纯高频增量；奇数 H/W 反射补齐后裁回。
- `out_proj=Conv2d(180,180,1)` 使用 `normal_(std=0.001)`，bias 为 0。

- [ ] **Step 1: 写失败测试**

```python
def test_shared_adapter_preserves_shape_and_rejects_constant_signal():
    adapter = SharedHaarDetailAdapter()
    x = torch.ones(2, 180, 47, 53)
    y = adapter(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    assert y.abs().max().item() < 1e-5
```

- [ ] **Step 2: 运行并确认失败**

```powershell
python -m pytest tests/test_routed_frequency_mambair.py::test_shared_adapter_preserves_shape_and_rejects_constant_signal -q
```

Expected: FAIL，因为 adapter 尚不存在。

- [ ] **Step 3: 实现 adapter**

不得复用当前 `DetailFrequencyEnhance` 的 `3C→3C` dense pointwise、triple gate 或 `.item()` 监控。模型只能持有一个 `SharedHaarDetailAdapter` 实例。

- [ ] **Step 4: 运行并确认通过**

Run 与 Step 2 相同。

Expected: PASS；常量输入的纯高频写回近零。

### Task 7: 实现 static top-2 route 和 fixed budget

**Files:**

- Modify: `basicsr/archs/routed_frequency_mambair_arch.py`
- Modify: `tests/test_routed_frequency_mambair.py`

**Interfaces:**

- `RoutedResidualGroup.forward(x:Tensor[B,HW,180],x_size:tuple[int,int],adapter:SharedHaarDetailAdapter,route_weight:Tensor[]) -> Tensor[B,HW,180]`.
- `RoutedFrequencyMambaIR(...,depths=(6,6,6,6,5,5),route_topk=2,route_temperature=1.0,adapter_bottleneck=48,freeze_routes_in_eval=True)`.
- `route_logits=Parameter(zeros(6))`.
- Train mask: `hard - soft.detach() + soft`，其中 `hard` 是 exactly two ones，`soft=softmax(logits/temperature)*2`。
- Eval mask: 只执行 top-2 groups 的 adapter；其他四组不得调用 adapter。

- [ ] **Step 1: 写失败测试**

```python
def test_route_budget_and_eval_freeze():
    net = RoutedFrequencyMambaIR(route_topk=2)
    train_mask = net.route_mask(training=True)
    eval_mask = net.route_mask(training=False)
    assert torch.isclose(train_mask.detach().sum(), torch.tensor(2.0))
    assert int(eval_mask.sum().item()) == 2
    assert set(torch.unique(eval_mask).tolist()) <= {0.0, 1.0}
    assert net.depths == (6, 6, 6, 6, 5, 5)
```

- [ ] **Step 2: 运行并确认失败**

```powershell
python -m pytest tests/test_routed_frequency_mambair.py::test_route_budget_and_eval_freeze -q
```

Expected: FAIL，因为 router 尚未实现。

- [ ] **Step 3: 实现 route**

保持原 `PatchEmbed/PatchUnEmbed/VSSBlock` 和 x4 PixelShuffle 接口。训练态可为 route gradient 计算六次共享 adapter；eval 态只对两个冻结组计算。forward 中禁止 `.item()`、Python 打印和 host synchronization。

- [ ] **Step 4: 运行 C01 结构套件**

在经批准的 Linux 环境运行：

```bash
python -m pytest tests/test_routed_frequency_mambair.py -q
```

Expected: shape、finite gradient、route budget、eval freeze、checkpoint audit 全部 PASS；Params `<=20.57M`。

- [ ] **Step 5: 回滚**

删除 `routed_frequency_mambair_arch.py`、C01 tests、migration 输出和 C01 option files；保留原 `mambair_arch.py` 不变。

### Task 8: 建立 C01 matched proxy/full 配置

**Files:**

- Create: `options/train_DepthMatchedMambaIR_x4_AID_proxy.yml`
- Create: `options/train_RoutedFrequencyMambaIR_x4_AID_proxy.yml`
- Create: `options/train_DepthMatchedMambaIR_x4_AID_full.yml`
- Create: `options/train_RoutedFrequencyMambaIR_x4_AID_full.yml`
- Modify: `tests/test_protocol_configs.py`

**Interfaces:**

- 两个 proxy 都从同一个 `net_g_295000.pth` 经审计 migration 初始化。
- 两个网络都使用 `depths:[6,6,6,6,5,5]` 和 bicubic matched reconstruction。
- baseline 设置 `route_topk:0`；candidate 设置 `route_topk:2, adapter_bottleneck:48, route_temperature:1.0`。

- [ ] **Step 1: 写 normalized diff 测试**

```python
def test_c01_pair_changes_only_route_fields():
    baseline = normalized_yaml(C01_BASELINE_PROXY)
    candidate = normalized_yaml(C01_CANDIDATE_PROXY)
    assert recursive_diff(baseline, candidate) == {
        "name", "network_g.route_topk", "network_g.adapter_bottleneck",
        "network_g.route_temperature"
    }
```

- [ ] **Step 2: 运行并确认失败**

Run:

```powershell
conda run -n basicsr-lab python -m pytest tests/test_protocol_configs.py -q
```

Expected: FAIL，因为 C01 configs 尚不存在。

- [ ] **Step 3: 创建配置**

Proxy 和 full 均为从 295k checkpoint 开始的 50k equal-budget fine-tune；optimizer 固定 Adam `lr=1e-4, betas=[0.9,0.99]`，milestones `[25000,40000,45000]`，L1-only，validation 每 5000。Full 的唯一区别是 seeds 42/43/44 分别运行并保存完整日志。

- [ ] **Step 4: 运行并确认通过**

Expected: 所有 protocol tests PASS；无 `freq_opt`；LPIPS crop 为 4；baseline/candidate normalized diff 精确等于允许集合。

## Part C — 统一 profiling、proxy 和 confirmatory

### Task 9: 替换平均延迟 profiler

**Files:**

- Create: `analysis/profile_sr_percentiles.py`
- Create: `tests/test_profile_statistics.py`

**Interfaces:**

- `profile(model,input_shape=(1,3,120,120),dtype='float32',warmup=30,repeat=200) -> dict`.
- 返回字段：`params_m, flops_g, peak_vram_mb, throughput_img_s, median_ms, p95_ms, samples_ms, device, torch, cuda, dtype, input_shape`。
- CUDA 每次 sample 用 event pair；sample 结束后 `torch.cuda.synchronize()`；禁止把 200 次 forward 聚成一个平均值。

- [ ] **Step 1: 写统计测试**

```python
def test_percentile_uses_per_repeat_samples():
    stats = summarize_samples([1.0, 2.0, 3.0, 4.0, 100.0])
    assert stats["median_ms"] == 3.0
    assert stats["p95_ms"] == 100.0
```

- [ ] **Step 2: 运行并确认失败**

```powershell
conda run -n basicsr-lab python -m pytest tests/test_profile_statistics.py -q
```

Expected: FAIL，因为新 profiler 尚不存在。

- [ ] **Step 3: 实现并运行**

本机只运行 C02 matched/candidate；C01 和最终跨模型 profiling 必须在同一 RTX 4090、同一进程隔离协议下依次运行。每个模型独立进程，先清空 cache，再 warm-up 30、repeat 200。

- [ ] **Step 4: 门槛**

C02 Params `<=5M`；C01 Params `<=20.57M`。延迟的最终通过/失败只认同一 RTX 4090 产生的 JSON，不引用本机与论文表值的跨硬件比例。

### Task 10: 执行 50k exploratory proxy

**Files:**

- Generated: `experiments/*/training_options.yml`
- Generated: `experiments/*/train_*.log`
- Generated: `planning-evidence/C01/proxy/` 和 `planning-evidence/C02/proxy/`

**Interfaces:**

- C02 pair: `PLKMatched(use_detail_state=false)` vs `DetailStatePLKSR(use_detail_state=true)`。
- C01 pair: `DepthMatchedMambaIR(route_topk=0)` vs `RoutedFrequencyMambaIR(route_topk=2)`。
- 每对使用同一 proxy manifest、seed 42、50k、batch、crop、optimizer、schedule、checkpoint selection 和评估代码。

- [ ] **Step 1: 用户批准检查**

列出服务器路径、四条训练命令、预计 GPU 时长和输出目录。只有用户针对这一次访问回复明确批准后，才通过 Xshell 连接。

- [ ] **Step 2: 运行前 structural gate**

执行全部 pytest、config diff、checkpoint audit 和 profiler。任一 shape 错误、NaN/Inf、non-finite gradient、OOM 或硬参数门槛失败时，不启动训练。

- [ ] **Step 3: 执行 proxy**

每个实验独立日志，固定 seed 42。每 5000 iterations 验证并保存 best-by-AID-PSNR checkpoint。日志必须记录实际 stop iteration，不用 YAML 计划值替代。

- [ ] **Step 4: proxy go/kill**

C01：candidate 相对 matched baseline AID `>=+0.03 dB` 且 Params/median latency 通过才进入 confirmatory。C02：candidate 相对 matched PLK baseline AID `>=+0.02 dB`、Params `<=5M`、无 state saturation，才进入 full；绝对 31.15 dB 只在 full 阶段判定。

- [ ] **Step 5: rollback**

训练失败时保留日志和 resolved config，停止该候选后续运行；只删除可重建的临时 cache，不删除 checkpoint、manifest 或失败日志。

### Task 11: 执行 seeds 42/43/44 confirmatory

**Files:**

- Generated: 每个实验的 seed-specific resolved YAML、log、checkpoint、metric JSON、profile JSON。
- Create after runs: `analysis/aggregate_confirmatory.py`

**Interfaces:**

- 聚合器读取每个 seed 的 JSON，输出 mean、sample standard deviation、逐 seed 值和 hard-gate verdict。
- C01：同一 295k checkpoint 上做三次 50k equal-budget fine-tune；candidate 与 depth-matched baseline 成对。
- C02：matched PLK baseline 与 DetailStatePLKSR 均从头训练 295k；三种子成对。

- [ ] **Step 1: 运行前冻结代码**

记录 git commit、环境 lock、dataset manifest hash、全部 YAML hash。confirmatory 期间不根据验证结果修改结构、loss 或 schedule。

- [ ] **Step 2: 运行**

依次执行 seeds 42、43、44。每个 seed 在 AID val 选 best PSNR checkpoint，再在 AID/DIOR/DOTA 上一次性计算 PSNR、SSIM、LPIPS。

- [ ] **Step 3: 同硬件 profiling**

对最终选定 checkpoint 运行统一 profiler。记录 Params、FLOPs、peak VRAM、throughput、median 和 p95。

- [ ] **Step 4: 生成结论**

只有 `acceptance-criteria.md` 的全部硬门槛通过，候选才能进入论文主表。未通过时按预先定义的 rollback/stop rule 结束，不用新的 loss 或未预注册模块挽救。

## Self-review

- Spec coverage：S1、S2、L1-only、50k proxy、seeds 42/43/44、checkpoint migration、AID/DIOR/DOTA、Params/FLOPs/VRAM/median/p95 均有对应任务。
- Type consistency：C02 全程使用 `(feature,state)`，C01 全程使用 token `B×HW×180` 与 spatial detail `B×180×H×W`。
- Isolation：第一个 C02 proxy 只改变 `use_detail_state`；第一个 C01 proxy 只改变 route/adapter fields，深度和 reconstruction matched。
- Planning evidence：仅 C02 独立原型已执行；没有训练，没有服务器访问，没有目标仓库修改。

## 实验矩阵

```yaml
schema_version: "1.0"
run_id: "20260725T173552Z-dfm-balanced"
status: planning
evidence_policy:
  structural: may_execute_locally
  proxy: exploratory_only
  confirmatory: planned_not_executed
  paper_rule: only_confirmatory_generated_json_may_enter_results

fixed_protocol:
  task: paired_RSISR_x4
  train_dataset: "AID 3000 pairs"
  validation_dataset: "AID 900 pairs"
  cross_dataset_tests:
    - "DIOR 900 pairs"
    - "DOTA 900 pairs"
  train_crop:
    hr: [192, 192]
    lr: [48, 48]
  augmentation:
    horizontal_flip: true
    rotation: true
  loss:
    type: L1Loss
    loss_weight: 1.0
    reduction: mean
  metrics:
    psnr:
      color_space: BT.601_Y
      crop_border: 4
    ssim:
      color_space: BT.601_Y
      crop_border: 4
    lpips:
      color_space: RGB
      crop_border: 4
  profile:
    input_shape: [1, 3, 120, 120]
    dtype: float32
    forward: direct_net_g
    warmup: 30
    repeat: 200
    synchronize_each_sample: true
    outputs:
      - Params
      - FLOPs
      - peak_VRAM
      - throughput
      - median_latency
      - p95_latency

planning_evidence:
  - id: PE-C02-STRUCT
    survivor: C02
    executed: true
    evidence_class: exploratory_planning_only
    changed_factor: "use_detail_state false -> true"
    fixed_controls: "64ch,16blocks,state16,partial0.25,kernel17,bicubic residual"
    seed: 42
    hardware: "RTX 4060 Laptop 8GB"
    input_shape: [1, 3, 120, 120]
    results:
      matched_baseline:
        params_m: 1.588592
        median_ms: 10.531616
        p95_ms: 12.725056
      candidate:
        params_m: 1.608816
        median_ms: 12.234160
        p95_ms: 14.812128
      delta:
        params: 20224
        params_pct: 1.273077
        median_latency_pct: 16.166031
    interpretation: "仅证明结构可运行和局部开销；不得跨硬件对比 MambaIR，不支持质量结论。"

structural_experiments:
  - id: S-C02-REGISTRY
    survivor: C02
    hypothesis: "无 mamba_ssm 时纯 CNN 架构仍能通过 BasicSR registry 构建。"
    changed_factor: optional_mamba_import
    fixed_controls: "其余 import error 必须抛出"
    command: "conda run -n basicsr-lab python -m pytest tests/test_optional_arch_import.py -q"
    go: "DetailStatePLKSR registry exists and skipped modules are explicitly recorded"
    stop: "any non-mamba import error is swallowed"
    artifacts:
      - "pytest stdout"
  - id: S-C02-CONTRACT
    survivor: C02
    hypothesis: "detail state 保持 x4 shape、dtype/device 和 finite gradient。"
    changed_factor: "use_detail_state false -> true"
    fixed_controls: "64ch,16blocks,state16,partial0.25,kernel17"
    command: "conda run -n basicsr-lab python -m pytest tests/test_detail_state_plksr.py -q"
    go: "all tests pass and Params <=5M"
    stop: "invalid shape, NaN/Inf, non-finite gradient or Params >5M"
    artifacts:
      - "pytest stdout"
      - "ONNX operator list"
  - id: S-C01-MIGRATION
    survivor: C01
    hypothesis: "295k checkpoint 可在显式 key 审计下迁移到 fixed-depth routed model。"
    changed_factor: "target depths [6,6,6,6,5,5] and new route/adapter keys"
    fixed_controls: "all shared baseline weights"
    command: "python -m pytest tests/test_routed_frequency_mambair.py -q"
    required_hardware: "Linux environment with mamba_ssm"
    access_gate: "fresh explicit user approval before server access"
    go: "only declared dropped and missing key prefixes occur"
    stop: "any undeclared missing/unexpected key"
    artifacts:
      - "checkpoint-migration.json"
      - "pytest stdout"

proxy_experiments:
  subset:
    train_pairs: 600
    validation_pairs: 180
    selection: "sort by sha256('42:'+relative_filename), then take prefix"
    manifest_seed: 42
  common:
    seed: 42
    iterations: 50000
    validation_frequency: 5000
    checkpoint_selection: best_AID_PSNR
    evidence_class: exploratory
    access_gate: "fresh explicit user approval before server access"
  experiments:
    - id: P-C02-B
      survivor: C02
      role: matched_baseline
      config: "options/train_PLKMatched_x4_AID_proxy.yml"
      changed_factor: "use_detail_state=false"
      initialization: from_scratch
      expected_artifacts:
        - resolved_config
        - subset_manifest
        - train_log
        - best_checkpoint
        - metric_json
        - profile_json
    - id: P-C02-C
      survivor: C02
      role: candidate
      config: "options/train_DetailStatePLKSR_x4_AID_proxy.yml"
      changed_factor: "use_detail_state=true"
      controls_from: P-C02-B
      initialization: from_scratch
      go:
        aid_psnr_delta_db_min: 0.02
        params_m_max: 5.0
        state_saturation_pct_max: 90
      stop:
        - "NaN or Inf"
        - "invalid output shape or range"
        - "non-finite gradients"
        - "CUDA OOM"
        - "AID PSNR delta <0.02 dB at 50k"
    - id: P-C01-B
      survivor: C01
      role: matched_baseline
      config: "options/train_DepthMatchedMambaIR_x4_AID_proxy.yml"
      changed_factor: "route_topk=0"
      initialization: "audited migration from net_g_295000.pth"
      expected_artifacts:
        - checkpoint_migration_json
        - resolved_config
        - subset_manifest
        - train_log
        - best_checkpoint
        - metric_json
        - profile_json
    - id: P-C01-C
      survivor: C01
      role: candidate
      config: "options/train_RoutedFrequencyMambaIR_x4_AID_proxy.yml"
      changed_factor: "route_topk=2, shared_adapter enabled"
      controls_from: P-C01-B
      initialization: "same audited net_g_295000.pth migration"
      go:
        aid_psnr_delta_db_min: 0.03
        params_m_max: 20.57
        median_latency_relative_max: 1.0
      stop:
        - "NaN or Inf"
        - "invalid output shape or range"
        - "non-finite gradients"
        - "CUDA OOM"
        - "Params >20.57M"
        - "RTX4090 median latency >1.0x matched baseline"
        - "AID PSNR delta <0.03 dB at 50k"

confirmatory_experiments:
  execution: planned_not_executed
  seeds: [42, 43, 44]
  required_hardware: "same Linux RTX 4090"
  access_gate: "fresh explicit user approval before every remote execution session"
  experiments:
    - id: F-C02-B
      survivor: C02
      role: matched_baseline
      config: "options/train_PLKMatched_x4_AID_full.yml"
      initialization: from_scratch
      iterations: 295000
    - id: F-C02-C
      survivor: C02
      role: candidate
      config: "options/train_DetailStatePLKSR_x4_AID_full.yml"
      controls_from: F-C02-B
      initialization: from_scratch
      iterations: 295000
    - id: F-C01-B
      survivor: C01
      role: matched_baseline
      config: "options/train_DepthMatchedMambaIR_x4_AID_full.yml"
      initialization: "audited net_g_295000.pth"
      fine_tune_iterations: 50000
    - id: F-C01-C
      survivor: C01
      role: candidate
      config: "options/train_RoutedFrequencyMambaIR_x4_AID_full.yml"
      controls_from: F-C01-B
      initialization: "same audited net_g_295000.pth"
      fine_tune_iterations: 50000
  outputs_per_seed:
    - resolved_config_hash
    - source_commit
    - environment_lock
    - dataset_manifest_hash
    - actual_iteration_count
    - AID_PSNR_SSIM_LPIPS
    - DIOR_PSNR_SSIM_LPIPS
    - DOTA_PSNR_SSIM_LPIPS
    - params_flops_vram_throughput_median_p95
  aggregation:
    report: [per_seed, mean, sample_std]
    checkpoint_selection: best_AID_validation_PSNR
    no_post_selection_structure_changes: true
```

## 验收标准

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
