# 遥感图像超分辨率论文：模型事实底稿

> 用途：作为后续论文写作的技术事实来源，不在本文件中确定论文名称、最终模块命名或投稿期刊。
> 当前结论日期：2026-08-08。
> 证据规则：仓库可复现结果、已有日志结果和作者口述结论必须分开记录；缺少原始输出时不得补写精确数字。

## 1. 最终模型选择

当前实验决策是保留三个异构条件专家和 EG-SFB，去除恢复进度 Router。最终候选对应现有代码中的：

```yaml
network_g:
  type: HMEPAEGSFBSR
  all_mepa: true
  all_mepa_group_tail: mepa_guided_sfb
  h_mepa_expert_width: 22
  h_mepa_rank: 8
  h_mepa_router_hidden: 22
  mepa_sfb_num_channel_groups: 6
  mepa_sfb_guidance_mode: full
  mepa_sfb_detach_guidance: false
```

当前运行时代码只保留这一种全局内容 Router，不再暴露历史 `legacy_gap` / `content_progress` 选择项。论文中宜称为“轻量内容路由”或“全局内容 Router”，不应把它描述成恢复进度 Router。

“保留 MEPA”指保留 MEPA 的前注意力插入位置、残差注入、PFA、ConvFFN 和专家混合范式；原来的三个同质多尺度专家已被三个异构专家替换。最终模型不是“原 MEPA 三专家与异构专家并联”。

## 2. 宏观架构

- 输入为 RGB 低分辨率遥感图像，放大倍率为 x4。
- `embed_dim=180`。
- 六个深层特征组，深度为 `[4,4,4,6,6,6]`。
- 共 30 个 H-MEPA 前注意力模块。
- 每个组尾部设置一个 EG-SFB，共六个。
- 保留原 PFA window/shifted-window attention、LePE、ConvFFN 和组残差。
- 使用 PixelShuffle 完成 x4 重建。
- 正式 AID 训练母协议为单卡、batch 6、GT 192、seed 10、L1-only、EMA 0.999、420k iterations。

总体数据流为：

```text
LR image
  -> shallow feature extraction
  -> Group 1: 4 x (H-MEPA -> PFA -> ConvFFN) -> EG-SFB
  -> Group 2: 4 x (H-MEPA -> PFA -> ConvFFN) -> EG-SFB
  -> Group 3: 4 x (H-MEPA -> PFA -> ConvFFN) -> EG-SFB
  -> Group 4: 6 x (H-MEPA -> PFA -> ConvFFN) -> EG-SFB
  -> Group 5: 6 x (H-MEPA -> PFA -> ConvFFN) -> EG-SFB
  -> Group 6: 6 x (H-MEPA -> PFA -> ConvFFN) -> EG-SFB
  -> body residual
  -> x4 PixelShuffle reconstruction
  -> SR image
```

## 3. 单个 H-MEPA

令归一化后的输入特征为 `M in [B,180,H,W]`。轻量内容 Router 为：

```text
p = Softmax(Conv1x1_22->3(ReLU(Conv1x1_180->22(GAP(M)))))
```

它输出样本级三路连续概率，不使用恢复进度、Haar/Sobel/DWT、Top-k、稀疏 dispatch、共享专家、stage embedding 或负载均衡损失。三个专家均执行一次并进行 dense 融合：

```text
U = p_dir * E_dir(M) + p_ctx * E_ctx(M) + p_str * E_str(M)
M_out = M + out_scale * U
out_scale init = 0.001
```

三个专家的职责为：

1. `DirectionalDetailExpert`：`1x7` 与 `7x1` depthwise 卷积建模道路、屋顶边缘、跑道及细长结构的方向连续性。
2. `LowRankContextExpert`：通过 `22 -> rank 8 -> 22` 的全局通道调制建模大区域和重复结构的一致性。
3. `MultiScaleStructureExpert`：使用 dilation 1、2、3 的三个 `3x3` depthwise 分支覆盖不同尺度地物结构。

## 4. 专家 telemetry 与 EG-SFB

H-MEPA 在不重复计算专家的前提下输出路由概率 `p` 和有效贡献 `q`：

```text
energy_k = mean(abs(E_k), dims=(C,H,W))
q_k = normalize(p_k * energy_k)
t_i = concat(p, q) in [B,6]
```

一个深度为 `D` 的组将所有 `t_i` 堆叠为 `[B,D,6]`，再计算深度均值和总体标准差，得到 `[B,12]` 专家描述符。EG-SFB 同时接收该描述符和组残差，生成六组空间分支增益与六组频率分支增益。EG-SFB 的空间分支、FFT 频率分支及融合主体保持不变，控制器输出层零初始化，使初始增益严格为 1。

这条 `H-MEPA telemetry -> EG-SFB` 信息链是最终模型的主要整体机制。telemetry 是模块接口，不宜单独包装成第三个互不相关的创新点。

## 5. 参数量与本地成本

`C=180`、专家宽度 22、rank 8、Router hidden 22 时：

| 组成 | 单块参数量 |
| --- | ---: |
| 方向细节专家 | 9,464 |
| 低秩上下文专家 | 8,504 |
| 多尺度结构专家 | 10,256 |
| GAP 内容 Router | 4,051 |
| `out_scale` | 1 |
| 单个 H-MEPA | **32,276** |

| 模型 | 参数量 | 相对 MG-SFB |
| --- | ---: | ---: |
| 已验证 MG-SFB | 14,785,083 | 基准 |
| 最终异构专家 + EG-SFB | **14,800,503** | +15,420 / **+0.104294%** |
| 被否定的恢复进度 Router 版本 | 14,941,563 | +156,480 / +1.058364% |

最终候选比恢复进度 Router 版本少 141,060 个参数。

2026-08-08 的预备 FP32 同机测速使用 RTX 4060 Laptop、PyTorch 2.5.1+cu121、batch 1、LR 64x64、20 次预热和 100 次同步测量：

| 模型 | Median | p95 | 吞吐 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| MG-SFB | 120.750 ms | 123.176 ms | 8.280 image/s | 308,868,096 B |
| 最终候选 | 124.406 ms | 127.208 ms | 8.031 image/s | 310,556,672 B |
| 变化 | +3.03% | +3.27% | -3.01% | +1,688,576 B / +0.55% |

上述测速由 `scripts/profile_h_mepa.py` 生成，但原始 JSON 目前位于本机临时测量副本，尚未纳入本论文分支。因此这些数值可用于工程预判，不应直接复制到投稿表格。正式论文效率表需在统一硬件上重新生成并提交原始 JSON。

精确整网 MAC/FLOP 当前不可用：THOP 和 `torch.profiler` 会漏记自定义 SMM 与 FFT 的非零成本。不得把不完整统计写成整网 FLOPs。

## 6. 当前可主张的创新主线

### 6.1 职责分化的轻量异构专家

原 MEPA 的三个专家主要依赖不同感受野，功能容易趋同。最终 H-MEPA 将专家职责拆分为方向细节、低秩上下文和多尺度结构，使专家差异来自算子机制与恢复职责，而不只是卷积核大小。

### 6.2 专家行为指导空间—频率恢复

模块不是简单串联 H-MEPA 与 EG-SFB，而是把路由使用 `p` 和响应幅值修正后的贡献 `q` 聚合为组级描述符，再指导空间/频率分支的通道组增益。该机制建立了专家建模与频率恢复之间的显式跨模块交互。

### 6.3 低风险、轻量的残差式升级

H-MEPA 保留 `out_scale=0.001`，EG-SFB 控制器采用恒等初始化。最终 Router 也回归为简单内容路由。该设计把新增参数控制在约 0.104%，并保留已验证 MG-SFB 主体。

论文最终贡献点建议压缩为前两项；第三项可作为设计原则和效率优势，不必强行包装成独立模块贡献。

## 7. 创新边界与写作风险

- SFB 的基本空间/频率双分支不是本工作的原创，必须在相关工作和方法中准确说明来源。
- 六组 SwinIR 式宏观组织不是创新点。
- 不应以重新命名代替机制创新。
- 恢复进度 Router 是负消融结果，不属于最终模型贡献。
- Spatial-MoE 和 DF-CGAF 是历史探索，不属于最终模型。
- 在没有下游检测实验时，只能主张改善小目标或细粒度结构的视觉恢复，不能主张提高检测精度。
- AID、DIOR、DOTA 的一致正向结果目前属于作者已确认结论；精确 PSNR、SSIM、LPIPS、随机种子、checkpoint 和评估脚本归档完成前，不得填入论文表格。
- 代码确实从 EFMSR 系列工程演进而来。论文可以重新组织方法叙事，但不能隐瞒技术来源或把既有模块宣称为原创。

## 8. 论文写作前仍需补齐

1. 最终候选在 AID、DIOR、DOTA 的完整 PSNR/SSIM/LPIPS 表。
2. 每项结果对应的配置、commit、seed、训练日志、checkpoint 与测试原始输出。
3. MG-SFB 与最终异构专家版本的统一硬件参数、延迟、显存和可获得的复杂度统计。
4. 路由概率、有效贡献、场景类别和小目标区域的可视化。
5. 对比方法的统一训练/测试协议与可核验引用。
6. 论文标题、最终模块命名、主基线表述及目标期刊；这些留到新会话讨论。
