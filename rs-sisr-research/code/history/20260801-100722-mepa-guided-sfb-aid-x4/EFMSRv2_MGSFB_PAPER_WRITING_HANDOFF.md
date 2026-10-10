# EFMSRv2 + MG-SFB 遥感图像超分辨率论文写作交接

> 文档用途：作为后续“论文专用新对话”的唯一入口，统一说明最终模型、创新主线、版本沿革、工程证据、实验现状与待补材料。  
> 更新时间：2026-08-03（Asia/Shanghai）  
> 当前状态：MG-SFB 代码与结构验证已完成；作者已确认其在 AID、DIOR、DOTA 上取得完整正向效果；精确指标、日志和服务器产物仍需归档后才能写入论文表格。  
> 证据原则：本文档不虚构任何 PSNR、SSIM、LPIPS 数字，不把作者口述结论伪装成已归档的可复现实验记录。

---

## 1. 一页结论

最终论文模型应以 **EFMSRv2 SFB-only** 为直接基线，在六个 group 尾部用 **MEPA-Guided Spatial-Frequency Block（MG-SFB）** 替代普通 SFB。模型仍保持六个 All-MEPA group、30 个 MEPA、x4 pixel-shuffle 重建和原有 MEPA 路由公式；新增机制只让 MEPA 的专家使用情况、专家实际响应贡献和当前 group 的残差需求共同控制 SFB 空间分支与频率分支的通道组增益。

论文最有说服力的逻辑不是“给 SFB 换名”，而是：

1. 遥感图像同时存在显著尺度差异、密集小结构和高频边缘恢复需求；
2. EFMSRv2 的 MEPA 能进行多尺度专家选择，但原 SFB 对这些选择完全不可见；
3. 已验证有效的 SFB 说明空间—频率 group tail 是正确方向；实验无效的 Spatial-MoE 说明继续增加重型空间路由并不必然有效；
4. MG-SFB 以低风险、低开销的方式建立 **MEPA → SFB** 的显式信息通路；
5. 该通路不改变 MEPA 主体输出方程，且采用恒等初始化，训练起点可严格回退到已验证 SFB；
6. 作者已确认 MG-SFB 在 AID、DIOR、DOTA 三个数据集上均有效，具备进入正式论文写作的实验基础。

当前最重要的写作边界：论文可以主张“多数据集上取得一致增益”，但必须先补录每个数据集的精确协议、基线数字、MG-SFB 数字、重复实验/随机种子、checkpoint 和日志地址。没有下游检测实验时，应写“改善小目标/细粒度结构的视觉恢复”，不要直接写“提高小目标检测性能”。

---

## 2. 证据等级与使用规则

| 等级 | 含义 | 当前内容 | 论文中的用法 |
| --- | --- | --- | --- |
| A：仓库可追溯 | 有提交、代码、配置、测试或结构验证文档 | 模型结构、参数量、FP32 本机延迟、兼容性测试、版本提交 | 可写入方法与工程实现；效率数字正式投稿前建议在论文统一硬件上重测 |
| B：作者已确认 | 作者已完成实验并明确告知结论，但本地尚无完整日志/表格 | SFB-only 有效；Spatial-MoE 无效；MG-SFB 在 AID、DIOR、DOTA 有效 | 可作为写作方向和结论框架，不能擅自填精确数字 |
| C：待归档 | 当前仓库未发现或尚未核验 | 三数据集完整结果表、LPIPS 统一评估、DIOR/DOTA 配置、训练日志、模型权重、可视化 | 必须由作者补录或从服务器导入后才能形成投稿结论 |
| D：假设/待验证 | 机制解释或未来实验 | 对小目标恢复的因果解释、路由—频率增益相关性、下游检测收益 | 只能作为假设、分析任务或未来工作，不能写成事实 |

所有论文数字都应能追溯到：配置文件、代码提交、随机种子、训练日志、checkpoint、评估脚本和原始输出。若后续新对话无法找到这些证据，应保留 `[AUTHOR: 补充……]`，不要推测。

---

## 3. 最终代码版本与唯一工作目录

### 3.1 最终论文代码

- 模型：EFMSRv2 + Full MG-SFB
- 工作树：
  `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4-worktrees\20260801-100722-mepa-guided-sfb-aid-x4`
- 分支：`codex/20260801-100722-mepa-guided-sfb-aid-x4`
- 当前 HEAD：`83464be21d731610e444a94fbf9c09ae2fcfd8fa`
- 实现与验证主提交：
  - `ced0a07`：暴露 MEPA 专家指导信息；
  - `26ea1df`：加入恒等初始化 MG-SFB；
  - `e37881b`：接入 MEPA-guided group tails；
  - `44419d5`：加入配对 AID 实验配置；
  - `05da742`：兼容性和结构开销验证；
  - `83464be`：版本 README 归档。
- 直接基线：SFB-only 提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`
- 依赖变化：MG-SFB 未新增运行时依赖。

### 3.2 当前未提交文件

当前工作树有两个未跟踪文件：

1. `.codex-isolation.json`：本地隔离清单，不参与模型训练；
2. `options/train/train_EFMSRv2_MGSFB_AID_x4_2.yml`：作者自用续训配置，设置 `resume_state` 为服务器 210k state、`total_iter: 380000`，并使用与正式 420k 配置不同的里程碑。

第二个文件可能对应实际实验过程，但它尚未纳入 Git，不能自动视为论文正式协议。论文写作前需要作者确认：三数据集最终结果究竟来自“420k 从 iter 0 训练协议”、该续训协议，还是其他服务器配置，并把真正使用的配置归档。

---

## 4. 历史版本、地址和论文角色

| 阶段 | 完整目录 | 分支 / HEAD | 技术内容 | 实验结论与论文角色 |
| --- | --- | --- | --- | --- |
| EFMSRv2 基线快照 | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main` | `main` / `c61165251f25aa64094eaf291e93f54f3988e67b` | 30-MEPA 基线快照；无新 SFB group-tail 改进 | 最原始代码参照；不能用原 EFMSR 历史日志替代匹配的 EFMSRv2 对照 |
| 第一阶段：SFB-only | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4` | `codex/20260728-142736-sfb-group-tail-aid-x4` / `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` | 六个 group tail 均替换为 SFB；30 MEPA 不变 | 作者已验证有效；是 MG-SFB 的唯一直接基线和回退版本 |
| 第二阶段：SFB + Spatial-MoE Last3 | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260729-030016-sfb-spatial-moe-last3-aid-x4` | `codex/20260729-030016-sfb-spatial-moe-last3-aid-x4` / `50b404347934f2ee1d9c852debf59f95066941d4` | 最后三个 group 的 18 个 MEPA 使用四尺度空间路由，前三组保留 global gate | 作者已验证无效；不进入最终模型。可在论文动机或补充实验中简短说明“直接强化路由未带来收益”，但不应占据主要篇幅 |
| DF-CGAF 早期设计分支 | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260729-030016-sfb-spatial-moe-last3-aid-x4-worktrees\20260729-140031-df-cgaf-dwt-aid-x4` | `codex/20260729-140031-df-cgaf-dwt-aid-x4` / `7142c7b258ea8e4c8c14096691aff3123b38ba27` | 在 Spatial-MoE 版本上记录 DF-CGAF 设计 | 含无效 Spatial-MoE 血统，且该 HEAD 主要是设计记录；不作为最终实现或公平基线 |
| 独立 SFB + DF-CGAF | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4-worktrees\20260729-164052-sfb-df-cgaf-aid-x4` | `codex/20260729-164052-sfb-df-cgaf-aid-x4` / `b406c7a5ff9e461da203a3e47e82851a04566156` | 从 SFB-only 干净派生；3+3 两阶段残差增量聚合；Uniform/Channel/DWT 三种 Gate | 工程实现完整的独立备选路线；未被最终 MG-SFB 继承。若论文不使用其结果，可放入项目演进记录，不要强行并入最终贡献 |
| 最终阶段：MG-SFB | `C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4-worktrees\20260801-100722-mepa-guided-sfb-aid-x4` | `codex/20260801-100722-mepa-guided-sfb-aid-x4` / `83464be21d731610e444a94fbf9c09ae2fcfd8fa` | 从 SFB-only 干净派生；MEPA 专家统计与 group 残差共同指导空间/频率融合 | 作者已确认在 AID、DIOR、DOTA 有效；最终论文模型 |

版本关系如下：

```text
c611652  EFMSRv2 baseline
   |
   +-- 9c1fa61  SFB-only（已验证有效）
   |      |
   |      +-- b406c7a  SFB + DF-CGAF（独立备选，不属于最终模型）
   |      |
   |      +-- 83464be  SFB -> MG-SFB（最终论文版本）
   |
   +-- 50b4043  SFB + Spatial-MoE Last3（已验证无效）
          |
          +-- 7142c7b  早期 DF-CGAF 设计记录（非最终实现基线）
```

---

## 5. EFMSRv2 基线架构

### 5.1 宏观数据流

正式模型使用：

- 输入：RGB 低分辨率遥感图像；
- 放大倍率：x4；
- embedding width：`C=180`；
- 六个 `AllMEPAGroup`；
- depths：`[4, 4, 4, 6, 6, 6]`；
- 合计 30 个 `MoEPreAttention`（MEPA）；
- 0 个 FDWA；
- 每个 group 尾部一个 SFB/MG-SFB，合计 6 个；
- `resi_connection: '1conv'`；
- pixel-shuffle 重建。

简化流程：

```text
LR image
  -> shallow feature extraction
  -> Group 1: 4 x MEPA -> MG-SFB
  -> Group 2: 4 x MEPA -> MG-SFB
  -> Group 3: 4 x MEPA -> MG-SFB
  -> Group 4: 6 x MEPA -> MG-SFB
  -> Group 5: 6 x MEPA -> MG-SFB
  -> Group 6: 6 x MEPA -> MG-SFB
  -> normalization / body residual
  -> x4 pixel-shuffle reconstruction
  -> SR image
```

### 5.2 MEPA 中的多尺度专家

每个 MEPA 内的 `MultiScaleMoEBlock` 使用全局池化 Gate 生成三个 softmax 权重。三个专家对应有效 3×3、5×5、7×7 感受野。原输出为：

```text
p = softmax(Gate(x))
e_k = Expert_k(x), k in {1,2,3}
y = x + out_scale * sum_k(p_k * e_k)
```

其中 `out_scale` 初始化为 0.001。MG-SFB 不改变 Gate、专家、softmax、加权和、attention、FFN 或残差方程，只复用已经计算出的专家输出生成指导统计。

### 5.3 SFB-only 中的结构断点

普通 SFB 具有：

- 两层 3×3 卷积组成的空间残差分支；
- `rfft2/irfft2` 频率分支及实虚部 1×1 混合；
- `1×1 (2C -> C)` 静态融合。

SFB 已被作者实验证明有效，但它只接收 MEPA group 的输出特征，不知道：

- 当前样本偏向使用哪个尺度专家；
- 高 Gate 权重的专家是否真的产生了较强响应；
- 当前 group 主要改变了哪些特征通道；
- 该样本更需要空间分支还是频率分支。

这正是最终 MG-SFB 要解决的结构问题。

---

## 6. MG-SFB 的完整机制

### 6.1 每个 MEPA 的专家遥测

保留 Gate 概率 `p_k`，并计算每个已求值专家输出的响应能量：

```text
a_k = mean(abs(e_k), dims=(C,H,W))
r_k = p_k * a_k
q_k = r_k / (sum_j(r_j) + eps)
t = [p_1,p_2,p_3,q_1,q_2,q_3]
```

- `p` 描述专家“被选择的程度”；
- `q` 描述专家在当前样本中的“实际归一化贡献”；
- 专家输出只计算一次，telemetry 复用已有结果；
- `out_scale` 对三个专家相同，在贡献归一化中会抵消，因此不进入 `q`。

### 6.2 group 级专家描述符

一个 group 内有 `D` 个 MEPA。将所有 `[B,6]` 统计堆叠为 `[B,D,6]`，沿深度计算总体均值和总体标准差：

```text
mu = mean(t, dim=1)
sigma = sqrt(mean((t-mu)^2, dim=1) + eps)
expert_descriptor = concat(mu, sigma)  # [B,12]
```

固定 12 维描述符同时适配深度为 4 和 6 的 group。均值反映总体专家偏好，标准差反映该 group 内不同 MEPA 的专家使用分化。

### 6.3 group 残差需求描述符

令 `X` 为进入 group 的 token，`Z` 为所有 MEPA 处理后、进入 group tail 前的 token：

```text
Delta = PatchUnEmbed(Z - X)          # [B,C,H,W]
d = mean(abs(Delta), dims=(H,W))     # [B,C]
```

绝对值池化避免正负响应相互抵消，`d` 表示本 group 对各通道的实际修改强度。

### 6.4 轻量控制器

正式配置 `C=180`、reduction=8，因此隐藏宽度为 22；通道划分为 `G=6` 组，每组 30 通道：

```text
h_delta  = Linear(180,22)(d)
h_expert = Linear(12,22)(expert_descriptor)
h = GELU(h_delta + h_expert)
delta_gain = Linear(22,12)(h)
gain = 1 + tanh(delta_gain)
```

12 个输出被划分为 6 个空间分支增益和 6 个频率分支增益，再扩展到通道维：

```text
s = SpatialResidualBranch(Z)
f = SpectralTransform(Z)
y = Fusion(concat(g_s * s, g_f * f))
```

没有新增专家卷积，也没有新增 FFT；仍然每个 group tail 只有一次既有频率变换。

### 6.5 恒等初始化与可回退性

控制器最后一层权重和偏置置零：

```text
delta_gain = 0
gain = 1 + tanh(0) = 1
```

加载共享的 SFB-only 权重后，MG-SFB 在初始化时与原 SFB 数值等价。训练只需学习围绕 1 的残差增益。这一点将创新风险控制在“已有有效模块上的自适应调制”，而不是从随机状态重造一个新 group tail。

实现时曾发现 EFMSR 全局 `_init_weights` 会重新初始化控制器零权重，现已通过专用标记和回归测试修复；正式配置构造的六个控制器输出层权重、偏置均保持为零。

### 6.6 指导梯度与消融

正式候选：

```yaml
all_mepa_group_tail: mepa_guided_sfb
mepa_sfb_num_channel_groups: 6
mepa_sfb_guidance_mode: full
mepa_sfb_detach_guidance: false
```

`detach_guidance: false` 允许损失通过指导分支回传到 MEPA Gate 和专家统计，但不改变 MEPA 前向路由公式。`true` 只切断进入控制器的残差/专家描述符梯度，不冻结 MEPA，也不切断普通特征主路径。

现有四个匹配变体：

- Full：`p + q + Delta`，允许指导梯度回传；
- Detach：Full 结构，但切断指导分支梯度；
- Gate-only：仅使用 `p` 的统计；
- Contribution-only：仅使用 `q` 的统计。

---

## 7. 核心创新点与创新边界

### 7.1 可作为论文贡献的内容

1. **MEPA—SFB 显式跨模块交互。** 原结构只是按顺序堆叠 MEPA 与 SFB；MG-SFB 首次在本模型内部将 MEPA 的专家行为显式传给空间—频率 group tail，使多尺度专家建模与频率恢复形成闭环。
2. **从“路由概率”扩展到“实际专家贡献”。** `q_k ∝ p_k · mean(|e_k|)` 同时考虑选择概率和专家响应幅度，避免把高 Gate 权重等同于高实际贡献。
3. **专家行为与恢复需求联合建模。** group 内专家统计描述“用了什么尺度”，group 残差描述“哪些通道被显著改变”，两者共同产生空间/频率分支增益。
4. **通道组级双分支调制。** 控制器不是对整张图只生成两个标量，而是为六个通道组分别生成空间、频率增益，在表达能力和开销之间取得平衡。
5. **恒等初始化的低风险升级。** MG-SFB 的初始函数严格退化为已验证 SFB，既便于加载旧 checkpoint，也使增益更容易归因于新交互机制。
6. **极低参数增量。** 六个控制器只增加 27,264 个参数，相对 SFB-only 增加 0.184743%，没有新增 FFT 或专家求值。

### 7.2 不应夸大的内容

- SFB 的基本空间/频率双分支不是本工作的原创，应明确说明它是既有结构基础；
- 不能仅靠“MG-SFB”命名宣称创新，创新必须落在指导信号、交互机制、恒等初始化和消融证据上；
- 在完成系统文献检索前，不要使用“首次”“首个”“从未有人”等排他性表述；
- AID、DIOR、DOTA 上 PSNR/SSIM 增益不能自动证明下游检测改善；
- LPIPS 必须使用统一实现和相同图像对重新评估，不能从 PSNR/SSIM 推断。

### 7.3 建议的论文工作名称

- 模块名：**MEPA-Guided Spatial-Frequency Block (MG-SFB)**；
- 整体模型暂称：**MG-SFB-enhanced EFMSRv2**；
- 是否另命名整网应在文献查重和投稿定位后决定，不建议为增加“新颖感”而额外改名。

---

## 8. 为什么最终选择 MG-SFB，而不是其他路线

| 路线 | 优点 | 问题 | 最终判断 |
| --- | --- | --- | --- |
| SFB-only | 已验证有效；空间与频率互补；风险低 | 与 MEPA 没有显式交互，融合对所有样本静态 | 必须保留为直接基线 |
| Spatial-MoE Last3 | 具有多尺度空间上下文；可细化专家路由 | 增加 18 个路由器和约 114,516 参数；作者实验无效；可能扰动已稳定的 MEPA 选择 | 排除出最终模型 |
| DF-CGAF | 提供跨 group 3+3 聚合；DWT Gate 有方向频率先验 | 改变跨 group 数据流；机制链更长；与最终“MEPA 指导 SFB”的中心叙事竞争 | 保留为独立研究分支，不并入最终模型 |
| MG-SFB | 保留有效 SFB；不改 MEPA 输出公式；显式交互；恒等初始化；低开销 | 需要完整消融证明 `p/q/Delta` 与梯度路径的作用；机制解释需可视化支持 | 最终论文路线 |

这条选择链本身具有较强逻辑性：先验证频域 group tail 有效，再发现直接强化空间路由无效，最后将改进重点从“增加新路由器”转向“利用已有 MEPA 的真实行为指导已有效的 SFB”。

---

## 9. 已有工程证据

### 9.1 结构与兼容性

- Python 语法检查通过；
- MG-SFB/SFB focused tests：40 passed；
- 正式 Full 配置构造：30 MEPA、6 MG-SFB、0 FDWA；
- 六个控制器的最终输出层权重和偏置均为零；
- telemetry 形状、归一化、有限值和单次专家求值均有测试；
- depth=4/6 的 group 聚合有测试；
- SFB checkpoint 兼容和初始化数值等价有测试；
- `detach_guidance` 梯度语义有测试；
- 原 `conv`、`sfb` 路径保持兼容。

全仓测试在本机构建真实 `smm_cuda` 后为 `54 passed, 1 failed`。唯一失败是修改前已存在的旧 YAML 协议等同性测试，不是 MG-SFB 回归。

### 9.2 参数与本机 FP32 成本

| 模型 | 参数量 | 相对变化 |
| --- | ---: | ---: |
| SFB-only | 14,757,819 | — |
| Full MG-SFB | 14,785,083 | +27,264 / +0.184743% |

本机环境：RTX 4060 Laptop、PyTorch 2.5.1+cu121、Python 3.10.16，batch 1，LR 64×64，20 次 warm-up + 100 次 FP32 推理。

| 指标 | SFB-only | Full MG-SFB | 相对变化 |
| --- | ---: | ---: | ---: |
| median latency | 113.041150 ms | 117.608600 ms | +4.040520% |
| p95 latency | 115.376300 ms | 120.896800 ms | +4.784778% |
| throughput | 8.866217 image/s | 8.491741 image/s | -4.223618% |
| peak allocated memory | 307,956,736 B | 308,209,664 B | +252,928 B / +0.082131% |

这些数字适合说明工程开销很小，但正式论文最好在统一服务器硬件上用固定脚本重测，并报告 GPU、CUDA、PyTorch、输入大小、warm-up 和测量次数。

### 9.3 AMP 限制

SFB 和 MG-SFB 都会因既有 `ops_smm` CUDA 算子要求 value tensor 为 float32，在 AMP warm-up 1 报错：`RuntimeError: B must be float32`。因此：

- 当前不能宣称 AMP 支持；
- 这不是 MG-SFB 独有缺陷，而是共同基线限制；
- 服务器应使用 FP32，除非后续单独修复算子并重新验证；
- 不得用 FP32 结果推断 AMP 延迟或显存。

完整结构证据位于：

`planning-evidence/MG-SFB-FULL/structural-verification.md`

---

## 10. 实验完成情况

### 10.1 已确认结论

- SFB-only：作者已确认有效；
- SFB + Spatial-MoE Last3：作者已确认无效；
- Full MG-SFB：作者已确认具有完整效果，并在 AID、DIOR、DOTA 上验证有效。

### 10.2 当前缺失的可引用数字

本地最终工作树目前只发现 AID 的正式训练/测试配置，没有发现 DIOR、DOTA 的配对配置、训练日志、checkpoint 或完整指标表。以下内容必须在论文写作开始时补录：

| 项目 | AID | DIOR | DOTA |
| --- | --- | --- | --- |
| 数据划分与图像数量 | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| HR/LR 生成与退化方式 | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| 训练迭代与是否续训 | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| 实际配置文件/服务器路径 | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| EFMSRv2 baseline PSNR/SSIM/LPIPS | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| SFB-only PSNR/SSIM/LPIPS | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| Full MG-SFB PSNR/SSIM/LPIPS | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| 最佳 iteration / checkpoint | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| 随机种子与重复次数 | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |
| 日志和结果图路径 | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` | `[AUTHOR: 补充]` |

### 10.3 当前正式 AID 母协议

仓库正式 Full 配置 `options/train/train_EFMSRv2_MGSFB_AID_x4.yml` 记录：

- x4；
- seed 10；
- GT crop 192；
- batch size 6；
- Adam，初始学习率 2e-4；
- L1-only；
- EMA 0.999；
- 420k iterations；
- PSNR/SSIM：Y channel、crop border 4；
- LPIPS 尚未写入现有 YAML。

若最终实验使用未提交的 `_2.yml` 从 210k state 续训至 380k，则论文必须按真实过程披露，不能仍写成“所有模型从 iter 0 训练 420k”。公平比较要求所有对照遵循等价预算，或明确解释续训与再现方式。

---

## 11. 推荐的论文叙事结构

### 11.1 核心研究问题

> 如何在不破坏 EFMSRv2 已有多尺度专家路由、且不显著增加计算成本的情况下，让专家行为自适应地指导空间—频率特征恢复，从而提升复杂遥感场景中的细粒度结构重建？

### 11.2 引言逻辑

1. 遥感图像的尺度变化、密集纹理、长边缘和小结构对 SR 提出联合需求；
2. 多尺度/混合专家方法能适应内容差异，频率建模能补充高频细节；
3. 现有串联设计通常让路由模块和频率恢复模块独立工作，缺少可解释的信息交互；
4. EFMSRv2 中 MEPA 与已验证 SFB 恰好存在这一断点；
5. 提出 MG-SFB，以专家使用、实际贡献和 group 残差联合调制空间/频率分支；
6. 强调恒等初始化和 0.185% 参数增量；
7. 用 AID、DIOR、DOTA 的一致结果、消融和可视化支撑结论。

### 11.3 方法章节建议

1. Overall Architecture；
2. EFMSRv2 and MEPA Preliminary；
3. Expert-Usage and Effective-Contribution Telemetry；
4. Group-Level Residual Demand Encoding；
5. MEPA-Guided Spatial-Frequency Block；
6. Identity-Compatible Initialization and Gradient Control；
7. Complexity Analysis。

### 11.4 实验章节建议

1. Datasets and Degradation Protocols；
2. Implementation and Evaluation Metrics；
3. Comparison with State of the Art；
4. Main Results on AID, DIOR and DOTA；
5. Ablation: SFB / Gate-only / Contribution-only / Full / Detach；
6. Complexity and Runtime；
7. Visual Analysis for Small Structures, Edges and Repetitive Textures；
8. Mechanism Analysis: expert contribution and spatial/frequency gains；
9. Limitations。

### 11.5 建议的贡献表述草案

在有完整结果后，可将贡献压缩为三点：

1. 提出 MG-SFB，在 EFMSRv2 内建立从多尺度专家行为到空间—频率恢复的显式指导路径；
2. 设计基于 Gate 概率、专家响应贡献和 group 残差的联合描述，并以恒等初始化的通道组增益实现低风险自适应融合；
3. 在多个遥感数据集上验证其有效性，并通过组件消融、梯度路径消融、复杂度和可视化分析说明收益来源。

“多个数据集”和“有效性”的具体表述强度要由最终数字决定。

---

## 12. 论文必须准备的表格和图

### 12.1 表格

1. AID、DIOR、DOTA 主结果：PSNR↑、SSIM↑、LPIPS↓、参数量；
2. 与 EFMSRv2 baseline、SFB-only 的严格阶段对照；
3. Gate-only、Contribution-only、Full、Detach 消融；
4. 通道组数 `G`、控制器 reduction 或其他真正运行过的超参数消融；
5. 参数量、FLOPs/MACs、显存、延迟、吞吐量；
6. 如有多随机种子，报告 mean ± std；
7. 如声称小目标任务价值，增加 SR 后下游检测 AP/AP_small；否则不要做此声称。

### 12.2 图像

1. 整体架构图：六个 MEPA group 与六个 MG-SFB；
2. MG-SFB 内部图：`p/q/Delta -> controller -> grouped spatial/frequency gains`；
3. 三数据集的定性对比图，重点裁剪飞机、车辆、舰船、跑道边缘、屋顶纹理等；
4. 误差图或边缘/频谱差异图；
5. 每个 group 的专家贡献分布和空间/频率增益分布；
6. `q` 与增益之间的相关性或样本级案例图。

所有视觉样本应预先固定，避免只挑选有利案例；原始图、裁剪坐标和生成脚本应归档。

---

## 13. 论文完整性与工程完成度评估

| 方面 | 状态 | 说明 |
| --- | --- | --- |
| 最终架构 | 完成 | 30 MEPA + 6 MG-SFB，机制和接口明确 |
| 核心代码 | 完成 | telemetry、controller、group tail、配置接入均已提交 |
| 回退与兼容性 | 完成 | 从 SFB-only 干净派生；恒等初始化；旧路径与 checkpoint 兼容 |
| 单元/结构测试 | 基本完成 | focused tests 通过；仅有共同的 AMP 限制和预存 YAML 测试失败 |
| 参数与 FP32 本机成本 | 完成 | 参数和 RTX 4060 Laptop 延迟/显存已有记录 |
| AID 正式配置 | 完成 | 420k Full 与三类消融配置均已提交 |
| DIOR/DOTA 工程归档 | 待补 | 本地未发现配对配置、日志和 checkpoint |
| 多数据集质量结论 | 作者已确认 | 需要导入精确表格与原始证据 |
| LPIPS | 待核验 | 现有 YAML 没有 LPIPS；需统一实现、色彩空间和版本 |
| 消融结果 | 待补录 | 配置已存在，结果尚未在本交接中归档 |
| SOTA 对比 | 待完成 | 需统一重测或明确引用官方/论文结果的协议差异 |
| 可视化与机制分析 | 待完成 | 对论文创新说服力非常关键 |
| 文献综述 | 待系统完成 | 不能仅依赖当前几个参考锚点 |
| 目标期刊与格式 | 未确定 | 决定篇幅、图表数量和实验强度后再套模板 |

结论：模型开发已经达到“可以正式开始论文写作”的阶段，但尚未达到“可直接投稿”的证据完整度。短板不再是模型代码，而是实验资产归档、严格消融、统一 LPIPS、SOTA 公平对比、视觉/机制解释和可复现性材料。

---

## 14. 当前代码与文档地图

### 14.1 核心模型

- `basicsr/archs/efmsr_arch.py`
  - `MultiScaleMoEBlock`：约第 524 行；
  - `MoEPreAttention`：约第 742 行；
  - `MEPAOnlyBlock`：约第 1064 行；
  - `AllMEPAGroup`：约第 1127 行；
  - `EFMSR`：约第 1268 行。
- `basicsr/archs/sfb.py`
  - `aggregate_mepa_guidance`：约第 7 行；
  - `SpatialFrequencyBlock`：约第 88 行；
  - `MEPAGuidanceController`：约第 105 行；
  - `MEPAGuidedSpatialFrequencyBlock`：约第 166 行。

行号会随后续文档修改或代码调整变化，论文写作时应优先按类名搜索。

### 14.2 配置

正式训练：

- `options/train/train_EFMSRv2_MGSFB_AID_x4.yml`；
- `options/train/train_EFMSRv2_MGSFB_Detach_AID_x4.yml`；
- `options/train/train_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`；
- `options/train/train_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`。

配对测试：

- `options/test/test_EFMSRv2_MGSFB_AID_x4.yml`；
- `options/test/test_EFMSRv2_MGSFB_Detach_AID_x4.yml`；
- `options/test/test_EFMSRv2_MGSFB_GateOnly_AID_x4.yml`；
- `options/test/test_EFMSRv2_MGSFB_ContributionOnly_AID_x4.yml`。

直接对照：

- `options/train/train_EFMSRv2_AID_x4.yml`；
- `options/train/train_EFMSRv2_SFB_AID_x4.yml`；
- `options/test/test_EFMSRv2_AID_x4.yml`；
- `options/test/test_EFMSRv2_SFB_AID_x4.yml`。

### 14.3 测试与设计证据

- `tests/test_efmsrv2_mepa_guided_sfb.py`；
- `tests/test_efmsrv2_sfb.py`；
- `docs/superpowers/specs/2026-08-01-efmsrv2-mepa-guided-sfb-design.md`；
- `docs/superpowers/plans/2026-08-01-efmsrv2-mepa-guided-sfb.md`；
- `docs/innovation/mepa-guided-sfb/baseline-architecture.md`；
- `docs/innovation/mepa-guided-sfb/experiment-matrix.yaml`；
- `planning-evidence/MG-SFB-FULL/structural-verification.md`；
- `README.md`。

---

## 15. 参考工作锚点与引用边界

当前已知的重要入口：

- 原始 EFMSR 论文：`https://doi.org/10.1007/s00371-026-04401-5`；
- SFB/SwinFIR 相关来源应在正式文献综述中核对并准确引用，不能把基础 SFB 写成本工作原创；
- HMoE 相关工作：`https://doi.org/10.1109/LGRS.2025.3557928`；
- Frequency Decoupling-Fusion：`https://doi.org/10.1109/TGRS.2025.3633053`；
- SFG-SwinSR：`https://arxiv.org/abs/2605.09687`；
- FreqOrtho：`https://arxiv.org/abs/2606.28745`。

这些只是检索锚点，不是完整 related work。正式写作必须围绕以下主题做系统检索：遥感 SR、Transformer SR、MoE SR、频域 SR、空间—频率交互、小目标/细结构恢复，并核验所有元数据、方法关系和发表状态。

---

## 16. 投稿前的关键风险

1. **协议不一致风险。** 正式 420k 配置与未提交 210k→380k 续训配置同时存在，必须确认实际结果来源。
2. **LPIPS 缺口。** 当前配置只定义 PSNR/SSIM，LPIPS 必须统一评估后才能成为主指标。
3. **多数据集证据未落盘。** DIOR/DOTA 的配置、划分、日志和权重不在当前工作树。
4. **创新归因风险。** 若没有 Gate-only、Contribution-only、Detach 消融，审稿人可能认为收益仅来自额外参数或普通注意力。
5. **机制解释不足。** 需要专家贡献、分支增益和典型图像频率/纹理之间的可视化联系。
6. **小目标表述过度。** 仅有 SR 指标和视觉图时，不可声称检测 AP 提升。
7. **公平对比风险。** 外部 SOTA 的训练数据、退化、颜色空间、边界裁剪可能不同；应优先统一重测。
8. **单随机种子风险。** 如果提升较小，至少对关键 baseline/SFB/MG-SFB 做多种子复验并报告方差。
9. **AMP 可复现性。** 当前只能可靠使用 FP32；训练环境说明必须如实记录。
10. **版本混用风险。** DF-CGAF、Spatial-MoE 和 MG-SFB 是独立分支，论文代码和结果表不得误混。

---

## 17. 新论文对话的第一轮工作清单

新对话读取本文档后，应按以下顺序推进：

1. 读取最终工作树 `README.md`、MG-SFB design spec 和 structural verification；
2. 让作者提供 AID、DIOR、DOTA 的最终结果表、实际 YAML、日志、checkpoint 和服务器路径；
3. 核验每组数字是否使用相同数据划分、退化、训练预算和评估方式；
4. 建立“主张—证据矩阵”，每个论文结论对应到日志、表格、图或代码；
5. 确认最终模型名称、论文题目方向和目标期刊；
6. 完成系统文献检索和引用库；
7. 先锁定主结果表和消融表，再写摘要与引言；
8. 生成架构图、MG-SFB 机制图和固定样本可视化；
9. 完成 Methods、Experiments、Results、Discussion；
10. 最后统一检查数字、引用、图表、可复现性和创新表述。

建议复制给新对话的开场提示：

```text
请先完整读取：
C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260728-142736-sfb-group-tail-aid-x4-worktrees\20260801-100722-mepa-guided-sfb-aid-x4\EFMSRv2_MGSFB_PAPER_WRITING_HANDOFF.md

这是本遥感图像超分辨率论文的唯一交接入口。最终模型为从 SFB-only 提交 9c1fa61 干净派生的 EFMSRv2 + MG-SFB，当前代码 HEAD 为 83464be。请严格区分仓库已验证证据、作者已确认但待归档的实验结论和仍待验证的机制假设；不要虚构任何 PSNR、SSIM、LPIPS、引用或实验设置。第一步请根据交接文档列出需要我补充的 AID、DIOR、DOTA 实验材料，并建立论文主张—证据矩阵，然后再开始论文提纲和写作。
```

---

## 18. 最终定位

这项工作的论文价值不在于堆叠多个模块，而在于提出一条清晰、可验证、低开销的交互机制：

```text
MEPA 多尺度专家行为
        +
当前 group 的残差恢复需求
        |
        v
轻量、恒等初始化的指导控制器
        |
        v
空间 / 频率分支的通道组级自适应融合
```

从项目演进看，SFB-only 提供了已验证的频率恢复基础，Spatial-MoE 的负结果帮助排除“继续加路由器”的方向，MG-SFB 则把改进集中在原结构最真实的断点——MEPA 与 SFB 缺乏信息交互。只要后续补齐多数据集精确结果、严格消融、LPIPS、可视化机制分析和公平 SOTA 对比，这条主线具有较好的逻辑完整性、工程可信度和论文可讲述性。
