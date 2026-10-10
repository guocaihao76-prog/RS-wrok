# EBSFFormer 公平消融重设计与论文修改方案

日期：2026-09-08  
适用模型：Content–Cumulative-Change Router 完整版 EBSFFormer  
完整模型参数：14,941,563（主对比表写 14.94 M，消融表写 14.9416 M）

## 1. 修改原则

本轮修改不把旧实验数字强行套入新结构。凡是 Router、专家集合、输入掩码或梯度路径发生变化的配置，都必须从 iteration 0 重新训练。论文中的比较应尽量满足：一次只改变一个因素、其余前向结构不变、参数计算与实际 checkpoint 严格一致。

CPR 不属于 RDEM 本体。建议采用以下层级：

- **RDEM**：DDE、LRCE 和 MSSE 三个异构专家；
- **CPR**：Content–Cumulative-Change Router；
- **expert mixer**：RDEM、CPR、加权融合与三路 telemetry；
- **EBRU**：expert mixer、PFA 和 ConvFFN；
- **EB-SFCB**：使用 group-level expert behavior 和 group residual 调制空间、频率分支。

表 3 不再把 `RDEM` 勾选隐含解释为“RDEM 自动包含 CPR”。Router 必须在表头或配置名称中明确出现。

## 2. 参数计算口径

所有参数量由 `scripts/audit_paper_parameters.py` 使用下式计算：

```python
sum(parameter.numel() for parameter in model.parameters())
```

固定规格为 `embed_dim=180`、`depths=[4,4,4,6,6,6]`、30 个预注意力单元、6 个 group、专家宽度 22、低秩维度 8、Router 隐藏维度 22、x4 PixelShuffle。

完整 CPR checkpoint：

```text
C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\ours\net_g_180000.pth
SHA-256: 1ba86d5eb2f914c14914f37e0c454e10a9c90ded20c411122257a296f5ee0a25
```

该 checkpoint 以 `params_ema` 严格加载到当前模型，missing keys 和 unexpected keys 均为零。

## 3. 表 3：公平的整体架构消融

### 3.1 新定义

为了隔离专家结构，B 和 C 必须采用相同的 CPR、相同的普通卷积 group tail、相同的 PFA 和 ConvFFN：

- A：移除完整 expert mixer，只保留 stripped PFA–ConvFFN backbone；
- B：homogeneous experts + CPR + conv tail；
- C：RDEM + CPR + conv tail；
- D：在 C 上将 conv tail 替换为 static SFB；
- E：在 D 上增加 expert-behavior guidance，形成 EB-SFCB。

HoEM 的原 GAP Gate 必须替换为与 C 完全相同的 CPR。这样 B → C 只改变专家算子，不改变 Router。

### 3.2 重新计算的参数量

| # | Homogeneous experts | RDEM | CPR | Static SFB | EBG | Params. (M) | 实验状态 |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| A | × | × | × | × | × | **11.2729** | 必须重新训练；不得沿用 SwinIR 指标 |
| B | ✓ | × | ✓ | × | × | **12.3668** | 新公平对照，必须重新训练 |
| C | × | ✓ | ✓ | × | × | **12.3822** | 必须重新训练或找回完全匹配的实验 |
| D | × | ✓ | ✓ | ✓ | × | **14.9143** | 必须确认/重训 CPR + static SFB |
| E | × | ✓ | ✓ | ✓ | ✓ | **14.9416** | 当前完整 checkpoint 严格匹配 |

计算依据：当前 homogeneous MEPA + GAP Router + conv tail 为 12,225,759 参数。30 个原 GAP Gate 共 121,530 参数，30 个 CPR 共 262,590 参数，因此 HoEM + CPR + conv tail 为：

```text
12,225,759 - 121,530 + 262,590 = 12,366,819
```

RDEM + CPR + conv tail 为 12,382,239。B 与 C 只相差 15,420 个参数，因此适合用于判断异构专家是否优于同质专家。

### 3.3 表 3 推荐英文说明

> Table 3 evaluates the architectural components under controlled one-factor changes. Model A retains the PFA–ConvFFN restoration backbone but removes the expert mixer; it is not the standard SwinIR architecture. Models B and C use the same content–cumulative-change router and convolutional group tail. They differ only in expert operators: Model B uses the homogeneous experts, whereas Model C replaces them with the role-differentiated DDE, LRCE, and MSSE experts. Model D replaces the convolutional group tail with a static spatial–frequency block. Model E further enables expert-behavior guidance for the spatial and frequency branches.

在新实验完成前，表 3 的 PSNR/SSIM 应写为 `TBD`。旧 A 行的 31.1593/0.8226 来自 SwinIR，不能保留。旧 B 与 C 同时改变专家和 Router，也不能用于新的 B → C 归因。

## 4. 表 4：三路 Router + pre-softmax expert mask

### 4.1 实现定义

每个 w/o-expert 模型满足以下要求：

- 被删除专家不实例化，也不参与前向计算；
- 三路 Router head 保留；
- 缺失专家在 softmax 之前被 mask；
- 剩余专家概率重新归一化；
- telemetry 仍为三路格式，缺失专家的 `p` 和 `rho` 均为零；
- EB-SFCB 的输入维度不变；
- 所有配置从 iteration 0 训练。

推荐逻辑：

```python
logits = router_head(hidden)  # [B, 3]
masked_logits = logits.masked_fill(
    ~active_mask[None, :],
    torch.finfo(logits.dtype).min,
)
probabilities = torch.softmax(masked_logits, dim=1)
```

以 w/o DDE 为例，`active_mask=[False, True, True]`，因此 `p_DDE=0` 且 `p_LRCE+p_MSSE=1`。

计算贡献 telemetry 时，应先构造三槽位 energy tensor。缺失专家槽位保持零；不能为了凑齐三路而执行已删除的专家。

### 4.2 参数量

| Configuration | DDE | LRCE | MSSE | Three-logit CPR | Params. (M) |
| --- | --- | --- | --- | --- | ---: |
| w/o DDE | × | ✓ | ✓ | ✓ | **14.6576** |
| w/o LRCE | ✓ | × | ✓ | ✓ | **14.6864** |
| w/o MSSE | ✓ | ✓ | × | ✓ | **14.6339** |
| Full | ✓ | ✓ | ✓ | ✓ | **14.9416** |

精确参数分别为 14,657,643、14,686,443、14,633,883 和 14,941,563。三路 head 相比两路 head 仅多保留 690 个参数，但它能维持 telemetry 和 EB-SFCB 接口不变。

### 4.3 表 4 推荐英文说明

> To isolate the contribution of each expert without wasting routing probability on an absent branch, we physically remove the selected expert and apply a pre-softmax mask to its router logit. The router retains its three-logit output interface, but the inactive probability is exactly zero and the active probabilities are renormalized to sum to one. The corresponding routing preference and response-weighted contribution entries are also set to zero, preserving the three-expert telemetry interface used by EB-SFCB.

旧表 4 的 PSNR/SSIM 不适用于这一新定义，必须重新训练后填写。

## 5. 表 5：纯 π/rho 行为分量消融

### 5.1 新定义

所有配置始终保留完全相同的 group-residual descriptor 和 EBGC 参数，只改变 expert descriptor 中的行为分量：

- Gate-only：保留 routing preference `pi`，mask `rho`；
- rho-only：mask `pi`，保留 response-weighted routing proportion `rho`；
- Full：同时保留 `pi` 和 `rho`。

不能再在 Gate-only 或 rho-only 中把 group residual 置零。建议在 `expert_projection` 之前对 12 维 descriptor 做 mask，而 group-residual 路径保持不变。

### 5.2 参数量

| Configuration | pi | rho | Group residual | Params. (M) |
| --- | --- | --- | --- | ---: |
| Gate-only | ✓ | × | ✓ | **14.9416** |
| rho-only | × | ✓ | ✓ | **14.9416** |
| Full | ✓ | ✓ | ✓ | **14.9416** |

三种配置只改变输入信息，不删除参数，因此参数量完全相同。

`Full-detach` 与 Full 的旧差值只有 0.0030 dB/0.0001，单次训练不能区分其是否超过随机波动。建议从正文主表删除 Full-detach。若希望研究梯度连接，可将其放入补充材料，并至少使用三个随机种子报告 mean ± standard deviation。

### 5.3 表 5 推荐英文说明

> Table 5 isolates the two components of the expert-behavior descriptor while preserving the group-residual pathway and the complete EBGC architecture. Gate-only masks the response-weighted contribution entries, whereas rho-only masks the routing-preference entries. Because these configurations modify only descriptor values and retain the same trainable layers, they have identical parameter counts.

旧 Gate-only 和 rho-only 结果来自同时移除 group residual 的实现，不能继续用于这张新表。

## 6. 表 6：EB-SFCB 输入消融的同步修正

为了让输入消融也满足相同原则，建议保留完整 EBGC 参数，只在投影之后 mask 对应来源。mask 必须施加到 projection output，而不是简单把输入置零，因为带 bias 的 Linear 在零输入下仍会产生偏置响应。

| Configuration | GEBD | Group residual | EBGC | Params. (M) |
| --- | --- | --- | --- | ---: |
| Static SFB | × | × | × | **14.9143** |
| GEBD guidance only | ✓ | × | ✓ | **14.9416** |
| Group-residual guidance only | × | ✓ | ✓ | **14.9416** |
| EB-SFCB Full | ✓ | ✓ | ✓ | **14.9416** |

推荐实现形式：

```python
expert_hidden = expert_mask * expert_projection(expert_descriptor)
residual_hidden = residual_mask * residual_projection(residual_descriptor)
hidden = expert_hidden + residual_hidden
```

这样三个 guided 配置拥有相同参数量，差异只来自是否提供对应信息。旧表 6 使用物理裁剪投影层的参数口径，应替换；旧 PSNR/SSIM 也需要按新定义重新训练。

## 7. 表 7：同族 Content-only Router

### 7.1 新定义

Content-only Router 必须保留 CPR 的：

- content LayerNorm；
- content projection；
- activation；
- three-logit head。

它只删除 progress LayerNorm 和 progress projection。这样 Content-only 与 Full CPR 的唯一区别是累计特征变化输入。

### 7.2 参数量

单个完整 CPR 为 8,753 个参数。单个同族 Content-only Router 为：

```text
content LayerNorm:       360
content projection:   3,982
three-logit head:         69
total:                 4,411
```

30 个 Router 共减少 `(8,753 - 4,411) × 30 = 130,260` 个参数。

| Configuration | Content | Cumulative change | Params. (M) |
| --- | --- | --- | ---: |
| Same-family Content-only Router | ✓ | × | **14.8113** |
| Content–Cumulative-Change Router | ✓ | ✓ | **14.9416** |

### 7.3 表 7 推荐英文说明

> The content-only router retains the content normalization, content projection, activation, and three-logit prediction head of CPR, while removing only the cumulative-change normalization and projection. This same-family design ensures that the comparison changes only the availability of the cumulative feature-change descriptor, rather than simultaneously changing the content encoder and routing architecture.

旧 `legacy_gap` 的 31.2578/0.8250 不能用于该新结构。两行均应从 iteration 0 在相同训练协议下重新训练。

## 8. 全文应删除或修改的内容

1. 全文主模型参数统一为 14.94 M；消融完整模型统一为 14.9416 M。
2. 表 3 增加 CPR 列，或将行名明确写成 `HoEM + CPR` 与 `RDEM + CPR`。
3. 删除“表 3 已证明 RDEM 优于 HoEM”的旧解释；在新实验完成后根据 B → C 的结果重新写。
4. 表 4 增加 pre-softmax mask 和三槽位 telemetry 的实现说明。
5. 表 5 删除 Full-detach 主表行，并明确 group residual 在所有 π/rho 配置中始终保留。
6. 表 6 改为等参数 guided 输入 mask；删除“两个单源配置由于输入维度不同而参数不同”的原说明。
7. 表 7 将 legacy-GAP 对比替换为同族 Content-only CPR。
8. 新实验完成前，表 3–7 中受重新定义影响的 PSNR/SSIM 全部标记为 `TBD`，不得保留旧值。

## 9. 建议重新训练矩阵

### 第一优先级：主要归因

| 实验 | 配置 | 建议种子 |
| --- | --- | --- |
| Expert topology | HoEM + CPR + conv tail | 10, 20, 30 |
| Expert topology | RDEM + CPR + conv tail | 10, 20, 30 |
| EB-SFCB | RDEM + CPR + static SFB | 10, 20, 30 |
| EB-SFCB | RDEM + CPR + EB-SFCB Full | 10, 20, 30 |
| Router input | Same-family Content-only | 10, 20, 30 |

完整 Full 模型的三个种子可在多组比较中复用，不需要重复训练同一配置。

### 第二优先级：机制解释

- w/o DDE、w/o LRCE、w/o MSSE：采用三路 logit mask，各训练三个种子；
- Gate-only、rho-only：保留 group residual，各训练三个种子；
- GEBD-only、GR-only：采用 projection-output mask，各训练三个种子。

Full-detach 只在需要补充梯度分析时训练，不再作为主贡献证据。

## 10. 结果报告规则

每个配置报告三个种子的 PSNR/SSIM mean ± standard deviation，并同时保存单种子结果。所有配置使用相同的数据划分、增强、训练迭代数、学习率计划、EMA、checkpoint 选择规则和测试脚本。每行至少归档：配置文件、代码 commit、seed、训练日志、checkpoint SHA-256、严格加载结果、参数统计 JSON 和原始评估输出。

在新实验完成前，只能确认完整 CPR 模型为 14.9416 M，不能据旧单次结果继续声称：Full-detach 提供稳定提升、累计变化输入稳定有效、RDEM 独立优于 HoEM，或 π/rho 各自带来确定增益。
