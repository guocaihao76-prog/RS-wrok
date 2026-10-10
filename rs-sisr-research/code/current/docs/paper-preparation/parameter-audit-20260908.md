# EBSFFormer 投稿前参数量审计

审计日期：2026-09-08  
审计对象：`EBSFFormer_RemoteSensing_efficiency.pdf`（2026-09-08 00:11 生成，共 21 页）  
代码工作树：`C:\Users\64867\Documents\GitHub\RS-wrok\research\ours-paper-staging-20260808`  
代码 HEAD：`490147d31bf6cfc3906247bc73d3816da6d22fb6`  

## 1. 结论

论文当前的参数量存在系统性错配。PDF 的方法描述、主 checkpoint 和效率测试对应 **Content–Cumulative-Change Router**，该模型的实际参数量是 **14,941,563（14.941563 M）**，因此对比表应写 **14.94 M**，消融表应写 **14.9416 M**。PDF 当前使用的 14.80 M / 14.8005 M 属于 `legacy_gap` Router 版本，而不是论文所描述的 CPR 版本。

主 checkpoint 已严格加载到当前 Content–Cumulative-Change 模型：

- checkpoint：`C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\ours\net_g_180000.pth`
- SHA-256：`1ba86d5eb2f914c14914f37e0c454e10a9c90ded20c411122257a296f5ee0a25`
- 权重键：`params_ema`
- 严格加载：通过；missing keys = 0，unexpected keys = 0
- 参数量：14,941,563

这个 SHA-256 与 RTX 4090 效率测试中 EBSFFormer 的 checkpoint 完全一致。因此，表 1、表 2、摘要、高亮、正文效率分析和所有以完整 CPR 模型为基准的消融表，都应以 14.941563 M 为锚点。

## 2. 复现方法

参数量按下面的 PyTorch 定义计算：

```python
sum(parameter.numel() for parameter in model.parameters())
```

复现脚本：`scripts/audit_paper_parameters.py`。该脚本只在 CPU 上实例化模型，不运行推理，也不依赖 SMM CUDA 扩展。

```powershell
python scripts/audit_paper_parameters.py `
  --checkpoint "C:\Users\64867\Desktop\实验结果最新\真实对比\efmsr\ours\net_g_180000.pth" `
  --output-json docs\paper-preparation\parameter-audit-results.json
```

机器可读结果：`docs/paper-preparation/parameter-audit-results.json`。

审计规格固定为：`embed_dim=180`、`depths=[4,4,4,6,6,6]`、30 个预注意力单元、6 个 group、专家宽度 22、低秩维度 8、Router 隐藏维度 22、x4 PixelShuffle 重建。

## 3. 主对比表和正文

### 3.1 表 1 与表 2

| 位置 | PDF 当前值 | 审计值 | 处理 |
| --- | ---: | ---: | --- |
| 表 1 EBSFFormer | 14.80 M | **14.94 M** | 必须修改 |
| 表 2 EBSFFormer | 14.80 M | **14.94 M** | 必须修改 |
| 完整精确值 | 14.8005 M | **14.9416 M** | 消融表统一使用四位小数 |

表 2 的 65.98 G MACs、131.95 G FLOPs、30.59 ms median、30.83 ms P95、298.88 MiB 和 32.71 images/s 来自同一 Content–Cumulative-Change checkpoint，可以保留。参数量一列必须改成 14.94 M。

### 3.2 正文联动数字

正文中所有 `14.80 M` 应改为 `14.94 M`。由参数量变化引出的比较也应同步修改：

| 比较 | PDF 当前表述 | 修正值 |
| --- | ---: | ---: |
| 相比 MFG-HMoE 少的参数 | 12.29 M | **12.15 M** |
| 相比 FAT 的参数降幅 | 24.5% | **23.7%** |
| 相比 MambaIRv2 的参数降幅 | 35.8% | **35.2%** |

应检查并更新高亮、图 1 的散点数据、表 1、表 2，以及当前 LaTeX 源文件约第 46、461、469、471、473、493 和 500 行附近的文字。MACs 降幅和延迟差值不受参数量修正影响。

## 4. 表 3：整体架构消融

表 3 当前参数不是由当前工作树中的对应结构计算得到。尤其是 A 行的 11.9002 M 与论文中的 SwinIR 参数完全相同，但 A 在正文中被定义为 PFA–ConvFFN 骨干。二者不是同一个 block。

在当前代码中，A 的可操作定义是：保留浅层提取、六组结构、PFA、LePE、ConvFFN、组尾卷积、body 卷积和重建头，只把 30 个 `MultiScaleMoEBlock` 替换为无参数恒等映射。按这个定义，参数量为 **11.272899 M**，并非 11.900199 M。

| # | 对应结构 | PDF 当前 Params. (M) | 当前代码审计 Params. (M) | 差值 (M) | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| A | stripped PFA–ConvFFN backbone | 11.9002 | **11.2729** | -0.6273 | PDF 值错误；不能把 SwinIR 参数用于该骨干 |
| B | homogeneous MEPA + conv tail | 13.8731 | **12.2258** | -1.6473 | PDF 值错误 |
| C | RDEM + CPR + conv tail | 13.8885 | **12.3822** | -1.5063 | PDF 值错误 |
| D | RDEM + CPR + static SFB | 14.7732 | **14.9143** | +0.1411 | PDF 使用了 legacy-GAP Router 口径 |
| E | RDEM + CPR + EBG | 14.8005 | **14.9416** | +0.1411 | PDF 使用了 legacy-GAP Router 口径 |

表 3 还存在结果证据风险。A 行的 31.1593/0.8226 与表 1 的 SwinIR 结果完全相同。如果 A 没有作为独立 PFA–ConvFFN 骨干从 iteration 0 训练，这一行不能称为内部架构消融。合规处理只有两种：

1. 实际训练 stripped PFA–ConvFFN backbone，报告 11.2729 M 和它自己的 PSNR/SSIM；
2. 删除 A 作为内部消融的表述，把 SwinIR 保留在外部对比表中。

不能只把 A 的参数改成 11.2729 M，却继续沿用 SwinIR 的 31.1593/0.8226。

## 5. 表 4：三个异构专家消融

下表按论文文字中的定义计算：只移除指定专家的参数，保留 CPR 的三路 logit 输出和其余结构。完整 CPR 模型作为基准。

| Configuration | PDF 当前 Params. (M) | 修正 Params. (M) | 精确参数量 |
| --- | ---: | ---: | ---: |
| w/o DDE | 14.5166 | **14.6576** | 14,657,643 |
| w/o LRCE | 14.5454 | **14.6864** | 14,686,443 |
| w/o MSSE | 14.4928 | **14.6339** | 14,633,883 |
| RDEM | 14.8005 | **14.9416** | 14,941,563 |

三个专家在 30 个单元中的参数总量分别为：DDE 283,920，LRCE 255,120，MSSE 307,680。PDF 现值均比 CPR 版本少 141,060，说明它们仍锚定在 14.800503 M 的 legacy-GAP 完整模型。

当前工作树没有“删除单个专家”的正式构造参数。因此，上述数值是结构删除后的精确推导值，不等于当前仓库能够直接实例化并严格加载的消融模型。投稿前必须找回每个消融实验实际使用的代码和 checkpoint。如果实验将 Router 同时改为两路输出，每行还应再减少 690 个参数；那将成为另一个消融定义，不能与上表混用。

## 6. 表 5：专家行为分量消融

`Gate-only`、`rho-only`、`Full-detach` 和 `Full` 在当前实现中保留完全相同的层，只改变输入掩码或梯度连接。因此四行参数量相同是合理的，但共同值应改为 14.9416 M。

| Configuration | PDF 当前 Params. (M) | 修正 Params. (M) |
| --- | ---: | ---: |
| Gate-only | 14.8005 | **14.9416** |
| rho-only | 14.8005 | **14.9416** |
| Full-detach | 14.8005 | **14.9416** |
| Full | 14.8005 | **14.9416** |

这一表的参数关系本身正确，错误来自完整模型版本用错。

## 7. 表 6：EB-SFCB 输入消融

若单源控制器确实物理删除未使用的输入投影，参数量应为：

| Configuration | PDF 当前 Params. (M) | 修正 Params. (M) | 精确参数量 |
| --- | ---: | ---: | ---: |
| Static SFB | 14.7732 | **14.9143** | 14,914,299 |
| GEBD guidance only | 14.7766 | **14.9177** | 14,917,671 |
| Group-residual guidance only | 14.7988 | **14.9398** | 14,939,847 |
| EB-SFCB | 14.8005 | **14.9416** | 14,941,563 |

这些修正值与论文原有的模块增量关系一致：GEBD-only 相比 Static SFB 增加 3,372 个参数，GR-only 增加 25,548 个参数，Full 增加 27,264 个参数。

但当前 `MEPAGuidanceController` 始终实例化 `residual_projection` 和 `expert_projection`，没有 GEBD-only 或 GR-only 的结构裁剪开关。如果实验仅将某一路输入置零，而没有删除对应层，那么两个单源模型都仍是 **14.9416 M**。论文现在声称单源模型采用不同输入维度，因此必须归档当时真正裁剪投影层的代码和 checkpoint；否则表 6 的参数量和结构描述无法由当前仓库复现。

## 8. 表 7：Router 输入消融

表 7 当前的 14.7732 M 等于旧 Router 口径下的 static-SFB 模型，不是带 EB-SFCB 的 Content-only 模型，因此确定错误。

当前仓库存在两个可直接实例化的 Router：

| Configuration | 结构定义 | Params. (M) |
| --- | --- | ---: |
| Content-only | `legacy_gap` GAP–Conv Router + 完整 EB-SFCB | **14.8005** |
| Content–Cumulative-Change | 双 LayerNorm/Linear CPR + 完整 EB-SFCB | **14.9416** |

如果 31.2578/0.8250 来自 `LegacyRouter` 配置，表 7 应使用上面的 14.8005 M，并将行名明确写成 “GAP content router”，因为它不仅删除 cumulative-change 路径，也改变了内容编码形式。

更严格的同族消融应保留 CPR 的 content LayerNorm、content projection 和三路 logit head，只删除 progress LayerNorm/projection。该结构的推导参数量是 **14.8113 M**，但当前代码没有实现它，也没有发现与之匹配的 checkpoint。因此不能把 14.8113 M 与现有 31.2578/0.8250 自动配对。

## 9. 对比方法参数审核

服务器统一效率统计已经直接得到以下参数量：EDSR 1.517571 M、RDN 22.271107 M、SwinIR 11.900199 M、RGT 13.365543 M、FAT 19.590992 M、MambaIR 20.569575 M、MambaIRv2 23.050713 M、MaIR 18.422319 M、EBSFFormer 14.941563 M。PDF 表 1 和表 2 中前八个方法按两位小数的写法与这些结果一致，EBSFFormer 需要从 14.80 改为 14.94。

本机 VDSR 代码 `vdsr.Net` 的直接计数为 664,704，即 0.664704 M，论文写 0.67 M 正确。

当前工作区没有找到 MFG-HMoE 的本地实现或 checkpoint，因此 27.09 M 只能视为外部来源值，不能标记为本次重新计算。投稿前应在表注中区分“由统一脚本对本地模型计算”和“取自原论文”的参数，或补齐 MFG-HMoE 的代码级计数证据。

## 10. 投稿阻断项与建议修复顺序

### 必须修复

1. 将主模型参数统一为 14.94 M；消融完整模型统一为 14.9416 M。
2. 修正表 3–7 的参数，并同步修改正文中的差值与百分比。
3. 不得继续把表 3 A 的 SwinIR 参数和指标当作 stripped PFA–ConvFFN backbone 的实验结果。
4. 确认表 4 和表 6 的消融 checkpoint 是否真的删除了对应层。若只是输入置零，必须按实际保留参数重新计数。
5. 明确表 7 的 Content-only 到底是 `legacy_gap` 还是同族线性 CPR；参数与 PSNR/SSIM 必须来自同一个 checkpoint。

### 当前证据缺口

在当前工作树和已有桌面日志中，没有定位到表 3 A、表 4、表 5、表 6 和表 7 各行的完整训练日志、checkpoint 与原始测试输出。只修改表格参数不能解决这一可复现性问题。每一行在投稿前都应建立最小证据包：实际配置、代码 commit、seed、训练日志、checkpoint SHA-256、严格加载结果、参数统计 JSON 和原始评估输出。

## 11. 建议替换后的参数表汇总

| Paper table | Row | Params. (M) | 状态 |
| --- | --- | ---: | --- |
| Table 3 | A | 11.2729 | 需实际训练或删除该行 |
| Table 3 | B | 12.2258 | 当前代码可实例化 |
| Table 3 | C | 12.3822 | 当前代码可实例化 |
| Table 3 | D | 14.9143 | 当前代码可实例化 |
| Table 3 | E | 14.9416 | checkpoint 严格匹配 |
| Table 4 | w/o DDE | 14.6576 | 条件推导；需找回实际消融代码 |
| Table 4 | w/o LRCE | 14.6864 | 条件推导；需找回实际消融代码 |
| Table 4 | w/o MSSE | 14.6339 | 条件推导；需找回实际消融代码 |
| Table 4 | RDEM | 14.9416 | checkpoint 严格匹配 |
| Table 5 | all rows | 14.9416 | 当前掩码/梯度定义下相同 |
| Table 6 | Static SFB | 14.9143 | 当前代码可实例化 |
| Table 6 | GEBD only | 14.9177 | 仅适用于物理裁剪 residual projection |
| Table 6 | GR only | 14.9398 | 仅适用于物理裁剪 expert projection |
| Table 6 | EB-SFCB | 14.9416 | checkpoint 严格匹配 |
| Table 7 | Content-only legacy GAP | 14.8005 | 当前代码可实例化 |
| Table 7 | Content-only same-family CPR | 14.8113 | 仅为推导，当前代码未实现 |
| Table 7 | Content + cumulative change | 14.9416 | checkpoint 严格匹配 |
Table 2  改为14.94

12.我重新测试的消融实验5，请你帮我替换latex中的数据，并帮我调整所以和MODEL COMPLEXITY AND INFERENCE EFFICIENCY相关和对应的表述。
#	HoEM	RDEM	SFB	EBG	Params(M)	PSNR↑	SSIM↑
A	×	×	×	×	11.2729	31.1238	0.8222
B	✓	×	×	×	12.2258	31.2180	0.8235
C	×	✓	×	×	12.3822	31.2080	0.8236
D	×	✓	✓	×	14.9143	31.2498	0.8249
E	×	✓	✓	✓	14.9416	31.2638	0.8252

13.另外我的表3第一列和后面的不太相同，为#，你认为需要如何修改一下表格第一列的相关内容，来匹配整篇论文。

