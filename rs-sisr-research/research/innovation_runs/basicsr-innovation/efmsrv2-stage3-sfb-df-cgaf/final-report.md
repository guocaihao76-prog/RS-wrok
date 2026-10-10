# BasicSR ×4 遥感超分模型创新分析报告

生成时间：`2026-07-29T17:13:27Z`

## 基线结构

# EFMSRv2 SFB-only 第三阶段基线

正式基线是提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5`，不是后续的 SFB + Spatial-MoE组合版本。

输入 LR 为 `B×3×H×W`。`forward()` 将空间尺寸镜像补齐到window size 16的整数倍，`conv_first`产生 `B×180×H×W`。`forward_features()` 经 `PatchEmbed` 得到 `B×HW×180`，依次运行六个 `AllMEPAGroup`，再由 `LayerNorm` 与 `PatchUnEmbed`恢复空间特征。`conv_after_body`与浅层特征形成主干残差，PixelShuffle路径输出 `B×3×4H×4W`。

六个group深度为 `[4,4,4,6,6,6]`，共30个MEPA。每个group尾部均为 `SpatialFrequencyBlock`。所有MEPA继续使用原有global MoE gate；该提交没有 `SpatialMoERouter`、`spatial_moe_groups`或Spatial-MoE配置。

`AllMEPAGroup.forward()`满足 `Xi = X(i-1) + Fi(X(i-1))`，所以可在不修改group内部的前提下计算 `Ri = Xi - X(i-1)`。这是CGAF唯一需要截取的数据。

训练配置固定AID x4、seed 10、batch 6、GT crop 192、L1-only、420k iterations与EMA 0.999。验证只配置Y通道PSNR/SSIM与crop border 4，LPIPS和小目标分区指标尚未接入。

用户报告SFB有效、Spatial-MoE无效，但当前代码树未包含对应服务器日志。该结论用于选择工程基线，不作为可复现的论文数值证据。

## 论文—代码映射

```json
{
  "schema_version": "1.0",
  "run_id": "20260729T163052Z-634761a5",
  "created_at": "2026-07-29T16:45:00Z",
  "source_fingerprints": {
    "repository": "git:9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5:worktree:cbbdd270a15fe296",
    "baseline_config": "sha256:0b429d3119cf13080185dfa277c158f2d35768dbd1046ab9acd20a489d156ef8",
    "paper": "sha256:6ded849b6a056507726a4e3715a986cfefcc24ca8ca9cbec1a2083f5c32a4629"
  },
  "input_artifacts": [
    "swinir-directional-frequency-rfa-idea-brief.md",
    "basicsr/archs/efmsr_arch.py",
    "basicsr/archs/sfb.py"
  ],
  "output_artifacts": [
    "paper-code-map.json"
  ],
  "status": "approved",
  "warnings": [
    "参考文档针对SwinIR stage；EFMSRv2适配是项目级结构假设。"
  ],
  "claims": [
    {
      "claim_id": "C01",
      "paper_anchor": "idea brief Section 2 and 4.2",
      "claim": "聚合连续stage的residual increment而不是完整stage输出。",
      "evidence_class": "paper_claim",
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "AllMEPAGroup.forward",
          "lines": "resolved-at-runtime"
        }
      ],
      "config_locations": [],
      "match_status": "exact",
      "difference": "EFMSRv2 group具有显式identity residual，可直接用Xi-X(i-1)得到增量。",
      "metric_link": [
        "PSNR",
        "SSIM"
      ],
      "source": {
        "path": "swinir-directional-frequency-rfa-idea-brief.md",
        "verified": true
      }
    },
    {
      "claim_id": "C02",
      "paper_anchor": "idea brief Section 4.3-4.5",
      "claim": "固定Haar方向频带能量可作为跨深度竞争式门控描述。",
      "evidence_class": "paper_claim",
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "proposed DirectionalFrequencyCrossGroupAggregation",
          "lines": "absent"
        }
      ],
      "config_locations": [],
      "match_status": "absent",
      "difference": "SFB-only基线没有跨组DWT Gate；现有SFB只处理各group尾部特征。",
      "metric_link": [
        "PSNR",
        "SSIM",
        "LPIPS"
      ],
      "source": {
        "path": "swinir-directional-frequency-rfa-idea-brief.md",
        "verified": true
      }
    },
    {
      "claim_id": "C03",
      "paper_anchor": "project experiment decision",
      "claim": "正式第三阶段必须排除Spatial-MoE。",
      "evidence_class": "analysis_hypothesis",
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.__init__/forward_features",
          "lines": "no Spatial-MoE symbols at baseline commit"
        }
      ],
      "config_locations": [
        "options/train/train_EFMSRv2_SFB_AID_x4.yml"
      ],
      "match_status": "exact",
      "difference": "用户报告负面实验结果，但缺少仓库内日志，因此不提升为measured_result。",
      "metric_link": [
        "PSNR",
        "SSIM",
        "LPIPS",
        "Params",
        "latency"
      ],
      "source": {
        "type": "user_reported_experiment",
        "verified": false
      }
    }
  ]
}
```

## 瓶颈诊断

# SFB-only 基线瓶颈报告

## B01：跨组信息仅顺序传播

`forward_features()`逐组覆盖 `x`，浅中层group信息必须穿过所有后续group才能进入重建端。当前没有显式的跨深度选择或聚合路径。

## B02：前三组与后三组深度不对称

前三组各4个MEPA，共12个；后三组各6个MEPA，共18个。3+3不再代表不同MoE路由制度，而代表浅中层与更深层处理的平衡分区。该解释是代码事实加结构假设，尚无残差统计验证。

## B03：频域增强已经存在

六个group tail都含SFB。新增DWT若直接重建或回写频率特征，容易与已验证的SFB职责重叠。DWT只能作为跨深度Gate描述器，不执行IDWT、不修改loss。

## B04：第二阶段负面结果限制新设计

用户报告Spatial-MoE无效，因此新分支必须从SFB-only提交创建，不能保留 `SpatialMoERouter`、相关配置或测试。该结果缺少仓库内日志，只用于设计约束。

## B05：门控稳定性风险

Depth Softmax可能塌缩到单一group；FP16能量平方可能溢出；极小LL可能放大HF/LL比率。设计必须使用float32统计、`log1p`、epsilon、零初始化logit head和小残差scale。

## B06：评价闭环不完整

当前只有PSNR/SSIM，不能由整图指标单独证明LPIPS或小目标恢复改善。后续评价扩展不能与第一轮结构训练同时改变损失。

## 候选创新点

```json
{
  "schema_version": "1.0",
  "run_id": "20260729T163052Z-634761a5",
  "created_at": "2026-07-29T16:52:00Z",
  "source_fingerprints": {
    "repository": "git:9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5:worktree:cbbdd270a15fe296",
    "baseline_config": "sha256:0b429d3119cf13080185dfa277c158f2d35768dbd1046ab9acd20a489d156ef8",
    "paper": "sha256:6ded849b6a056507726a4e3715a986cfefcc24ca8ca9cbec1a2083f5c32a4629"
  },
  "input_artifacts": [
    "design-brief.json",
    "baseline-architecture.md",
    "bottleneck-report.md",
    "paper-code-map.json"
  ],
  "output_artifacts": [
    "candidate-ledger.json",
    "ranked-survivors.json",
    "evidence-index.json",
    "killed-candidates.md"
  ],
  "status": "screened",
  "warnings": [
    "质量方向均为待验证假设。",
    "Spatial-MoE负面结果为用户报告，缺少仓库内日志，仅用于排除相似空间路由方案。",
    "uniform和channel保留为C01消融接口，不作为独立正式创新。"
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
  "candidates": [
    {
      "id": "C01",
      "title": "SFB-only 3+3 Directional-Frequency CGAF",
      "direction": "architecture",
      "hypothesis": "在Group 3和6后对三个residual increment进行方向频率条件化深度竞争，可能减少浅中层边缘与小目标信息在串行传播中的衰减。",
      "mechanism": "记录Ri=Xi-X(i-1)，以固定Haar方向能量生成六个channel-group的三深度Softmax，再通过小gamma残差校正回注。",
      "bottleneck_ids": [
        "B01",
        "B02",
        "B03",
        "B05"
      ],
      "evidence": [
        "E01",
        "E02",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "DirectionalFrequencyCrossGroupAggregation",
          "insertion": "new module"
        },
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "after groups[2] and groups[5]"
        }
      ],
      "tensor_contract": "stage output and three residuals [B,HW,180] -> [B,HW,180]; final x4 output remains [B,3,4H,4W].",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown-to-down",
        "small_object": "up"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.52,
          "max": 0.55
        },
        "flops_pct": {
          "min": 1.0,
          "max": 4.0
        },
        "vram_pct": {
          "min": 1.0,
          "max": 5.0
        },
        "latency_pct": {
          "min": 1.0,
          "max": 6.0
        }
      },
      "implementation_risks": [
        "odd spatial sizes",
        "AMP energy overflow",
        "checkpoint compatibility"
      ],
      "training_risks": [
        "gate collapse",
        "DWT statistics may duplicate SFB information"
      ],
      "falsifying_experiment": "Under matched AID x4 training, uniform must first beat SFB-only and DWT must then beat uniform on PSNR or SSIM without unacceptable LPIPS or efficiency regression.",
      "scores": {
        "quality": 4.5,
        "novelty": 3.8,
        "feasibility": 4.6,
        "compute": 4.7,
        "inference": 4.4
      },
      "confidence": "high",
      "status": "active",
      "kill_reason": "",
      "novelty_label": "known_combination"
    },
    {
      "id": "C02",
      "title": "3+3 Channel-Statistic CGAF",
      "direction": "new_module",
      "hypothesis": "全局channel统计可能以低成本选择互补group residual。",
      "mechanism": "使用mean/std/abs-mean/RMS/max-abs描述生成三深度channel-group权重。",
      "bottleneck_ids": [
        "B01",
        "B02"
      ],
      "evidence": [
        "E01",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "gate_type='channel'",
          "insertion": "C01 ablation"
        }
      ],
      "tensor_contract": "Same token and x4 contracts as C01.",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.5,
          "max": 0.55
        },
        "flops_pct": {
          "min": 0.9,
          "max": 3.8
        },
        "vram_pct": {
          "min": 0.8,
          "max": 4.5
        },
        "latency_pct": {
          "min": 0.8,
          "max": 5.5
        }
      },
      "implementation_risks": [
        "global statistics omit directional detail"
      ],
      "training_risks": [
        "single-depth collapse"
      ],
      "falsifying_experiment": "Reject adaptive channel routing if it does not beat uniform under matched training.",
      "scores": {
        "quality": 3.7,
        "novelty": 2.2,
        "feasibility": 4.8,
        "compute": 4.8,
        "inference": 4.6
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "As a standalone formal innovation it lacks the directional small-object mechanism; retain only as C01 ablation.",
      "novelty_label": "project_new"
    },
    {
      "id": "C03",
      "title": "3+3 Uniform Residual Aggregation",
      "direction": "module_refinement",
      "hypothesis": "固定平均可能在不学习路由的情况下复用跨组信息。",
      "mechanism": "三个residual固定权重1/3，投影后通过gamma注入。",
      "bottleneck_ids": [
        "B01",
        "B02"
      ],
      "evidence": [
        "E01",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "gate_type='uniform'",
          "insertion": "C01 mechanism control"
        }
      ],
      "tensor_contract": "Same token and x4 contracts as C01.",
      "metric_hypotheses": {
        "PSNR": "up-or-flat",
        "SSIM": "up-or-flat",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.43,
          "max": 0.46
        },
        "flops_pct": {
          "min": 0.8,
          "max": 3.5
        },
        "vram_pct": {
          "min": 0.7,
          "max": 4.0
        },
        "latency_pct": {
          "min": 0.7,
          "max": 5.0
        }
      },
      "implementation_risks": [
        "redundant residual amplification"
      ],
      "training_risks": [
        "no content adaptation"
      ],
      "falsifying_experiment": "If uniform does not beat SFB-only, stop the CGAF family before interpreting DWT.",
      "scores": {
        "quality": 3.1,
        "novelty": 1.5,
        "feasibility": 5.0,
        "compute": 4.9,
        "inference": 4.8
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "It is a required mechanism control, not an adaptive formal innovation.",
      "novelty_label": "project_new"
    },
    {
      "id": "C04",
      "title": "Late Group-2/4/6 Full-Output Fusion",
      "direction": "architecture",
      "hypothesis": "One late fusion of evenly spaced full outputs may expose multi-depth features cheaply. ",
      "mechanism": "Collect X2/X4/X6 and fuse once before final norm.",
      "bottleneck_ids": [
        "B01"
      ],
      "evidence": [
        "E01"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "before self.norm"
        }
      ],
      "tensor_contract": "Three [B,HW,180] full outputs -> [B,HW,180].",
      "metric_hypotheses": {
        "PSNR": "up-or-flat",
        "SSIM": "up-or-flat",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.25,
          "max": 0.4
        },
        "flops_pct": {
          "min": 0.4,
          "max": 2.0
        },
        "vram_pct": {
          "min": 0.5,
          "max": 3.0
        },
        "latency_pct": {
          "min": 0.5,
          "max": 3.0
        }
      },
      "implementation_risks": [
        "full outputs repeat identity content"
      ],
      "training_risks": [
        "late-only correction"
      ],
      "falsifying_experiment": "Compare to residual-increment C01 with matched width.",
      "scores": {
        "quality": 2.9,
        "novelty": 2.0,
        "feasibility": 4.5,
        "compute": 4.8,
        "inference": 4.7
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Mechanism mismatch: full outputs repeatedly include identity content and do not let early aggregation affect Groups 4-6.",
      "novelty_label": "project_new"
    },
    {
      "id": "C05",
      "title": "Six-Residual Concatenation RFA",
      "direction": "detail_texture",
      "hypothesis": "Concatenating all six increments may expose shallow and deep details to one fusion layer.",
      "mechanism": "Concatenate R1-R6 to6C and compress near the trunk end.",
      "bottleneck_ids": [
        "B01"
      ],
      "evidence": [
        "E01"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "after Group6"
        }
      ],
      "tensor_contract": "Six [B,HW,180] -> [B,HW,1080] -> [B,HW,180].",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.2,
          "max": 8.0
        },
        "flops_pct": {
          "min": 3.0,
          "max": 18.0
        },
        "vram_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "latency_pct": {
          "min": 3.0,
          "max": 18.0
        }
      },
      "implementation_risks": [
        "large full-resolution activation"
      ],
      "training_risks": [
        "texture overfit"
      ],
      "falsifying_experiment": "Profile against weighted-sum C01 and reject if quality does not justify activation cost.",
      "scores": {
        "quality": 3.5,
        "novelty": 2.4,
        "feasibility": 3.4,
        "compute": 2.5,
        "inference": 2.6
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Constraint-first rejection: 6C activation is avoidable and loses the Group3 early correction point.",
      "novelty_label": "known_combination"
    },
    {
      "id": "C06",
      "title": "DWT/IDWT Cross-Group Reconstruction",
      "direction": "frequency",
      "hypothesis": "Explicit subband reconstruction might restore high-frequency targets.",
      "mechanism": "DWT residuals, learn subband mixing, then IDWT a correction feature.",
      "bottleneck_ids": [
        "B01",
        "B03"
      ],
      "evidence": [
        "E02"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "rejected reconstruction branch",
          "insertion": "after Groups3/6"
        }
      ],
      "tensor_contract": "Three [B,C,H,W] -> subbands -> IDWT [B,C,H,W].",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "unknown",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.8,
          "max": 6.0
        },
        "flops_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "vram_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "latency_pct": {
          "min": 5.0,
          "max": 25.0
        }
      },
      "implementation_risks": [
        "boundary artifacts",
        "external dependency",
        "inverse-size bookkeeping"
      ],
      "training_risks": [
        "duplicates six verified SFB tails"
      ],
      "falsifying_experiment": "Compare descriptor-only DWT against DWT/IDWT reconstruction under matched cost.",
      "scores": {
        "quality": 3.1,
        "novelty": 2.5,
        "feasibility": 2.5,
        "compute": 2.2,
        "inference": 2.0
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Baseline duplication: feature reconstruction overlaps the six verified SFB tails and adds dependency/boundary risk.",
      "novelty_label": "known_combination"
    },
    {
      "id": "C07",
      "title": "Symmetric SWT/UWT Loss",
      "direction": "frequency",
      "hypothesis": "Stationary-wavelet supervision might sharpen directional texture.",
      "mechanism": "Add symlet UWT subband loss on SR and HR.",
      "bottleneck_ids": [
        "B06"
      ],
      "evidence": [
        "E04"
      ],
      "code_locations": [
        {
          "path": "basicsr/losses",
          "symbol": "new UWT loss",
          "insertion": "training objective"
        }
      ],
      "tensor_contract": "SR and HR [B,3,4H,4W] -> scalar loss.",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "up",
        "LPIPS": "down"
      },
      "cost_estimates": {
        "params_pct": 0.0,
        "flops_pct": 0.0,
        "vram_pct": {
          "min": 3.0,
          "max": 15.0
        },
        "latency_pct": 0.0
      },
      "implementation_risks": [
        "new dependency and device handling"
      ],
      "training_risks": [
        "changes frozen L1-only protocol"
      ],
      "falsifying_experiment": "A separate loss-only study after architecture confirmation.",
      "scores": {
        "quality": 3.4,
        "novelty": 2.0,
        "feasibility": 2.8,
        "compute": 4.5,
        "inference": 5.0
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Hard protocol failure: it changes the frozen L1-only objective and confounds the architecture comparison.",
      "novelty_label": "domain_adaptation"
    },
    {
      "id": "C08",
      "title": "Spatial HxW Cross-Group Gate",
      "direction": "new_module",
      "hypothesis": "Per-pixel depth weights might route local targets to the most useful residual.",
      "mechanism": "Generate [B,3,H,W] cross-group logits and spatially fuse depths.",
      "bottleneck_ids": [
        "B01",
        "B04"
      ],
      "evidence": [
        "E01",
        "E05"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "rejected spatial gate",
          "insertion": "after Groups3/6"
        }
      ],
      "tensor_contract": "Three [B,C,H,W] with [B,3,H,W] weights -> [B,C,H,W].",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "unknown",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.4,
          "max": 1.5
        },
        "flops_pct": {
          "min": 2.0,
          "max": 10.0
        },
        "vram_pct": {
          "min": 3.0,
          "max": 15.0
        },
        "latency_pct": {
          "min": 2.0,
          "max": 12.0
        }
      },
      "implementation_risks": [
        "full-resolution routing maps"
      ],
      "training_risks": [
        "reintroduces the spatial-routing family reported ineffective in Stage2"
      ],
      "falsifying_experiment": "Require reproducible Stage2 evidence before reopening spatial routing.",
      "scores": {
        "quality": 2.8,
        "novelty": 2.2,
        "feasibility": 3.4,
        "compute": 3.3,
        "inference": 3.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "Interaction-first rejection: it reintroduces high-resolution spatial routing immediately after the user reported that routing family ineffective.",
      "novelty_label": "known_combination"
    },
    {
      "id": "C09",
      "title": "One-Shot Six-Residual Global Gate",
      "direction": "architecture",
      "hypothesis": "One six-depth global gate might select all increments with one correction point.",
      "mechanism": "Retain R1-R6 and apply a six-way channel-group gate after Group6.",
      "bottleneck_ids": [
        "B01"
      ],
      "evidence": [
        "E01",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "after Group6"
        }
      ],
      "tensor_contract": "Six [B,HW,180] -> [B,HW,180].",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.35,
          "max": 0.55
        },
        "flops_pct": {
          "min": 0.5,
          "max": 3.0
        },
        "vram_pct": {
          "min": 1.0,
          "max": 6.0
        },
        "latency_pct": {
          "min": 0.8,
          "max": 4.0
        }
      },
      "implementation_risks": [
        "retains six maps"
      ],
      "training_risks": [
        "no early correction"
      ],
      "falsifying_experiment": "Compare with3+3 under matched gate width.",
      "scores": {
        "quality": 3.2,
        "novelty": 2.4,
        "feasibility": 4.0,
        "compute": 4.4,
        "inference": 4.2
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Mechanism mismatch: shallow fusion cannot influence the deeper 18 MEPAs and six maps must remain live until the end.",
      "novelty_label": "project_new"
    },
    {
      "id": "C10",
      "title": "Shared Aggregator Across Both Stages",
      "direction": "module_refinement",
      "hypothesis": "Sharing weights might halve parameters without losing selection quality.",
      "mechanism": "Reuse one CGAF instance after Group3 and Group6.",
      "bottleneck_ids": [
        "B02"
      ],
      "evidence": [
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.__init__",
          "insertion": "one shared module"
        }
      ],
      "tensor_contract": "Both boundaries use dim180 but different residual distributions.",
      "metric_hypotheses": {
        "PSNR": "flat-or-down",
        "SSIM": "flat-or-down",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.25,
          "max": 0.28
        },
        "flops_pct": {
          "min": 1.0,
          "max": 4.0
        },
        "vram_pct": {
          "min": 1.0,
          "max": 5.0
        },
        "latency_pct": {
          "min": 1.0,
          "max": 6.0
        }
      },
      "implementation_risks": [
        "checkpoint naming ambiguity"
      ],
      "training_risks": [
        "12-MEPA and18-MEPA stages need not share statistics"
      ],
      "falsifying_experiment": "Test only after independent C01 succeeds.",
      "scores": {
        "quality": 2.7,
        "novelty": 2.0,
        "feasibility": 4.5,
        "compute": 4.8,
        "inference": 4.4
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Unsupported simplification: equal channel size does not establish equal shallow/deep residual distributions.",
      "novelty_label": "project_new"
    },
    {
      "id": "C11",
      "title": "Directional-Frequency Reconstruction Head",
      "direction": "detail_texture",
      "hypothesis": "A separate frequency head might sharpen small targets.",
      "mechanism": "Split final feature into spatial/frequency branches before PixelShuffle.",
      "bottleneck_ids": [
        "B03",
        "B06"
      ],
      "evidence": [
        "E02"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward",
          "insertion": "replace reconstruction head"
        }
      ],
      "tensor_contract": "[B,180,H,W] -> branches -> [B,3,4H,4W].",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 2.0,
          "max": 12.0
        },
        "flops_pct": {
          "min": 5.0,
          "max": 25.0
        },
        "vram_pct": {
          "min": 3.0,
          "max": 18.0
        },
        "latency_pct": {
          "min": 5.0,
          "max": 25.0
        }
      },
      "implementation_risks": [
        "checkpoint and output initialization changes"
      ],
      "training_risks": [
        "confounds head and aggregation"
      ],
      "falsifying_experiment": "Only a separate factorial study after C01.",
      "scores": {
        "quality": 3.3,
        "novelty": 2.5,
        "feasibility": 2.8,
        "compute": 2.2,
        "inference": 2.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "Integration failure for this phase: it modifies the frozen PixelShuffle head and prevents attribution to CGAF.",
      "novelty_label": "known_combination"
    },
    {
      "id": "C12",
      "title": "Per-MEPA Directional DWT Attention",
      "direction": "frequency",
      "hypothesis": "DWT attention inside all MEPAs might enhance local detail.",
      "mechanism": "Insert Haar descriptors or subband gates in30 MEPAs.",
      "bottleneck_ids": [
        "B03"
      ],
      "evidence": [
        "E02",
        "E04"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "MEPAOnlyBlock",
          "insertion": "inside every block"
        }
      ],
      "tensor_contract": "[B,HW,180] -> [B,HW,180] per block.",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "unknown",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.0,
          "max": 15.0
        },
        "flops_pct": {
          "min": 10.0,
          "max": 40.0
        },
        "vram_pct": {
          "min": 10.0,
          "max": 35.0
        },
        "latency_pct": {
          "min": 10.0,
          "max": 45.0
        }
      },
      "implementation_risks": [
        "touches all blocks"
      ],
      "training_risks": [
        "duplicates six verified SFB tails"
      ],
      "falsifying_experiment": "One-block prototype versus descriptor-only C01.",
      "scores": {
        "quality": 2.7,
        "novelty": 2.0,
        "feasibility": 2.0,
        "compute": 1.5,
        "inference": 1.4
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "Baseline duplication and efficiency failure: repeated frequency attention ignores the missing cross-group path and overlaps SFB.",
      "novelty_label": "known_combination"
    }
  ]
}
```

## 淘汰记录

# SFB-only第三阶段候选淘汰记录

- `C02`：只保留为channel消融，独立正式候选缺少方向性机制。
- `C03`：只保留为uniform机制对照，不是自适应创新。
- `C04`：完整输出重复identity成分，且不能早期回注。
- `C05`：6C全分辨率拼接成本过高，并失去Group3校正点。
- `C06`：DWT/IDWT重建与六个已验证SFB重复。
- `C07`：改变冻结的L1-only协议。
- `C08`：重新引入用户报告无效的高分辨率空间路由家族。
- `C09`：末端一次聚合不能影响后三个更深group。
- `C10`：浅/深阶段残差分布相同的共享假设没有证据。
- `C11`：修改冻结的PixelShuffle重建头，无法归因CGAF。
- `C12`：在30个MEPA重复DWT attention，重复SFB且开销高。

`C01`是唯一正式survivor。`uniform`与`channel`作为C01内部消融实现，不构成被淘汰候选的复活。

## 幸存方案排名

```json
{
  "schema_version": "1.0",
  "run_id": "20260729T163052Z-634761a5",
  "created_at": "2026-07-29T16:48:37Z",
  "source_fingerprints": {
    "repository": "git:9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5:worktree:cbbdd270a15fe296",
    "baseline_config": "sha256:0b429d3119cf13080185dfa277c158f2d35768dbd1046ab9acd20a489d156ef8",
    "paper": "sha256:6ded849b6a056507726a4e3715a986cfefcc24ca8ca9cbec1a2083f5c32a4629"
  },
  "input_artifacts": [
    "candidate-ledger.json"
  ],
  "output_artifacts": [
    "ranked-survivors.json"
  ],
  "status": "screening-complete",
  "warnings": [
    "质量方向均为待验证假设。",
    "Spatial-MoE负面结果为用户报告，缺少仓库内日志，仅用于排除相似空间路由方案。",
    "uniform和channel保留为C01消融接口，不作为独立正式创新。"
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
      "id": "C01",
      "title": "SFB-only 3+3 Directional-Frequency CGAF",
      "direction": "architecture",
      "hypothesis": "在Group 3和6后对三个residual increment进行方向频率条件化深度竞争，可能减少浅中层边缘与小目标信息在串行传播中的衰减。",
      "mechanism": "记录Ri=Xi-X(i-1)，以固定Haar方向能量生成六个channel-group的三深度Softmax，再通过小gamma残差校正回注。",
      "bottleneck_ids": [
        "B01",
        "B02",
        "B03",
        "B05"
      ],
      "evidence": [
        "E01",
        "E02",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "DirectionalFrequencyCrossGroupAggregation",
          "insertion": "new module"
        },
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "after groups[2] and groups[5]"
        }
      ],
      "tensor_contract": "stage output and three residuals [B,HW,180] -> [B,HW,180]; final x4 output remains [B,3,4H,4W].",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown-to-down",
        "small_object": "up"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.52,
          "max": 0.55
        },
        "flops_pct": {
          "min": 1.0,
          "max": 4.0
        },
        "vram_pct": {
          "min": 1.0,
          "max": 5.0
        },
        "latency_pct": {
          "min": 1.0,
          "max": 6.0
        }
      },
      "implementation_risks": [
        "odd spatial sizes",
        "AMP energy overflow",
        "checkpoint compatibility"
      ],
      "training_risks": [
        "gate collapse",
        "DWT statistics may duplicate SFB information"
      ],
      "falsifying_experiment": "Under matched AID x4 training, uniform must first beat SFB-only and DWT must then beat uniform on PSNR or SSIM without unacceptable LPIPS or efficiency regression.",
      "scores": {
        "quality": 4.5,
        "novelty": 3.8,
        "feasibility": 4.6,
        "compute": 4.7,
        "inference": 4.4
      },
      "confidence": "high",
      "status": "active",
      "kill_reason": "",
      "novelty_label": "known_combination",
      "base_score": 87.9,
      "confidence_factor": 1.0,
      "final_score": 87.9,
      "budget_warnings": []
    },
    {
      "id": "C02",
      "title": "3+3 Channel-Statistic CGAF",
      "direction": "new_module",
      "hypothesis": "全局channel统计可能以低成本选择互补group residual。",
      "mechanism": "使用mean/std/abs-mean/RMS/max-abs描述生成三深度channel-group权重。",
      "bottleneck_ids": [
        "B01",
        "B02"
      ],
      "evidence": [
        "E01",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "gate_type='channel'",
          "insertion": "C01 ablation"
        }
      ],
      "tensor_contract": "Same token and x4 contracts as C01.",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.5,
          "max": 0.55
        },
        "flops_pct": {
          "min": 0.9,
          "max": 3.8
        },
        "vram_pct": {
          "min": 0.8,
          "max": 4.5
        },
        "latency_pct": {
          "min": 0.8,
          "max": 5.5
        }
      },
      "implementation_risks": [
        "global statistics omit directional detail"
      ],
      "training_risks": [
        "single-depth collapse"
      ],
      "falsifying_experiment": "Reject adaptive channel routing if it does not beat uniform under matched training.",
      "scores": {
        "quality": 3.7,
        "novelty": 2.2,
        "feasibility": 4.8,
        "compute": 4.8,
        "inference": 4.6
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "As a standalone formal innovation it lacks the directional small-object mechanism; retain only as C01 ablation.",
      "novelty_label": "project_new",
      "base_score": 76.4,
      "confidence_factor": 1.0,
      "final_score": 76.4,
      "budget_warnings": []
    },
    {
      "id": "C03",
      "title": "3+3 Uniform Residual Aggregation",
      "direction": "module_refinement",
      "hypothesis": "固定平均可能在不学习路由的情况下复用跨组信息。",
      "mechanism": "三个residual固定权重1/3，投影后通过gamma注入。",
      "bottleneck_ids": [
        "B01",
        "B02"
      ],
      "evidence": [
        "E01",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "gate_type='uniform'",
          "insertion": "C01 mechanism control"
        }
      ],
      "tensor_contract": "Same token and x4 contracts as C01.",
      "metric_hypotheses": {
        "PSNR": "up-or-flat",
        "SSIM": "up-or-flat",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.43,
          "max": 0.46
        },
        "flops_pct": {
          "min": 0.8,
          "max": 3.5
        },
        "vram_pct": {
          "min": 0.7,
          "max": 4.0
        },
        "latency_pct": {
          "min": 0.7,
          "max": 5.0
        }
      },
      "implementation_risks": [
        "redundant residual amplification"
      ],
      "training_risks": [
        "no content adaptation"
      ],
      "falsifying_experiment": "If uniform does not beat SFB-only, stop the CGAF family before interpreting DWT.",
      "scores": {
        "quality": 3.1,
        "novelty": 1.5,
        "feasibility": 5.0,
        "compute": 4.9,
        "inference": 4.8
      },
      "confidence": "high",
      "status": "killed",
      "kill_reason": "It is a required mechanism control, not an adaptive formal innovation.",
      "novelty_label": "project_new",
      "base_score": 70.1,
      "confidence_factor": 1.0,
      "final_score": 70.1,
      "budget_warnings": []
    },
    {
      "id": "C09",
      "title": "One-Shot Six-Residual Global Gate",
      "direction": "architecture",
      "hypothesis": "One six-depth global gate might select all increments with one correction point.",
      "mechanism": "Retain R1-R6 and apply a six-way channel-group gate after Group6.",
      "bottleneck_ids": [
        "B01"
      ],
      "evidence": [
        "E01",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "after Group6"
        }
      ],
      "tensor_contract": "Six [B,HW,180] -> [B,HW,180].",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.35,
          "max": 0.55
        },
        "flops_pct": {
          "min": 0.5,
          "max": 3.0
        },
        "vram_pct": {
          "min": 1.0,
          "max": 6.0
        },
        "latency_pct": {
          "min": 0.8,
          "max": 4.0
        }
      },
      "implementation_risks": [
        "retains six maps"
      ],
      "training_risks": [
        "no early correction"
      ],
      "falsifying_experiment": "Compare with3+3 under matched gate width.",
      "scores": {
        "quality": 3.2,
        "novelty": 2.4,
        "feasibility": 4.0,
        "compute": 4.4,
        "inference": 4.2
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Mechanism mismatch: shallow fusion cannot influence the deeper 18 MEPAs and six maps must remain live until the end.",
      "novelty_label": "project_new",
      "base_score": 68.8,
      "confidence_factor": 0.85,
      "final_score": 58.48,
      "budget_warnings": []
    },
    {
      "id": "C04",
      "title": "Late Group-2/4/6 Full-Output Fusion",
      "direction": "architecture",
      "hypothesis": "One late fusion of evenly spaced full outputs may expose multi-depth features cheaply. ",
      "mechanism": "Collect X2/X4/X6 and fuse once before final norm.",
      "bottleneck_ids": [
        "B01"
      ],
      "evidence": [
        "E01"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "before self.norm"
        }
      ],
      "tensor_contract": "Three [B,HW,180] full outputs -> [B,HW,180].",
      "metric_hypotheses": {
        "PSNR": "up-or-flat",
        "SSIM": "up-or-flat",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.25,
          "max": 0.4
        },
        "flops_pct": {
          "min": 0.4,
          "max": 2.0
        },
        "vram_pct": {
          "min": 0.5,
          "max": 3.0
        },
        "latency_pct": {
          "min": 0.5,
          "max": 3.0
        }
      },
      "implementation_risks": [
        "full outputs repeat identity content"
      ],
      "training_risks": [
        "late-only correction"
      ],
      "falsifying_experiment": "Compare to residual-increment C01 with matched width.",
      "scores": {
        "quality": 2.9,
        "novelty": 2.0,
        "feasibility": 4.5,
        "compute": 4.8,
        "inference": 4.7
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Mechanism mismatch: full outputs repeatedly include identity content and do not let early aggregation affect Groups 4-6.",
      "novelty_label": "project_new",
      "base_score": 68.5,
      "confidence_factor": 0.85,
      "final_score": 58.225,
      "budget_warnings": []
    },
    {
      "id": "C07",
      "title": "Symmetric SWT/UWT Loss",
      "direction": "frequency",
      "hypothesis": "Stationary-wavelet supervision might sharpen directional texture.",
      "mechanism": "Add symlet UWT subband loss on SR and HR.",
      "bottleneck_ids": [
        "B06"
      ],
      "evidence": [
        "E04"
      ],
      "code_locations": [
        {
          "path": "basicsr/losses",
          "symbol": "new UWT loss",
          "insertion": "training objective"
        }
      ],
      "tensor_contract": "SR and HR [B,3,4H,4W] -> scalar loss.",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "up",
        "LPIPS": "down"
      },
      "cost_estimates": {
        "params_pct": 0.0,
        "flops_pct": 0.0,
        "vram_pct": {
          "min": 3.0,
          "max": 15.0
        },
        "latency_pct": 0.0
      },
      "implementation_risks": [
        "new dependency and device handling"
      ],
      "training_risks": [
        "changes frozen L1-only protocol"
      ],
      "falsifying_experiment": "A separate loss-only study after architecture confirmation.",
      "scores": {
        "quality": 3.4,
        "novelty": 2.0,
        "feasibility": 2.8,
        "compute": 4.5,
        "inference": 5.0
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Hard protocol failure: it changes the frozen L1-only objective and confounds the architecture comparison.",
      "novelty_label": "domain_adaptation",
      "base_score": 67.1,
      "confidence_factor": 0.85,
      "final_score": 57.035,
      "budget_warnings": []
    },
    {
      "id": "C10",
      "title": "Shared Aggregator Across Both Stages",
      "direction": "module_refinement",
      "hypothesis": "Sharing weights might halve parameters without losing selection quality.",
      "mechanism": "Reuse one CGAF instance after Group3 and Group6.",
      "bottleneck_ids": [
        "B02"
      ],
      "evidence": [
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.__init__",
          "insertion": "one shared module"
        }
      ],
      "tensor_contract": "Both boundaries use dim180 but different residual distributions.",
      "metric_hypotheses": {
        "PSNR": "flat-or-down",
        "SSIM": "flat-or-down",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.25,
          "max": 0.28
        },
        "flops_pct": {
          "min": 1.0,
          "max": 4.0
        },
        "vram_pct": {
          "min": 1.0,
          "max": 5.0
        },
        "latency_pct": {
          "min": 1.0,
          "max": 6.0
        }
      },
      "implementation_risks": [
        "checkpoint naming ambiguity"
      ],
      "training_risks": [
        "12-MEPA and18-MEPA stages need not share statistics"
      ],
      "falsifying_experiment": "Test only after independent C01 succeeds.",
      "scores": {
        "quality": 2.7,
        "novelty": 2.0,
        "feasibility": 4.5,
        "compute": 4.8,
        "inference": 4.4
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Unsupported simplification: equal channel size does not establish equal shallow/deep residual distributions.",
      "novelty_label": "project_new",
      "base_score": 66.3,
      "confidence_factor": 0.85,
      "final_score": 56.355,
      "budget_warnings": []
    },
    {
      "id": "C05",
      "title": "Six-Residual Concatenation RFA",
      "direction": "detail_texture",
      "hypothesis": "Concatenating all six increments may expose shallow and deep details to one fusion layer.",
      "mechanism": "Concatenate R1-R6 to6C and compress near the trunk end.",
      "bottleneck_ids": [
        "B01"
      ],
      "evidence": [
        "E01"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "after Group6"
        }
      ],
      "tensor_contract": "Six [B,HW,180] -> [B,HW,1080] -> [B,HW,180].",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.2,
          "max": 8.0
        },
        "flops_pct": {
          "min": 3.0,
          "max": 18.0
        },
        "vram_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "latency_pct": {
          "min": 3.0,
          "max": 18.0
        }
      },
      "implementation_risks": [
        "large full-resolution activation"
      ],
      "training_risks": [
        "texture overfit"
      ],
      "falsifying_experiment": "Profile against weighted-sum C01 and reject if quality does not justify activation cost.",
      "scores": {
        "quality": 3.5,
        "novelty": 2.4,
        "feasibility": 3.4,
        "compute": 2.5,
        "inference": 2.6
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Constraint-first rejection: 6C activation is avoidable and loses the Group3 early correction point.",
      "novelty_label": "known_combination",
      "base_score": 60.5,
      "confidence_factor": 0.85,
      "final_score": 51.425,
      "budget_warnings": [
        "flops_pct upper-bound overhead 18.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 18.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 20.00% exceeds advisory budget 15.00%"
      ]
    },
    {
      "id": "C06",
      "title": "DWT/IDWT Cross-Group Reconstruction",
      "direction": "frequency",
      "hypothesis": "Explicit subband reconstruction might restore high-frequency targets.",
      "mechanism": "DWT residuals, learn subband mixing, then IDWT a correction feature.",
      "bottleneck_ids": [
        "B01",
        "B03"
      ],
      "evidence": [
        "E02"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "rejected reconstruction branch",
          "insertion": "after Groups3/6"
        }
      ],
      "tensor_contract": "Three [B,C,H,W] -> subbands -> IDWT [B,C,H,W].",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "unknown",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.8,
          "max": 6.0
        },
        "flops_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "vram_pct": {
          "min": 5.0,
          "max": 20.0
        },
        "latency_pct": {
          "min": 5.0,
          "max": 25.0
        }
      },
      "implementation_risks": [
        "boundary artifacts",
        "external dependency",
        "inverse-size bookkeeping"
      ],
      "training_risks": [
        "duplicates six verified SFB tails"
      ],
      "falsifying_experiment": "Compare descriptor-only DWT against DWT/IDWT reconstruction under matched cost.",
      "scores": {
        "quality": 3.1,
        "novelty": 2.5,
        "feasibility": 2.5,
        "compute": 2.2,
        "inference": 2.0
      },
      "confidence": "medium",
      "status": "killed",
      "kill_reason": "Baseline duplication: feature reconstruction overlaps the six verified SFB tails and adds dependency/boundary risk.",
      "novelty_label": "known_combination",
      "base_score": 52.9,
      "confidence_factor": 0.85,
      "final_score": 44.965,
      "budget_warnings": [
        "flops_pct upper-bound overhead 20.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 25.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 20.00% exceeds advisory budget 15.00%"
      ]
    },
    {
      "id": "C08",
      "title": "Spatial HxW Cross-Group Gate",
      "direction": "new_module",
      "hypothesis": "Per-pixel depth weights might route local targets to the most useful residual.",
      "mechanism": "Generate [B,3,H,W] cross-group logits and spatially fuse depths.",
      "bottleneck_ids": [
        "B01",
        "B04"
      ],
      "evidence": [
        "E01",
        "E05"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "rejected spatial gate",
          "insertion": "after Groups3/6"
        }
      ],
      "tensor_contract": "Three [B,C,H,W] with [B,3,H,W] weights -> [B,C,H,W].",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "unknown",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.4,
          "max": 1.5
        },
        "flops_pct": {
          "min": 2.0,
          "max": 10.0
        },
        "vram_pct": {
          "min": 3.0,
          "max": 15.0
        },
        "latency_pct": {
          "min": 2.0,
          "max": 12.0
        }
      },
      "implementation_risks": [
        "full-resolution routing maps"
      ],
      "training_risks": [
        "reintroduces the spatial-routing family reported ineffective in Stage2"
      ],
      "falsifying_experiment": "Require reproducible Stage2 evidence before reopening spatial routing.",
      "scores": {
        "quality": 2.8,
        "novelty": 2.2,
        "feasibility": 3.4,
        "compute": 3.3,
        "inference": 3.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "Interaction-first rejection: it reintroduces high-resolution spatial routing immediately after the user reported that routing family ineffective.",
      "novelty_label": "known_combination",
      "base_score": 57.3,
      "confidence_factor": 0.7,
      "final_score": 40.11,
      "budget_warnings": []
    },
    {
      "id": "C11",
      "title": "Directional-Frequency Reconstruction Head",
      "direction": "detail_texture",
      "hypothesis": "A separate frequency head might sharpen small targets.",
      "mechanism": "Split final feature into spatial/frequency branches before PixelShuffle.",
      "bottleneck_ids": [
        "B03",
        "B06"
      ],
      "evidence": [
        "E02"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward",
          "insertion": "replace reconstruction head"
        }
      ],
      "tensor_contract": "[B,180,H,W] -> branches -> [B,3,4H,4W].",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "up",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 2.0,
          "max": 12.0
        },
        "flops_pct": {
          "min": 5.0,
          "max": 25.0
        },
        "vram_pct": {
          "min": 3.0,
          "max": 18.0
        },
        "latency_pct": {
          "min": 5.0,
          "max": 25.0
        }
      },
      "implementation_risks": [
        "checkpoint and output initialization changes"
      ],
      "training_risks": [
        "confounds head and aggregation"
      ],
      "falsifying_experiment": "Only a separate factorial study after C01.",
      "scores": {
        "quality": 3.3,
        "novelty": 2.5,
        "feasibility": 2.8,
        "compute": 2.2,
        "inference": 2.0
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "Integration failure for this phase: it modifies the frozen PixelShuffle head and prevents attribution to CGAF.",
      "novelty_label": "known_combination",
      "base_score": 55.4,
      "confidence_factor": 0.7,
      "final_score": 38.78,
      "budget_warnings": [
        "flops_pct upper-bound overhead 25.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 25.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 18.00% exceeds advisory budget 15.00%"
      ]
    },
    {
      "id": "C12",
      "title": "Per-MEPA Directional DWT Attention",
      "direction": "frequency",
      "hypothesis": "DWT attention inside all MEPAs might enhance local detail.",
      "mechanism": "Insert Haar descriptors or subband gates in30 MEPAs.",
      "bottleneck_ids": [
        "B03"
      ],
      "evidence": [
        "E02",
        "E04"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "MEPAOnlyBlock",
          "insertion": "inside every block"
        }
      ],
      "tensor_contract": "[B,HW,180] -> [B,HW,180] per block.",
      "metric_hypotheses": {
        "PSNR": "unknown",
        "SSIM": "unknown",
        "LPIPS": "unknown"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 1.0,
          "max": 15.0
        },
        "flops_pct": {
          "min": 10.0,
          "max": 40.0
        },
        "vram_pct": {
          "min": 10.0,
          "max": 35.0
        },
        "latency_pct": {
          "min": 10.0,
          "max": 45.0
        }
      },
      "implementation_risks": [
        "touches all blocks"
      ],
      "training_risks": [
        "duplicates six verified SFB tails"
      ],
      "falsifying_experiment": "One-block prototype versus descriptor-only C01.",
      "scores": {
        "quality": 2.7,
        "novelty": 2.0,
        "feasibility": 2.0,
        "compute": 1.5,
        "inference": 1.4
      },
      "confidence": "low",
      "status": "killed",
      "kill_reason": "Baseline duplication and efficiency failure: repeated frequency attention ignores the missing cross-group path and overlaps SFB.",
      "novelty_label": "known_combination",
      "base_score": 42.9,
      "confidence_factor": 0.7,
      "final_score": 30.03,
      "budget_warnings": [
        "flops_pct upper-bound overhead 40.00% exceeds advisory budget 15.00%",
        "latency_pct upper-bound overhead 45.00% exceeds advisory budget 15.00%",
        "vram_pct upper-bound overhead 35.00% exceeds advisory budget 15.00%"
      ]
    }
  ],
  "survivors": [
    {
      "id": "C01",
      "title": "SFB-only 3+3 Directional-Frequency CGAF",
      "direction": "architecture",
      "hypothesis": "在Group 3和6后对三个residual increment进行方向频率条件化深度竞争，可能减少浅中层边缘与小目标信息在串行传播中的衰减。",
      "mechanism": "记录Ri=Xi-X(i-1)，以固定Haar方向能量生成六个channel-group的三深度Softmax，再通过小gamma残差校正回注。",
      "bottleneck_ids": [
        "B01",
        "B02",
        "B03",
        "B05"
      ],
      "evidence": [
        "E01",
        "E02",
        "E03"
      ],
      "code_locations": [
        {
          "path": "basicsr/archs/cross_group_aggregation.py",
          "symbol": "DirectionalFrequencyCrossGroupAggregation",
          "insertion": "new module"
        },
        {
          "path": "basicsr/archs/efmsr_arch.py",
          "symbol": "EFMSR.forward_features",
          "insertion": "after groups[2] and groups[5]"
        }
      ],
      "tensor_contract": "stage output and three residuals [B,HW,180] -> [B,HW,180]; final x4 output remains [B,3,4H,4W].",
      "metric_hypotheses": {
        "PSNR": "up",
        "SSIM": "up",
        "LPIPS": "unknown-to-down",
        "small_object": "up"
      },
      "cost_estimates": {
        "params_pct": {
          "min": 0.52,
          "max": 0.55
        },
        "flops_pct": {
          "min": 1.0,
          "max": 4.0
        },
        "vram_pct": {
          "min": 1.0,
          "max": 5.0
        },
        "latency_pct": {
          "min": 1.0,
          "max": 6.0
        }
      },
      "implementation_risks": [
        "odd spatial sizes",
        "AMP energy overflow",
        "checkpoint compatibility"
      ],
      "training_risks": [
        "gate collapse",
        "DWT statistics may duplicate SFB information"
      ],
      "falsifying_experiment": "Under matched AID x4 training, uniform must first beat SFB-only and DWT must then beat uniform on PSNR or SSIM without unacceptable LPIPS or efficiency regression.",
      "scores": {
        "quality": 4.5,
        "novelty": 3.8,
        "feasibility": 4.6,
        "compute": 4.7,
        "inference": 4.4
      },
      "confidence": "high",
      "status": "active",
      "kill_reason": "",
      "novelty_label": "known_combination",
      "base_score": 87.9,
      "confidence_factor": 1.0,
      "final_score": 87.9,
      "budget_warnings": []
    }
  ],
  "preferred_experiment_id": "C01"
}
```

## 实施计划

# SFB-only DF-CGAF实施计划

## 计划头

- 目标：在提交 `9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5` 上实现 `C01 SFB-only 3+3 Directional-Frequency CGAF`。
- Survivor评分：`87.9`。
- 基线配置：`options/train/train_EFMSRv2_SFB_AID_x4.yml`，SHA256 `0b429d3119cf13080185dfa277c158f2d35768dbd1046ab9acd20a489d156ef8`。
- 技术栈：Python、PyTorch、BasicSR、pytest、YAML；不增加wavelet依赖。
- 全局不变量：30 MEPA、6 SFB、无Spatial-MoE、AID x4、L1-only、420k、EMA 0.999、输出 `[B,3,4H,4W]`。

## Task 1：固定Haar描述器

- 创建 `basicsr/archs/cross_group_aggregation.py` 中的 `FixedHaarDirectionalEnergy(eps=1e-6)`。
- 创建 `tests/test_efmsrv2_cross_group_aggregation.py`，先覆盖偶数/奇数/1×1 shape、常量高频、水平/垂直方向、float32有限性。
- 失败命令：`python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k haar -v`，期望因模块不存在失败。
- 实现合同：`forward([B,C,H,W]) -> [B,5,C]`；仅描述器内部replicate padding；Haar能量在float32计算。
- 通过命令：相同pytest命令，所有Haar测试通过。
- 回退范围：仅上述新模块文件和测试文件。

## Task 2：三种Gate与聚合器

- 在新模块文件实现 `DirectionalFrequencyCrossGroupAggregation`、`routing_weights()`和 `forward()`。
- `uniform`返回严格1/3；`channel`使用五类channel统计；`dwt`使用五类Haar统计；channel/dwt共享 `C→C/8`描述投影、LayerNorm和MLP宽度。
- Gate head零初始化，`gamma=1e-3`，输出投影为 `1×1 C→C`。
- 先写失败测试覆盖权重shape/sum、无效参数、错误residual数量、CPU梯度和CUDA AMP。
- 失败命令：`python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k 'gate or aggregation' -v`。
- 通过命令：同一命令全部通过；无CUDA时AMP测试必须显示skipped。
- 参数阈值：正式dim180的两个DWT聚合器参数增量必须为78,726。

## Task 3：EFMSR 3+3集成

- 修改 `basicsr/archs/efmsr_arch.py` 的导入、`EFMSR.__init__()`和 `forward_features()`。
- 新配置键：`cross_group_aggregation='none'`、`cross_group_gate_type='dwt'`、`cross_group_reduction=8`、`cross_group_gate_groups=6`。
- `none`不注册聚合器；`df_cgaf`严格要求 `all_mepa=True`和6个group，并创建两个不共享参数的聚合器。
- group循环记录 `Ri=x_after-x_before`；在索引2和5后分别校正。Group4的 `x_before`必须是校正后的Y3。
- 失败测试覆盖默认兼容性、两个聚合器、30 MEPA、6 SFB、x4输出、Group4输入hook、旧checkpoint `strict=False` key集合。
- 失败命令：`python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k 'efmsr or topology or checkpoint' -v`。
- 通过命令：该命令全部通过，并执行 `python -m pytest tests/test_efmsrv2_sfb.py tests/test_efmsrv2_cross_group_aggregation.py -v` 防止SFB回归。

## Task 4：训练与测试配置

- 基于SFB-only配置创建uniform/channel/dwt各一份train和test YAML。
- 只改变实验名、checkpoint路径和四个CGAF字段；不得出现 `spatial_moe_groups`。
- 训练配置保持seed10、batch6、GT192、L1-only、420k、EMA0.999。
- 配置测试将每份YAML标准化回SFB-only后做深度字典相等比较。
- 失败命令：`python -m pytest tests/test_efmsrv2_cross_group_aggregation.py -k config -v`。
- 通过命令：相同命令全部通过。

## Task 5：结构与复杂度验证

- 运行完整CPU测试：`python -m pytest tests/test_efmsrv2_sfb.py tests/test_efmsrv2_cross_group_aggregation.py -v`。
- 在服务器环境运行CUDA AMP测试和正式模型实例化。
- 固定batch1、LR48×48、float32和相同GPU，记录Params、FLOPs、peak VRAM、throughput、median latency与p95 latency。
- DWT参数增量必须为78,726且低于1%；任何资源增量超过15%均记录警告并阻止直接宣布正式候选。
- 用 `rg -n "SpatialMoERouter|spatial_moe_groups" basicsr options tests`；新版本运行代码、配置和测试必须无匹配。

## Task 6：版本文档与服务器交接

- 先提交代码、测试和配置的稳定实现提交。
- 更新根目录 `README.md` 的受管版本块，写明SFB-only基线、3+3数据流、三种Gate、正式DWT配置、验证结果和未测质量结论。
- 运行 `validate_version_readme.py`，通过后单独提交README并再次验证。
- 运行 `create_server_handoff.py`，生成必须上传、建议上传、本地专用、服务器需删除、依赖变化、训练命令、当前HEAD和未提交文件清单。
- 默认只生成清单，不执行上传或服务器删除。

## 实验顺序

结构测试通过后按 `SFB baseline -> uniform -> channel -> dwt` 从iter0匹配训练。第一轮保持seed10以复现既有协议；若进入论文结论，再使用42、43、44三个确认性seed。所有质量变化在日志生成前均为假设。

## 实验矩阵

```yaml
schema_version: "1.0"
run_id: "20260729T163052Z-634761a5"
baseline_commit: "9c1fa616bf2b33d50f3426e17f3e90865f2aa7f5"
fixed_protocol:
  scale: 4
  dataset: AID
  gt_crop: 192
  lr_crop: 48
  loss: L1Loss
  total_iter: 420000
  ema_decay: 0.999
  batch_per_gpu: 6
  crop_border: 4
  test_y_channel: true
  checkpoint_key: params_ema
experiments:
  - id: structural_none
    factor: cross_group_aggregation=none
    seed: 10
    purpose: checkpoint and forward compatibility with SFB-only
    stop: any state-dict key mismatch or output mismatch
  - id: formal_sfb_baseline
    config: options/train/train_EFMSRv2_SFB_AID_x4.yml
    factor: no CGAF
    seed: 10
    purpose: matched baseline from iter0
  - id: cgaf_uniform
    config: options/train/train_EFMSRv2_SFB_DFCGAF_Uniform_AID_x4.yml
    factor: uniform gate
    seed: 10
    go: mean validation PSNR or SSIM exceeds matched SFB baseline without non-finite training
    stop: no baseline advantage at final matched checkpoint
  - id: cgaf_channel
    config: options/train/train_EFMSRv2_SFB_DFCGAF_Channel_AID_x4.yml
    factor: channel gate
    seed: 10
    go: exceeds uniform on PSNR or SSIM with resource overhead within advisory budget
    stop: does not exceed uniform
  - id: cgaf_dwt
    config: options/train/train_EFMSRv2_SFB_DFCGAF_DWT_AID_x4.yml
    factor: dwt gate
    seed: 10
    go: exceeds uniform on PSNR or SSIM and LPIPS relative regression is at most 1 percent
    stop: does not exceed uniform or violates numerical/resource limits
confirmatory:
  enabled_after_seed10_go: true
  seeds: [42, 43, 44]
  variants: [formal_sfb_baseline, cgaf_uniform, cgaf_dwt]
  controls: all fixed_protocol fields and identical hardware
metrics: [PSNR, SSIM, LPIPS, Params, FLOPs, peak_VRAM, throughput, median_latency, p95_latency]
```

## 验收标准

# SFB-only DF-CGAF验收标准

## 结构验收

- 默认 `cross_group_aggregation="none"` 与第一阶段SFB-only具有相同state dict keys和数值输出。
- `df_cgaf`严格创建两个独立聚合器，校正点为Group3和Group6。
- Group4输入是校正后的Y3。
- 正式模型保持30 MEPA、6 SFB，且运行代码、配置和测试不含Spatial-MoE路径。
- 输出shape保持 `[B,3,4H,4W]`。

## 数值与梯度验收

- Haar描述在偶数、奇数和1×1输入上有限；常量输入高频接近零。
- 三种Gate权重非负，沿depth维和为1；uniform严格为1/3。
- channel/dwt初始权重为1/3，两个gamma初始值为1e-3。
- CPU float32输出和梯度有限；CUDA可用时float16 autocast输出和梯度有限。
- 非法shape和配置抛出可定位的ValueError。

## 复杂度验收

- 两个DWT聚合器参数增量为78,726，低于SFB-only参数量的1%。
- Params、FLOPs、VRAM和latency使用同一设备、dtype、batch与LR48×48输入测量。
- 任一资源相对增量超过15%时必须标记预算警告，不能直接宣布正式候选。

## 实验验收

- uniform若不优于SFB-only，则停止channel/dwt的正式升级解释。
- dwt必须在PSNR或SSIM上超过uniform，且平均LPIPS相对退化不超过1%。
- 论文级结论要求seed42、43、44的匹配训练；seed10单次结果只作为阶段决策证据。
- 小目标恢复若没有固定标注或分区脚本，不得由主观图像替代定量结论。

## 版本验收

- 代码、测试、配置形成稳定实现提交。
- 根README受管块通过两次验证并单独提交。
- 服务器交接报告状态为READY，除 `.codex-isolation.json` 外无未提交文件。
- 交接默认只提供清单，不自动上传或删除服务器文件。
