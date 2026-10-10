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
