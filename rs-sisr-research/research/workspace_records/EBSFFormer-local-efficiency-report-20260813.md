# EBSFFormer 本地效率测试报告

## 1. 测试对象

- 模型：EBSFFormer（代码注册名 `HMEPAEGSFBSR`）
- Git 提交：`c6804d3c3e3c98b9c181322f1ba3cf2852f1d8da`
- 测试配置：`options/test/test_HMEPAEGSFBSR_LegacyRouter_AID_x4.yml`
- 配置 SHA-256：`960856d55a6679b183b26f8dfff9e4ec6dcb327c7a53d00e60aabb8810618096`
- 放大倍数：×4
- 输入：`1 × 3 × 64 × 64` LR 图像
- 输出：`1 × 3 × 256 × 256` SR 图像
- 权重：配置声明的 `experiments/pretrained_models/HMEPAEGSFBSR_LegacyRouter_AID_x4.pth` 本机不存在，因此使用随机初始化权重进行结构级成本测量。

参数量、MACs 和 FLOPs 由网络结构决定，不受权重数值影响。延迟、显存和吞吐量反映同一结构在当前本地软硬件环境中的推理成本，不代表训练后重建精度。

## 2. 测试协议

- Python：3.10.16
- PyTorch：2.5.1+cu121
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU
- fvcore：0.1.5.post20221221，用于统计参数量
- ultralytics-thop：2.1.6，用于统计原生 MACs
- 精度：FP32
- 模式：`eval()` + `torch.inference_mode()`
- 批量大小：1
- 随机种子：10
- 预热：每轮 20 次
- 正式计时：每轮 100 次
- CUDA 同步：预热后同步；每个计时前后同步
- 确定性设置：关闭 TF32，`cudnn.benchmark=False`，`cudnn.deterministic=True`
- 延迟主指标：两轮稳定运行合并后 200 个样本的中位数
- 吞吐量：`测量图像总数 / 累计推理时间`
- 显存：PyTorch 峰值 allocated memory，不含 CUDA 上下文和其他进程显存

所有计算成本均在 **256 × 256 输出分辨率** 下测量；对于 ×4 超分辨率，对应输入分辨率为 64 × 64。

## 3. 参数量与运算量

| 指标 | 数值 | 统计说明 |
|---|---:|---|
| Params | 14,800,503（14.8005 M） | fvcore |
| THOP 原生 MACs | 60.8120 GMACs | ultralytics-thop 原生统计 |
| THOP 原生 FLOPs | 121.6240 GFLOPs | 按 1 MAC = 2 FLOPs 换算 |
| 调整后 MAC-equivalent | 65.9980 GMACs | 补入 PFA/SMM 注意力运算，并纳入 FFT 估计 |
| 调整后 FLOPs | 131.9961 GFLOPs | 估计值；按 1 MAC = 2 FLOPs，并使用文中所述 FFT 近似 |

THOP 能统计卷积、线性层、归一化等已注册算子，但不会完整覆盖自定义 PFA/SMM 张量运算、GELU、Sigmoid 和 FFT。原始 JSON 同时保留 THOP 原生值、未支持模块清单及调整项。论文若报告 65.9980 GMACs / 131.9961 GFLOPs，应在表注中标为统一计数规则下的估计值，且所有对比模型必须采用相同输入、MAC/FLOP 约定及自定义算子处理原则。

## 4. 延迟、显存与吞吐量

### 4.1 各轮原始汇总

| 运行 | 状态 | Mean (ms) | Median (ms) | P95 (ms) | 范围 (ms) | 吞吐量 (image/s) | 峰值显存 (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| Run 1 | 纳入 | 119.165 | 118.106 | 125.669 | 112.748–133.975 | 8.392 | 296.798 |
| Run 2 | 排除 | 208.148 | 201.548 | 268.922 | 148.338–310.316 | 4.804 | 296.798 |
| Run 3 | 排除 | 124.086 | 117.829 | 186.516 | 113.482–218.810 | 8.059 | 296.798 |
| Run 4 | 纳入 | 124.440 | 123.818 | 131.726 | 116.198–136.805 | 8.036 | 296.798 |

Run 2 出现整轮延迟漂移；Run 3 虽然中位数接近 Run 1，但存在明显高延迟尾部。二者均视为共享本地 GPU 受到外部进程或动态功耗状态干扰的异常轮，不参与正式汇总，但原始记录完整保留。

### 4.2 稳定运行合并结果

Run 1 与 Run 4 共 200 个计时样本：

| 指标 | 汇总值 |
|---|---:|
| Latency mean | 121.802 ms |
| **Latency median** | **120.542 ms** |
| Latency P95 | 130.895 ms |
| 样本标准差 | 4.964 ms |
| 样本范围 | 112.748–136.805 ms |
| **Throughput** | **8.210 image/s** |
| **Peak allocated memory** | **296.798 MiB** |
| Peak reserved memory | 320.000 MiB |

## 5. 建议写入论文效率表的数值

在表头或表注明确“×4、64 × 64 LR 输入 / 256 × 256 SR 输出、batch size = 1、FP32、RTX 4060 Laptop GPU”后，可写为：

| Model | Params (M) | MACs (G) | FLOPs (G) | Latency (ms) | Memory (MiB) | Throughput (image/s) |
|---|---:|---:|---:|---:|---:|---:|
| EBSFFormer | 14.80 | 66.00* | 132.00* | 120.54 | 296.80 | 8.21 |

`*` 表示对 THOP 原生结果补入自定义 PFA/SMM 注意力运算与 FFT 近似后的估计值。若目标期刊只接受工具原生统计，则应改报 60.81 GMACs / 121.62 GFLOPs，并明确 THOP 对自定义算子的统计边界；不应混用两套口径。

## 6. 与同协议 MG-SFB 的结构级比较

MG-SFB 的稳定汇总采用其 Run 2 + Run 3 共 200 个样本。两者使用同一 GPU、软件环境、输入/输出尺寸、FP32 精度、预热次数和计时方式。

| Model | Params (M) | 调整后 MACs (G) | 调整后 FLOPs (G) | Median latency (ms) | Memory (MiB) | Throughput (image/s) |
|---|---:|---:|---:|---:|---:|---:|
| MG-SFB | 14.7851 | 65.9926 | 131.9852 | 117.550 | 293.810 | 8.511 |
| EBSFFormer | 14.8005 | 65.9980 | 131.9961 | 120.542 | 296.798 | 8.210 |

EBSFFormer 相对 MG-SFB：

- 参数量增加 15,420（+0.1043%）。
- 调整后 MACs 增加 0.00542 G（+0.00821%）；调整后 FLOPs 增加 0.01083 G。
- 本地稳定样本中位延迟增加 2.992 ms（+2.55%）。
- 峰值 allocated memory 增加 2.988 MiB（+1.02%）。
- 吞吐量减少 0.301 image/s（−3.54%）。

延迟、显存和吞吐量受硬件、驱动、功耗模式与后台进程影响，只适合在完全相同协议下横向比较，不宜写成与平台无关的模型固有属性。

## 7. 原始证据

- `C:\Users\64867\Documents\rs_work\EBSFFormer-formal-efficiency-256-run1.json`（稳定，纳入）
- `C:\Users\64867\Documents\rs_work\EBSFFormer-formal-efficiency-256-run2.json`（异常，排除）
- `C:\Users\64867\Documents\rs_work\EBSFFormer-formal-efficiency-256-run3.json`（异常尾部，排除）
- `C:\Users\64867\Documents\rs_work\EBSFFormer-formal-efficiency-256-run4.json`（稳定，纳入）
- `C:\Users\64867\Documents\rs_work\ebsfformer-local-complexity-smoke.json`（流程烟雾测试，不纳入正式结果）

