# 超分辨率对比模型本地效率测试报告

## 统一协议

- GPU：NVIDIA GeForce RTX 4060 Laptop GPU
- 输入/输出：`1×3×64×64` LR 输入，`1×3×256×256` SR 输出，×4
- 推理：batch size 1、FP32、`eval()`、`torch.inference_mode()`
- 计时：每个模型 20 次预热、100 次逐次 CUDA 同步计时，只运行一轮
- 参数量：fvcore；运算量：ultralytics-thop；FLOPs 按 `1 MAC = 2 FLOPs`
- 权重：本地均未加载训练权重；结构成本不受权重数值影响

## 正式测量结果

| Model | Params (M) | MACs (G) | FLOPs (G) | Median latency (ms) | P95 (ms) | Memory (MiB) | Throughput (image/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EDSR-M | 1.5176 | 8.1231 | 16.2461 | 2.488 | 3.411 | 39.893 | 381.704 |
| RDN-B | 22.2711 | 93.0997 | 186.1993 | 21.237 | 21.911 | 135.042 | 47.009 |
| SwinIR | 11.9002 | 53.9437 | 107.8874 | 35.832 | 37.739 | 115.270 | 27.688 |
| RGT | 13.3655 | 61.3899 | 122.7798 | 66.337 | 73.505 | 245.578 | 14.780 |
| FAT | 19.5910 | 71.0071* | 142.0142* | 112.074 | 165.077 | 226.471 | 8.760 |

EDSR 使用真实实验归档 `config.txt` 指定的 EDSR-M：16 个残差块、64 个特征通道。RDN 使用归档配置指定的 RDN-B：16 个 RDB、每块 8 个卷积、growth rate 64。SwinIR 使用本机 AID 配置中的 classical ×4 版本：embed dimension 180，6 个 RSTB，每组深度 6，窗口大小 8。RGT 使用真实三数据集测试配置：embed dimension 180、8 个深组、每组深度 6。FAT 使用 `comparative experiment/FAT/models/FAT.py` 中 dim 128、6 个 SRTBlock、每块 3 个局部 Transformer 的 ×4 版本；`experiments/best.pth` 与该结构严格匹配。五个模型均成功产生 256×256 输出且输出为有限数值。

FAT 的最大窗口为 12，模型不能直接划分 64×64 特征。依据仓库 `inference.py` 和 `test_fat_y_metrics.py` 的正式推理逻辑，本测试将 64×64 输入反射填充到 72×72，完成 ×4 推理后裁剪回 256×256。表中的 FAT 运算量、延迟和显存均包含这部分必要开销。

SwinIR 的 THOP 规则显式补计每个 WindowAttention 中的 `QK^T` 与 `attention×V` 两次矩阵乘法；若不注册该规则，THOP 会得到 50.5463 GMACs，补计后为表中的 53.9437 GMACs。RGT 同样补计 WindowAttention 和 RG-SA 中两次注意力矩阵乘法；未经补计的值为 51.9055 GMACs，补计后为 61.3899 GMACs。FAT 补计窗口注意力、LSH 稀疏注意力中的矩阵乘法，并以 `2.5Nlog2(N)` 近似 rFFT/irFFT，因此其 MACs/FLOPs 为带明确公式的估计值。卷积、线性层和归一化由 THOP 原生规则统计，GELU、Sigmoid 等逐元素运算未完整计入。

单轮延迟分布：EDSR mean 2.620 ms、median 2.488 ms、P95 3.411 ms；RDN mean 21.272 ms、median 21.237 ms、P95 21.911 ms；SwinIR mean 36.116 ms、median 35.832 ms、P95 37.739 ms；RGT mean 67.660 ms、median 66.337 ms、P95 73.505 ms；FAT mean 114.149 ms、median 112.074 ms、P95 165.077 ms、范围 71.866–183.184 ms。FAT 使用随机 LSH 投影且本机为共享 GPU，单轮分布较宽，论文应优先报告中位数并同时给出 P95。

## 跳过项目

| Model | 原因 |
|---|---|
| MambaIR | 所有本机 Conda 环境均缺少 mamba_ssm/selective_scan CUDA 扩展 |
| MambaIRv2 | 所有本机 Conda 环境均缺少 mamba_ssm/selective_scan CUDA 扩展 |
| MaIR | 仓库包含 mamba_ssm 源码，但缺少 Windows 已编译 selective_scan_cuda |


MambaIR、MambaIRv2 和 MaIR 依赖选择性扫描 CUDA 扩展；用纯 Python 参考实现替代会使延迟和吞吐量失去比较意义，因此没有生成伪结果。

## 论文使用边界

当前可直接用于同机效率表的是 EDSR-M、RDN-B、SwinIR、RGT 和 FAT。若后续在 Linux/CUDA 环境中安装与仓库匹配的 `mamba_ssm`，可以用同一脚本协议补测 MambaIR、MambaIRv2 和 MaIR。

## 原始证据

- `C:\Users\64867\Documents\rs_work\sr-efficiency-EDSR-256.json`
- `C:\Users\64867\Documents\rs_work\sr-efficiency-RDN-256.json`
- `C:\Users\64867\Documents\rs_work\sr-efficiency-SwinIR-256.json`
- `C:\Users\64867\Documents\rs_work\sr-efficiency-RGT-256.json`
- `C:\Users\64867\Documents\rs_work\sr-efficiency-FAT-256.json`
- `C:\Users\64867\Documents\rs_work\scripts\sr_comparison_factories.py`
- `C:\Users\64867\Documents\rs_work\scripts\summarize_sr_comparators.py`
