# MG-SFB 本地复杂度与推理效率测试报告

## 测试对象

- 模型目录：`C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260804-191306-simplified-h-mepa-base-staging`
- Git commit：`83464be21d731610e444a94fbf9c09ae2fcfd8fa`
- 配置：`options/test/test_EFMSRv2_MGSFB_AID_x4.yml`
- 实际模型：MG-SFB，而非最终异构专家 EBSFFormer。
- checkpoint：配置声明的 `experiments/pretrained_models/EFMSRv2_MGSFB_AID_x4.pth` 在本机目录中不存在，本次使用随机初始化权重。参数量和结构运算量不受影响；延迟、显存与吞吐量作为结构级推理成本测量。

## 测试协议

- GPU：NVIDIA GeForce RTX 4060 Laptop GPU
- Python：3.10.16
- PyTorch：2.5.1+cu121
- fvcore：0.1.5.post20221221
- ultralytics-thop：2.1.6
- 输入：`[1,3,64,64]`
- 输出：`[1,3,256,256]`
- 精度：FP32，关闭 TF32，启用 cuDNN deterministic
- 测量：20 次预热，100 次正式同步推理
- FLOPs 约定：`1 MAC = 2 FLOPs`
- SMM：依据实际稀疏张量形状补计
- FFT：每次实数 FFT 使用 `2.5 N log2(N)` 的算法级估算

## 参数量与运算量

| 指标 | 结果 |
|---|---:|
| Params | 14,785,083 / 14.7851 M |
| THOP native MACs | 60.8066 GMACs |
| PFA/SMM 补计 | 5.1197 GMACs |
| FFT 补计 | 0.1327 GFLOPs |
| Adjusted MACs equivalent | 65.9926 GMACs |
| Adjusted FLOPs | 131.9852 GFLOPs |

Adjusted FLOPs 属于明确口径下的估算值。THOP 不完整统计 GELU、Sigmoid 及部分直接张量操作，因此不应写成硬件实现级精确 FLOPs。

## 稳定运行结果

| 运行 | Mean (ms) | Median (ms) | p95 (ms) | Throughput (image/s) | Peak allocated memory |
|---|---:|---:|---:|---:|---:|
| Run 2 | 119.752 | 119.047 | 124.782 | 8.351 | 293.810 MiB |
| Run 3 | 115.237 | 115.008 | 119.663 | 8.678 | 293.810 MiB |
| 两轮合并，200 个样本 | 117.494 | 117.550 | 123.943 | 8.511 | 293.810 MiB |

两轮稳定运行的 median 范围为 115.008–119.047 ms。论文若采用合并统计，应明确说明结果来自两轮独立的 100 次同步推理，共 200 个样本。

## 异常运行记录

Run 1 的前段样本约为 118–125 ms，后段突然变为 306–330 ms，形成明显双峰；其 median 为 306.395 ms。该轮受到本机功耗状态或后台 GPU 负载干扰，不作为论文效率结果，但原始 JSON予以保留，不能删除或覆盖。

## 原始证据

- `C:\Users\64867\Documents\rs_work\MG-SFB-formal-efficiency-256.json`：异常 Run 1。
- `C:\Users\64867\Documents\rs_work\MG-SFB-formal-efficiency-256-run2.json`：稳定 Run 2。
- `C:\Users\64867\Documents\rs_work\MG-SFB-formal-efficiency-256-run3.json`：稳定 Run 3。
- 生成脚本：`C:\Users\64867\Documents\GitHub\RS-wrok\research\EFMSR-codeandpaper\EFMSR-main (1)\EFMSR-main-worktrees\20260804-191306-simplified-h-mepa-base-staging-worktrees\20260804-111337-simplified-h-mepa-eg-sfb\scripts\model_complexity.py`。

## 论文使用边界

本报告只代表 MG-SFB 历史版本，不能作为最终异构专家 EBSFFormer 的效率结果。最终论文表格还需对最终 EBSFFormer 和所有对比模型在同一台 GPU、相同 `64×64 -> 256×256` 协议下重新测量。
