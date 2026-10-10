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
