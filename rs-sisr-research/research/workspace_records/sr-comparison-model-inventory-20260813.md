# 超分辨率对比模型本机清单

| 模型 | 本机实现/配置 | 选定变体 | 状态 |
|---|---|---|---|
| EDSR | `真实对比/edsr/config.txt`；`BasicSR-master/basicsr/archs/edsr_arch.py` | EDSR-M，64 channels，16 blocks，×4 | 已测；使用与配置和源码计算图一致的独立 factory 构建 |
| RDN | `真实对比/rdn/config.txt` | RDN-B，D=16，C=8，G0=G=64，×4 | 已测；按官方 RDN-B 标准计算图构建 |
| SwinIR | `SwinIR/SwinIR-main/SwinIR-main/models/network_swinir.py`；`train_swinir_SR_classic_x4.json` | classical ×4，embed 180，depths 6×6，window 8 | 可测 |
| RGT | `实验结果最新/RGT-main/basicsr/archs/rgt_arch.py`；`真实对比/rgt/test_RGT_x4.yml` | embed 180，8×6 blocks，split [8,32] | 已测 |
| FAT | `comparative experiment/FAT/models/FAT.py`；`models/FSSA.py`；`experiments/best.pth` | dim 128，6 个 SRTBlock，每块 3 个局部 Transformer 与 1 个频率融合 Transformer，×4 | 已测；权重与网络严格匹配 |
| MambaIR | `mambair_6/basicsr/archs/mambair_arch.py`；`options/test/mambair/test_MambaIR_SR_x4.yml` | ×4，embed 180，depths 6×6 | 跳过；缺少 `mamba_ssm`/选择性扫描 CUDA 扩展 |
| MambaIRv2 | `mambair_6/basicsr/archs/mambairv2_arch.py`；`options/test/mambairv2/test_MambaIRv2_SR_x4.yml` | Base ×4，embed 174，depths 6×6 | 跳过；缺少 `mamba_ssm`/选择性扫描 CUDA 扩展 |
| MaIR | `MaIR/2025-CVPR-MaIR-main/basicsr/archs/mair_arch.py`；`options/test/test_MaIR_SR_x4.yml` | ×4，embed 180，depths 6×6 | 跳过；自带 Mamba 源码缺少已编译 `selective_scan_cuda` |

模型首先在 `C:\Users\64867\Documents\GitHub\RS-wrok\research` 下核查，随后依据此前论文交接信息补查了 `C:\Users\64867\Desktop\实验结果最新\真实对比`，由此找回 RDN、RGT 与 FAT 的实验归档。当前测试没有加载训练权重；这不影响结构参数量与运算量，运行时数字表示对应计算图在本机的结构级推理成本。
