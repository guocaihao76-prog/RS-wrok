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
