# EFMSRv2 第三阶段瓶颈报告

## B01：跨组信息只顺序传播

- `code_fact`：`forward_features()` 依次覆盖变量 `x`，最终只显式返回 Group 6 的输出。
- 机制风险：浅中层 group 的边缘和小目标响应必须穿过后续所有 group 才能到达重建端，没有显式的跨深度选择。
- 影响假设：PSNR、SSIM、小目标边缘保真。
- 不确定性：尚未测量各 `R_i` 的互补性。

## B02：现有频率与空间增强已较密集

- `code_fact`：六个 group tail 都含 SFB；后 18 个 MEPA 还含四尺度 Spatial-MoE。
- 机制风险：继续在每个 MEPA 或 group 内加入 FFT/DWT 特征增强，会与现有模块重复并增加成本。
- 设计约束：第三阶段频率算子只能作为跨深度决策描述器，不能再次作为完整特征增强器。

## B03：六组存在天然的 3+3 语义边界

- `code_fact`：Group 1–3 使用 global gate，Group 4–6 使用 Spatial-MoE。
- 设计机会：在 Group 3 后聚合第一阶段残差，可把浅中层信息送入后 18 个空间路由 MEPA；在 Group 6 后再聚合深层残差。
- 影响假设：比只在末端取 Group 2/4/6 更有机会改善信息流，也更容易解释两个聚合器的职责。

## B04：DWT 门控可能与 SFB 重复

- `analysis_hypothesis`：若 DWT 直接回写或重建特征，会与 SFB 的 Fourier 分支重叠。
- 缓解：只对压缩后的 `R_i` 计算固定 Haar 子带能量，以此产生 depth-wise channel-group gate；不执行 IDWT，不生成空间注意力图。
- 证伪：若 DWT gate 不优于 uniform aggregation 或 channel-stat gate，应删除 DWT 描述器，保留更简单的跨组聚合。

## B05：门控塌缩与数值稳定风险

- 风险：depth Softmax 可能固定选择同一 group；原始能量比可能被极小 LL 放大；FP16 平方可能溢出。
- 设计约束：能量统计和 gate MLP 使用 float32；能量使用 `log1p` 压缩；比例分母加 epsilon；最终 depth logits 近零初始化；校正分支使用 `1e-3` 级残差缩放。

## B06：评价闭环不完整

- `code_fact`：当前配置只计算 Y 通道 PSNR/SSIM，crop border 4。
- 限制：无法由整图指标证明小目标恢复，也无法评估 LPIPS。
- 后续要求：把 LPIPS 和小目标/边缘分区评测作为评价扩展，不与第三阶段结构变量同时改变训练损失。
