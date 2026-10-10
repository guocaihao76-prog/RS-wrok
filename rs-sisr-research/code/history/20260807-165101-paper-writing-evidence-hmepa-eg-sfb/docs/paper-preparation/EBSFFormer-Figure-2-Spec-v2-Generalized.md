# Figure 2：职责分化专家混合器 RDEM（v2 通用符号版）

## 目的

- 读者结论：GCR 为三个全部执行的异构专家产生稠密权重；三条路径按结构职责分化，融合结果经小尺度残差注入主特征，并输出路由偏好与有效贡献。
- 放置位置：方法 3.2 节。

## 证据与范围

- 实现依据：`basicsr/archs/h_mepa.py`、`basicsr/archs/efmsr_arch.py`，commit `490147d31bf6cfc3906247bc73d3816da6d22fb6`。
- 专家数固定为 \(E=3\)；不绘制 Top-k、稀疏 dispatch、负载均衡或 CPR。
- 通用符号：主干宽度 \(C\)、专家宽度 \(C_e\)、LRCE 瓶颈宽度 \(R_e\)、Router 隐藏宽度 \(C_r\)。

## 内容

1. GCR：`GAP → 1×1 C→C_r → ReLU → 1×1 C_r→3 → Softmax`。
2. DDE：`C→C_e → DW 1×7 || DW 7×1 → mix/residual → C_e→C`。
3. LRCE：`C→C_e → GAP → C_e→R_e→C_e → sigmoid → z×(1+gate) → C_e→C`。
4. MSSE：`C→C_e → DW 3×3(d=1/2/3) → mix/residual → C_e→C`。
5. 三专家输出按 \(\boldsymbol\pi\) 稠密加权求和，经过近零初始化的可训练 \(\alpha\) 残差注入。
6. \(e_k=\mathrm{Mean}(|E_k|)\)，\(\boldsymbol\rho\) 由 \(\boldsymbol\pi\odot\mathbf e\) 归一化得到；\(\mathbf t=[\boldsymbol\pi;\boldsymbol\rho]\in\mathbb R^{2E}\)。

## 图注草案

**图2 RDEM结构及专家行为生成。** GCR依据全局内容产生三个稠密Softmax权重，DDE、LRCE和MSSE分别采用方向卷积、低秩全局调制和多膨胀率卷积。三个专家均参与计算，其加权响应经小尺度残差注入主特征。路由偏好 \(\boldsymbol\pi\) 与响应能量修正后的有效贡献 \(\boldsymbol\rho\) 共同构成专家行为。

## QA

- [x] 图中不出现180、22、8和0.001等实验实例值。
- [x] \(R_e\) 仅表示 LRCE 瓶颈，不与 EBGC 降维比混用。
- [x] 三专家全部执行，路由仅连接对应专家乘法节点。
- [x] 职责名称被限定为算子设计角色。

