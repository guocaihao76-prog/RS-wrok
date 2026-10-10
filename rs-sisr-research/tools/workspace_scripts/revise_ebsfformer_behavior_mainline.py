from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt


SOURCE = Path(r"C:\Users\64867\Desktop\EBSFFormer-Chinese-Draft-v0.1.docx")
OUTPUT = Path(
    r"C:\Users\64867\Documents\rs_work"
    r"\EBSFFormer-Chinese-Draft-v0.2-专家行为主线修订.docx"
)
DOC_SKILL = Path(
    r"C:\Users\64867\.codex\plugins\cache\openai-primary-runtime"
    r"\documents\26.813.12317\skills\documents"
)
sys.path.insert(0, str(DOC_SKILL / "scripts"))
from table_geometry import apply_table_geometry  # noqa: E402


REPLACEMENTS = {
    "EBSFFormer：面向遥感图像超分辨率的异构专家行为引导空间—频率协同Transformer":
        "EBSFFormer：面向遥感图像超分辨率的专家行为引导空间—频率协同Transformer",
    "EBSFFormer: A Heterogeneous Expert Behavior-Guided Spatial–Frequency Collaborative Transformer for Remote Sensing Image Super-Resolution":
        "EBSFFormer: An Expert-Behavior-Guided Spatial–Frequency Collaborative Transformer for Remote Sensing Image Super-Resolution",
    "摘要：遥感图像超分辨率需要在有限观测条件下同时恢复局部方向边缘、跨区域结构上下文与高频纹理。现有多专家模型能够按内容调节特征处理，但若专家仅以卷积核尺度区分，其响应容易趋同；另一方面，空间—频率模块通常作为静态单元串接于骨干，无法感知前序专家已经强化了哪些成分以及仍缺少哪些信息。为此，本文提出EBSFFormer，一种异构专家行为引导的空间—频率协同Transformer。在SwinIR式分层骨干上，首先构建职责分化专家混合器（RDEM），以方向细节、低秩上下文和多尺度结构三类异构专家形成互补响应，并由全局内容路由器进行稠密自适应融合。随后，将路由偏好和能量修正后的有效贡献聚合为组级专家行为描述符，驱动专家行为引导控制器，对空间与频率分支进行分组调制，由此建立专家建模与高频恢复之间的显式信息链。在×4 Bicubic退化设置下，模型从iteration 0开始在AID上训练420k次，并直接在AID、DIOR和DOTA上评估。作者提供的单次训练结果表明，EBSFFormer在三套数据上分别获得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM；相对SwinIR分别提高0.1045、0.1162和0.1374 dB。模型参数量为14.8005 M，相对采用同质专家指导的前序版本仅增加约0.104%。这些结果说明，利用专家实际行为而非静态串联来组织空间—频率恢复，是提升遥感图像结构重建的一条有效路径。":
        "摘要：遥感图像超分辨率需要在有限观测条件下同时恢复局部方向边缘、跨区域结构上下文与高频纹理。现有多专家模块能够按内容调节特征处理，但路由与响应信息通常停留在模块内部；空间—频率单元也多以静态方式串接于骨干，无法依据前序处理状态调整后续恢复。为此，本文提出EBSFFormer，一种专家行为引导的空间—频率协同Transformer。模型在SwinIR式分层骨干中构建职责分化专家混合器（RDEM），以方向细节、低秩上下文和多尺度结构三类算子路径形成结构可区分的响应基础，并由全局内容路由器进行稠密融合。RDEM的作用是为行为描述提供具有明确算子来源的信号，而非单独依靠增加专家容量获得性能提升。模型进一步联合路由偏好与能量修正后的有效贡献形成组级专家行为描述符，并通过专家行为引导控制器调节空间与频率分支，由此建立前序专家处理与组尾恢复之间的显式信息链。在×4 Bicubic退化设置下，模型从iteration 0开始在AID上训练420k次，并直接在AID、DIOR和DOTA上评估。单次正式训练结果显示，EBSFFormer在三套数据上分别获得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM，相对SwinIR分别提高0.1045、0.1162和0.1374 dB。模型参数量为14.8005 M，相对同质专家行为指导版本增加约0.104%。这些结果支持以专家实际行为调节空间—频率恢复的整体设计；RDEM的独立作用则由专家类型与行为指导的受控消融及响应差异分析进一步判断。",
    "关键词：遥感图像；图像超分辨率；Transformer；异构专家；空间—频率协同；行为引导":
        "关键词：遥感图像；图像超分辨率；Transformer；专家行为；空间—频率协同；行为引导",
    "多专家机制为内容自适应处理提供了另一种思路：路由器可以根据输入改变不同专家的权重，使网络形成条件化计算或特征组合[13–15]。稀疏门控 MoE、Switch Transformer 和 CondConv 表明，路由器可以根据输入选择或组合不同参数路径 [13–15]；图像恢复领域也已出现面向退化核选择、跨任务恢复和遥感超分辨率的专家模型，例如 MoESR、Complexity Experts 和 MFG-HMoE `[待编号：MoESR；Complexity Experts；MFG-HMoE]`。这些研究证明了专家路由在低层视觉任务中的可行性。":
        "多专家机制为内容自适应处理提供了另一种思路：路由器可以根据输入改变不同专家的权重，使网络形成条件化计算或特征组合[13–15]。稀疏门控MoE、Switch Transformer和CondConv表明，路由器可以根据输入选择或组合不同参数路径[13–15]；图像恢复领域也已出现面向退化核选择、跨任务恢复和遥感超分辨率的专家模型，例如MoESR、Complexity Experts和MFG-HMoE `[待编号：MoESR；Complexity Experts；MFG-HMoE]`。这些研究证明了专家路由在低层视觉任务中的可行性，但多数方法把路由结果用于当前模块的特征组合，很少把专家实际处理状态继续传递给后续恢复模块。",
    "基于上述观察，本文关注一个更具体的问题：如何让专家建模与空间—频率恢复形成可解释、低开销的跨模块协同，而不是两个相互独立的功能块。本文提出EBSFFormer。其第一部分是职责分化专家混合器（Role-Differentiated Expert Mixer, RDEM），包含方向细节专家、低秩上下文专家和多尺度结构专家，并使用全局内容路由器（Global Content Router, GCR）进行稠密融合。其第二部分是专家行为引导的空间—频率协同块（Expert-Behavior-Guided Spatial–Frequency Collaboration Block, EB-SFCB）。RDEM把路由偏好与经响应能量修正的有效贡献作为“专家行为”输出，组级聚合后驱动空间与频率分支的通道组增益。这样，后续频率恢复能够依据前序专家的实际处理行为进行调整。以可控的模 型参数和计算复杂度实现性能改进。我们的EFMSR 在Manga109 ×4数据集和ERF可视化上的PSNR结果 对比如图1所示。":
        "基于上述观察，本文关注一个更具体的问题：如何使前序专家的实际处理状态显式影响后续空间—频率恢复。本文提出EBSFFormer，其核心是专家行为引导的空间—频率协同块（Expert-Behavior-Guided Spatial–Frequency Collaboration Block, EB-SFCB）。模型联合路由偏好与经响应能量修正的有效贡献描述组内专家行为，并据此生成空间和频率通道组增益。为使行为描述具有可区分的算子来源，模型使用职责分化专家混合器（Role-Differentiated Expert Mixer, RDEM），以方向细节、低秩上下文和多尺度结构三类路径构造响应基础，再由全局内容路由器（Global Content Router, GCR）进行稠密融合。RDEM在本文中承担结构化行为信号生成器的角色，其必要性不由模块命名或参数增加预设，而由专家类型×行为指导的受控消融与响应差异分析判断。",
    "（1）提出 RDEM，以方向细节、低秩上下文和多尺度结构三类恢复职责组织异构专家，并使用轻量 GCR 完成三路稠密内容融合，从算子结构上为专家互补性提供约束。":
        "（1）建立专家行为到空间—频率恢复的显式接口。模型联合路由偏好与响应能量形成组级行为描述，并由EBGC生成空间和频率通道组增益，使前序内容自适应处理能够调节后续恢复。",
    "（2）建立专家行为到空间—频率恢复的显式接口。模型联合路由偏好与专家响应形成行为描述，并据此调节 EB-SFCB 的空间和频率通道组，使前序内容自适应处理能够影响后续高频补偿。":
        "（2）构建职责分化专家混合器RDEM，以方向细节、低秩上下文和多尺度结构三类算子路径提供结构可区分的响应基础，并使用轻量GCR进行稠密内容融合。RDEM服务于专家行为表征，本文不预设其能够单独提高重建指标。",
    "（3）我们对几个常见的遥感公共基准数据集进行了广泛的评估， 表明EFMSR始终优于一系列先进的SR方法。消融实验进一步验证了其主要模块的有效性。":
        "（3）在AID训练并跨AID、DIOR和DOTA评估的统一×4协议下，EBSFFormer取得最高的PSNR和SSIM。为避免把完整模型结果直接归因于单一模块，本文设置专家类型×行为指导的2×2消融，并以专家响应相似度和行为指导可视化限定后续机制结论的证据边界。",
    "混合专家模型通过门控或路由机制组合多个子网络。稀疏门控 MoE 与 Switch Transformer 采用条件激活扩展模型容量，CondConv 则根据样本内容组合卷积核 [13–15]。大规模 MoE 主要关心稀疏分发、专家负载和通信效率，而单图像超分辨率中的核心需求有所不同：网络规模较小，输出又要求像素级精确重建，专家是否形成互补表征比增加专家数量更直接。":
        "混合专家模型通过门控或路由机制组合多个子网络。稀疏门控MoE与Switch Transformer采用条件激活扩展模型容量，CondConv则根据样本内容组合卷积核[13–15]。大规模MoE主要关心稀疏分发、专家负载和通信效率，而单图像超分辨率中的网络规模较小，输出又要求像素级精确重建。对本文而言，更直接的问题不是增加专家数量，而是专家响应能否形成可解释的行为描述，并被后续恢复模块继续利用。",
    "相关工作表明，Transformer、专家模型和频率建模分别能够改善上下文、内容适应与高频恢复，但三者通常作为相互独立的能力叠加。本文将研究重点收敛为两个问题：专家之间如何产生可解释的互补性，以及专家处理结果如何显式影响后续空间—频率恢复。":
        "相关工作表明，Transformer、专家模型和频率建模分别提供上下文建模、内容适应与频率域交互能力，但这些能力通常相互独立。本文把研究重点收敛为一个问题：如何把前序专家的实际处理状态转化为可复用的行为描述，并据此调节后续空间—频率恢复。RDEM提供结构化响应来源，专家行为指导接口构成论文的主要方法主线。",
    "EBSFFormer延续SwinIR的三阶段组织方式[9]，包括浅层特征提取、深层特征提取和图像重建。区别在于，本文在深层恢复过程中引入职责分化专家建模，并把组内专家行为传递给组尾空间—频率模块。网络首先通过3×3卷积把输入映射到C维浅层特征空间：":
        "EBSFFormer延续SwinIR的三阶段组织方式[9]，包括浅层特征提取、深层特征提取和图像重建。本文的主要变化位于深层恢复阶段：RDEM提供具有明确算子来源的专家响应，组内路由与响应信息被聚合为专家行为，并传递给组尾空间—频率模块。网络首先通过3×3卷积把输入映射到C维浅层特征空间：",
    "EBSFFormer的核心关系不是把多专家模块和FFT模块并排放入同一骨干，而是让前序专家处理状态成为组尾空间—频率恢复的条件。RDEM先用三种算子生成内容相关响应。π说明GCR倾向使用哪条路径，ρ补充专家实际响应幅值。GEBD再把一个深层组内的平均状态与层间变化压缩为固定描述，EBGC结合组残差幅值决定空间和频率分支各通道组的缩放。图1—3中的虚线完整对应这条行为链。":
        "EBSFFormer的核心关系不是把多专家模块和FFT模块并排放入同一骨干，而是让前序专家处理状态成为组尾空间—频率恢复的条件。RDEM先用三种算子生成具有不同结构来源的内容响应，其主要职责是为行为描述提供可区分的信号基础，而不是被预设为独立性能增益来源。π说明GCR倾向使用哪条路径，ρ补充专家实际响应幅值。GEBD把一个深层组内的平均状态与层间变化压缩为固定描述，EBGC再结合组残差幅值决定空间和频率分支各通道组的缩放。图1—3中的虚线对应这条行为指导链。",
    "常见多分支设计主要用不同尺寸的方形卷积核区分专家。此类分支共享相近的局部滤波机制，容易形成高度相关的响应。RDEM把方向连续性、全局通道关系和多尺度结构分别映射到三种算子路径。三类专家接收同一输入M∈ℝ^(B×C×H×W)，并由全局内容路由器GCR进行样本级稠密融合，如图2所示。":
        "常见多分支设计主要用不同尺寸的方形卷积核区分专家。由于这些分支共享相近的局部滤波机制，路由权重和响应能量虽然可以形成行为向量，但各维度缺少清晰的结构含义。RDEM把方向连续性、全局通道关系和多尺度结构分别映射到三种算子路径，为后续行为描述提供具有明确算子来源的响应基础。三类专家接收同一输入M∈ℝ^(B×C×H×W)，并由全局内容路由器GCR进行样本级稠密融合，如图2所示。",
    "RDEM使每个恢复单元能够根据内容组合三类专家，但静态空间—频率模块仍无法获知一个深层组已经采用了何种专家组合，也无法判断该组对输入产生了多大改变。EBSFFormer因此在组尾建立GEBD—EBGC—EB-SFCB接口，把组内专家行为转化为空间和频率分支的通道组增益。该过程是从前序专家到后续空间—频率恢复的指导，图3给出了完整信息链。":
        "RDEM为每个恢复单元产生内容相关的路由与响应状态，但静态空间—频率模块仍无法获知一个深层组已经采用了何种专家组合，也无法判断该组对输入产生了多大改变。EBSFFormer因此在组尾建立GEBD—EBGC—EB-SFCB接口，把组内专家行为转化为空间和频率分支的通道组增益。该跨模块指导是本文的主要机制，图3给出了完整信息链。",
    "基础空间残差分支、傅里叶变换与拼接融合沿用已有SFB的双分支组织。本文新增的关系位于跨模块接口：RDEM显式输出专家行为，GEBD汇总组内状态，EBGC再联合专家行为和组残差调节两条恢复分支。这样，频率建模不再以固定融合规则处理所有样本，而是根据前序专家实际处理状态改变各通道组的响应尺度。":
        "基础空间残差分支、傅里叶变换与拼接融合沿用已有SFB的双分支组织。本文新增的主要关系位于跨模块接口：RDEM显式输出专家行为，GEBD汇总组内状态，EBGC再联合专家行为和组残差调节两条恢复分支。这样，频率域特征混合不再以固定规则处理所有样本，而是根据前序专家处理状态改变各通道组的响应尺度。RDEM的算子分化为该行为接口提供结构化输入，其独立价值由受控消融和响应分析判断。",
    "本章从合成退化重建精度、组件消融、模型复杂度、频率分层行为和重建残差分布等方面评价EBSFFormer。首先介绍数据集、退化方式、评价指标与实现设置，随后与代表性的 CNN、Transformer 和Mamba超分辨率方法进行比较，并通过受控消融分析。":
        "本章从合成退化重建精度、组件消融、模型复杂度、专家响应差异和行为指导可视化等方面评价EBSFFormer。首先介绍数据集、退化方式、评价指标与实现设置，随后与代表性的CNN、Transformer和Mamba超分辨率方法进行比较。组件分析重点区分专家类型与行为指导的独立作用，并检验专家行为是否真正影响空间—频率分支。",
    "训练细节：数据增强包括随机水平翻转和随机旋转，mini-batch 大小为 6，数据加载线程数为 4，随机种子设为 10。优化器采用 Adam [57]，β1=0.9、β2=0.99，初始学习率为 2×10^-4，并使用 MultiStep 衰减策略，总训练长度为 500k iterations。学习率在250k、350k、400k和450k次迭代处乘以0.5，不采用warm-up。实验使用 PyTorch [58] 2.1.1、CUDA 11.8 和 NVIDIA RTX 4090 GPU，训练阶段不采用指数滑动平均或混合精度。所以模型均采用L1损失函数。":
        "训练细节：数据增强包括随机水平翻转和随机旋转，mini-batch大小为6，数据加载线程数为4，随机种子设为10。优化器采用Adam [57]，β1=0.9、β2=0.99，初始学习率为2×10^-4，并使用MultiStep衰减策略，总训练长度为420k iterations。学习率在250k、320k、380k和400k次迭代处乘以0.5，不采用warm-up。实验使用PyTorch [58] 2.1.1、CUDA 11.8和NVIDIA RTX 4090 GPU，训练阶段不采用指数滑动平均或混合精度。所有模型均使用L1损失函数。",
    "我们使用fvcore库来计 算模型参数，使用ultralytics-thop来计算FLOPs，所有计算成本以1280 ×720的输出分辨率测量。":
        "模型参数量使用fvcore统计，MACs与FLOPs使用ultralytics-thop统计。复杂度和运行效率均以64×64低分辨率输入、256×256超分辨率输出的×4设置测量。",
    "4.5.1 定量比较": "4.4.1 定量比较",
    "4.5.2 定性对比": "4.4.2 定性对比",
    "如表X所示，在AID训练并以统一的×4设置进行测试时，EBSFFormer在AID、DIOR和DOTA三个数据集上均取得了最高的PSNR和SSIM。具体而言，EBSFFormer在三个数据集上的PSNR分别达到31.2638 dB、31.1957 dB和34.4098 dB，SSIM分别达到0.8252、0.8230和0.8649。与Transformer基线SwinIR相比，EBSFFormer在AID、DIOR和DOTA上的PSNR分别提高0.1045 dB、0.1162 dB和0.1374 dB，SSIM分别提高0.0026、0.0028和0.0024。这表明，职责分化的异构专家建模及其与空间—频率恢复模块之间的行为指导，有助于提高重建图像的像素保真度和结构一致性。":
        "如表X所示，在AID训练并以统一的×4设置进行测试时，EBSFFormer在AID、DIOR和DOTA三个数据集上均取得了最高的PSNR和SSIM。具体而言，EBSFFormer在三个数据集上的PSNR分别达到31.2638 dB、31.1957 dB和34.4098 dB，SSIM分别达到0.8252、0.8230和0.8649。与Transformer基线SwinIR相比，EBSFFormer在AID、DIOR和DOTA上的PSNR分别提高0.1045 dB、0.1162 dB和0.1374 dB，SSIM分别提高0.0026、0.0028和0.0024。上述比较支持EBSFFormer完整结构在像素保真度和结构一致性上的优势，但不能单独归因于RDEM。专家类型与行为指导各自的作用由第4.5节的2×2受控消融进一步区分。",
    "4.5.1 主因果链": "4.5.1 专家类型与行为指导的2×2消融",
    "主消融围绕“基础空间—频率价值—专家行为指导价值—异构专家价值—路由简化选择”组织，避免把所有历史探索都塞入正文。表5中的最终模型结果已由作者确认；其余行仅在具有统一训练/评估协议与原始输出后填写。历史日志可用于定位实验，但不同checkpoint下分别出现的PSNR或SSIM最大值不能直接拼成一行。":
        "主消融采用专家类型×行为指导的2×2设计，在同一骨干、训练长度、随机种子、检查点选择和评估脚本下，分别比较同质专家与RDEM、静态SFB与行为指导EB-SFCB。该设计把专家类型和行为指导两个因素正交展开，避免将完整模型相对SwinIR的差值直接解释为某个模块的独立贡献。表5中的EBSFFormer结果已由作者确认，其余配置仅在完成匹配训练并归档原始输出后填写。",
    "表5 EBSFFormer主消融设计（AID ×4；黄色单元为待补证据）":
        "表5 专家类型与行为指导的2×2消融设计（AID ×4；黄色单元为待补证据）",
    "A→B用于验证基础空间—频率组尾的价值；B→C用于验证专家行为和组残差对空间—频率分支的指导；C→D隔离职责分化异构专家的贡献；D→E检验加入恢复进度是否必要。作者已确认CPR没有贡献，因此最终模型保留更简单的GCR，但正式稿仍应提供同协议数值，或将该结论降为设计选择而非定量因果结论。":
        "表中A为HoEM+静态SFB，B为RDEM+静态SFB，C为HoEM+EB-SFCB，D为完整EBSFFormer；EBG表示专家行为指导。A→B比较静态SFB条件下的专家类型差异，C→D比较行为指导条件下的专家类型差异；A→C与B→D分别检验同质专家和RDEM条件下的行为指导价值。若C与D结果接近，应将RDEM表述为结构化行为信号生成器，而不是独立性能增益来源。只有当专家响应相似度或行为可视化同时显示稳定的结构差异时，才能进一步讨论其职责分化。",
    "为判断性能来自路由选择还是响应修正，应比较仅使用π、仅使用ρ、联合π+ρ以及切断指导梯度四种设置。表6给出预注册式表格结构。配置文件的存在并不等价于实验结论；在日志归档前不填写数值。":
        "为判断行为指导依赖路由偏好还是响应修正，应比较仅使用π、仅使用ρ、联合π+ρ以及切断指导梯度四种设置。表6给出待验证的证据结构。配置文件的存在并不等价于实验结论，在日志和原始评估输出归档前不填写数值。",
    "4.5.3 专家职责与Router": "4.5.3 专家响应差异与Router",
    "异构专家消融应至少包括：将三类专家替换为同构多尺度卷积；分别移除DDE、LRCE或MSSE；将GCR替换为均匀权重；以及增加被否定的CPR。若训练预算有限，优先保证“同构专家→RDEM”和“GCR→均匀权重”两项，因为它们直接对应论文两条机制中的第一条和内容适应性来源。移除单专家可作为补充材料。":
        "当RDEM与同质专家取得接近的PSNR和SSIM时，其必要性不能由重建指标差值单独建立。除表5的2×2比较外，应在匹配输入和通道宽度下统计HoEM与RDEM的专家间余弦相似度或CKA，并结合π与ρ的分布判断响应是否更具结构差异。GCR与均匀权重、GCR与CPR的比较用于说明路由选择；分别移除DDE、LRCE或MSSE可放入补充材料。若诊断证据不支持专家分工，应将RDEM降为实现细节，不再列为独立贡献。",
    "为了验证“专家确实分工”而不仅是名称不同，建议对AID、DIOR和DOTA样本统计三类专家的平均π与ρ，并按场景或局部结构分组展示。若DDE在方向边缘区域具有更高贡献、LRCE在重复大区域上响应更集中、MSSE对尺度变化场景更敏感，则可为职责分化提供直接证据。仅展示Router权重不足以证明专家实际贡献，因此π与ρ应成对可视化。":
        "专家响应分析首先比较HoEM与RDEM不同专家输出之间的余弦相似度或CKA，再对AID、DIOR和DOTA样本统计三类RDEM专家的π与ρ。若RDEM表现出更低的专家间响应重合，并且DDE、LRCE和MSSE在不同结构区域呈现可重复的响应差异，才能把三条路径解释为职责分化。仅展示Router权重不足以证明专家实际贡献，因此π与ρ应成对分析，并与专家输出相似度共同报告。",
    "为了验证专家行为真正影响空间—频率融合，可展示六个空间增益与六个频率增益随样本的变化，并计算它们与GEBD各维度的相关性。还可选择同一场景中的平滑区域、边缘区域和密集纹理区域，对比行为指导开启与关闭时的频谱误差。如果这些分析尚未完成，正文应把它们列为待验证假设，而不是提前写成事实。":
        "行为指导分析应展示六个空间增益与六个频率增益随样本的变化，并计算它们与GEBD各维度的相关性。还可在平滑区域、边缘区域和密集纹理区域比较行为指导开启与关闭时的频谱误差及局部重建差异。该分析直接检验专家行为是否影响后续空间—频率恢复。如果结果尚未生成，正文只能把这些关系列为待验证假设，不能提前写成事实。",
    "图5 专家行为与空间—频率增益可视化设计（待生成）":
        "图5 专家响应差异与行为指导可视化设计（待生成）",
    "表7给出当前可核验的参数量。EBSFFormer相对同质专家行为指导版本增加15,420个参数；含CPR的历史版本则增加到14.9416 M。由于预备延迟与显存结果尚未连同原始JSON归档，且现有FLOPs工具漏计自定义模块和FFT成本，本稿不把这些预备数字作为正式实验结论。":
        "表7给出当前可核验的参数量。EBSFFormer相对同质专家行为指导版本增加15,420个参数，增幅约0.104%；含CPR的历史版本增加到14.9416 M。较小的参数差异说明RDEM没有依靠明显扩容获得完整模型结果，但不能证明其独立必要性。该问题仍需结合表5的2×2消融和专家响应诊断判断。延迟、显存与FLOPs仅在原始统计输出和计数边界统一后用于正式比较。",
    "现有结果支持两个较为克制的判断。第一，EBSFFormer在AID及两个跨数据集测试集上取得更高PSNR和SSIM，且相对SwinIR的PSNR增益在DIOR和DOTA上不低于AID，说明该结构并未只适配训练集的单一分布。第二，LPIPS并非全面领先，提示像素/结构保真与感知距离仍存在差异。后续可研究在不破坏PSNR/SSIM的前提下加入更合适的感知或频率约束。":
        "现有结果支持两个较为克制的判断。第一，EBSFFormer完整模型在AID及两个跨数据集测试集上取得更高PSNR和SSIM，且相对SwinIR的PSNR增益在DIOR和DOTA上不低于AID。第二，LPIPS并非全面领先，说明当前改善主要体现在像素和结构保真。现有对比结果尚不能区分RDEM与行为指导各自的贡献；在2×2消融完成前，论文不把异构专家写成独立性能来源。",
    "本研究仍有四点局限：其一，当前只进行一次正式训练，不能评估随机种子波动；其二，跨数据集结果尚需补齐配置、checkpoint和原始评估输出的统一归档；其三，专家分工与行为—增益关联仍需统计可视化，而不能只由结构设计推断；其四，本文只评估超分辨率重建，未进行目标检测或分割实验，因此不主张提升下游识别性能。":
        "本研究仍有四点局限：其一，当前只进行一次正式训练，不能评估随机种子波动；其二，跨数据集结果尚需补齐配置、checkpoint和原始评估输出的统一归档；其三，RDEM的独立必要性仍需2×2消融、专家响应相似度和行为—增益可视化共同判断，不能只由算子设计推断；其四，本文只评估超分辨率重建，未进行目标检测或分割实验，因此不主张提升下游识别性能。",
    "本文提出EBSFFormer，一种面向遥感图像超分辨率的异构专家行为引导空间—频率协同Transformer。针对多专家功能易重叠的问题，RDEM以方向细节、低秩上下文和多尺度结构三类异构算子建立职责分工，并使用轻量GCR进行稠密内容路由。针对空间—频率模块与前序专家缺少交互的问题，本文把路由偏好和响应感知贡献聚合为GEBD，再由EBGC调节EB-SFCB的空间与频率通道组，从而形成从专家建模到高频恢复的显式信息链。":
        "本文提出EBSFFormer，一种面向遥感图像超分辨率的专家行为引导空间—频率协同Transformer。模型把路由偏好和响应感知贡献聚合为GEBD，再由EBGC调节EB-SFCB的空间与频率通道组，从而形成从前序专家处理到组尾恢复的显式信息链。RDEM使用方向细节、低秩上下文和多尺度结构三类算子路径，为专家行为描述提供结构化响应基础；其作用不是被预设为独立提高PSNR，而是使行为信号具有可区分的算子来源。",
    "在AID训练、AID/DIOR/DOTA测试的×4设置下，作者提供的单次结果显示，EBSFFormer在三套数据上分别获得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM，并以14.8005 M参数实现。结果同时表明，LPIPS并未在所有数据集上达到最优。因此，当前证据更适合支持“专家行为指导有助于提高像素和结构保真”这一结论，而非“感知质量全面领先”。后续工作将围绕统一证据归档、专家分工统计、完整效率测量以及感知质量改进展开。":
        "在AID训练、AID/DIOR/DOTA测试的×4设置下，单次正式训练结果显示，EBSFFormer在三套数据上分别获得31.2638/0.8252、31.1957/0.8230和34.4098/0.8649的PSNR/SSIM，并以14.8005 M参数实现。LPIPS并未在所有数据集上达到最优，因此当前证据支持完整模型在像素和结构保真上的改善，不支持感知质量全面领先。专家行为指导是否构成主要增益来源、RDEM是否形成可重复的职责差异，仍需由2×2消融、专家响应相似度和行为指导可视化完成归因。",
    "□ 5. 主消融：按同一seed=10、420k、checkpoint规则补齐SFB、同质专家EB-SFCB、最终RDEM以及CPR负消融的配对结果。":
        "□ 5. 主消融：按同一seed=10、420k、checkpoint规则补齐HoEM+静态SFB、RDEM+静态SFB、HoEM+EB-SFCB和RDEM+EB-SFCB四种配置，形成专家类型×行为指导的2×2比较。",
    "□ 7. 机制图：输出π/ρ分布、空间/频率增益、频谱误差和统一视觉样本；避免只挑单一有利样本。":
        "□ 7. 机制图：比较HoEM与RDEM的专家间余弦相似度或CKA，并输出π/ρ分布、空间/频率增益、频谱误差和统一视觉样本；避免只挑单一有利样本。",
}


def replace_paragraph_text(paragraph, new_text: str) -> None:
    first_rpr = None
    for run in paragraph.runs:
        if run._r.rPr is not None:
            first_rpr = deepcopy(run._r.rPr)
            break
    for run in list(paragraph.runs):
        paragraph._p.remove(run._r)
    new_run = paragraph.add_run(new_text)
    if first_rpr is not None:
        if new_run._r.rPr is not None:
            new_run._r.remove(new_run._r.rPr)
        new_run._r.insert(0, first_rpr)


def set_cell_shading(cell, fill: str | None) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), fill or "auto")


def set_cell_border(cell, edge: str, *, size: int = 8) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    el = borders.find(qn(f"w:{edge}"))
    if el is None:
        el = OxmlElement(f"w:{edge}")
        borders.append(el)
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(size))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")


def clear_cell_borders(cell) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for child in list(borders):
        borders.remove(child)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "nil")
        borders.append(el)


def set_table_cell_text(
    cell,
    text: str,
    *,
    bold: bool = False,
    left: bool = False,
    size: float = 7.2,
) -> None:
    paragraph = cell.paragraphs[0]
    for extra in list(cell.paragraphs[1:]):
        cell._tc.remove(extra._p)
    for run in list(paragraph.runs):
        paragraph._p.remove(run._r)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if left else WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), "SimSun")
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def rebuild_two_by_two_table(doc: Document) -> None:
    table = doc.tables[2]
    if len(table.rows) != 6 or len(table.columns) != 6:
        raise RuntimeError("Unexpected main ablation table shape")
    table.add_column(Pt(36))
    table.add_column(Pt(36))
    table._tbl.remove(table.rows[-1]._tr)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    rows = [
        ["#", "HoEM", "RDEM", "SFB", "EBG", "Params", "PSNR↑", "SSIM↑"],
        ["A", "✓", "×", "✓", "×", "待统计", "待统一重测", "待统一重测"],
        ["B", "×", "✓", "✓", "×", "待统计", "待统一重测", "待统一重测"],
        ["C", "✓", "×", "×", "✓", "14.7851 M", "待归档", "待归档"],
        ["D", "×", "✓", "×", "✓", "14.8005 M", "31.2638", "0.8252"],
    ]
    widths = [600, 950, 950, 850, 850, 1250, 1413, 1414]
    apply_table_geometry(
        table,
        widths,
        table_width_dxa=sum(widths),
        indent_dxa=120,
        cell_margins_dxa={"top": 70, "bottom": 70, "start": 80, "end": 80},
    )

    for ri, row in enumerate(table.rows):
        for ci, cell in enumerate(row.cells):
            clear_cell_borders(cell)
            is_header = ri == 0
            is_full = ri == 4
            set_table_cell_text(
                cell,
                rows[ri][ci],
                bold=is_header or is_full,
                left=ci == 0 and not is_header,
                size=6.4 if is_header else 7.2,
            )
            set_cell_shading(cell, "F2F2F2" if is_header else None)
            if ri in {1, 2, 3} and ci in {5, 6, 7} and "待" in rows[ri][ci]:
                set_cell_shading(cell, "FFF2CC")
    for cell in table.rows[0].cells:
        set_cell_border(cell, "top", size=10)
        set_cell_border(cell, "bottom", size=8)
    for cell in table.rows[-1].cells:
        set_cell_border(cell, "bottom", size=10)
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def revise_mechanism_figure_placeholder(doc: Document) -> None:
    cell = doc.tables[5].cell(0, 0)
    paragraph = cell.paragraphs[0]
    for run in list(paragraph.runs):
        paragraph._p.remove(run._r)
    lines = [
        ("左：HoEM与RDEM的专家间响应相似度（余弦/CKA）及π、ρ分布", True),
        ("中：六组spatial gains与frequency gains热图", False),
        ("右：指导开启/关闭的频谱误差及局部重建差异", False),
        ("注意：不以单张挑选样本替代总体统计", False),
    ]
    for index, (text, bold) in enumerate(lines):
        run = paragraph.add_run(text)
        run.bold = bold
        run.font.size = Pt(10.5)
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.get_or_add_rFonts()
        rfonts.set(qn("w:ascii"), "Times New Roman")
        rfonts.set(qn("w:hAnsi"), "Times New Roman")
        rfonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        if index < len(lines) - 1:
            run.add_break()


def improve_accessibility(doc: Document) -> None:
    alt_texts = [
        "图1 EBSFFormer总体架构及深层组结构",
        "图2 RDEM结构及专家行为生成",
        "图3 GEBD、EBGC与EB-SFCB专家行为指导链",
        "图6 AID数据集上不同方法的四倍超分辨率视觉比较",
        "机场与停车场样例的归因热图对比",
        "不同模型的有效感受野热图对比",
    ]
    if len(doc.inline_shapes) != len(alt_texts):
        raise RuntimeError("Unexpected inline image count")
    for shape, description in zip(doc.inline_shapes, alt_texts):
        shape._inline.docPr.set("descr", description)

    for index in (0, 1, 2, 3, 6):
        tr_pr = doc.tables[index].rows[0]._tr.get_or_add_trPr()
        if tr_pr.find(qn("w:tblHeader")) is None:
            tbl_header = OxmlElement("w:tblHeader")
            tbl_header.set(qn("w:val"), "true")
            tr_pr.append(tbl_header)


def main() -> None:
    doc = Document(SOURCE)
    matched = set()
    for paragraph in doc.paragraphs:
        old = paragraph.text.strip()
        if old in REPLACEMENTS:
            replace_paragraph_text(paragraph, REPLACEMENTS[old])
            matched.add(old)
    missing = set(REPLACEMENTS) - matched
    if missing:
        sample = "\n".join(sorted(missing)[:5])
        raise RuntimeError(f"Missing {len(missing)} expected paragraphs:\n{sample}")

    rebuild_two_by_two_table(doc)
    revise_mechanism_figure_placeholder(doc)
    improve_accessibility(doc)
    doc.core_properties.title = "EBSFFormer：专家行为引导空间—频率协同Transformer"
    doc.core_properties.subject = "中文论文初稿：专家行为主线局部修订"
    doc.save(OUTPUT)
    print(f"saved={OUTPUT}")
    print(f"paragraph_replacements={len(matched)}")


if __name__ == "__main__":
    main()
