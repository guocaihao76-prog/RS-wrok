# 频域引导图像超分辨率论文与代码

整理时间：2026-07-28

目录结构：

- `code/`: 官方代码仓库
- `papers/`: 已成功下载并通过 PDF 读取校验的公开论文
- `logs/failed_pdf_downloads/`: IEEE 直连失败时返回的网页残片，用于追踪原因

## 下载结果

| 模型/论文 | 级别 | 代码目录 | PDF 状态 | 论文/页面链接 |
| --- | --- | --- | --- | --- |
| FreqFormer: Exploiting Frequency Transformer for Lightweight Image Super-Resolution | IJCAI 2024 | `code/FreqFormer` | 已下载：`papers/FreqFormer_IJCAI2024.pdf` | https://www.ijcai.org/proceedings/2024/0081.pdf |
| Image Super-Resolution via Efficient Transformer Embedding Frequency Decomposition With Restart, FDRNet | IEEE TIP 2024 | `code/FDRNet` | 当前网络下 IEEE PDF 返回非 PDF，未保存为论文；页面残片在 `logs/failed_pdf_downloads/FDRNet_TIP2024.pdf.part` | https://ieeexplore.ieee.org/document/10643469 |
| FABNet: Frequency-Aware Binarized Network for Single Image Super-Resolution | IEEE TIP 2023 | `code/FABNet-PyTorch` | 当前网络下 IEEE PDF 返回非 PDF，未保存为论文；页面残片在 `logs/failed_pdf_downloads/FABNet_TIP2023.pdf.part` | https://ieeexplore.ieee.org/document/10314443 |
| Two-Stage Spatial-Frequency Joint Learning for Large-Factor Remote Sensing Image Super-Resolution, TSFNet | IEEE TGRS 2024 | `code/TSFNet_RSISR` | 当前网络下 IEEE PDF 返回非 PDF，未保存为论文；页面残片在 `logs/failed_pdf_downloads/TSFNet_TGRS2024.pdf.part` | https://ieeexplore.ieee.org/document/10411925 |
| Frequency-Assisted Mamba for Remote Sensing Image Super-Resolution, FMSR/FreMamba | IEEE TMM 2024 / arXiv 开放版 | `code/FreMamba` | 已下载：`papers/FMSR_FreMamba_TMM2024_arxiv.pdf` | https://arxiv.org/pdf/2405.04964 |
| WaveMixSR: Resource-Efficient Neural Network for Image Super-Resolution | WACV 2024 | `code/WaveMixSR` | 已下载：`papers/WaveMixSR_WACV2024.pdf` | https://openaccess.thecvf.com/content/WACV2024/papers/Jeevan_WaveMixSR_Resource-Efficient_Neural_Network_for_Image_Super-Resolution_WACV_2024_paper.pdf |
| Large Kernel Frequency-enhanced Network for Efficient Single Image Super-Resolution, LKFN | CVPRW/NTIRE 2024 | `code/LKFN` | 已下载：`papers/LKFN_CVPRW2024.pdf` | https://openaccess.thecvf.com/content/CVPR2024W/NTIRE/papers/Chen_Large_Kernel_Frequency-enhanced_Network_for_Efficient_Single_Image_Super-Resolution_CVPRW_2024_paper.pdf |
| SwinFIR: Revisiting the SwinIR with Fast Fourier Convolution and Improved Training for Image Super-Resolution | arXiv 2022 | `code/SwinFIR` | 已下载：`papers/SwinFIR_arxiv_2208.11247.pdf` | https://arxiv.org/pdf/2208.11247 |

## PDF 校验

已下载的 5 个 PDF 均能被 PDF 解析库正常读取：

| PDF | 页数 |
| --- | ---: |
| `FreqFormer_IJCAI2024.pdf` | 9 |
| `FMSR_FreMamba_TMM2024_arxiv.pdf` | 14 |
| `WaveMixSR_WACV2024.pdf` | 9 |
| `LKFN_CVPRW2024.pdf` | 10 |
| `SwinFIR_arxiv_2208.11247.pdf` | 14 |

## 说明

FDRNet、FABNet、TSFNet 三篇 IEEE 论文的页面和 DOI 已确认，但在当前网络环境中 IEEE PDF 接口返回的是 HTML/防抓页面，不是 PDF 文件。因此没有把这些内容伪装成论文 PDF。若之后使用学校/机构网络或 IEEE 登录会话访问，建议从上表的 IEEE 页面重新下载。
