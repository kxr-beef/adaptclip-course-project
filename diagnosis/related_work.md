# 相关工作 · B 的参考可靠性诊断

| 原文 | 研究要点 | 对当前实验的启发与边界 |
|---|---|---|
| [InCTRL，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhu_Toward_Generalist_Anomaly_Detection_via_In-context_Residual_Learning_with_Few-shot_CVPR_2024_paper.pdf) | 用少量正常图在图像和局部层面建模残差，辅助未见类别的异常检测。 | 将整图退化和局部定位分开报告。参考选择造成的整图排序变化还需用单参考分数验证。 |
| [AnomalyNLP，Electronics 2025](https://www.mdpi.com/2079-9292/14/20/4016) | 研究少样本工业异常检测中支持样本标注噪声对提示学习的影响。 | 支持集质量值得检查。我们的输入是正常参考图，排序退化本身不能证明图片有标注错误。可以请 C 检查极端案例中的姿态和背景差异。 |
| [Deep Ensembles，NeurIPS 2017](https://papers.nips.cc/paper/7219-simple-and-scalable-predictive-uncertainty-estimation-using-deep-ensembles.pdf) | 通过多个模型的预测分布估计预测不确定性。 | 本实验固定同一模型，仅更换参考，因此标准差度量参考敏感性。不同参考可能一起产生同方向错误，低分歧不能直接解释为高置信度。 |
| [QMF，ICML 2023](https://proceedings.mlr.press/v202/zhang23ar.html) | 研究不同质量模态的动态融合及其相对静态融合的条件。 | 若参考分歧确能预示退化，可将固定融合与逐图降权对照。零样本和少样本共享特征，不能直接套用多模态的理论保证。 |

## 讨论前要检验的事

先按类别、shot 和种子分别检查分歧与排序变化，再按正常、异常拆开。两个参考时样本标准差等于分数绝对差除以 √2，四个参考中重复的槽位不能提供额外证据。若未来设计动态权重，应保留零样本、原始少样本、固定权重和缺失分歧回退对照。参数与回退规则在辅助数据上确定，当前三个类别只做开发诊断。

## 三类完整表带来的验证问题

[WinCLIP+（CVPR 2023）](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf) 用正常参考的多尺度局部特征匹配补充语言引导评分。它提示我们区分局部匹配和整图融合。当前 [B 的结果](results/B_findings.md) 显示螺丝高分歧档中正常与异常图的退化率方向相反。等 A 的分支表到位后，可对同一 ID 检查 PQ、分支均值及热图峰值各自改变了哪些排序。参考间标准差只能刻画对参考选择的敏感性，权重是否有效仍需独立验证。

## B2 · 从局部定位到整图排序

- [AnomalyDINO，Damm 等](https://arxiv.org/abs/2405.14529) 用局部特征相似度同时做少样本异常定位与整图判断。对照 [螺丝头划痕](cases/B_case_findings.md)，可分别检查局部匹配是否把缺陷排在背景之前，以及图级证据能否把该图排在正常图之前。这两个次序可以向相反方向变化。
- [PALADIN，CVPR 2026 VAND Workshop](https://openaccess.thecvf.com/content/CVPR2026W/VAND/papers/Basaran_PALADIN_Prompt-Aligned_Localization_and_Anomaly_Detection_with_DINOv3_CVPRW_2026_paper.pdf) 在图像评分环节汇总热图最高一部分像素的均值。网格边界存在孤立响应，适合将此类汇总与峰值对照；小胶渍和窄划痕又可能被大范围平均稀释。B2 的最高 1% **标注占比**使用真值做定位检查，与推理时只用预测分数的 Top 均值用途不同。
- [QMF，ICML 2023](https://proceedings.mlr.press/v202/zhang23ar.html) 探讨按输入质量动态融合的条件。结合 [A 的分支对照](results/A_component_findings.md)，grid__glue__008 的峰值排序较强，screw__manipulated_front__002 则是分支均值排序较强。可以在辅助集检验分支间排序冲突是否比单参考标准差提供更多信息。各分支共享模型，不能直接假设多模态方法的保证成立。
