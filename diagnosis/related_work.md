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
