# 分支可靠性与自适应融合：B1 评测依据

本轮设 b=(v+t)/2，冲突 d=|p−b|，PQ 整图权重 w=exp(−λd)/3。d 衡量同一图片的两个分支输出之差，上一轮标准差衡量更换参考图后的敏感性。两者都无法仅靠数值大小识别谁判断正确。下列研究为实验设计提供依据，未直接验证本项目的指数权重公式。

| 原文 | 可借鉴的方法或条件 | 本轮怎样验证 |
|---|---|---|
| [Zhang 等，Provable Dynamic Fusion for Low-Quality Multimodal Data，ICML 2023](https://proceedings.mlr.press/v202/zhang23ar.html) | 讨论动态融合优于静态融合的条件，强调不确定性估计与分支损失之间的关系。 | 比较固定 1/6、去 PQ 和动态权重。若直接减小 PQ 贡献已取得相近效果，不能将收益全部归因于自适应机制。 |
| [Zou 等，CoRiM，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zou_CoRiM_Conflict-driven_Risk_Minimization_for_Dynamic_Multimodal_Fusion_CVPR_2026_paper.pdf) | 同时考察融合分布的不确定性、分支自身置信度和对最终共识的一致性。 | 当前规则仅使用绝对差，默认 b 是锚点。尤其要记录 PQ 原本提供正确补充、降权后反而退化的正常/异常配对。 |
| [Guo 等，On Calibration of Modern Neural Networks，ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | 神经网络置信度可能与实际正确率不匹配，文中分析了温度缩放等校准方法。 | 三路输出同在 0–1 不等于同样校准。报告分歧和权重时要保留尺度差异这一替代解释。本轮不额外拟合温度或改变预定公式。 |
| [Jeong 等，WinCLIP，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf) | WinCLIP+ 结合语言引导信号与正常参考图的局部匹配证据。 | 区分 PQ 整图降权和删除参考信息。即使 w=0，热图 m 仍含参考信息，因此 no_pq 不能当作零样本。 |

## 从现有案例推导的检查

[上一阶段案例](../diagnosis/cases/B_case_findings.md)中，grid__glue__008 的热图峰值排序较强而分支均值较弱，screw__manipulated_front__002 的方向相反。整图分支改善也可能被局部峰值限制。建议在冻结参数后，按既有配对规则同时列出改善和退化样本，追踪 p、b、d、w、m 与最终分数，比较同一对图片调整前后的顺序。标签仅用于计分与事后解释。

三条分支共享模型与输入，不能直接套用独立模态上的保证。[六组样例](B_evaluation.md)只做实现核验，正式结论要依据冻结后的独立新类别结果。
