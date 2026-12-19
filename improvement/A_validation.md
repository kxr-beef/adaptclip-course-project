# A：辅助验证选参

按预定方案，仅使用 carpet、capsule 的18组少样本结果（每类1/2/4-shot，各3个种子，2241条图次）。每组独立计算指标，18组等权平均。采用未舍入的 I-AUROC 选择，完全同分取较小 λ。C 的辅助输入完整性复核通过。

| λ | I-AUROC (%) | I-AUPR (%) |
| --- | ---: | ---: |
| 0 | 96.9507 | 99.3073 |
| 1 | 97.0682 | 99.3332 |
| 3 | 97.2122 | 99.3694 |
| 5 | 97.2920 | 99.3894 |
| 10 | 97.3740 | 99.4087 |

按预定规则，A 选择 λ=10，较原少样本 I-AUROC 提高0.4233个百分点，I-AUPR 提高0.1014个百分点。固定1/6为97.2056% / 99.3698%，去PQ整图为97.3895% / 99.4119%。去PQ在辅助类别上略优于自适应，因此尚不能证明动态权重优于所有对照。λ=10为候选上界，按预定规则停止搜索。

本阶段仅确定A建议参数，B独立核对后再合并 frozen.json。独立检验类别尚未用于计算，像素指标沿用对应少样本原热图指标。

复现：python -B improvement/select_lambda.py --out improvement/results/validation_replay

结果文件：results/validation/candidates.csv、per_group.csv（含零样本及全部对照）、weights.csv、proposed_config.json。
