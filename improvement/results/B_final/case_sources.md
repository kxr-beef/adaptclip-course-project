# 案例来源与使用范围

[案例表](case_analysis.csv) 只引用 MVTec AD 的相对路径、类别、测试标签和评分。每个案例两行，按 category、shot、seed、query_id 连接下列资料。label＝1 为异常，0 为正常。reference_paths 保留抽样顺序和重复槽位。

| 范围 | A 的分支分数与权重 | C 的实际参考 | C 的原热图记录 |
|---|---|---|---|
| 开发 | [逐图表](../development/per_image.csv) | [参考表](../../data/development/reference_positions.csv) | [路径与哈希](../../data/development/original_metrics.csv) |
| 独立 | [逐图表](../heldout/per_image.csv) | [参考表](../../data/heldout/reference_positions.csv) | [路径与哈希](../../data/heldout/original_metrics.csv) |

开发案例沿用 [B 开发报告](../../B_development.md) 的网格和瓶子配对。新三类取金属螺母中 I-AUROC 增幅最大的组、晶体管中降幅最大的组，在各组严格翻转的配对中取异常分数减正常分数的变化绝对值最大者。同值时依次取较小的 shot、seed 及字典序较早的异常和正常 ID。选例仅说明机制，不代表变化频率。

本轮未查看、提取或发布案例图片，无新增提图请求。原图、mask 与预测数组留在服务器，公开使用许可未核实。报告不作图像外观或缺陷定位推断。若论文需要展示图片，须先核实数据集和素材使用条件，再按案例表的组号和 ID 关联原图及预测。四种少样本方法各组共用一份热图。
