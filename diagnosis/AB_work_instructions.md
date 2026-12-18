# A、B本轮工作指令

共同输入为main提交9e1ddf0中的diagnosis/data两张完整表、manifest、server_baselines统一指标和fusion_inputs参考槽位。当前三个类别用于开发诊断，结论限定在这些数据上。

## A在本地

比较原整图分数、热图max、Top0.1%/0.5%/1%均值的I-AUROC/I-AUPR。每个类别、shot、seed单独计分，再按种子汇总均值与样本标准差。先确认original_score恢复已发布统一指标。

```sh
python diagnosis/analyze_image.py --input diagnosis/data/image_scores.csv --out diagnosis/results/A_recheck
```

out选新目录。正式交付已在main的results/A_image及results/A_findings.md中。

本次已重新运行全部30组，生成150条方法比较、60条汇总，与已发布两张A结果表逐字段一致。当前整图评分对照已完成，不需要再次从服务器提取这批数据。

结果支持继续拆开整图融合。网格4-shot原I-AUROC为95.043%，热图max为98.385%，Top0.5%为99.192%。螺丝4-shot原值82.654%，max82.763%，Top0.5%降至77.837%，瓶子则原值99.444%、Top0.5%为99.709%。三类表现不同，不能据此选一个测试集最优比例作为正式算法。

A现在向C发送下节需求，等待分支小表后比较分支平均、热图max和原最终融合。无需等待B完成分歧分析；两条线并行。

## A发给C的中间分数需求

请读取或补存screw、bottle、grid，seed10，2/4-shot，共6组。先做grid、4-shot、seed10，验收通过后处理其余组。

输出diagnosis/data/component_scores.csv，每行包含category、shot、seed、query_id、query_relative_path、label、visual_score、text_score、pq_score、branch_mean、map_max、reconstructed_score、saved_original_score。

visual/text为softmax后异常通道，pq为每层softmax异常通道的四层平均，branch_mean=(visual+text+pq)/3。map_max使用平滑后的最终热图。reconstructed_score按原实现计算branch_mean与map_max的调和平均。

先读已有文件。缺少时对同权重、同预处理、同参考顺序的模型增加中间量导出，保持原计算。保存新的输出目录。比较重建分数与本次重跑最终分数，再比较重跑与冻结原分数，分别报告最大绝对误差；检查重跑热图与原热图的一致性。若不一致，定位原因后再继续，不把不同运行的量直接混成一组。

提交component_scores.csv、component_checks.json、component_manifest.json、提取/补算脚本和命令。记录输入路径、哈希、版本、样本数与资源使用。完成这6组及检查后暂停，等A分析。

## B在本地

请使用完整数据执行排序变化与参考分歧分析。先运行6项测试，再运行data模式，out选新目录。无需开启全量pair_details导出，汇总和逐图记录已足够第一轮判断。

```sh
python -m unittest discover -s diagnosis -p test_reference.py -v
python diagnosis/analyze_reference.py data --input diagnosis/data --out diagnosis/results/B_full
```

检查30组原指标回算、27组少样本的改善/退化配对，以及净配对变化能否解释AUROC差值。对18组2/4-shot分析独立参考分数的分歧，先去重，独立参考少于2张记缺失。

解释分歧与逐图排序变化的关系，同时报告正常/异常数量，避免把异常比例差异当作可靠度关系。相关不明显时明确记录。不要根据结果修改分组规则后只保留更理想的一版。

交付B_full中的B_run.json、B_metric_checks.csv、pair_changes.csv、reference_disagreement.csv、disagreement_summary.csv、case_requests.csv和图。更新diagnosis/results/B_findings.md，区分此前preview、样例分析和本轮完整分析。

把case_requests.csv交给C，要求按清单提取原图、mask、零样本和对应少样本热图。案例按脚本的既定选择规则，保留ID与选择原因；没有某种方向的案例时如实注明。C可以在处理A的6组任务之外独立提取图片。

等待图片时补充参考可靠度、预测分歧和自适应融合相关工作。拿到图片后写cases说明，指出哪些现象支持或不支持候选方法。

## 汇合

A拿到分支小表完成component_comparison，B完成完整分歧分析和案例后，三人共同选择主改法与辅助验证数据。当前不按单个类别最佳成绩定公式，不启动新参数大规模搜索。

所有新增产物用独立分支与PR提交。仓库根规则可能忽略results目录，小型CSV/JSON和报告确需提交时逐文件git add -f；避免对整个目录强制加入大型数组。
