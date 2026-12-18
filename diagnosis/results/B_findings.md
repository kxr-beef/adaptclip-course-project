# B · 参考分歧与整图排序变化

**初步判断**　不宜仅凭一组参考的平均分差决定是否降低参考权重。三类产品对参考图的反应不同，当前证据只能定位哪些组值得追查，尚不能判断单张测试图的参考分歧能否预测排序退化。

## 已有证据

来自服务器统一评测的 3 个零样本组与 27 个少样本组，种子 10、20、30。每个类别都使用同一个零样本组。表中为三个种子相对零样本的 I-AUROC 平均变化，单位为百分点。没有使用早期 CPU 五种子预测。

| 类别 | 1-shot | 2-shot | 4-shot | 9 个少样本组 |
|---|---:|---:|---:|---|
| screw | −11.83 | −6.55 | −3.20 | 全部下降 |
| grid | −6.74 | −5.71 | −3.87 | 全部下降 |
| bottle | +8.36 | +8.52 | +8.73 | 全部上升 |

![各组相对零样本的整图 AUROC 变化，点为各个种子，条形为平均值](../B_preview/net_changes.svg)

[逐组净变化](../B_preview/net_changes.csv) · [服务器统一指标](../../server_baselines/run/per_group.csv) · [参考分差原表](../../fusion_inputs/records/distributions/group_reference_disagreement.json)

- **优先核对 screw 4-shot**。seed 10、20、30 的独立参考两两整图分数平均绝对差依次为 0.03353、0.03331、0.03261（0–1），I-AUROC 变化分别为 −1.599、−0.061、−7.952 个百分点。分差最小的一组退化最多。seed 30 仅有 3 张独立参考，其他两组有 4 张。三次观察不足以解释因果。
- **先核对净变化，再区分改善与退化**。screw 4-shot seed 10 有 41 × 119 = 4,879 个对立标签配对，净得分 −78。可能同时发生大量改善和退化，不能把这个值说成“正好有 78 对退化”。净得分等于配对数乘 I-AUROC 变化（0–1），按半分网格还原并反验。
- **重复与缺失**。据[槽位清单](../../fusion_inputs/records/reference_positions.csv)，screw 2-shot seed 30 仅有 screw__037，160 张图的分歧均应缺失。三类 4-shot seed 30 各有 3 张独立参考。原组分数保持原样。18 组中 17 组可分析分歧，预期 1,926 条逐图记录中有 1,766 条有效。1-shot 无多参考分歧。

## C 的样例验收清单

提供 `diagnosis/sample/image_scores.csv` 和 `single_reference_scores.csv`，建议测试图相对路径字段用 `query_relative_path`。保留小数原精度和 query_id 前导零。样例的 checks.json 需另记输入预测路径或哈希、导出版本、顺序和 Top 算法。当前数值是预期检查值，尚未收到 C 的表。

| screw 组别 | 行数 | I-AUROC % | I-AUPR % |
|---|---:|---:|---:|
| 0-shot seed 10 | 160 | 85.85775774 | 93.83893409 |
| 4-shot seed 10 | 160 | 84.25906948 | 93.38110804 |

单参考表应有 640 行，参考依次为 screw__137、screw__125、screw__292、screw__207。核对原图路径、标签、顺序及参考 ID 后，按整图分数降序处理整块同分，PR 曲线从召回率 0、精确率 1 起做梯形积分，与统一表误差不超过 0.000001 个百分点。脚本检查 Top 均值单调性，脚本无法从小表证明导出端取了正确数量的像素，需另查 C 的提取实现。

## 收表后执行

在仓库根目录使用 Python 3.9+ 标准库。输入基准提交 `d6491b32c0296c210c929e9355be49a5e7f45ec3`。[输入哈希和命令](../B_preview/B_run.json) · [分析入口](../analyze_reference.py) · [测试](../test_reference.py)

```bash
python3 -B -m unittest discover -s diagnosis -v
python3 diagnosis/analyze_reference.py preview
# 收到样例后运行，结果单独放在 diagnosis/B_sample
python3 diagnosis/analyze_reference.py sample
# 样例通过、C 导出完整两表后运行
python3 diagnosis/analyze_reference.py data
```

完整输入位于 `diagnosis/data/`，预期整图表 3,210 行、独立参考表 3,371 行。每次输出 B_run.json 记录版本、哈希及案例缺额。可加 `--pairs --out /tmp/b-pairs` 在本地保存每一对的 ID、两路得分和差值。默认仅落盘小表，正式结果放在 `diagnosis/results/`。

1. **排序**。异常分数高于正常记 1，同分记 0.5，低于正常记 0。少样本减零样本，正负分别计入改善和退化，半分单列。每组验证平均差等于 I-AUROC 变化，见 pair_changes.csv；原指标检查见 B_metric_checks.csv。
2. **分歧**。每图对去重后的单参考分数取样本标准差（ddof=1），不足两张填空。每张图的排序变化取与所有相反标签图配对的平均差 × 100，见 reference_disagreement.csv。同一对分别贡献给两张图，不把配对强行归入某个分歧组。
3. **分组**。每个类别、shot、seed 内以第 ⌈n/3⌉ 和 ⌈2n/3⌉ 个有序值为上界，并列留在同一档。空档不报，缺失单列。disagreement_summary.csv 和 disagreement.svg 给出实际分组。仅含一种标签时组内 AUROC 留空。优先比较各档内正常和异常图分别的 mean_delta_pp，并核对异常比例。若高分歧档跨种子、同标签下仍更常退化，才有理由进一步验证按分歧降权。若只有总体均值有差距，先排查标签构成。重复使用同批测试图，不把跨种子记录视为独立样本。
4. **案例**。case_requests.csv 固定在每类 4-shot seed 10，正常与异常各取退化最大 2 张、改善最大 1 张，按 query_id 字符串升序打破平局。零变化不入选。不足时不补位。排名指相对于另一类的变化，无阈值不称误报或漏检。收到 C 的同色标图片后再解释区域变化。

当前尚无逐图表和案例图。人工数据仅用于测试，没有写入真实结果。参考文献和对照建议见[相关工作](../related_work.md)。
