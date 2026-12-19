# B1｜PQ 整图自适应融合独立评测

**B 端六组样例通过。已从 B 端完成 A 分支交叉复核及 C 的数据交接检查，尚未选择 λ。** 最新结果见 [G 与 V 交接记录](B_handoff.md)。sample_B.json 的 pending 记录的是取得 A 分支之前的状态。 本轮只使用 screw、grid、bottle 的 2/4-shot、seed 10 共 642 条分支记录，以及三类各一组共 321 条零样本记录。零样本的 10 是原目录编号。实验未训练模型、未改写热图、未访问新检验类别的标签。

## 验收依据

基准提交 `71d1bacbb047e309598b3fc34d4c31fc30518af0`。输入为 [C 的组件表](../diagnosis/data/component_scores.csv)、[冻结逐图表](../diagnosis/data/image_scores.csv)、[统一指标](../server_baselines/run/per_group.csv)、C 的清单及 [前轮配对结果](../diagnosis/results/B_full/pair_changes.csv)。[运行记录](checks/sample_B.json)列出输入哈希、各组参考路径、误差及热图来源摘要；跨平台核对文本 SHA-256 时先将 CRLF 还原为 LF。

| 检查项 | 结果 |
|---|---|
| 输入一致性 | 642 条分量的 ID、相对路径、标签、顺序、最终分数、热图最大值和原预测一致。六组有序参考与原清单一致 |
| 原公式与 λ=0 | 相对保存分数的最大绝对误差 4.96 × 10⁻⁸，低于 2 × 10⁻⁶。六组两项整图指标均恢复 |
| 统一整图指标 | 含零样本共九组 I-AUROC、I-AUPR，最大差 7.11 × 10⁻¹⁴ 个百分点 |
| 排序变化 | 六组原少样本对零样本的改善、退化、持平和半分计数与上一轮一致。96 个配对对照中最大恒等式误差 1.34 × 10⁻¹⁴ 个百分点以内 |
| 额外复核 | [独立脚本](crosscheck_B.py)从原始分量重算权重和调和平均，用 scikit-learn 校验 51 行、102 个指标，[最大差](checks/sklearn_B.json) 5.69 × 10⁻¹⁴ 个百分点以内 |

## 样例观察

下表单位为 I-AUROC 百分数。原少样本使用冻结分数。λ=0 在这六组与原少样本指标一致。所有行均只有一个种子，因此样本标准差留空。

| 类别 | shot | 零样本 | 原少样本 | 去 PQ 整图 | 固定 1/6 | λ=1 | λ=3 | λ=5 | λ=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| screw | 2 | 85.86 | 82.91 | 82.82 | 82.99 | 82.97 | 82.78 | 82.80 | 82.74 |
| screw | 4 | 85.86 | 84.26 | 85.20 | 84.73 | 84.65 | 84.98 | 85.16 | 85.18 |
| grid | 2 | 98.91 | 91.23 | 98.33 | 95.49 | 94.07 | 97.41 | 97.99 | 98.50 |
| grid | 4 | 98.91 | 96.24 | 99.00 | 98.33 | 97.41 | 98.58 | 98.83 | 98.75 |
| bottle | 2 | 90.71 | 99.13 | 99.13 | 99.13 | 99.13 | 99.13 | 99.13 | 99.13 |
| bottle | 4 | 90.71 | 99.29 | 99.29 | 99.29 | 99.29 | 99.29 | 99.29 | 99.29 |

- **减轻退化和消除退化要分别报告。** 原方法与五个 λ 的 I-AUROC 均有 4/6 组低于零样本。固定 1/6 同样为 4/6，但退化组平均降幅由 3.73 降至 2.00 个百分点。仅看组数会错过幅度变化。
- **不能把改善都归于动态权重。** 网格两组直接去除 PQ 整图项也有明显改善。螺丝的两档结果不同，2-shot 甚至随部分 λ 略降。瓶子在这两组的 I-AUROC 不变，不代表各图分数不变或其他种子没有风险。
- **不据此选参数。** B2 仅用 carpet、capsule 的 18 个少样本组，类别、shot、seed 等权，平均 I-AUROC 最大者入选，同分取较小 λ。若为 0，按无收益记录。冻结前不使用 leather、metal_nut、transistor 的标签。

## 结果表与统计规则

- [逐组结果](checks/B_tables/per_group.csv)包含 3 条零样本及 6 × 8 条少样本结果。三个对照为 original、no_pq、fixed，另有五个 adaptive 候选。整图分数为 0–1，指标为 %，变化以百分点计。零样本不重复计数。像素指标直接沿用对应分组的冻结结果，核对了统一 CSV/JSON、热图来源哈希及 C 的逐位一致性记录。没有在本机重新加载服务器热图。
- [分组汇总](checks/B_tables/summary.csv)按类别、shot、方法汇总，样本标准差用 ddof=1。只有一个种子时无法估计波动，空值不等于零。
- [退化统计](checks/B_tables/degradation.csv)分别按 I-AUROC 和 I-AUPR 计算相对零样本的退化。ALL 行统计六组。降幅取正，仅对严格下降的组取平均和最大值，未下降时留空。
- [配对变化](checks/B_tables/pair_changes.csv)分别对照零样本与原少样本。每对正常/异常图比较异常分数，异常图更高得 1，同分 0.5，否则 0。改善、退化计对数，半分列为其中子集。净得分除以总对数乘 100 等于 I-AUROC 变化。I-AUPR 按分数降序、同分整体进入，从召回 0、精确率 1 开始做梯形积分，非插值 AP 不参与选择。

## 复现与 A 端交接

在仓库根目录运行。主程序与测试使用 Python 3.9+ 标准库。输出目录必须尚不存在，以免覆盖已有实验。复跑记录中的 HEAD 会随检出版本变化。

```bash
python3 -B -m unittest discover -s improvement -p test_evaluate.py -v
python3 -B improvement/evaluate.py --out improvement/B_replay
# 可选。只用于额外交叉验证
uv run --no-project --with scikit-learn==1.10.0 python -B improvement/crosscheck_B.py improvement/B_replay
```

[12 项测试](checks/tests_B.txt)包括半分并列、手算梯形面积、近似同分、非法输入、零分母、固定权重、五个 λ 边界、样本标准差、缺失/错位和模拟交接。[主脚本](evaluate.py)输出 sample_B.json 和五份 CSV。本地归档把四张小型统计表放在 checks/B_tables/；逐图核对表 oracle.csv 可按上面命令生成，不必上传。

**G 节点备用接口**。实际核对已由 check_handoff_B.py 直接读取 A 的原生输出。B 的建议宽表按以下字段交接，保留组内原顺序与完整精度。分数误差门槛为 2e-6，指标误差门槛为 1e-6 个百分点。即使分数误差很小，发生临界换序也应查明。参考槽位应使用同一份 C 清单。

```text
category,shot,seed,query_id,query_relative_path,label,visual_score,textual_score,pq_score,map_max,b,d,original_formula,no_pq,fixed,w_0,adaptive_0,w_1,adaptive_1,w_3,adaptive_3,w_5,adaptive_5,w_10,adaptive_10
```

```bash
python3 -B improvement/evaluate.py --a-scores /path/to/A_sample.csv --out improvement/B_joint
```

如 A 的字段不同，先适配列名或长宽格式，保留 A 的原值。禁止使用 B 的 oracle.csv 作为 A 的独立输出。当前脚本刻意限制在六组样例，后续待 C 的新增数据结构确认后再扩展输入检查。理论动机与反例见[相关工作](related_work.md)。
