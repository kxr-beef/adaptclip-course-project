# 样例验收

## A核对结果

结论为通过。输入取自main提交7589d4e，C提供screw零样本及4-shot、seed10的样例。

- 两组各160张图，均为41正常、119异常，ID、路径、标签对应，两组顺序一致。
- 四个独立参考137、125、292、207各160行，共640行，均可按图片ID关联。
- 所有评分字段有限且在0～1内，指标输出为百分数、差值为百分点，字段足够支持下一轮A整图评分对照。
- 热图max及三种Top均值全部可读取并生成5种评分方法的结果。各图满足max≥Top0.1%均值≥Top0.5%均值≥Top1%均值。
- 核对导出代码与说明，Top像素数为269、1342、2684，使用已平滑热图及float64均值。原始服务器热图未在本机重新计算，该部分依据代码审阅与C的运行记录。
- 零样本I-AUROC/I-AUPR为85.8577577%/93.8389341%，4-shot为84.2590695%/93.3811080%，与已发布统一指标误差小于1e-9个百分点。
- Windows检出后的CSV换行符为CRLF，直接文件哈希与服务器LF文件不同；仅将CRLF还原为LF后，两份CSV的SHA256均与C记录一致。核验脚本明确记录了该转换。

运行命令如下。第二条输出目录已存在时，换用新目录。

```sh
python diagnosis/check_A_sample.py
python diagnosis/analyze_image.py --input diagnosis/sample/image_scores.csv --out diagnosis/sample/A_analysis
```

机器记录见A_checks.json，逐组结果见A_analysis/image_score_comparison.csv。样例仅核验接口和数值，不据此选择Top比例或确定改进结论。

## B 核对结果

**通过。** C 的 screw 零样本与 4-shot seed 10 样例满足排序、分歧和案例筛选要求，无需补字段。首次检查使用 `7589d4edfaac08541c2b3cd452a6595b43344768`。合入 A 的记录后，在 `bfba8aeff2a212726791d8e998883a5cfbb8df66` 复跑，5 份 CSV 和 SVG 图与首次输出逐字节一致。输入与脚本哈希见 [B_run.json](../B_sample/B_run.json)。

| 检查项 | B 端结果 |
|---|---|
| 图片与参考关联 | 320 行整图记录，每组 160 张，41 正常、119 异常。按类别与 query_id 关联，两组的 ID、路径、标签和测试顺序一致。两份 CSV 的 SHA256 与 C 的记录一致。 |
| 单参考分数 | 137、125、292、207 各 160 行。逐图可读 4 个独立参考分数，均在 0–1，6 对参考的整图平均绝对差与 PR #5 一致。 |
| 重复与缺失 | 原组保留参考槽位。计算分歧时按参考 ID 去重，取样本标准差（ddof=1），不足两个独立参考记缺失。真实样例没有重复参考，此规则用人工数据验证。 |
| [整图指标](../B_sample/B_metric_checks.csv) | 零样本 I-AUROC / I-AUPR 为 85.857758% / 93.838934%，4-shot 为 84.259069% / 93.381108%。与统一表最大绝对差约 7.11 × 10⁻¹⁴ 个百分点。 |
| [配对排序](../B_sample/pair_changes.csv) | 4,879 对中改善 556、退化 634、不变 3,689。异常分高记 1，同分记 0.5，低记 0。净变化 (556 − 634) / 4,879 × 100 = −1.598688 个百分点，与 I-AUROC 变化一致。 |
| [逐图分歧](../B_sample/reference_disagreement.csv)与[分组汇总](../B_sample/disagreement_summary.csv) | 160 张图的分歧逐一复核，低、中、高三档分别为 54、53、53 张，异常占比分别为 92.59%、75.47%、54.72%。各档标签构成不同，仅凭该样例不能确定分歧能否预测退化。 |
| [案例清单](../B_sample/case_requests.csv) | 正常与异常各选退化 2 张、改善 1 张。6 个 ID 均能唯一关联原始清单中的路径和标签。只核对了索引，未查看原图。全量分析后再给 C 正式提图清单。 |

![各分歧档的逐图平均排序变化，单位为百分点](../B_sample/disagreement.svg)

### B 复现命令与测试记录

在仓库根目录执行，实测 Python 3.9.6。测试文件没有直接运行入口，需用 unittest 发现并执行用例。

```sh
python3 -B -m unittest discover -s diagnosis -p 'test_reference.py' -v
python3 diagnosis/analyze_reference.py sample --out diagnosis/B_sample
```

本次 **6 项测试全部通过**，运行记录如下。

```text
test_cases (test_reference.ReferenceTest) ... ok
test_half_credit (test_reference.ReferenceTest) ... ok
test_one_label (test_reference.ReferenceTest) ... ok
test_range (test_reference.ReferenceTest) ... ok
test_refs (test_reference.ReferenceTest) ... ok
test_synthetic_pipeline (test_reference.ReferenceTest) ... ok

----------------------------------------------------------------------
Ran 6 tests in 0.112s

OK
```

## 交接状态

A、B 均已通过样例验收，当前没有阻碍全量导出的待修正问题。三人确认后，由 C 按同一格式扩展到 screw、bottle、grid 三类完整小表。
