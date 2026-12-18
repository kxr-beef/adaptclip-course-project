# C 组服务器样例：字段说明与交接

本次仅导出 **screw 的 0-shot 与 4-shot / seed 10**，不重新推理、不改变基线、不对热图改分方案选参。样例提交至 C 独立分支；**等待 A、B 在 PR 中确认字段、顺序、单位与原指标后再生成三类完整表**。A 未提出分支中间分数需求、B 未给案例清单时，不补算分支也不提取图片。

## 输出

| 文件 | 行数（不含表头） | 顺序 |
| --- | ---: | --- |
| [sample/image_scores.csv](sample/image_scores.csv) | 320 | 先 0-shot，再 4-shot / seed 10；每组按螺丝原测试顺序 160 行。0-shot 的 seed 字段为原保存目录的 10，不是参考抽样种子。 |
| [sample/single_reference_scores.csv](sample/single_reference_scores.csv) | 640 | 按实际槽位首次出现的参考顺序 137、125、292、207，每个参考按同样的 160 张原测试顺序。 |
| [sample/checks.json](sample/checks.json) | — | 标签与顺序、输入文件路径和 SHA-256、统一指标回算、两表行数、代码版本、命令和输出哈希。 |

服务器导出耗时 **0.80 秒**（CPU，只读已有预测）。原整图分数复算：0-shot 的 I-AUROC / I-AUPR 为 **85.857758% / 93.838934%**，4-shot 为 **84.259069% / 93.381108%**；与已发布统一结果的最大绝对差为 `1.11e-14` 个百分点。

## 字段与单位

- **两表关联**：用 `category + query_id` 连接；`query_id` 形如 `screw__scratch_neck__002`，由类别、测试子目录（缺陷类型或 `good`）和文件名生成。不同缺陷类型下同名文件是不同图片。`query_relative_path` 是数据集根目录相对路径；已验证与 ID 一一对应。不要用文件名或 CSV 行号跨表连接。
- **基线表**：`category`、`shot`、`seed` 表示原预测组；`label` 为 0 正常、1 异常（41/119）。`original_score` 是原模型保存的整图异常分数，`map_max` 是最终热图的最大值，`top_0p1_mean`、`top_0p5_mean`、`top_1_mean` 分别是最高 0.1%、0.5%、1% 像素的均值。
- **Top 均值**：每张图使用已经带原平滑的最终 518×518 热图，不再缩放、归一化或重平滑。对每个比例 `p` 取最大 `max(1, ceil(p × 518 × 518))` 个像素，分别为 **269、1342、2684** 个；用分区选择和 float64 累计。包含正常图。像素同分时只看数值，不另选位置。
- **单参考表**：`reference_id` 形如 `screw__137`、带类别；`reference_relative_path` 是相对于数据根目录的参考图路径；`score` 是该参考单独推理所得的整图分数。每个参考与测试图组合只写一次。原多参考组到槽位的对应关系使用 [PR #5 参考位置表](../fusion_inputs/records/reference_positions.csv)，重复槽位仍保留；单参考分数不是原 k-shot 分数。
- 两个 CSV 内的所有分数为 **0–1**，不是百分数；`checks.json` 中 `recomputed`、`published` 也为 0–1，`delta_pp` 是百分点。核验使用 `main` 的统一 AUROC／梯形 AUPR 实现，只读取标签核对原整图指标，不用标签选择汇总方案。

## 服务器复跑命令

输入冻结在 `/home/sc/adaptclip-reproduction` 下：`data/mvtec`、`results/v1`、`fusion-stage/v1`、`unified-evaluation/all_30_v2`。本次输出在 `diagnosis-stage/c-sample-v1/sample`；大型数组不出服务器，提交中只包含脚本、小表和校验。

```bash
P=/home/sc/adaptclip-reproduction
U="$P/unified-evaluation"
X="$P/diagnosis-stage/c-sample-v1"
cd "$P"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/time -v "$U/env/bin/python" -B "$X/code/export_inputs.py" \
  --server "$P" --adapter-dir "$U/tools/v2" \
  --evaluator "$U/tools/v2/main_evaluate.py" \
  --out "$X/sample" --main-commit d6491b32c0296c210c929e9355be49a5e7f45ec3
```

将仓库 `diagnosis/export_inputs.py` 同步到服务器 `$X/code/` 后运行；用新的输出目录复跑，不覆盖已有样例。本次实际提交号和服务器 argv 见 `checks.json`；复跑请选择同一源提交。
