# C：三个类别的完整分析输入

样例已获 A、B 确认。完整表延用[已验收字段和算法](../schema.md)，读取原 30 组预测、统一指标和 PR #5 的单参考输出。没有运行模型或补算中间分数，也没有生成案例图。

| 类别 | 测试图（正常 / 异常） | 原预测组 | 整图表行数 | 独立参考 | 单参考表行数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| screw | 160（41 / 119） | 10 | 1,600 | 10 | 1,600 |
| bottle | 83（20 / 63） | 10 | 830 | 11 | 913 |
| grid | 78（21 / 57） | 10 | 780 | 11 | 858 |
| **合计** | **321** | **30** | **3,210** | **32** | **3,371** |

- [image_scores.csv](image_scores.csv)：原整图分数、最终热图最大值与 Top 0.1% / 0.5% / 1% 像素均值；每组按原测试顺序。Top 分别取 269 / 1342 / 2684 个像素，按 float64 求均值，不改变热图。
- [single_reference_scores.csv](single_reference_scores.csv)：每张独立参考对本类全部测试图的整图分数。用 `category + query_id` 连接图像表。每个参考只输出一次，18 组的 **54 个有序参考槽位**（含重复）原样保留在 [manifest.json](manifest.json) 及 [PR #5 位置表](../../fusion_inputs/records/reference_positions.csv)。
- [manifest.json](manifest.json)：字段版本、行数、组参考关系、输入/输出 SHA-256、实际 argv、完整源 Git 提交号。
- [checks.json](checks.json)：逐组原分数 I-AUROC/I-AUPR 回算与差值，逐输入文件的路径和 SHA-256，以及标签、ID、顺序、有效范围和 CSV 回读核验。完整表中与旧样例重叠的 320 行和 640 行逐字段相同。
- [consumer_checks.json](consumer_checks.json)：A、B 在 main 上的输入读取函数均通过完整表检查。C 回算 30 组原整图指标的最大差为 1.11 × 10⁻¹⁴ 个百分点；这不是 A、B 的正式分析结果。
- [export_run.log.txt](export_run.log.txt)：服务器实际命令、耗时和资源记录。

## 运行及交接

源 `main`：`bfba8aeff2a212726791d8e998883a5cfbb8df66`。服务器 Linux CPU 导出耗时 **4.09 秒**。输入基线、单参考及大数组仍在服务器；输出位于 `/home/sc/adaptclip-reproduction/diagnosis-stage/c-full-v1/data`。

复跑时先把 [export_inputs.py](../export_inputs.py) 同步到服务器的新目录下，不覆盖原产物：

```bash
P=/home/sc/adaptclip-reproduction
U="$P/unified-evaluation"
X="$P/diagnosis-stage/c-full-replay"
cd "$P"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$U/env/bin/python" -B "$X/code/export_inputs.py" \
  --server "$P" --adapter-dir "$U/tools/v2" --evaluator "$U/tools/v2/main_evaluate.py" \
  --scope full --accepted-sample "$P/diagnosis-stage/c-sample-v1/sample" \
  --out "$X/data" --main-commit bfba8aeff2a212726791d8e998883a5cfbb8df66
```

A 读取整图表比较评分方式；B 读取两张表与参考槽位，分析排序和分歧。后续按需补充的证据单独保存在 [六组整图融合分量](components.md) 和 [B 案例索引](../cases/README.md)，不覆盖这里的完整小表和已有预测。
