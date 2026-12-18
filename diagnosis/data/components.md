# C → A：六组原始整图融合分量

在冻结基线的保存目录中只找到最终整图分数、最终热图和路径，没有视觉、文本、PQ 分支分数。因此用相同权重、环境、预处理、参考及顺序重放，**仅在独立目录增加捕获**：不改服务器的 `AdaptCLIP/test.py`、不覆盖原预测、不改变融合。先独立验收 screw / 4-shot / seed 10，再跑剩余五组。对照范围为 screw、bottle、grid 的 2-shot 和 4-shot，均为 seed 10。

六组共 **642 行**（螺丝 320、瓶子 166、网格 156）。首组 160 行，用时 **34.59 秒**；余五组 **1 分 41.76 秒**。六组重放的最终分数、热图最大值和完整热图均与冻结基线逐位一致，最大误差为 0；642 行的 ID、路径、标签、最终分数和热图最大值均与 C 此前发布的整图表对应。根据六组导出的分量重建最终分数，float64 独立计算的最大误差是 **4.96×10⁻⁸**，原函数 float32 复算为 **5.96×10⁻⁸**（分数按 0–1 计）。

## 小表、字段与核验

- [component_scores.csv](component_scores.csv)：每个类别、shot、seed 下的每张原测试图一行。用 `category,shot,seed,query_id` 与 [image_scores.csv](image_scores.csv) 连接；图片相对路径和标签也保留。所有分数为 **0–1**。
- `visual_score`、`textual_score`：各分支整图 softmax 异常通道；`pq_score`：PQ 整图四层 softmax 异常通道的原实现聚合结果；`map_max`：最终平滑热图最大值；`final_score`：原推理重放最终分数；`baseline_final_score`：此前冻结的最终分数。
- [component_checks.json](component_checks.json)：输入路径、SHA-256、原图顺序、参考槽位顺序、源码/权重/环境版本，以及逐组公式还原和原始数组对照。参考重复如实保留。
- [component_pilot_acceptance.json](component_pilot_acceptance.json)：首组通过记录；[component_pilot.log.txt](component_pilot.log.txt) 与 [component_remaining.log.txt](component_remaining.log.txt) 保留服务器命令和耗时。

复算公式：先对视觉、文本和 PQ 分数求算术均值 `g = (v + t + p) / 3`，再与最终热图最大值 `m` 求调和均值 `2 / (1/g + 1/m)`。脚本既用原 Torch float32 函数验证，又从回读的 CSV 独立用 float64 计算；两种方式均设绝对误差门槛 `2e-6`。float32 复算把单张推理结果拼成一批，可能存在舍入差异，按实测记录，不将其宣称为逐位相同。

## 来源与复跑

源 `main`：`101fa97a85488a6173c0ddd8627e86ca0f3a0d15`。Linux RTX 3090，实际运行使用原冻结服务器环境和数据。用 [export_components.py](../export_components.py) 和 [export_inputs.py](../export_inputs.py) 同步到新的服务器目录；下面示例不覆盖已保存结果。

```bash
P=/home/sc/adaptclip-reproduction
X="$P/diagnosis-stage/c-components-replay"
mkdir -p "$X/code"
# 将两份脚本同步到 "$X/code"。
export CUDA_VISIBLE_DEVICES=1 LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--project "$P/AdaptCLIP" --data "$P/data/mvtec" --baseline "$P/results/v1"
        --out "$X" --source-main 101fa97a85488a6173c0ddd8627e86ca0f3a0d15)
"$P/env/bin/python" -B "$X/code/export_components.py" "${common[@]}" --scope pilot
# 检查 pilot_acceptance.json 确认通过后：
"$P/env/bin/python" -B "$X/code/export_components.py" "${common[@]}" --scope remaining
```

实际服务器输出目录：`/home/sc/adaptclip-reproduction/diagnosis-stage/c-components-v1`。此次只为 A 提供可核验的分量，不运行正式新方法或选参。
