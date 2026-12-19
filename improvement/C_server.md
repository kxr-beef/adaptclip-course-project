# C 服务器交接：开发范围与辅助验证输入

本目录负责原方法的分量和对照输入，不实现或选择最终 λ。改进只替换三个**整图**分支的等权平均：用视觉/文本均值与 PQ 的分歧决定 PQ 整图权重，之后仍与原少样本热图最大值调和融合。PQ 局部路径、对齐差异、平滑和模型参数保持不变。不能从输入交付推导出改进有效。

## 输出及使用

| 数据范围 | 类别 | 原方法基线组 | 少样本分量组 | 用途 |
| --- | --- | ---: | ---: | --- |
| [development](data/development/) | screw / bottle / grid | 30 | 27 | 开发诊断与回顾性对照，不用于本轮统一 λ 选择 |
| [validation](data/validation/) | carpet / capsule | 20 | 18 | 仅用于辅助验证与参数选择，不计作独立测试 |

每个目录均有 `component_scores.csv`（逐图 v/t/p、最终热图最大值、原最终分数）、`zero_scores.csv`（原零样本整图分数及热图最大值）、`original_metrics.csv`（四项指标、热图路径和 SHA-256）、`reference_positions.csv`（有放回抽样的逐位置实录）和 `checks.json`（完整命令、数据、版本、输入/输出指纹和逐组核验）。辅助目录另有使用过的 `meta.json`。用 `category + shot + seed + query_id` 对齐；分数 0–1，指标百分数。`baseline_final_score` 保存冻结/原方法整图分数，`final_score` 保存捕获的原公式输出。生成表时对冻结热图只读，不输出新融合热图。

开发集保留原 30 组：已有 6 组少样本分量按文件哈希核验后复用，其余 21 组仅为补存分量重新执行原推理并对照冻结结果。辅助类使用同一服务器环境和模型，从已有的官方 MVTec AD 归档提取，校验正常训练图、测试顺序和像素标注。每类 0-shot 一组；1/2/4-shot 各为 seed 10/20/30。少样本调用作者的有放回抽样器，重复槽位不去重。辅助像素指标用 main 已核验的统一评测函数（全部像素、双线性 mask、梯形 AUPR），非 AP。

**实际核验：**21 组重放的最终整图分数和完整热图均与冻结数组逐位一致。开发集 2,889 行少样本分量及 321 行零样本分数；辅助集 2,241 行少样本分量及 249 行零样本分数（carpet 117 张测试图，capsule 132 张）。从导出的分量还原原最终分数，两批最大绝对误差分别为 **5.46×10⁻⁸**、**4.93×10⁻⁸**（0–1 分数）。用 B 的独立指标函数复核两批的 I-AUROC/I-AUPR，最大差分别为 **7.11×10⁻¹⁴**、**4.26×10⁻¹⁴** 个百分点。辅助 20 组的 518×518 真值 mask 与统一重建均逐像素一致。详见 [服务器逐组重放回执](server/capture_receipt.json) 和 [独立复核](server/independent_checks.json)。

## 版本、原数组位置

- 工作从 `main@71d1bacbb047e309598b3fc34d4c31fc30518af0` 开始。冻结模型代码清单 `9461a16a…`、权重清单 `313d54c8…`、推理环境 `81e66a3a…`；完整值见两份检查表。推理在原 Linux RTX 3090、PyTorch 2.7.1+cu118，批大小 1、518×518、特征层 6/12/18/24、DPAM=20、`context=True`、`sigma=4`。
- 服务器根目录 `/home/sc/adaptclip-reproduction`。开发数据 `data/mvtec`，冻结原预测 `results/v1`，前六组分量 `diagnosis-stage/c-components-v1`，统一分数 `unified-evaluation/all_30_v2`。
- 本轮目录 `improvement-stage/c-phase1-v1`；辅助数据 `aux-mvtec`，原始预测 `runs/validation/<category>/shot_<k>/seed_<seed>/{pr_masks,gt_masks,pr_anomalys,gt_anomalys,query_paths}.npy`。开发补存 `runs/development` 只写小型分量记录，热图仍读原预测。
- 实测首个开发补跑 30.30 秒，辅助 20 组推理 8 分 00.74 秒，最终 CPU 取表和统一计分 54.28 秒。两张 RTX 3090 分担各组，时长不能按所有日志简单相加。新增辅助数组 5,346,131,240 字节（约 4.98 GiB）；未上传图像、权重或大数组。仓库的运行日志只去除了进度条，原始日志保留在服务器。

## 复跑

在服务器以新输出根目录重放，勿覆盖已有记录。把本目录的 `prepare_data.py`、`export_components.py`、`collect.py` 和同提交的 `diagnosis/export_inputs.py` 放入 `$X/code/`；把 `diagnosis/export_components.py` 复制为 `$X/code/diagnostic_components.py`。先检查磁盘与空闲 GPU。实际日志和脚本见 [server/](server/)。

```bash
P=/home/sc/adaptclip-reproduction
X="$P/improvement-stage/c-replay-01"
mkdir -m 700 -p "$X/code"
cd "$P"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P/env/bin/python" -B "$X/code/prepare_data.py" \
  --archive "$P/data/mvtec_anomaly_detection.tar.xz" --project "$P/AdaptCLIP" --out "$X/aux-mvtec"
opts=(--project "$P/AdaptCLIP" --baseline "$P/results/v1" --original-data "$P/data/mvtec"
      --data "$X/aux-mvtec" --stage "$X" --source-main 71d1bacbb047e309598b3fc34d4c31fc30518af0)
export CUDA_VISIBLE_DEVICES=1 # 请选择实测空闲设备
"$P/env/bin/python" -B "$X/code/export_components.py" "${opts[@]}" --mode development --only screw 1 10
# 首组生成 SUCCESS 后核对 checks.json；随后全量会安全跳过这组。
"$P/env/bin/python" -B "$X/code/export_components.py" "${opts[@]}" --mode development
"$P/env/bin/python" -B "$X/code/export_components.py" "${opts[@]}" --mode validation
U="$P/unified-evaluation"
"$U/env/bin/python" -B "$X/code/collect.py" --stage "$X" --out "$X/handoff" \
  --adapter-dir "$U/tools/v2" --evaluator "$U/tools/v2/main_evaluate.py" \
  --source-main 71d1bacbb047e309598b3fc34d4c31fc30518af0
# 在课程仓库执行交付表格的独立复核：
python -B improvement/verify_handoff.py
```

## 停止条件

数据交给 A 比较预定 λ 候选，B 独立核对验证指标与选参规则。本阶段不选参、不生成 held-out 评价结果。等 `improvement/config/frozen.json` 与 B 的独立复算记录合并后，再启动 leather、metal_nut、transistor 的最终检验。
