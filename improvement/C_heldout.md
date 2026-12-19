# C 服务器交接：三个独立类别的原算法基线

输入协议来自 `main@5777dd7fc70283e4b6fc07a7f26803ad6a4c9135` 的 [冻结配置](config/frozen.json)。本次只运行 **原始 AdaptCLIP**：leather、metal_nut、transistor，各一组 0-shot（目录 seed 10）及 1/2/4-shot × seed 10/20/30。原模型、权重、预处理、局部计算、参考抽样和统一评测均不变。这里没有根据独立测试标签选 λ，也没有运行或比较自适应方法。

## 数据位置

| 类别 | 正常训练图 | 测试图 | 正常 / 异常 |
| --- | ---: | ---: | ---: |
| leather | 245 | 124 | 32 / 92 |
| metal_nut | 220 | 115 | 22 / 93 |
| transistor | 213 | 100 | 60 / 40 |

从已校验的 MVTec AD 官方归档提取，生成并保存独立的 `meta.json`，不改动其他类别的 meta。预检覆盖文件配对、图像可读性、mask 和原图尺寸、异常标注非空及正常训练库。逐图连接键为 `category, shot, seed, query_id`。参考使用同一 `PromptDataset` 的 PyTorch 有放回抽样；逐位置保存，包括重复参考。

服务器根目录：`/home/sc/adaptclip-reproduction`。本轮目录 `improvement-stage/c-heldout-v1`，三类数据 `heldout-mvtec`。大型冻结输出仅在同目录的 `runs/heldout/{category}/shot_{k}/seed_{seed}/`，包括原最终热图 `pr_masks.npy`、真值 `gt_masks.npy`、分数、标签和路径。每类测试顺序、标签和 mask 在所有预测组完全相同，经比较一致后使用硬链接共享本轮的零样本文件，不复制占用磁盘，也不与旧实验建立硬链接。每组的原热图仍单独保存。

## 小表与口径

[data/heldout/](data/heldout/) 提供下列文件：

- `component_scores.csv`：视觉 `visual_score`、文本 `textual_score`、PQ `pq_score`、最终热图最大值 `map_max`、原最终 `final_score`，以及逐图 ID、相对路径、标签和原索引。
- `zero_scores.csv`：原 0-shot 的逐图分数和热图最大值。
- `original_metrics.csv`：I-AUROC、I-AUPR、P-AUROC、P-AUPR 和逐组原热图路径与 SHA-256。分数为 0–1，指标为百分数。
- `reference_positions.csv`：逐组参考位置；`meta.json`：实际训练/测试清单；`checks.json`：路径、版本、公式与一致性记录。

少样本原整图分数是 `H((v+t+p)/3,m)`，`H` 是调和均值，`m` 是原始平滑后的最终热图最大值。分量来自经版本核验的原推理脚本，导出只读取原测试循环内的变量。核验环节从 CSV 回读重建分数（绝对误差阈值 2×10⁻⁶），并对照最终整图数组和实际热图最大值。像素指标沿用原统一口径：按类别及组展平所有像素，mask 采用双线性并以 >127.5 二值化，使用梯形 AUPR 而非 AP。

**实测核验通过：**30 组、3,390 行逐图数据（其中 27 组少样本共 3,051 行，3 组零样本共 339 行）；63 个实际参考槽位。30 组重建 mask 与保存标签逐像素一致，导出整图分数和热图最大值与保存数组的最大差均为 0。原评分公式重建最大绝对误差 **6.16×10⁻⁸**（0–1 尺度）；独立整图指标复核的最大差 **2.84×10⁻¹⁴ 个百分点**。

首批 leather 零样本和 4-shot seed10 核验通过后再跑全量。初次命令因新模式未纳入组筛选而在推理前退出，修正后重跑，未产生额外预测。两张 RTX 3090 各跑一条队列。metal_nut、transistor 的推理墙钟耗时分别为 3 分 24.87 秒、3 分 03.65 秒；CPU 汇总计分耗时 1 分 11.24 秒。服务器预测目录实际占约 **3.8 GiB**（已计硬链接去重）。[环境与运行日志](server/heldout/)登记 Python、GPU、驱动、代码和配置 SHA-256；冻结模型、权重和 pip 环境的指纹列在 [checks.json](data/heldout/checks.json)。日志在 Git 中仅去掉进度条，服务器保留原件。

## 服务器复跑

先检查磁盘与 GPU 空闲。同步本目录的 `prepare_data.py`、`export_components.py`、`collect.py` 及 `config/frozen.json` 到新目录下 `code/`；另放入同提交的 `diagnosis/export_inputs.py`，并将 `diagnosis/export_components.py` 复制为 `code/diagnostic_components.py`。下面用新的输出根目录，不覆盖已交付预测。

```bash
P=/home/sc/adaptclip-reproduction
X="$P/improvement-stage/c-heldout-replay"
U="$P/unified-evaluation"
mkdir -m 700 -p "$X/code"
cd "$P"
umask 077
export CUDA_VISIBLE_DEVICES=1 LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
MAIN=5777dd7fc70283e4b6fc07a7f26803ad6a4c9135
"$P/env/bin/python" -B "$X/code/prepare_data.py" \
    --archive "$P/data/mvtec_anomaly_detection.tar.xz" --project "$P/AdaptCLIP" \
    --out "$X/heldout-mvtec" --scope heldout --frozen-config "$X/code/frozen.json"
opts=(--project "$P/AdaptCLIP" --baseline "$P/results/v1" --original-data "$P/data/mvtec"
      --data "$X/heldout-mvtec" --stage "$X" --mode heldout --source-main "$MAIN")
"$P/env/bin/python" -B "$X/code/export_components.py" "${opts[@]}" --only leather 0 10
"$P/env/bin/python" -B "$X/code/export_components.py" "${opts[@]}" --only leather 4 10
# 两个首组通过后执行全量；已完成组会按 SUCCESS 和回执校验后跳过。
"$P/env/bin/python" -B "$X/code/export_components.py" "${opts[@]}"
"$U/env/bin/python" -B "$X/code/collect.py" --stage "$X" --out "$X/handoff" \
    --adapter-dir "$U/tools/v2" --evaluator "$U/tools/v2/main_evaluate.py" \
    --scope heldout --source-main "$MAIN"
# 仓库根目录运行，独立复核交付的小表。
python -B improvement/verify_handoff.py --scope heldout
```
