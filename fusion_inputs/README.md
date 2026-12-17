# 自适应融合：输入准备与固定融合验收

本阶段从 `main@2664355` 的[服务器基线](../server_baselines/README.md)起步，原 30 组预测和统一指标保持不变。新增产物写到独立的 `fusion-stage/v1`。**只准备输入、描述分布、验收固定融合端点，不做正式权重对照，不用目标测试标签或 mask 选参。** 待组内确定辅助验证集和权重方案后再继续。

## 参考集合和首组验收

从原实际 2/4-shot 清单读取 3 类 × 2 档 × 3 个种子，保留 54 个有序位置（包括重复位置）。用 `类别__文件名` 作为简短 ID，每条记录还保存类别和完整的数据集相对路径；同名不同类不会被合并。只复用同类、同一参考、同一版本的完整 1-shot 预测。

| 类别 | 测试图 | 去重参考 | 已有 1-shot 可复用 | 新增单参考 | 新增 query × reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| screw | 160 | 10 | 3 | 7 | 1,120 |
| bottle | 83 | 11 | 3 | 8 | 664 |
| grid | 78 | 11 | 3 | 8 | 624 |
| 合计 | — | 32 | 9 | 23 | 2,408 |

首组 `screw / 4-shot / seed 10` 的顺序是 `137 → 125 → 292 → 207`。核对了原 1-shot 的参考清单、预处理/推理源码、模型权重、环境、meta 和测试顺序。参考 `137` 再跑一次，与原整图分数和热图逐位一致（最大绝对差为 0），实际复用仍指向冻结的原文件，不复制。后三个参考分别作为唯一 prompt 调用原推理的 1-shot 分支。四份预测均为 float32、顺序一致、全部有限且在 [0,1]，数组形状为 `[160]` 和 `[160,518,518]`。

预计 23 份新增热图约 2.41 GiB（float32，不重复存标签）；首组新数组约 0.48 GiB，端到端实测 65.10 秒。查询 CLIP 特征按类别在 **CPU 内存** 缓存，缓存命中时检查预处理后张量的 SHA-256；不改变精度、不写磁盘，换类或进程结束后释放。每次仍运行该参考自己的比较和后处理，未缓存整个推理输出。首组 3 个新参考各命中 160 条查询；参考图分别编码。

## 批跑完成记录

- 32 份单参考输入清单齐全：9 份复用、23 份新推理。首组通过后，其余阶段壁钟耗时 **3 分 15.38 秒**，与首组相加为 **4 分 20.48 秒**（包含版本/哈希检查、复用确认及导出，不含后续分布和端点汇总）。两阶段实际新增单参考数组共 **2,585,270,688 字节（2.408 GiB）**。另有首组两个端点写盘样例，约 328 MiB。
- 新预测以原测试行序保存。整批缓存共命中 **2,087** 条查询，CPU RAM 缓存张量载荷最高 **2.509 GiB**（screw；不含模型或工作区）。设备为 RTX 3090，驱动 535.261.03。
- [参考位置清单](records/reference_positions.csv) · [首组验收](records/pilot_acceptance.json) · [首组四份验证和范围](records/pilot_predictions.json) · [批跑验收](records/remaining_acceptance.json) · [预测路径/哈希](records/distributions/prediction_manifest.json) · [实际路径、容量和版本](records/storage_and_runtime.json)。
- [原始运行命令](run_stage.sh) · [后处理命令](finalize.sh) · [首组日志](records/pilot.log.txt) · [批跑日志](records/remaining.log.txt)。原 30 组完成标记仍在，服务器统一评分 CSV 的 SHA-256 与合并基线一致。

## 固定融合

`S=(1−α)S_zero+α S_original_kshot`。整图和像素权重可分别设置（默认相同）；保持行序和坐标。两端直接返回相应数组，避免浮点误差。**少样本端点是同类、同 shot、同 seed 的原多参考预测，不是单参考均值。** 输入和分布汇总均不用于选择测试集权重。

[18 组端点检查](records/fixed_endpoints.json)的整图和热图数组均逐位一致，查询顺序保持。另将首组两个端点分别写盘；[权重 0](records/fixed_weight_0.json)和[权重 1](records/fixed_weight_1.json)的整图、热图和查询清单文件 SHA-256 均与各自原始输入完全一致。没有对任何内点权重进行正式评测。

## 分数尺度与参考分歧（不读目标标签）

以下数值为每个预测的均值范围；单值为该类别的唯一 0-shot。热图峰值指先取每图热图的最大值、再对所有测试图求均值。

| 类别 | 整图均值：0-shot / 原 k-shot / 单参考 | 每图热图峰值的均值：0-shot / 原 k-shot / 单参考 |
| --- | --- | --- |
| screw | 0.854 / 0.292–0.342 / 0.331–0.354 | 0.624 / 0.175–0.213 / 0.206–0.222 |
| bottle | 0.922 / 0.361–0.376 / 0.381–0.398 | 0.837 / 0.244–0.257 / 0.260–0.274 |
| grid | 0.476 / 0.235–0.265 / 0.253–0.287 | 0.621 / 0.181–0.207 / 0.203–0.226 |

首组 4 个参考的 6 对比较，整图分数平均绝对差为 **0.03353**，逐像素平均绝对差为 **0.00560**。重复槽位仍留在原组清单，但分歧只比较不同参考；例如 screw 2-shot seed 30 两个槽位同一照片，分歧记为空，不计成 0。

两支分数不能直接当成同尺度概率：尤其是 screw/bottle 的整图分数，以及三类的每图热图峰值。**原始线性融合保留为未校准对照**；正式比较时建议在独立辅助验证集检验是否需要校准，并分别评估整图和像素尺度。本阶段不拟合校准器、不推荐权重；均值差不等于校准一定改善指标。

[分数分布 CSV](records/distributions/score_distributions.csv)分开记录整图、全像素和每图峰值统计；另见[参考对分歧 CSV](records/distributions/pairwise_reference_disagreement.csv)、[按组分歧](records/distributions/group_reference_disagreement.json)及[统计口径](records/distributions/distribution_method.json)。

## 实际运行位置

下列是 Linux 服务器路径。`D:/A_深度学习/...` 是本地仓库，不是计算节点。

| 项目 | 服务器位置 |
| --- | --- |
| MVTec AD、原始 meta | `/home/sc/adaptclip-reproduction/data/mvtec` |
| 原推理代码与环境 | `/home/sc/adaptclip-reproduction/AdaptCLIP`、`/home/sc/adaptclip-reproduction/env` |
| 原 30 组预测 / 统一评分 | `/home/sc/adaptclip-reproduction/results/v1` / `/home/sc/adaptclip-reproduction/unified-evaluation/all_30_v2` |
| 本次实验根目录 | `/home/sc/adaptclip-reproduction/fusion-stage/v1` |
| 新单参考预测 | 实验根目录下 `single/<reference_id>/{pr_anomalys,pr_masks,query_paths}.npy`；复用项的 `prediction.json` 指向原数组 |
| 有序查询清单 | 实验根目录下 `query_order/{screw,bottle,grid}.json` |
| CLIP 特征缓存 | GPU 推理进程中的 CPU RAM，一次一类；**无长期磁盘缓存路径** |
| 真实数据端点样例 | 实验根目录下 `fixed_endpoint_examples/weight_{0,1}` |

## 复跑命令（服务器 Linux）

新建输出目录，先复制 `fusion_inputs/*.py` 到新目录的 `code/`，不要覆盖 v1。使用原已核验的 Python、权重和预处理；先确认 GPU 空闲和磁盘余量。

```bash
P=/home/sc/adaptclip-reproduction
X="$P/fusion-stage/replay-01"        # 必须为新目录
R=/path/to/checked-out-course-repo
mkdir -m 700 -p "$X/code" "$X/records"
cp "$R"/fusion_inputs/*.py "$X/code/"
cp "$R/fusion_inputs/records/reference_plan.json" "$X/records/"
export CUDA_VISIBLE_DEVICES=1 LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
args=(--project "$P/AdaptCLIP" --data "$P/data/mvtec" --baseline "$P/results/v1"
      --out "$X" --plan "$X/records/reference_plan.json")
/usr/bin/time -v "$P/env/bin/python" -B "$X/code/predict.py" pilot "${args[@]}"
# 仅在检查 records/pilot_acceptance.json 后执行。
/usr/bin/time -v "$P/env/bin/python" -B "$X/code/predict.py" remaining "${args[@]}"
"$P/env/bin/python" -B "$X/code/fixed_fuse.py" --baseline "$P/results/v1" \
  --plan "$X/records/reference_plan.json" --endpoint-audit --out "$X/records/fixed_endpoints.json"
"$P/env/bin/python" -B "$X/code/describe.py" --baseline "$P/results/v1" \
  --stage "$X" --out "$X/records/distributions"
# 写出某组融合数组时，加 --category screw --shot 4 --seed 10 --weight <approved>
# 与可选 --pixel-weight；--out 必须是新目录。正式内点需组内确认后运行。
```

预测、原图、权重和特征不进 Git。本阶段未拟合任何校准器，未产生正式融合性能表。
