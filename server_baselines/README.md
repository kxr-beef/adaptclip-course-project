# AdaptCLIP 服务器基线：统一口径复算

**30/30 组已按课程统一评测代码重评分。** 使用原服务器预测，不重新推理、抽样、训练或调参。全部 30 组的 mask 与原结果逐像素一致；主要差异来自 AUPR 积分时等召回点的顺序。原指标和统一指标均保留，课程汇报采用统一列。

## 交叉核对：screw，1-shot，seed 10

实际参考图是 `screw/train/good/137.png`。160 张测试图（41 正常、119 异常）共计 **42,931,840** 个像素；两套 mask 均有 107,041 个正像素，差 0 像素。负对照：若改用最近邻，正像素为 107,119，118 张图共改变 1,378 像素；这不是服务器原流程。

| 指标 | 原服务器 (%) | 统一复算 (%) | 统一 − 原（百分点） |
| --- | ---: | ---: | ---: |
| I-AUROC | 73.78561497 | 73.78561181 | −0.00000316 |
| I-AUPR | 87.66367435 | 87.67375072 | +0.01007636 |
| P-AUROC | 97.42862582 | 97.42862904 | +0.00000322 |
| P-AUPR | 14.70123231 | 14.70123253 | +0.00000021 |

[逐图输入清单](crosscheck/input_manifest.csv)（数组索引、图片、原生 mask、标签、整图分数和 mask 差异） · [输入版本和数组 SHA-256](crosscheck/input_provenance.json) · [实际参考](crosscheck/actual_references.json) · [两套结果及差值](crosscheck/metric_comparison.csv) · [原始指标 JSON](crosscheck/original_raw_metrics.json) · [统一指标 JSON](crosscheck/unified_metrics.json) · [最近邻负对照](crosscheck/mask_comparison_nearest_518.csv) · [PR 诊断](diagnostics/curve_diagnostic.json)。两列来自同一份服务器预测，不是与旧 CPU 同名种子的横向比较。

## 四项口径核对

组内旧评测交接包也做了独立正对照：[校验结果](diagnostics/legacy_handoff_control.json)。主线脚本核验了全部 341 个文件的大小和 SHA-256，且用原交接包复算的 0-shot、1-shot seed 10 与 main CSV 一致（最大差 < 10⁻¹⁴ 个百分点）。它用于验证评测实现，不用于替换服务器的预测、参考清单或指标。

| 项目 | 原服务器与统一实现的对照 |
| --- | --- |
| Mask | 原代码把原生灰度正值设为 255，默认双线性缩放至 518×518，归一化后严格大于 0.5 为正；正常图全零。统一实现直接用 Pillow 双线性和严格 >127.5。从原生 mask 重建，30/30 组与原保存标签完全相同。 |
| AUPR | 两者都计算梯形 PR 曲线面积，不是非插值 AP。原 `I-AP/P-AP` 字段实际调用 `auc(recall, precision, reorder=True)`。TorchMetrics 1.7.3 按召回率稳定升序排序，与原阈值遍历中等召回点的先后关系不同，可改变相邻梯形使用的精确率；统一 NumPy 算法按分数阈值顺序积分，同分一并计入，双精度累计。诊断 AP 单列标出。 |
| 像素汇总 | 每个类别、shot、种子，将全部 518×518 热图和标签展平得到一条全局曲线，含正常图全部像素，不是逐图指标平均，不降采样、不分箱。整图指标用保存的分数，不从热图改算。 |
| 标准差 | 同类别、同 shot 的三个种子按样本标准差计算（n−1，ddof=1），单位为百分点。0-shot 只有一组，不报标准差。用 NumPy 独立核对。旧 CSV 使用五个种子，定义相同，样本集合不同。 |

交叉组的 CPU TorchMetrics 原排序精确复现 I-AUPR 87.66367435%；保留阈值顺序后为 87.67375350%，与统一值只差 0.00000278 个百分点。仅换双精度并保留原排序不能消除差异。[30 个整图诊断](diagnostics/image_curve_diagnostic_30.csv)中两个分支各自都在 0.000018 个百分点以内复现对应原值或统一值。

## 30 组结果

- [逐组指标 CSV（统一值、原值、差值）](run/per_group.csv) · [均值与样本标准差](run/summary.csv) · [逐组 JSON](run/groups/) · [全量审计](run/audit.json)
- 最大绝对变化（百分点）：I-AUROC 0.00000913、I-AUPR **0.16682505**、P-AUROC 0.00000998、P-AUPR 0.00034693。最大 I-AUPR 差来自 bottle 2-shot seed 20；最大 P-AUPR 差来自 grid 1-shot seed 10，[附加诊断](diagnostics/grid_1shot_seed10_curve.json)用原排序精确复现原值，保留阈值顺序后仅差 0.00000122 个百分点。
- screw 0-shot 的统一 P-AUPR 为 28.7521205%，与 CPU 参考 28.7522% 差约 −0.0000795 个百分点：符合之前服务器 0.10 个百分点的验收门槛，但不符合旧 CPU 交接包的 0.00005 个百分点门槛；两套保存的预测不同，不沿用旧包的验收判定。
- 统一后结论不变：从 0-shot 到 4-shot，三个类别的平均 P-AUPR 均提高；screw 和 grid 的平均 I-AUROC 仍低于 0-shot。只覆盖三个预定类别，不能外推至全部 MVTec AD 类别。
- 旧 Voxel51 五种子独立采样与服务器新 meta 上作者有放回抽样分开记录。没有重抽、删除重复参考或假设与论文原始参考清单相同；各组实际参考路径在逐组 CSV 和 JSON 中。

## 版本与交接

- 基准依据：[统一评测 README](../evaluation_outputs/README.md)、[旧实验逐组 CSV](../evaluation_outputs/run/per_group.csv)、[旧实验汇总 CSV](../evaluation_outputs/run/summary.csv)、[评测实现](../evaluation_outputs/evaluate.py)。固定主线提交 `8e01b307a0cd9d4ad8163ee54256a8f2ea0535da`；`evaluate.py` SHA-256 `e31e89e30bd9aa2b9ba8e87aeb43b2796f896019ced862033fae0f3a2dd0b4a8`。适配器直接调用该文件的 `validate()` 和 `metrics()`，不运行只兼容旧交接包的 `prepare()/run()`。
- 推理版本：[56 文件版本清单](provenance/source_sha256.txt)（清单 SHA-256 `9461a16a0b54b994c7da2cc6b055bafbf7c76b3e0095e8696427b48691ad1b4a`）、[权重哈希](provenance/weights_sha256.json)、[meta](provenance/meta.json)、[meta 哈希](provenance/mvtec-meta.sha256)、[数据预检](provenance/mvtec-preflight.json)、[推理环境](provenance/inference-pip-freeze.txt)、[Conda 环境](provenance/inference-conda-explicit.txt)。RTX 3090，PyTorch 2.7.1+cu118，输入 518×518，特征层 6/12/18/24，DPAM=20，context=True，sigma=4，batch=1。实际推理命令见每组 JSON。
- 统一复算：[实际环境](provenance/unified-environment.txt)、[版本](run/evaluation_versions.json)、[实际命令与工作目录](run/evaluation_invocation.json)。Linux CPU，Python 3.10.22，按课程锁定 NumPy 1.26.4、Pillow 10.4.0、scikit-learn 1.5.1。单组核对耗时 3.70 秒（含输入哈希），全 30 组 59.63 秒，峰值 RSS 681,244 KiB。
- 大型热图、标签与逐图分数保留服务器：`/home/sc/adaptclip-reproduction/results/v1/{category}/shot_{shot}/seed_{seed}/official/{pr_masks,gt_masks,query_paths,pr_anomalys,gt_anomalys}.npy`。原指标也在该目录；复算产物在服务器 `/home/sc/adaptclip-reproduction/unified-evaluation/`。Git 不提交权重、原图或预测数组。

原部署入口及与课程仓库有实质差异的载入器保存在 [inference_overrides](provenance/inference_overrides/)；[批跑编排命令](provenance/run_remaining.sh)、[零样本验收命令](provenance/wait_acceptance.sh) 和 [数据准备命令](provenance/prepare_data.sh) 为服务器记录。上述脚本仅供复现原推理；以下命令只做重评分。

## 重放命令（Linux，仓库根目录）

```bash
P=/home/sc/adaptclip-reproduction
python3 -m venv .venv
.venv/bin/python -m pip install -r evaluation_outputs/requirements.txt
{ .venv/bin/python --version; .venv/bin/python -m pip freeze --all; } > replay-environment.txt
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--results "$P/results/v1" --data "$P/data/mvtec" --eval-env-record replay-environment.txt)
.venv/bin/python -B server_baselines/replay_saved.py "${common[@]}" --out replay-crosscheck --crosscheck-only
.venv/bin/python -B server_baselines/replay_saved.py "${common[@]}" --out replay-full
# 该诊断使用原推理环境（TorchMetrics 1.7.3）。
OMP_NUM_THREADS=4 "$P/env/bin/python" -B server_baselines/diagnose_curve.py --crosscheck replay-crosscheck/screw_1shot_seed10.json --all-unified replay-full --out replay-diagnostic
```

输出目录必须是新的；不覆盖已发布指标和原预测。后续自适应融合另用辅助验证数据选参，目标测试标签与 mask 仅用于最终评测。
