# B 端辅助验证与跨类别脚本验收

**独立复算支持 A 提议的 λ＝10，可交三人确认冻结。** 本次未写入冻结配置。以下均为辅助验证，不能据此判断瓶子收益或独立检验表现。

## 18 组辅助验证

[独立核对记录](results/validation/independent_checks.json) 的 `per_group` 保存逐组指标，`comparison` 保存总体和各类别均值，`crosscheck` 保存 A、B 差异。输入取 C 的 [validation](data/validation)（7dae5c0）。先由 [B 的程序](check_validation_B.py)复算，选定后才由 Git 读取 A 的 [44e81be](https://github.com/kxr-beef/adaptclip-course-project/commit/44e81be66573b67f8bf602f016f3ebaf1d01de85) 三份结果核对。未调用 A 的选参程序。

carpet 117 张，capsule 132 张。每类 1、2、4-shot 各用 seed 10、20、30，合计 2,241 条少样本图次。另有零样本 249 张，每类单列一次。每组单独计算指标，按 18 组等权平均。I-AUROC 由正常与异常图配对计分，同分计半，使用精确分数比较均值，并列取较小 λ。I-AUPR 用梯形积分，仅报告。原少样本取保存分数，λ＝0 独立恢复原公式。

| 方法 | 平均 I-AUROC (%) | 平均 I-AUPR (%) | carpet I-AUROC (%) | capsule I-AUROC (%) |
|---|---:|---:|---:|---:|
| 原少样本、λ＝0 | 96.9507 | 99.3073 | 99.9911 | 93.9104 |
| λ＝1 | 97.0682 | 99.3332 | 99.9955 | 94.1409 |
| λ＝3 | 97.2122 | 99.3694 | 99.9955 | 94.4289 |
| λ＝5 | 97.2920 | 99.3894 | 100.0000 | 94.5841 |
| **λ＝10** | **97.3740** | **99.4087** | **100.0000** | **94.7480** |
| 固定 1/6 | 97.2056 | 99.3698 | 99.9955 | 94.4156 |
| 去 PQ 整图 | 97.3895 | 99.4119 | 100.0000 | 94.7791 |

λ＝10 在预设五项中最高，相对原少样本提高 0.4233 和 0.1014 个百分点。I-AUROC 增益主要来自 capsule（9 组均改善，平均 +0.8377 个百分点），但仍低于其零样本 95.1735%。carpet 仅 4-shot 的 seed 10、20 提高，其余 7 组持平。去 PQ 整图比 λ＝10 高 0.0155 个 I-AUROC 百分点，不能断言动态权重优于所有对照。两个对照未参与选参，搜索止于预定上界。各组重复使用同一批图，不能视作独立样本。

[输入检查](inputs_B.py)覆盖元数据、图像 ID、标签、顺序、参考槽位、热图哈希和原指标。六份输入哈希与 A 一致。146 行含 90 行候选、54 行对照和 2 行零样本。逐组 I-AUROC、I-AUPR 最大差分别小于 1.43×10⁻¹⁴、2.42×10⁻¹³ 个百分点，候选汇总最大差小于 2.85×10⁻¹⁴ 个百分点。原分数重建最大误差小于 4.93×10⁻⁸。两项像素指标与 A 完全一致，依据 C 的热图记录沿用，未加载服务器数组重算。

## 复现与验收

在含 A 提交的完整 Git 仓库根目录运行，使用 Python 3.9+ 标准库。浅克隆可先执行 `git fetch origin 44e81be66573b67f8bf602f016f3ebaf1d01de85`。输出使用新路径。

```sh
python3 -B improvement/check_validation_B.py --out improvement/B_validation_replay.json
python3 -B improvement/evaluate_cross_category.py --scope smoke --out improvement/B_smoke_replay.json
python3 -B -m unittest discover -s improvement -p 'test*.py' -v
```

[21 项测试](checks/tests_next_stage_B.txt)通过，含[新增 9 项](test_next_stage_B.py)。[接口验收](checks/cross_category_B.json)使用原三类和样例 λ＝3，由 A 的 fuse.py 临时生成逐图表，检查 27 组少样本、3 组零样本。111 行逐组结果、56 行汇总、80 行退化统计、216 行配对对照仅在测试中生成。配对恒等式最大误差低于 1.34×10⁻¹⁴ 个百分点。未读取新类别成绩。

## 冻结后使用

[跨类别入口](evaluate_cross_category.py)按 A 的 proposed_config.json 字段约定检查 config/frozen.json，要求 status 为 frozen，参数、公式、类别划分和输入哈希对应本次核对。每个范围分别读取 C 的 data/范围/ 和 A 的 results/范围/per_image.csv，可用 `--data` 与 `--scores` 指定路径。开发集使用原仓库元数据，新三类预期按 C 辅助交接结构提供 meta.json。冻结文件和未来交付格式仍待实物核对。

先等 A 交付原三类评分，再运行第一条。收到 C 新三类完整分量和 A 对应评分后再运行第二条。

```sh
python3 -B improvement/evaluate_cross_category.py --scope development --out improvement/results/B_development
python3 -B improvement/evaluate_cross_category.py --scope heldout --out improvement/results/B_heldout
```

- per_group.csv 按零样本、原少样本、固定降权、去 PQ 整图、自适应五种方法记录四项指标（%）及相对零样本和原少样本变化（百分点）。同组四种少样本方法共用热图。
- summary.csv 按类别和 shot 汇总。ALL 行每个种子先求类别等权均值，跨 shot 时在类别内等权平均各 shot。样本标准差按三个种子计算，ddof=1，单位为百分点。零样本每类一次，标准差留空。
- degradation.csv 分别统计两项整图指标严格低于零样本的组数、仅退化组的平均和最大降幅。无退化时降幅留空。
- pair_changes.csv 分别与零样本和原少样本比较，含改善、退化、持平及半分计数。净得分除以总对数乘 100 与 I-AUROC 变化核对。metric_checks.json 保存输入哈希和最大误差。开发与独立检验分开报告。
