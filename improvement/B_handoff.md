# B 端复核｜六组样例与辅助验证输入

**结论：G、V 的 B 端检查通过。** 本地基准 `71d1bacbb047e309598b3fc34d4c31fc30518af0`。本次直接检查分支提交，未合并到工作树，也不代表其他成员已确认。后续如分支改动需核对新版本。

## G · A 的整图实现

[A 分支提交](https://github.com/kxr-beef/adaptclip-course-project/commit/0b147a5a578080239be9364caf248f9f609f4d79)提供 λ=3 的样例。B 在相同 642 行上重跑 A 的脚本，覆盖 λ=0、1、3、5、10。每次都以六组开发样例的相同图片为输入，逐项检查 ID、路径、标签、分量、权重、去 PQ、固定降权、原公式及自适应分数。λ=3 直接以 A 已发布 CSV 与 B 比较，其余使用该提交的重跑输出。

- A 发布的 λ=3 表与本机重跑有 7 个浮点字段末位不同，最大绝对差 1.11 × 10⁻¹⁶，未改变指标。
- A 与 B 逐字段最大绝对差 2.22 × 10⁻¹⁶，整图 AUROC 和梯形 AUPR 最大差为 0 个百分点。相对冻结分数的恢复误差见 [B1 独立检查](checks/sample_B.json)。

## V · C 的两批输入

[PR #19](https://github.com/kxr-beef/adaptclip-course-project/pull/19)，提交 `7dae5c0866ad60660552627bc3e81dd3f71b0970`。

| 范围 | 原方法组数 | 零样本行 | 少样本行 | 原分数最大重建误差 | 整图指标最大误差（百分点） |
|---|---:|---:|---:|---:|---:|
| screw / bottle / grid | 30 | 321 | 2,889 | 5.47 × 10⁻⁸ 以内 | 7.11 × 10⁻¹⁴ 以内 |
| carpet / capsule | 20 | 249 | 2,241 | 4.93 × 10⁻⁸ 以内 | 4.27 × 10⁻¹⁴ 以内 |

检查 CSV 与元数据哈希、全组覆盖、图片 ID 和顺序、路径和标签、参考图来源及有放回槽位、已冻结六组分量、整图原分数重建及独立计分。像素指标依据 C 的核验记录与热图哈希对照，未重新读取服务器数组。未发现阻碍数据交接的问题。本次交接检查只验收原方法输入，未使用新检验类别。参数比较由 B2 单独记录，本次不冻结参数。

## 复现

在已获取上述两个 Git 提交的本地仓库根目录运行。脚本从固定提交读取 A 的融合脚本和 C 的表，临时目录仅用于复跑。输出路径须为新文件。

```sh
git fetch origin 0b147a5a578080239be9364caf248f9f609f4d79 7dae5c0866ad60660552627bc3e81dd3f71b0970
python3 -B -m unittest discover -s improvement -p test_evaluate.py -v
python3 -B improvement/check_handoff_B.py --out improvement/checks/handoff_B_recheck.json
```

[机器记录](checks/handoff_B.json) · [复核脚本](check_handoff_B.py)。下一阶段是 A 在辅助类别选参，B 独立核对参数比较和选择规则。当前停在交接。
