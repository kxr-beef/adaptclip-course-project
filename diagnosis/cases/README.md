# C → B：清单内 14 张案例素材

按已合入 main 的 [B 案例请求](../results/B_full/case_requests.csv) 只读取原始数据和冻结预测。已核对请求行的 ID、相对路径、正常/异常标签、原零样本/少样本分数以及测试索引。共 **7 张正常、7 张异常**，少样本均为 4-shot / seed 10。

- [manifest.csv](manifest.csv)：每个案例的来源、排名变化、原图/掩码/热图路径、各热图原始范围、统一色标。
- [checks.json](checks.json)：请求清单、版本、每类两个预测来源的 SHA-256 和核验状态。
- [export.log.txt](export.log.txt)：服务器导出日志和私有压缩包 SHA-256。

每案包括原图、原分辨率 mask、两路原始 float32 518×518 热图切片与四联预览。正常图的 mask 是按原图尺寸产生的全零 PNG，不是假称原数据有标注。**所有案例的两路热图共用线性色标 `magma`，范围 `[0, 0.8912720680236816]`**；上限取这批已请求热图的最大保存值，不对每张图或每路单独拉伸，也不改写数组。

素材仅组内共享，不进入公开 Git。服务器路径：`/home/sc/adaptclip-reproduction/diagnosis-stage/c-components-v1/cases-private/`；组内压缩包：其同级 `cases-private.tar.gz`。需由有权访问服务器或收到组内文件的成员读取。B 的现象解释不属于这个提取步骤。

复跑用 [export_cases.py](../export_cases.py)（与 [export_inputs.py](../export_inputs.py) 同目录）：

```bash
P=/home/sc/adaptclip-reproduction
R=/path/to/course-repo
umask 077
"$P/env/bin/python" -B "$R/diagnosis/export_cases.py" --server "$P" \
  --requests "$R/diagnosis/results/B_full/case_requests.csv" \
  --out "$P/diagnosis-stage/c-cases-replay" --source-main 101fa97a85488a6173c0ddd8627e86ca0f3a0d15
```
