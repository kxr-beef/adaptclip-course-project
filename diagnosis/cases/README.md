# C → B：清单内 14 张案例素材

从更新后的 main（`aa8c557de6e04412ebadb926e01908e0e5f071f3`）读取 [B 案例请求](../results/B_full/case_requests.csv)，在新目录从原始数据和冻结预测提取，不重跑模型。14 个 ID、相对路径、正常/异常标签、原始分数和测试索引均匹配。共 **7 张正常、7 张异常**，少样本均为 4-shot / seed 10。

- [manifest.csv](manifest.csv)：每个案例的来源、排名变化、原图/掩码/热图路径、各热图原始范围、统一色标。
- [checks.json](checks.json)：请求清单、版本、每类两个预测来源的 SHA-256、逐案例回读和各文件 SHA-256。核验 14 张原图均与源文件字节相同，14 张 mask 均与原图同尺寸，7 张正常图的 mask 全零、7 张异常图的 mask 与原异常标注灰度像素一致且非空。两路共 28 个热图切片均为 float32、518×518，并与基线对应行逐像素相同；14 张四联预览均为 1950×540。
- [export.log.txt](export.log.txt)：服务器导出日志和私有压缩包 SHA-256。

每案包括原图、原分辨率 mask、两路原始 float32 518×518 热图切片与四联预览。正常图的 mask 是按原图尺寸产生的全零 PNG，不是假称原数据有标注。**所有案例的两路热图共用线性色标 `magma`，范围 `[0, 0.8912720680236816]`**；上限取这批已请求热图的最大保存值，不对每张图或每路单独拉伸，也不改写数组。

## 文件读取与共享

- 依每行的 `private_bundle_subdirectory` 打开所在案例目录。`original.png` 是原图，`mask.png` 是原分辨率灰度标注，`comparison.png` 是预览。用 Pillow 或常用图片查看器即可读取。
- 两路数组 `zero_heatmap.npy` / `few_heatmap.npy` 可用 `numpy.load(path, allow_pickle=False)` 读取；热图是模型坐标 518×518，不是原图尺寸。比较时使用清单的统一显示上下限，而不是按各自 min/max 拉伸。清单两路的整图分数和局部 min/max 均为原 0–1 数值，`mean_delta_pp` 为百分点。
- 私有素材服务器目录：`/home/sc/adaptclip-reproduction/diagnosis-stage/c-cases-v2/cases-private/`；组内包为同级 `cases-private.tar.gz`（SHA-256 见 [导出日志](export.log.txt)）。公开仓库只保存代码、清单和校验；未确认公开许可的案例对照图不上传。云盘待组内提供目标文件夹，当前清单记录服务器和归档内路径，不将服务器路径冒称为云盘链接。

复跑用 [export_cases.py](../export_cases.py)（与 [export_inputs.py](../export_inputs.py) 同目录）：

```bash
P=/home/sc/adaptclip-reproduction
R=/path/to/course-repo
umask 077
"$P/env/bin/python" -B "$R/diagnosis/export_cases.py" --server "$P" \
  --requests "$R/diagnosis/results/B_full/case_requests.csv" \
  --out "$P/diagnosis-stage/c-cases-replay" --source-main aa8c557de6e04412ebadb926e01908e0e5f071f3
tar -czf "$P/diagnosis-stage/c-cases-replay.tar.gz" -C "$P/diagnosis-stage" c-cases-replay
```
