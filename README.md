# AdaptCLIP 课程项目

基于 [AdaptCLIP 官方实现](https://github.com/gaobb/AdaptCLIP) 的课程复现与后续改进项目。上游论文为 *AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection*（AAAI 2026）。作者方法和代码归原作者所有，保留 GPL-2.0 LICENSE 和上游 README_UPSTREAM.md。上游基线提交为 354d9e3332ec5348b3d8e4439111d34f8e94c0a9。

## 已完成实验

使用官方 VisA 训练适配器权重，在 CPU 上评测 MVTec AD screw 全部160张测试图（41正常、119异常）。零样本 I-AUROC/I-AUPR/P-AUROC/P-AUPR 分别为85.8578%/93.8389%/97.8954%/28.7522%，在论文报告精度下与螺丝单类结果一致。

另有1/2/4-shot各5组的本地参考敏感性实验，使用Python无放回嵌套采样，旧像素结果为最近邻mask及非插值AP。已按双线性 mask 和梯形 AUPR 完成 15 组重算，详见[复算报告与复现命令](evaluation_outputs/README.md)及[五种子汇总](evaluation_outputs/run/summary.csv)。该实验与官方少样本采样不同，详见docs。当前发布使用作者权重的推理复现记录，后续参考可靠度自适应融合仍处于设计阶段。

服务器已完成 MVTec AD screw、bottle、grid 的 30 组基线（作者有放回抽样），并用统一评测实现复算保存的预测。见[服务器基线报告](server_baselines/README.md)和[30 组指标及差值 CSV](server_baselines/run/per_group.csv)。该结果不与上述五种子 CPU 实验混合统计。

服务器交付材料：[先读摘要](server_baselines/00_先读.md) · [文件结构与内容索引](server_baselines/01_文件结构与内容索引.md)。

## 文件

- adaptcliplib、dataset、metrics、tools、train.py、test.py、scripts 来自原实现或本地复现版本。
- cpu_*.py 为课程CPU运行脚本。cpu_demo.py支持传入单图和权重路径。其余批量脚本需要已有数据清单或特征缓存。
- experiment_records 保存历史指标，docs说明评测差异与任务交接。
- README_UPSTREAM.md包含原项目数据准备、训练和GPU测试说明。scripts/test_adaptclip.sh中跨数据集配置应逐项核对，历史核对记录见docs。

## 本地CPU单图入口

在Python3.11独立环境安装与设备匹配的PyTorch/torchvision，再安装requirements.txt。历史CPU环境清单见docs/CPU环境依赖.txt，包含平台依赖，应根据当前系统选择安装。

按作者要求从 https://huggingface.co/csgaobb/AdaptCLIP 获取VisA训练权重，放到自己指定的路径。首次加载CLIP骨干需要网络或预先准备的缓存。

```sh
python cpu_demo.py --image /path/to/screw.png --checkpoint /path/to/epoch_15.pth --output results/demo
```

输出为单图演示。完整测试必须使用真实标签、明确的图片顺序和统一评测口径。

## 数据和大型实验文件

MVTec AD官方来源 https://www.mvtec.com/company/research/datasets/mvtec-ad ，VisA官方来源 https://github.com/amazon-science/spot-diff 。已有螺丝实验采用Voxel51镜像，尚未与官方压缩包逐文件校验。数据使用遵循其原始许可。

数据集、权重、特征缓存、批量热图通过组内云盘交接。评测交接包为2458932237字节，SHA256为99a09c52ebe751604d6e616e023fae8dafe242a6c641450794d7d0fb06410047，云盘位置由组长补充。解压后按复算报告中的命令运行。预测按清单顺序存储，勿重新排序。

## 协作

每轮实验登记代码提交、数据类别、参考清单、种子、配置、指标定义、耗时和结果路径。对比方法使用相同测试集与参考图，目标测试标签用于最终评测。参数在辅助验证集确定。

本次整理已检查Python语法；当前机器此前验证过CPU推理，整理后的完整跨机器环境与GPU运行仍需各成员按说明验收。
