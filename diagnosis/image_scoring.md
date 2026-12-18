# A的整图打分核对与评分对照入口

核对基线main提交d6491b3，服务器入口明确设置fusion_type=average_mean。下面的分数均取异常通道。程序来源见test.py第249～301行、adaptcliplib/adaptclip.py第589～622及第750～805行，服务器实际调用见server_baselines/provenance/inference_overrides/server_baseline.py。

## 零样本怎么算

令v、t为视觉与文本分支的整图异常分数，V、T为对应位置图。分支整图logit先softmax再取异常通道。

最终热图 M0 = Gaussian((V+T)/2, sigma=4)。取m0=max(M0)，整图分数 S0=(v+t+m0)/3。

这个max取的是平滑后的全图最大值。整图分支分数与热图最大值一起参与最终排序。

## 少样本怎么算

PQ使用四层特征。每层的整图logit各自softmax，取异常通道再对四层平均，得到p。每层局部分数也取异常通道再平均，得到P。四层直接对齐差异图取调和平均，得到D。

令H表示调和平均，对两个正数H(a,b)=2ab/(a+b)。最终热图 Mk = Gaussian(H((V+T+P)/3,D), sigma=4)。令mk=max(Mk)，整图分支平均g=(v+t+p)/3，最终整图分数Sk=H(g,mk)。

官方代码通过倒数求和计算H，定位代码时应按实际实现核验零值行为。已保存的输出先检查有限性。

PQ的整图输入本身也由空间特征汇总而来。每层先将待测特征与对齐残差结合，经过共享BN；每个通道的空间均值与最高10个位置均值取平均，再送整图头。这里的Top10发生在特征通道内，与最终热图的Top像素汇总是两个位置。

## 为什么需要检查

零样本最终用算术平均，少样本最终用调和平均，且少样本热图也引入PQ和对齐差异。因此定位变好与整图排序改善之间需要实测。更换参考会影响PQ和差异图，最终整图分数也会跟着变化。当前记录不能单独确定哪一步导致退化。

本轮对同一张已保存热图计算max及Top 0.1%、0.5%、1%均值，与原整图分数比较。Top计数为ceil(比例×像素数)，至少一个。脚本读取C导出的汇总值，不重新生成热图。局部预测不变时，定位指标沿用对应基线。

## 等C提供什么

先提供screw、4-shot、seed10及对应零样本的样例，随后是30组完整导出。CSV至少包含category、shot、seed、query_id、label、original_score、map_max、top_0p1_mean、top_0p5_mean、top_1_mean。相同类别各组必须使用同一批有标签ID，单组内ID不能重复，分数有限。来源与数组顺序由C的manifest及验收文件说明。

## A如何运行

Python3.11及以上，评分脚本仅依赖标准库，Windows和Linux均可使用。在仓库根目录运行，out选择新的目录。

```sh
python diagnosis/analyze_image.py --input diagnosis/sample/image_scores.csv --out diagnosis/sample/A_analysis
python diagnosis/analyze_image.py --input diagnosis/data/image_scores.csv --out diagnosis/results/A_image
```

产生image_score_comparison.csv（逐组逐方法）、image_score_summary.csv（按类别、shot和方法汇总）、image_analysis_run.json（输入/脚本哈希与口径）。I-AUROC/I-AUPR为百分数，对原分数的差值为百分点。AP同时保留供核验。标准差使用ddof=1，单次结果留空。

先将original_score计算出的指标与server_baselines/run/per_group.csv对应组比较，确认差异在核定容差内，再解释其他汇总方法。分析目录分别容纳A/B结果，避免两人覆盖文件。

三类已用于开发分析。当前比较用于选择下一候选规则，后续比例和参数须明确验证方案，并在未参与设计的类别上检验。

## 当前完成状态

已完成原打分代码阅读和评分对照脚本。脚本可用小型已知答案验证指标、同分、CSV读取和输出。C的样例尚未接入，本阶段没有新增真实性能结论。收到样例后继续核对原指标、汇总对照并写A_findings.md。
