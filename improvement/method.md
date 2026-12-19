# A：整图自适应融合第一阶段

使用已有六组 seed10（screw、bottle、grid 的 2/4-shot）验证实现，共642条逐图记录。模型骨干和局部热图沿用原方法。脚本仅使用 Python 标准库。

## 公式

令 v、t、p 分别为视觉、文本、PQ 整图异常分数，m 是原少样本平滑后热图最大值。设 b=(v+t)/2、d=abs(p-b)、w=exp(-lambda*d)/3。

- 原少样本：保存的 original_score；另输出 reconstructed_original = H((v+t+p)/3,m) 用于核对。
- 去 PQ 整图：H(b,m)。
- 固定降权：H((1-1/6)*b+p/6,m)。
- 自适应：H((1-w)*b+w*p,m)。
- 原零样本：对应类别和 query_id 的保存分数 zero_original。

H(a,b)=2ab/(a+b)，两者均为0时取0。lambda=0 恢复原等权公式（浮点容差2e-6）。标签仅用于匹配和后续评测，权重计算不使用标签。各方法保留同一个少样本热图，因此可沿用该组的像素指标。

正式 lambda 候选为0、1、3、5、10，按计划在 carpet、capsule 上选择。样例的 lambda=3 仅用于接口检查，不是最终参数。

## 运行样例

    python improvement/fuse.py --components diagnosis/data/component_scores.csv --zero-scores diagnosis/data/image_scores.csv --lambda 3 --out improvement/checks/sample_A_replay

服务器交接后的 components 和 zero-scores 参数可分别替换为对应目录的 component_scores.csv、zero_scores.csv。脚本接受1/2/4-shot，检查组内ID完整性、标签/路径对应、分数范围、重建误差；输出目录需为新目录。

## 输出

- per_image.csv：每张图的类别、shot、seed、ID、标签、原分支分数、热图峰值、b/d/w/g_new、原零样本和少样本分数、两种固定对照及自适应结果。所有分数为0–1，越大越可疑。
- checks.json：组数、行数、输入和脚本哈希、重建误差、权重范围。
- checks/sample_A.json：六组样例验收记录及额外边界检查。
- checks/sample_A/per_image.csv：B可直接使用的逐图样例。每组应按全部测试图片计算指标，零样本在每组重复用于配对比较。

下一步由B独立复核样例评分和指标，C的辅助验证交接通过后再确定统一参数。
