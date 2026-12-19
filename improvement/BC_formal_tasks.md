# C、B 下一阶段交接

从已冻结的 main 5777dd7 或其后包含原三类结果的 main 开始，保持冻结配置不变。

## C（服务器）

对 leather、metal_nut、transistor 共三个新类别运行原 AdaptCLIP 推理，每类完整测试集10组（0-shot 一组，1/2/4-shot 各 seed10/20/30），共30组。沿用原 CLIP 权重、适配器、预处理、随机抽样和统一评测。正常参考从各自正常训练图库有放回选择，记录全部位置，包括重复。保留原预测，导出27组少样本分支中间分数（v/t/p、最终热图最大值、原分数）、3组零样本原分数、四项指标、参考清单及 meta。

现有 prepare_data.py、export_components.py、collect.py 的类别和范围写死为开发及辅助范围，请在新服务器脚本或新分支中扩展 heldout 范围，沿用原推理逻辑，保留原阶段脚本。先检查一组，然后批跑。收集时按 B 的 inputs_B.py 中 heldout 接口生成收据：scope=heldout、passed=true、lambda_selected_or_tuned=false 等字段，保持组数、图序、标签、参考路径、mask 检查、原分数重建与热图 SHA256 一致。由本机 score_frozen.py 调用此接口。不要用新类别结果再选参。

提交到 GitHub 的内容：

- improvement/data/heldout/component_scores.csv、zero_scores.csv、original_metrics.csv、reference_positions.csv、meta.json、checks.json。
- 新范围提取/推理/收集脚本、运行命令、环境版本和验收记录（建议 improvement/server/heldout/ 与 improvement/C_heldout.md）。
- 原始数组保留服务器，逐组路径及哈希写入交接记录。

## B（本地）

A 的原三类逐图评分已经生成。使用之前准备的 evaluate_cross_category.py 复跑 development 范围，核对 A 的实际结果和冻结配置。统计五种方法四项指标及均值、样本标准差、相对原少样本和零样本差值、退化组数/平均与最大降幅、配对排序变化。分析动态权重是否优于固定权重与去PQ，特别检查网格收益、螺丝的残余退化和瓶子优势。开发结果与后续独立检验分开。

    python -B improvement/evaluate_cross_category.py --scope development --out improvement/results/B_development

提交到仓库：

- improvement/results/B_development/per_group.csv、summary.csv、degradation.csv、pair_changes.csv、metric_checks.json。
- improvement/B_development.md，记录原三类主要发现及限制。
- 等 C 交付且 A 完成新类别评分后，按相同规则提交 improvement/results/B_heldout/ 五份表及新类别分析。无需提前等待 C 才开始开发结果统计。

A 接到 C 完整小表后将运行 score_frozen.py --scope heldout 生成对应逐图文件。本轮所有实验使用 λ=10。
