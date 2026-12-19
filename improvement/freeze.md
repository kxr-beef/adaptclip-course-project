# 正式实验冻结记录 v1

A、B、C 前序成果已合并至 main 4de0fb7。A 与 B 在两个辅助类别的 18 个少样本组独立选择 λ=10。本机再次运行双方选参代码，四份 A 结果与原提交一致，B 对 146 行结果的核对通过，21 项单元测试全部通过，跨类别接口测试通过。

正式配置见 config/frozen.json。统一采用 λ=10，固定对照权重 1/6，去 PQ 整图权重为 0，原少样本采用保存的原始分数。所有方法沿用对应少样本热图及原像素指标。评价类别、参考种子、抽样、四项指标、等权汇总、退化和排序统计规则均在配置中登记。

辅助验证 I-AUROC：原少样本 96.9507%，固定降权 97.2056%，自适应 λ=10 为 97.3740%，去 PQ 整图 97.3895%。动态权重在辅助验证上未超过去 PQ 对照，正式独立检验保留该对照。搜索在预先指定的上界停止。

后续分工：

- C：在 leather、metal_nut、transistor 各运行10组原基线，导出27组少样本分量及三组零样本、指标、meta、参考清单、检查记录，放入 improvement/data/heldout。沿用原服务器参数和统一评测，不为这些类别调整 λ。
- A：使用冻结参数执行原三个开发类别的对照；C 交付后使用同一算法执行新类别。输出 improvement/results/development/per_image.csv 与 improvement/results/heldout/per_image.csv。
- B：使用 evaluate_cross_category.py 独立计算四项指标和汇总，比较退化与排序变化，分别提交开发与独立检验结果。

运行命令（从仓库根目录，输出目录需尚不存在）：

    python -B improvement/fuse.py --components improvement/data/development/component_scores.csv --zero-scores improvement/data/development/zero_scores.csv --lambda 10 --out improvement/results/development
    python -B improvement/evaluate_cross_category.py --scope development --out improvement/results/B_development
    python -B improvement/fuse.py --components improvement/data/heldout/component_scores.csv --zero-scores improvement/data/heldout/zero_scores.csv --lambda 10 --out improvement/results/heldout
    python -B improvement/evaluate_cross_category.py --scope heldout --out improvement/results/B_heldout

本轮只完成冻结，不读取尚未交付的独立类别。核验记录见 checks/freeze_B_recheck.json、checks/freeze_smoke.json。
