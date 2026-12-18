# 样例验收

## A核对结果

结论为通过。输入取自main提交7589d4e，C提供screw零样本及4-shot、seed10的样例。B的正式确认由B另行补充，当前只代表A验收。

- 两组各160张图，均为41正常、119异常，ID、路径、标签对应，两组顺序一致。
- 四个独立参考137、125、292、207各160行，共640行，均可按图片ID关联。
- 所有评分字段有限且在0～1内，指标输出为百分数、差值为百分点，字段足够支持下一轮A整图评分对照。
- 热图max及三种Top均值全部可读取并生成5种评分方法的结果。各图满足max≥Top0.1%均值≥Top0.5%均值≥Top1%均值。
- 核对导出代码与说明，Top像素数为269、1342、2684，使用已平滑热图及float64均值。原始服务器热图未在本机重新计算，该部分依据代码审阅与C的运行记录。
- 零样本I-AUROC/I-AUPR为85.8577577%/93.8389341%，4-shot为84.2590695%/93.3811080%，与已发布统一指标误差小于1e-9个百分点。
- Windows检出后的CSV换行符为CRLF，直接文件哈希与服务器LF文件不同；仅将CRLF还原为LF后，两份CSV的SHA256均与C记录一致。核验脚本明确记录了该转换。

运行命令如下。第二条输出目录已存在时，换用新目录。

```sh
python diagnosis/check_A_sample.py
python diagnosis/analyze_image.py --input diagnosis/sample/image_scores.csv --out diagnosis/sample/A_analysis
```

机器记录见A_checks.json，逐组结果见A_analysis/image_score_comparison.csv。样例仅核验接口和数值，不据此选择Top比例或确定改进结论。

## 交接状态

A确认通过，可供下一阶段使用。待B补充排序、参考分歧及案例接口的验收结论，三人确认后由C扩展导出全部数据。
