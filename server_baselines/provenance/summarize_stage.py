"""Create a lightweight handoff from completed runs without copying predictions."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from run_recorded import REFERENCE_PCT, matrix


METRICS = tuple(REFERENCE_PCT)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(root, phase):
    rows, missing = [], []
    for category, shot, seed in matrix(phase):
        path = root / category / f"shot_{shot}" / f"seed_{seed}"
        if not (path / "SUCCESS").is_file():
            missing.append(str(path))
            continue
        config = read(path / "run.json")
        resources = read(path / "resource.json")
        references = read(path / "references.json")
        scores = read(path / "metrics_aupr.json")
        row = {"category": category, "shot": shot, "seed": seed}
        row.update({f"{k}_pct": round(scores[k] * 100, 6) for k in METRICS})
        row.update(
            seconds=resources["elapsed_seconds"],
            gpu_peak_MiB=resources["gpu_device_sampled_peak_MiB"],
            source_sha256=config["source_sha256"],
            runner_sha256=config["runner_sha256"],
            env_sha256=config["environment_sha256"],
            meta_sha256=config["meta_sha256"],
            gpu=config["gpu_selector"],
            reference_paths=json.dumps(references["paths"], ensure_ascii=False),
            command=config["command"],
            run_path=str(path),
        )
        rows.append(row)
    return rows, missing


def grouped(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["category"], row["shot"])].append(row)
    for (cat, shot), items in groups.items():
        values = []
        for metric in METRICS:
            samples = [r[f"{metric}_pct"] for r in items]
            val = f"{mean(samples):.3f}"
            if len(samples) > 1:
                val += f" ± {stdev(samples):.3f}"
            values.append(val)
        yield cat, shot, len(items), values


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase", choices=["acceptance", "screw-few", "expansion"])
    a.add_argument("--results", type=Path, required=True)
    a.add_argument("--handoff", type=Path, required=True)
    args = a.parse_args()
    root = args.results.resolve()
    rows, missing = collect(root, args.phase)
    if not rows or missing:
        raise SystemExit("Stage incomplete; no final handoff written. Pending: " + "; ".join(missing))
    args.handoff.mkdir(parents=True, exist_ok=True)
    table = args.handoff / f"{args.phase}.csv"
    report = args.handoff / f"{args.phase}.md"
    if table.exists() or report.exists():
        raise SystemExit("Final stage handoff already exists; not overwritten.")
    with table.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        f"# AdaptCLIP 基线阶段：{args.phase}", "",
        f"- 完成工作：{len(rows)}/{len(matrix(args.phase))} 组推理和记录。",
        "- 配置：VisA 适配器 → MVTec AD，ViT-L/14@336px，518×518，原方法设置。",
        "- 结果：下表指标为百分数；少样本为种子 10/20/30 的均值 ± 样本标准差。",
        "- 口径：AUPR 是 PR 曲线积分；少样本按作者代码有放回抽样。",
        "- 问题及限制：本轮自行生成 meta，原论文参考列表未确认；旧独立采样不合并。",
        f"- 文件位置：`{root}`；逐组指标与参考列表：`{table}`。",
        "- 大型像素预测留在服务器各组的 `official/` 目录。", "",
        "| 类别 | Shot | 组数 | I-AUROC | I-AUPR | P-AUROC | P-AUPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cat, shot, n, metric_values in grouped(rows):
        lines.append("| " + " | ".join([cat, str(shot), str(n), *metric_values]) + " |")
    if args.phase == "acceptance":
        first = Path(rows[0]["run_path"])
        acceptance = read(first / "acceptance.json")
        time_details = (first / "time.txt").read_text(encoding="utf-8")
        rss = next((s.split(":")[-1].strip() for s in time_details.splitlines()
                    if "Maximum resident set size" in s), "未记录")
        lines.extend([
            "", "## 验收详情", "",
            "- 数据：160 张（41 正常、119 异常）。",
            f"- 比较阈值：每项与参考相差 ≤{acceptance['tolerance_pp']:.2f} 个百分点。",
            f"- 耗时：{rows[0]['seconds']:.2f} 秒；CPU 峰值 RSS：{rss} KiB；"
            f"GPU 整卡采样峰值：{rows[0]['gpu_peak_MiB']} MiB。",
            "- 下一步：完成 screw 1/2/4-shot，再扩展预先固定的 bottle 和 grid。",
            "", "| 指标 | 服务器 (%) | CPU 参考 (%) | 差值 (百分点) |",
            "| --- | ---: | ---: | ---: |",
        ])
        for k, v in acceptance["metrics"].items():
            lines.append(f"| {k} | {v['actual_percent']:.4f} | "
                         f"{v['reference_percent']:.4f} | "
                         f"{v['delta_percentage_points']:+.4f} |")
    elif args.phase == "screw-few":
        lines.extend(["", "下一步：在相同设置下完成预先固定的 bottle 和 grid。"])
    else:
        lines.extend(["", "下一步：汇报原方法基线；如开展自适应融合，另建辅助验证集选参，"
                      "不使用这些目标测试标签和 mask 选参。"])
    with report.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(report)
    print(table)


if __name__ == "__main__":
    main()
