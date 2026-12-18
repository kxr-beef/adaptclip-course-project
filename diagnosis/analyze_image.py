"""Compare image scoring methods in C's exported CSV; requires Python 3.11+."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

METHODS = ('original_score', 'map_max', 'top_0p1_mean', 'top_0p5_mean', 'top_1_mean')


def metrics(labels, scores):
    """Exact pairwise AUROC and threshold-ordered trapezoidal PR area."""
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError('Both normal and anomalous samples are required')
    blocks = defaultdict(lambda: [0, 0])
    for label, score in zip(labels, scores):
        blocks[score][label] += 1
    tp = fp = 0
    previous_precision = 1.0
    auroc = aupr = ap = 0.0
    for score in sorted(blocks, reverse=True):
        normal, abnormal = blocks[score]
        auroc += abnormal * (negatives - fp - normal / 2)
        tp += abnormal
        fp += normal
        precision = tp / (tp + fp)
        recall_step = abnormal / positives
        aupr += recall_step * (previous_precision + precision) / 2
        ap += recall_step * precision
        previous_precision = precision
    return auroc / (positives * negatives), aupr, ap


def read_groups(path):
    groups = defaultdict(list)
    seen = set()
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'category', 'shot', 'seed', 'query_id', 'label', *METHODS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Missing columns: {required - set(reader.fieldnames or [])}')
        for row in reader:
            key = (row['category'], int(row['shot']), int(row['seed']))
            identity = (*key, row['query_id'])
            if identity in seen:
                raise ValueError(f'Duplicate image: {identity}')
            seen.add(identity)
            row['label'] = int(row['label'])
            if row['label'] not in (0, 1):
                raise ValueError('Labels must be 0 or 1')
            for method in METHODS:
                row[method] = float(row[method])
                if not math.isfinite(row[method]):
                    raise ValueError(f'Non-finite {method}: {identity}')
            groups[key].append(row)
    if not groups:
        raise ValueError('Empty input')
    # Comparable groups must contain the same labeled images within a category.
    identities = {}
    for (category, shot, seed), rows in groups.items():
        current = {r['query_id']: r['label'] for r in rows}
        if category in identities and identities[category] != current:
            raise ValueError(f'Image IDs or labels differ within {category}')
        identities[category] = current
    return groups


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a new output directory to preserve earlier results')
    groups = read_groups(args.input)
    records = []
    for (category, shot, seed), rows in sorted(groups.items()):
        labels = [r['label'] for r in rows]
        original_auc, original_pr, _ = metrics(labels, [r['original_score'] for r in rows])
        for method in METHODS:
            auc, pr, ap = metrics(labels, [r[method] for r in rows])
            records.append(dict(category=category, shot=shot, seed=seed, n=len(rows),
                                method=method, I_AUROC_pct=auc * 100, I_AUPR_pct=pr * 100,
                                I_AP_pct=ap * 100, delta_AUROC_original_pp=(auc-original_auc)*100,
                                delta_AUPR_original_pp=(pr-original_pr)*100))
    summaries = []
    buckets = defaultdict(list)
    for record in records:
        buckets[(record['category'], record['shot'], record['method'])].append(record)
    for (category, shot, method), values in sorted(buckets.items()):
        if shot == 0 and len(values) != 1:
            raise ValueError('Expected one zero-shot run per category')
        summary = dict(category=category, shot=shot, method=method, n_seeds=len(values))
        for field in ('I_AUROC_pct', 'I_AUPR_pct', 'delta_AUROC_original_pp', 'delta_AUPR_original_pp'):
            numbers = [v[field] for v in values]
            summary[field + '_mean'] = statistics.mean(numbers)
            summary[field + '_sd'] = statistics.stdev(numbers) if len(numbers) > 1 else ''
        summaries.append(summary)
    args.out.mkdir(parents=True)
    write_csv(args.out / 'image_score_comparison.csv', records)
    write_csv(args.out / 'image_score_summary.csv', summaries)
    metadata = dict(input=str(args.input.resolve()), input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    groups=len(groups), methods=METHODS, metric='threshold-ordered trapezoidal AUPR; ties grouped; sample SD',
                    scope='Development comparison; input validation does not prove source provenance')
    (args.out / 'image_analysis_run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Compared {len(groups)} groups; results in {args.out}')


if __name__ == '__main__':
    main()
