"""Local A sample checks using exported tables, without server heatmap arrays."""
import csv
import hashlib
import json
import math
from pathlib import Path

from analyze_image import METHODS, metrics, read_groups

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'diagnosis/sample'


def main():
    audit = json.loads((SAMPLE / 'checks.json').read_text(encoding='utf-8'))
    hashes = {}
    for name in ('image_scores.csv', 'single_reference_scores.csv'):
        # Git on Windows may expand LF to CRLF in the working tree.
        actual = hashlib.sha256((SAMPLE / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        assert actual == audit['output_files'][name]['sha256'], name
        hashes[name] = actual
    groups = read_groups(SAMPLE / 'image_scores.csv')
    assert set(groups) == {('screw', 0, 10), ('screw', 4, 10)}
    ordered_ids = None
    results = []
    for (category, shot, seed), rows in sorted(groups.items()):
        assert len(rows) == 160 and sum(r['label'] for r in rows) == 119
        ids = [r['query_id'] for r in rows]
        if ordered_ids is None:
            ordered_ids = ids
        assert ids == ordered_ids
        assert len({r['query_relative_path'] for r in rows}) == 160
        assert all(r['query_id'] == r['query_relative_path'].replace('/test/', '__').replace('/', '__').removesuffix('.png') for r in rows)
        assert all(r['label'] == int('/good/' not in r['query_relative_path']) for r in rows)
        for row in rows:
            assert all(0 <= row[m] <= 1 for m in METHODS)
            assert row['map_max'] + 1e-12 >= row['top_0p1_mean']
            assert row['top_0p1_mean'] + 1e-12 >= row['top_0p5_mean']
            assert row['top_0p5_mean'] + 1e-12 >= row['top_1_mean']
        auc, pr, _ = metrics([r['label'] for r in rows], [r['original_score'] for r in rows])
        published = json.loads((ROOT / f'server_baselines/run/groups/screw_{shot}shot_seed10.json').read_text())['unified']
        differences = {'I_AUROC_pp': (auc-published['I-AUROC'])*100,
                       'I_AUPR_pp': (pr-published['I-AUPR'])*100}
        assert max(abs(v) for v in differences.values()) < 1e-9
        results.append(dict(shot=shot, count=len(rows), normal=41, abnormal=119,
                            I_AUROC_pct=auc*100, I_AUPR_pct=pr*100, differences_pp=differences))
    with (SAMPLE / 'single_reference_scores.csv').open(encoding='utf-8-sig', newline='') as stream:
        references = list(csv.DictReader(stream))
    assert len(references) == 640
    ref_ids = list(dict.fromkeys(r['reference_id'] for r in references))
    assert ref_ids == ['screw__137', 'screw__125', 'screw__292', 'screw__207']
    for ref in ref_ids:
        rows = [r for r in references if r['reference_id'] == ref]
        assert [r['query_id'] for r in rows] == ordered_ids
        assert all(math.isfinite(float(r['score'])) and 0 <= float(r['score']) <= 1 for r in rows)
    assert audit['top_pixel_counts'] == {'top_0p1_mean':269, 'top_0p5_mean':1342, 'top_1_mean':2684}
    output = dict(passed=True, hash_normalization='CRLF to LF for Git text checkout', hashes=hashes, baseline_results=results,
                  reference_rows=640, reference_ids=ref_ids,
                  scope='CSV values and exporter code reviewed; raw server arrays not independently recalculated')
    (SAMPLE / 'A_checks.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print('A sample acceptance PASS')


if __name__ == '__main__':
    main()
