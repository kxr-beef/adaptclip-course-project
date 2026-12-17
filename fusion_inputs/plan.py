"""Build a label-free reference plan from the versioned baseline evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

CATEGORIES = ("screw", "bottle", "grid")
SEEDS = (10, 20, 30)
PILOT = ("screw", 4, 10)
BASE_COMMIT = "2664355f0a638d45e916f320933759dd66ed045d"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def baseline_dir(root, cls, shot, seed):
    return root / cls / f"shot_{shot}" / f"seed_{seed}"


def build(evidence):
    meta_path = evidence / "provenance/meta.json"
    meta = read(meta_path)
    meta_sha = sha(meta_path)
    normal = {c: {r["img_path"] for r in meta["train"][c] if r["anomaly"] == 0}
              for c in CATEGORIES}
    sizes = {c: len(meta["test"][c]) for c in CATEGORIES}
    groups, refs, versions = [], {}, None
    for c in CATEGORIES:
        for s in (0, 1, 2, 4):
            for seed in ((10,) if s == 0 else SEEDS):
                p = evidence / "run/groups" / f"{c}_{s}shot_seed{seed}.json"
                row = read(p)
                assert (row["category"], row["shot"], row["seed"]) == (c, s, seed)
                assert row["meta_sha256"] == meta_sha and row["query_count"] == sizes[c]
                versions = versions or row["inference_versions"]
                assert row["inference_versions"] == versions
                paths = row["references"]["paths"]
                assert len(paths) == s and set(paths) <= normal[c]
                ordered = []
                for i, path in enumerate(paths, start=1):
                    ident = f"{c}__{PurePosixPath(path).stem}"
                    ref = refs.setdefault(ident, {"id": ident, "category": c, "image": path,
                                                   "reused_baseline_seed": None, "positions": []})
                    assert path == ref["image"]
                    if s == 1 and ref["reused_baseline_seed"] is None:
                        ref["reused_baseline_seed"] = seed
                    if s in (2, 4):
                        ordered.append(ident)
                        ref["positions"].append({"shot": s, "seed": seed, "position": i})
                if s in (2, 4):
                    groups.append({"category": c, "shot": s, "seed": seed,
                                   "reference_ids": ordered, "baseline_reference_paths": paths,
                                   "baseline_evidence_sha256": sha(p)})
    refs = {k: v for k, v in refs.items() if v["positions"]}
    counts = {}
    for c in CATEGORIES:
        records = [r for r in refs.values() if r["category"] == c]
        new = sum(r["reused_baseline_seed"] is None for r in records)
        counts[c] = {"queries": sizes[c], "unique_references": len(records),
                     "reuse": len(records) - new, "new": new,
                     "new_query_reference_pairs": sizes[c] * new,
                     "new_heatmap_payload_bytes": sizes[c] * new * 518**2 * 4}
    pilot = next(g for g in groups if (g["category"], g["shot"], g["seed"]) == PILOT)
    return {"baseline_git_commit": BASE_COMMIT, "meta_sha256": meta_sha,
            "inference_versions": versions, "baseline_unified_csv_sha256": sha(evidence/"run/per_group.csv"),
            "settings": {"image_size": 518, "feature_layers": [6, 12, 18, 24],
                         "DPAM_layer": 20, "pq_context": True, "sigma": 4,
                         "batch_size": 1, "fusion_type": "average_mean",
                         "predictions": "official final postprocessed score and map"},
            "groups": groups, "references": dict(sorted(refs.items())), "pilot": pilot, "counts": counts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-evidence", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan = build(a.baseline_evidence)
    save(a.out/"reference_plan.json", plan)
    with (a.out/"reference_positions.csv").open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("category", "shot", "seed", "position_1based", "reference_id", "reference_path",
                    "reused_1shot_seed"))
        for g in plan["groups"]:
            for i, ident in enumerate(g["reference_ids"], start=1):
                row = plan["references"][ident]
                w.writerow((g["category"], g["shot"], g["seed"], i, ident, row["image"],
                            row["reused_baseline_seed"]))
    print(json.dumps(plan["counts"], indent=2))


if __name__ == "__main__":
    main()
