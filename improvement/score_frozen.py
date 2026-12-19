"""Run the frozen A score calculation for development or held-out data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from evaluate_cross_category import frozen_lambda, load
from fuse import prepare, read_rows
from inputs_B import inputs

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("development", "heldout"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    config_path = ROOT / "config/frozen.json"
    config = load(config_path)
    lam = frozen_lambda(config, load(ROOT / "results/validation/independent_checks.json"))
    data = args.data or ROOT / "data" / args.scope
    _, _, _, hashes = inputs(data, args.scope)
    rows, checks = prepare(read_rows(data / "component_scores.csv"), read_rows(data / "zero_scores.csv"), lam)
    checks.update(scope=args.scope, input_sha256_lf=hashes,
                  frozen_config_sha256_lf=hashlib.sha256(config_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    args.out.mkdir(parents=True)
    with (args.out / "per_image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "checks.json").write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")
    print("PASS", args.scope, checks["groups"], checks["rows"], "lambda", lam)


if __name__ == "__main__":
    main()
