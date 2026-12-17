import argparse
from pathlib import Path
from dataset.mvtec import MVTecSolver

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
args = parser.parse_args()
root = Path(args.data).resolve()
if (root / "meta.json").exists():
    raise SystemExit("meta.json exists. Preserve it for reproducible sampling.")
solver = MVTecSolver(root=str(root))
solver.CLSNAMES = ["screw", "bottle", "grid"]
solver.run()
