#!/usr/bin/env bash
set -euo pipefail
umask 077
X="$(cd "$(dirname "$0")" && pwd -P)"
cd "$X"
for _ in $(seq 1 120); do
  if test -f heldout-mvtec/data_receipt.json; then break; fi
  if grep -qs Traceback logs/data.log; then cat logs/data.log; exit 1; fi
  sleep 5
done
python3 - <<'PY'
from pathlib import Path
import json, shutil
p=Path.cwd()
r=json.loads((p/'heldout-mvtec/data_receipt.json').read_text())
assert r['passed']
n=sum(x['test'] for x in r['classes'].values())
forecast=11*n*4*518**2
free=shutil.disk_usage(p).free
assert free>=forecast+6*2**30, (free,forecast)
print('Estimated map bytes',forecast,'available',free,flush=True)
PY
bash run.sh 1 --only leather 0 10 >logs/pilot-zero.log 2>&1
bash run.sh 1 --only leather 4 10 >logs/pilot-few.log 2>&1
test -f runs/heldout/leather/shot_4/seed_10/SUCCESS
echo PILOT_OK
bash -c 'set -e; bash run.sh 0 --category metal_nut; bash run.sh 0 --category transistor' >logs/gpu0.log 2>&1 &
p0=$!
bash run.sh 1 --category leather >logs/gpu1.log 2>&1 &
p1=$!
c0=0; c1=0
wait "$p0" || c0=$?
wait "$p1" || c1=$?
test "$c0" -eq 0 && test "$c1" -eq 0
echo ALL_INFERENCE_DONE
P="$HOME/adaptclip-reproduction"; U="$P/unified-evaluation"
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/time -v "$U/env/bin/python" -B code/collect.py \
 --stage "$X" --out "$X/handoff" --adapter-dir "$U/tools/v2" --evaluator "$U/tools/v2/main_evaluate.py" \
 --scope heldout --source-main 5777dd7fc70283e4b6fc07a7f26803ad6a4c9135 >logs/collect.log 2>&1
{
 date -u --iso-8601=seconds
 nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
 "$P/env/bin/python" --version
 df -h .
 du -sh heldout-mvtec runs handoff
 sha256sum code/*.py code/frozen.json run.sh batch.sh
} >logs/environment.txt
tar -czf receipts.tar.gz handoff logs run.sh batch.sh heldout-mvtec/data_receipt.json
sha256sum receipts.tar.gz
echo HANDOFF_READY
