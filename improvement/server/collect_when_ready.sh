#!/usr/bin/env bash
set -euo pipefail
umask 077
P="$HOME/adaptclip-reproduction"; X="$P/improvement-stage/c-phase1-v1"
cd "$X"
for _ in $(seq 1 200); do
 if grep -qx GPU0_DONE logs/gpu0.log && grep -qx GPU1_DONE logs/gpu1.log; then break; fi
 if grep -qaE 'Exit status: [1-9]|Traceback|refusing launch' logs/gpu{0,1}.log; then tail -30 logs/gpu{0,1}.log; exit 1; fi
 sleep 5
done
grep -qx GPU0_DONE logs/gpu0.log; grep -qx GPU1_DONE logs/gpu1.log
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/usr/bin/time -v "$P/unified-evaluation/env/bin/python" -B code/collect.py \
 --stage "$X" --out "$X/handoff" --adapter-dir "$P/unified-evaluation/tools/v2" \
 --evaluator "$P/unified-evaluation/tools/v2/main_evaluate.py" --source-main 71d1bacbb047e309598b3fc34d4c31fc30518af0
tar -czf receipts.tar.gz handoff logs run.sh collect_when_ready.sh aux-mvtec/data_receipt.json
sha256sum receipts.tar.gz
du -sh aux-mvtec runs handoff
df -h .
echo HANDOFF_READY
