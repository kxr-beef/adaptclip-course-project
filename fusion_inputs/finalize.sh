#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P="$HOME/adaptclip-reproduction"
cd "$P/fusion-stage/v1"
for i in $(seq 1 120); do
  if grep -qs 'Exit status: 0' records/remaining.log && test -f records/remaining_acceptance.json; then break; fi
  if grep -qs 'Exit status: [1-9]' records/remaining.log; then echo 'Bulk failed'; exit 1; fi
  sleep 5
done
grep -q 'Exit status: 0' records/remaining.log
common=(--baseline "$P/results/v1" --plan "$PWD/records/reference_plan.json")
"$P/env/bin/python" -B code/fixed_fuse.py --endpoint-audit "${common[@]}" --out records/fixed_endpoints.json
for alpha in 0 1; do
  "$P/env/bin/python" -B code/fixed_fuse.py "${common[@]}" \
    --category screw --shot 4 --seed 10 --weight "$alpha" --out "$PWD/fixed_endpoint_examples/weight_$alpha"
done
"$P/env/bin/python" -B code/describe.py --baseline "$P/results/v1" --stage "$PWD" --out records/distributions
"$P/env/bin/python" - "$PWD" <<'PY'
from pathlib import Path
import json, hashlib, shutil, subprocess, sys
stage=Path(sys.argv[1])
p=stage.parent.parent
def sha(x):
    with x.open('rb') as f:
        h=hashlib.sha256()
        for part in iter(lambda: f.read(4<<20),b''): h.update(part)
        return h.hexdigest()
preds=json.loads((stage/'records/distributions/prediction_manifest.json').read_text())
assert len(preds)==32
data={
 "data":str(p/'data/mvtec'),
 "inference_project":str(p/'AdaptCLIP'),
 "inference_python":str(p/'env/bin/python'),
 "baseline_read_only_inputs":str(p/'results/v1'),
 "existing_unified_results":str(p/'unified-evaluation/all_30_v2'),
 "existing_unified_csv_sha256":sha(p/'unified-evaluation/all_30_v2/per_group.csv'),
 "baseline_complete_groups":len(list((p/'results/v1').glob('*/*/*/SUCCESS'))),
 "new_predictions":str(stage/'single'),
 "query_order":str(stage/'query_order'),
 "endpoint_examples":str(stage/'fixed_endpoint_examples'),
 "new_prediction_array_bytes":sum(sum(v['bytes'] for v in r['files'].values()) for r in preds.values()
   if r['provenance']=='explicit_single_reference'),
 "cache_location":"One process, CPU RAM per category; reload unchanged model for each reference; no persistent cache files.",
 "cache_peak_tensor_payload_bytes":max(x['cache_bytes_cpu_ram'] for x in preds.values()),
 "cache_hit_queries_total":sum(x['cache_hit_queries'] for x in preds.values()),
 "remaining_stage_free_bytes":shutil.disk_usage(stage).free,
 "code_hashes":{f.name:sha(f) for f in sorted((stage/'code').glob('*.py'))},
 "run_stage_shell_sha256":sha(stage/'run_stage.sh'),
 "cuda_gpu": subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"],text=True).strip(),
 "nvidia_visible_device_during_inference":1,
}
assert data["baseline_complete_groups"]==30
for alpha in (0,1):
    out=stage/'fixed_endpoint_examples'/f'weight_{alpha}'
    info=json.loads((out/'fusion.json').read_text())
    source=Path(info['zero_source'] if alpha==0 else info['few_source'])
    assert (out/'SUCCESS').is_file()
    assert all(row['sha256']==sha(source/(key+'.npy')) for key,row in info['arrays'].items())
    assert all(row['sha256']==sha(out/(key+'.npy')) for key,row in info['arrays'].items())
    shutil.copyfile(out/'fusion.json',stage/'records'/f'fixed_weight_{alpha}.json')
data["serialized_endpoint_examples"]="Byte-for-byte .npy SHA-256 matches the baseline at both weights."
with (stage/'records/storage_and_runtime.json').open('x') as f: json.dump(data,f,indent=2)
PY
tar -czf "$PWD/evidence.tar.gz" \
   code run_stage.sh finalize.sh query_order \
   records/pilot_acceptance.json records/pilot_predictions.json records/pilot.log \
   records/remaining_acceptance.json records/remaining.log \
   records/fixed_endpoints.json records/fixed_weight_0.json records/fixed_weight_1.json \
   records/distributions records/storage_and_runtime.json
sha256sum evidence.tar.gz
echo FUSION_INPUTS_DONE
