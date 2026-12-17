#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/adaptclip-reproduction"
export LC_ALL=C
url='https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz'
landing='https://www.mvtec.com/research-teaching/datasets/mvtec-ad'
archive="$PWD/data/mvtec_anomaly_detection.tar.xz"
root="$PWD/data/mvtec"
printf '%s\n' "$landing" "$url" 'CC BY-NC-SA 4.0; official MVTec archive; selected screw,bottle,grid only' >logs/mvtec-source.txt
curl -fsSIL --max-time 20 "$url" >logs/mvtec-source.headers
if test ! -f "$archive"; then
  curl -fL --retry 4 --retry-delay 4 --connect-timeout 15 -C - -o "$archive.part" "$url"
  test "$(stat -c %s "$archive.part")" = 5264982680
  mv -- "$archive.part" "$archive"
fi
sha256sum "$archive" >logs/mvtec-archive.sha256
test ! -e "$root"
mkdir -m 700 "$root"
python3 - "$archive" "$root" <<'PY'
from pathlib import Path, PurePosixPath
import collections, shutil, sys, tarfile
archive, root = map(Path,sys.argv[1:])
classes = {'screw','bottle','grid'}
counts = collections.Counter()
with tarfile.open(archive, mode='r|xz') as tar:
    for member in tar:
        path = PurePosixPath(member.name)
        if path.is_absolute() or '..' in path.parts:
            raise RuntimeError('Unsafe tar path: '+member.name)
        for idx, category in enumerate(path.parts):
            if category not in classes:
                continue
            suffix = path.parts[idx:]
            if (len(suffix) == 4 and suffix[1] in {'train','test','ground_truth'}
                    and suffix[3].lower().endswith('.png')):
                if not member.isfile():
                    raise RuntimeError('Image entry is not a regular file: '+member.name)
                target = root.joinpath(*suffix)
                target.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src,dst,1024*1024)
                counts[(category,suffix[1])] += 1
            break
for cls in sorted(classes):
    for phase in ('train','test','ground_truth'):
        n = counts[cls,phase]
        if n == 0:
            raise RuntimeError('Missing selected data: '+cls+'/'+phase)
        print(cls,phase,n)
PY
(
  cd AdaptCLIP
  ../env/bin/python prepare_meta.py --data "$root"
)
sha256sum "$root/meta.json" >logs/mvtec-meta.sha256
env/bin/python ops/verify_mvtec.py --data "$root" --check-images --report logs/mvtec-preflight.json
printf '%s\n' 'DATA_PREFLIGHT_OK'
