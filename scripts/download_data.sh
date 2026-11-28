#!/bin/bash
# Download UCF101 (keep the 10 TAG classes) and TAG-Bench into data/.  ~7 GB download.
# Needs: wget, a RAR extractor (bsdtar from libarchive, or unrar), python with huggingface_hub.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads
CLASSES=$(cat metadata/classes.txt)
if [ ! -d data/UCF101 ]; then
  [ -s data/downloads/UCF101.rar ] || wget -c -O data/downloads/UCF101.rar https://www.crcv.ucf.edu/data/UCF101/UCF101.rar
  mkdir -p data/ucf_tmp
  pats=""; for c in $CLASSES; do pats="$pats UCF-101/$c/*"; done
  if command -v bsdtar >/dev/null; then bsdtar -xf data/downloads/UCF101.rar -C data/ucf_tmp $pats
  else (cd data/ucf_tmp && unrar x -idq ../downloads/UCF101.rar $pats); fi
  mv data/ucf_tmp/UCF-101 data/UCF101 && rmdir data/ucf_tmp
fi
for c in $CLASSES; do printf "%-18s %s videos\n" $c $(ls data/UCF101/$c | wc -l); done
python -c "from huggingface_hub import snapshot_download as s; s('dghadiya/TAG-Bench-Video', repo_type='dataset', local_dir='data/TAG-Bench-Video')"
python scripts/stage_tagbench.py
