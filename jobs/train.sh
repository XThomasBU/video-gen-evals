#!/bin/bash -l
#$ -P ivc-ml          # your SGE project
#$ -N tag_train
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_type=A40|A6000|L40S|L40|A100|A100-80G  # torch 2.1+cu118 has no Blackwell kernels
#$ -l gpu_memory=24G
#$ -pe omp 8
#$ -l h_rt=24:00:00
#$ -j y
#$ -cwd
#$ -o logs/
set -e
# Submit from the repo root:  qsub [-v EPOCHS=..,STRIDE=..,SEED=..,REAL_MESHES=..,RUN_NAME=..] jobs/train.sh
PY=${PY:-.venv-tag/bin/python}
# dataloader workers create temp dirs; keep them off NFS (avoids ".nfs* Device or resource busy" on exit)
export TMPDIR=$(mktemp -d /tmp/tag_XXXXXX)
REAL=${REAL_MESHES:-data/real_meshes_paper}; GEN=${GEN_MESHES:-data/generated_meshes_all}
NR=$(find -L $REAL -name '*.npz' | wc -l); NG=$(find -L $GEN -name '*.npz' | wc -l)
echo "REAL_MESHES=$REAL ($NR)  GEN_MESHES=$GEN ($NG)  EPOCHS=${EPOCHS:-90} STRIDE=${STRIDE:-24} WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4} SEED=${SEED:-1337} SAVE_EVERY=${SAVE_EVERY:-0} RUN_NAME=${RUN_NAME:-}"
# refuse to train on incomplete mesh extraction
if [ "$NR" -lt 500 ] || [ "$NG" -lt 150 ]; then echo "Too few meshes; aborting"; exit 1; fi
nvidia-smi -L
$PY -u train.py
