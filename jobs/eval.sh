#!/bin/bash -l
#$ -P ivc-ml          # your SGE project
#$ -N tag_eval
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_type=A40|A6000|L40S|L40|A100|A100-80G  # torch 2.1+cu118 has no Blackwell kernels
#$ -pe omp 4
#$ -l h_rt=4:00:00
#$ -j y
#$ -cwd
#$ -o logs/
set -e
# Evaluate a run's final-epoch checkpoint (the released model) against the human scores; or pass CKPT=...
#   qsub [-v RUN=SAVE/<run>,STRIDE=..,SEED=..,REAL_MESHES=..] jobs/eval.sh
PY=${PY:-.venv-tag/bin/python}
export TMPDIR=$(mktemp -d /tmp/tag_XXXXXX)
RUN=${RUN:-$(ls -td SAVE/${RUN_NAME:-*}_20* | head -1)}
CKPT=${CKPT:-$(ls $RUN/epoch*.pt | sort | tail -1)}
echo "RUN=$RUN CKPT=$CKPT"
OUT_JSON=$RUN/video_scores.json MODEL_PATH=$CKPT $PY -u eval.py
$PY tools/correlation.py $RUN/video_scores.json TAG_final_human_scores.json
