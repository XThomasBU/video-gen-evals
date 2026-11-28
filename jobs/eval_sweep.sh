#!/bin/bash -l
# Score every checkpoint in $RUN on the human-rated videos. Needs RUN, REAL_MESHES, GEN_MESHES (qsub -v).
#$ -P ivc-ml          # your SGE project
#$ -N tag_sweep
#$ -l gpus=1
#$ -l gpu_c=8.0
#$ -l gpu_type=A40|A6000|L40S|L40|A100|A100-80G  # torch 2.1+cu118 has no Blackwell kernels
#$ -pe omp 4
#$ -l h_rt=8:00:00
#$ -j y
#$ -cwd
#$ -o logs/
# (runs in the submission directory: the repo root)
export TMPDIR=$(mktemp -d /tmp/tag_XXXXXX)
PY=${PY:-.venv-tag/bin/python}
RUN=${RUN:-$(ls -td SAVE/${RUN_NAME}_20* | head -1)}
echo "RUN=$RUN REAL_MESHES=$REAL_MESHES GEN_MESHES=$GEN_MESHES STRIDE=${STRIDE:-24}"
for CKPT in $(ls $RUN/*.pt | sort); do
  OUT=${CKPT%.pt}_scores.json
  [ -s $OUT ] || OUT_JSON=$OUT MODEL_PATH=$CKPT $PY -u eval.py > ${CKPT%.pt}_eval.log 2>&1
  echo "== $(basename $CKPT)"
  $PY tools/correlation.py $OUT TAG_final_human_scores.json | grep strict
done
