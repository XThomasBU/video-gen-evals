#!/bin/bash -l
# TokenHMR meshes. Tasks 1-10: one UCF101 class each -> data/real_meshes/<cls>/<vid>.npz
#                  Tasks 11-20: one class of the 300 TAG-Bench videos -> data/generated_meshes/<cls>/<vid>.npz
# Needs TokenHMR/data/checkpoints/{tokenhmr_model_latest.ckpt,model_config.yaml} + body models (fetch_demo_data.sh).
#$ -P ivc-ml          # your SGE project
#$ -N tag_mesh_all
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -l gpu_memory=24G
#$ -pe omp 4
#$ -l h_rt=24:00:00
#$ -t 1-20
#$ -j y
#$ -cwd
#$ -o logs/
set -e
REPO=$PWD  # submit from the repo root (qsub -cwd)
cd $REPO
PY=$REPO/.venv-tag/bin/python
export PYOPENGL_PLATFORM=egl  # headless pyrender for TokenHMR Renderer
i=$(( (SGE_TASK_ID - 1) % 10 + 1 )); CLS=$(sed -n "${i}p" metadata/classes.txt)
nvidia-smi -L
if [ "$SGE_TASK_ID" -le 10 ]; then
  $PY extract_mesh.py --action $CLS --input_dir data/UCF101 --out_root data/real_meshes_all --log_dir data/logs_real_all --keep_all
else
  $PY extract_mesh.py --action $CLS --input_dir data/gen_videos --out_root data/generated_meshes_all --log_dir data/logs_gen_all --keep_all
fi
