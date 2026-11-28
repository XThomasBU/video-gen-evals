#!/bin/bash -l
# DWPose keypoints. Tasks 1-10: one UCF101 class each -> data/real_kps/<cls>/<vid>/keypoints.npy
#                   Task 11: 300 human-scored TAG-Bench videos -> data/generated_kps/<vid>/keypoints.npy
#$ -P ivc-ml          # your SGE project
#$ -N tag_kps
#$ -l gpus=1
#$ -l gpu_c=7.0
#$ -pe omp 4
#$ -l h_rt=12:00:00
#$ -t 1-11
#$ -j y
#$ -cwd
#$ -o logs/
set -e
REPO=$PWD  # submit from the repo root (qsub -cwd)
# onnxruntime-gpu 1.22 needs CUDA 12 + cuDNN 9: cuda module + pip cuDNN/cuBLAS in .venv-dwpose
module load cuda/12.8
SP=$(echo $REPO/.venv-dwpose/lib/python*/site-packages/nvidia)
export LD_LIBRARY_PATH=$SP/cudnn/lib:$SP/cublas/lib:$SP/cuda_nvrtc/lib:$LD_LIBRARY_PATH
PY=$REPO/.venv-dwpose/bin/python
cd $REPO/DWPose-onnx/ControlNet-v1-1-nightly
if [ "$SGE_TASK_ID" -le 10 ]; then
  export VID_DIR=$REPO/data/UCF101 POSE_SAVE_PATH=$REPO/data/real_kps FLAT=0
  export ONLY_ACTION=$(sed -n "${SGE_TASK_ID}p" $REPO/metadata/classes.txt)
else
  export VID_DIR=$REPO/data/gen_videos POSE_SAVE_PATH=$REPO/data/generated_kps FLAT=1
fi
nvidia-smi -L
$PY -c "import onnxruntime as o; s=o.InferenceSession('annotator/ckpts/yolox_l.onnx', providers=['CUDAExecutionProvider']); p=s.get_providers(); print('ORT providers:', p); assert p[0]=='CUDAExecutionProvider'"
$PY -m annotator.process_video
