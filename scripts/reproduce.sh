#!/bin/bash
# End-to-end reproduction on one GPU (sequential). For an SGE cluster, the same steps are
# parallelised in jobs/*.sh.  Interpreters (see README "Environments"):
#   PY        TokenHMR + training env  (torch 2.1, numpy 1.23.5)
#   DWPOSE_PY DWPose env               (onnxruntime-gpu; CUDA 12 + cuDNN 9 libraries on LD_LIBRARY_PATH)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}; DWPOSE_PY=${DWPOSE_PY:-python}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
REPO=$PWD

# 1. external code + data   (TokenHMR weights need a manual, licensed download; see setup_external.sh)
bash scripts/setup_external.sh
bash scripts/download_data.sh

# 2. DWPose keypoints: real -> data/real_kps/<cls>/<vid>/, generated -> data/generated_kps/<vid>/
(cd DWPose-onnx/ControlNet-v1-1-nightly &&
  VID_DIR=$REPO/data/UCF101     POSE_SAVE_PATH=$REPO/data/real_kps              $DWPOSE_PY -m annotator.process_video &&
  VID_DIR=$REPO/data/gen_videos POSE_SAVE_PATH=$REPO/data/generated_kps FLAT=1 $DWPOSE_PY -m annotator.process_video)

# 3. TokenHMR meshes for every frame with a person; per-frame person counts are stored (n_persons)
for CLS in $(cat metadata/classes.txt); do
  $PY extract_mesh.py --keep_all --action $CLS --input_dir data/UCF101     --out_root data/real_meshes_all      --log_dir data/logs_real_all
  $PY extract_mesh.py --keep_all --action $CLS --input_dir data/gen_videos --out_root data/generated_meshes_all --log_dir data/logs_gen_all
done

# 4. training set: drop videos with >1 person in more than 30% of frames (gives the paper's ~930 of 1,279)
#    and the UCF clips whose first frame seeded TAG-Bench
$PY scripts/build_real_subset.py data/real_meshes_all data/real_meshes_paper --max_multi_frac 0.3

# 5. train (paper settings are the defaults: 90 epochs, stride 24, AdamW lr 3e-4 wd 1e-4)
SEED=1337 $PY train.py   # seed 1337 = the released model
RUN=$(ls -td SAVE/HumanActionScorer_* | head -1)
CKPT=$RUN/epoch090.pt   # released model = final epoch (no selection on human scores)

# 6. evaluate against the human scores and export the scoring bundle
OUT_JSON=$RUN/video_scores.json MODEL_PATH=$CKPT $PY eval.py
$PY export_model.py --ckpt $CKPT --out release/tag_scorer.pt --seed 1337
