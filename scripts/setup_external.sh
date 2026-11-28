#!/bin/bash
# Clone TokenHMR and DWPose (ONNX branch), apply this repo's modifications, fetch DWPose weights.
# TokenHMR weights + SMPL body models need a (free) account at https://tokenhmr.is.tue.mpg.de:
# afterwards run   cd TokenHMR && bash fetch_demo_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d TokenHMR/tokenhmr ] || git clone https://github.com/saidwivedi/TokenHMR.git TokenHMR
[ -d DWPose-onnx/ControlNet-v1-1-nightly ] || git clone -b onnx https://github.com/IDEA-Research/DWPose.git DWPose-onnx
cp modifications/mesh_generator.py TokenHMR/tokenhmr/mesh_generator.py
cp modifications/token_head.py     TokenHMR/tokenhmr/lib/models/heads/token_head.py
A=DWPose-onnx/ControlNet-v1-1-nightly/annotator
cp modifications/process_video.py  $A/process_video.py
cp modifications/dwpose_init.py    $A/dwpose/__init__.py
mkdir -p $A/ckpts
for f in dw-ll_ucoco_384.onnx yolox_l.onnx; do
  [ -s $A/ckpts/$f ] || wget -q -O $A/ckpts/$f https://huggingface.co/yzd-v/DWPose/resolve/main/$f
done
[ -s TokenHMR/data/checkpoints/tokenhmr_model_latest.ckpt ] \
  && echo "TokenHMR weights present." \
  || echo "NEXT: register at https://tokenhmr.is.tue.mpg.de, then: cd TokenHMR && bash fetch_demo_data.sh"
