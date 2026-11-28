# Generative Action Tell-Tales: Assessing Human Motion in Synthesized Videos

<p align="center">
  <strong>ECCV 2026</strong>
</p>

<p align="center">
  <a href="https://xavierohan.github.io">Xavier Thomas</a><sup>1</sup>,
  <a href="https://sgt-lim.github.io">Youngsun Lim</a><sup>1</sup>,
  <a href="https://www.linkedin.com/in/ananya-srinivasann">Ananya Srinivasan</a><sup>2*</sup>,
  <a href="https://www.linkedin.com/in/audrey-zheng-6443b5314/">Audrey Zheng</a><sup>3*</sup>,
  <a href="https://deeptigp.github.io">Deepti Ghadiyaram</a><sup>1,4</sup>
  <br>
  <sub>
    <sup>1</sup>Boston University ·
    <sup>2</sup>Belmont High School ·
    <sup>3</sup>Canyon Crest Academy ·
    <sup>4</sup>Runway ·
    <sup>*</sup>Equal contribution
  </sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2512.01803"><img src="https://img.shields.io/badge/arXiv-2512.01803-b31b1b.svg" alt="arXiv"></a>
  <a href="https://xthomasbu.github.io/video-gen-evals/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="https://eccv.ecva.net/"><img src="https://img.shields.io/badge/ECCV-2026-0B5FFF.svg" alt="ECCV 2026"></a>
  <a href="https://huggingface.co/papers/2512.01803"><img src="https://img.shields.io/badge/🤗-Papers-yellow.svg" alt="Hugging Face Papers"></a>
  <a href="https://huggingface.co/datasets/dghadiya/TAG-Bench-Video"><img src="https://img.shields.io/badge/🤗-Dataset-ffcc4d.svg" alt="TAG-Bench Dataset"></a>
</p>

<p align="center">
  <strong>Key idea: Judge realism by looking at how real humans perform an action</strong>
</p>

<p align="center">
  <img src="assets/hero.png" alt="Key idea: Judge realism by looking at how real humans perform an action" width="100%">
</p>

<p align="center">
  <sub>We learn a human-centric embedding space where consistent generated videos lie close to real videos of the same action, while inconsistent generated videos lie further away.</sub>
</p>

---

## Overview

Despite rapid advances in video generative models, robust metrics for evaluating visual and temporal correctness of complex human actions remain elusive. Existing video metrics and MLLMs are strongly appearance-biased and struggle to discern intricate motion dynamics and anatomical implausibilities.

We learn a human-centric embedding space of real-world actions by fusing appearance-agnostic skeletal geometry with appearance-based features, then score a generated video by how close its representations lie to this real-action distribution.

Our benchmark is available at [TAG-Bench](https://huggingface.co/datasets/dghadiya/TAG-Bench-Video).

## Abstract

Despite rapid advances in video generative models, robust metrics for evaluating visual and temporal correctness of complex human actions remain elusive. Critically, existing pure-vision encoders and Multimodal Large Language Models (MLLMs) are strongly appearance-biased, lack temporal understanding, and thus struggle to discern intricate motion dynamics and anatomical implausibilities in generated videos. We tackle this gap by introducing a novel evaluation metric derived from a learned latent space of real-world human actions. Our method first captures the nuances, constraints, and temporal smoothness of real-world motion by fusing appearance-agnostic human skeletal geometry features with appearance-based features. We posit that this combined feature space provides a robust representation of action plausibility. Given a generated video, our metric quantifies its action quality by measuring the distance between its underlying representations to this learned real-world action distribution. For rigorous validation, we develop a new multi-faceted benchmark specifically designed to probe temporally challenging aspects of human action fidelity. Through extensive experiments, we demonstrate that our metric achieves substantial improvement of over 68% over existing state-of-the-art methods on our benchmark, performs competitively on established external benchmarks, and has a stronger correlation with human perception.

## Method

<p align="center">
  <img src="assets/intrinsics.png" alt="Breaking human motion into intrinsics" width="100%">
</p>

<p align="center">
  <sub><b>Break human motion down to its intrinsics</b> — 3D mesh pose/shape/orientation, 2D keypoints, visual cues, and temporal differences.</sub>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="Human-centric encoder" width="100%">
</p>

<p align="center">
  <sub><b>Human-centric encoder.</b> Appearance-agnostic geometry and temporal features are fused to learn what constitutes a plausible action.</sub>
</p>

<p align="center">
  <img src="assets/metrics.jpg" alt="Action Consistency and Temporal Coherence metrics" width="100%">
</p>

<p align="center">
  <sub><b>Metrics.</b> Action Consistency measures distance to the real-action embedding centroid; Temporal Coherence measures smoothness of per-frame embedding trajectories.</sub>
</p>

## Scoring videos with the released model

Two scores per video, both distances where **lower is better**:

| Score | Measures | Needs the action class |
|---|---|---|
| `ac` — Action Consistency (S_cons) | distance of the video's embedding to the real-action centroid of its class | yes |
| `tc` — Temporal Coherence (S_temp) | mean distance between consecutive per-frame embeddings | no |

Supported actions (the 10 UCF101 training classes): BodyWeightSquats, HulaHoop, JumpingJack, PullUps, PushUps, Shotput, SoccerJuggling, TennisSwing, ThrowDiscus, WallPushups.

The scoring bundle `tag_scorer.pt` (129 MB) contains the model, the feature-normalisation statistics and the class centroids, so scoring needs no training data. Download it from [Google Drive](https://drive.google.com/file/d/190GHeBRdS2CLlrsWSJWNtIiQQrd6gC0D/view?usp=sharing) into `release/`, or run the script below, which also checks the SHA-256:

```bash
python scripts/download_model.py
```

You can also build it yourself with `export_model.py` (see [Reproducing the paper](#reproducing-the-paper)). You still need the two feature extractors, TokenHMR for meshes and DWPose for keypoints; see [Setup](#setup).

```bash
# one action for every video in a folder
python score.py my_videos/ --action PushUps --bundle release/tag_scorer.pt

# mixed actions: inferred from file names (e.g. "gen_PushUps_03.mp4"), or given in a CSV (video,action)
python score.py my_videos/ --actions_csv actions.csv --bundle release/tag_scorer.pt \
    --dwpose_python /path/to/dwpose-env/bin/python
```

Output (`tag_scores.json`):

```json
{"gen_PushUps_03": {"action": "PushUps", "ac": 0.41, "tc": 0.11, "n_windows": 4}}
```

From Python, on features you already extracted:

```python
from tag_scorer import TAGScorer
scorer = TAGScorer.from_file("release/tag_scorer.pt")
scores = scorer.score_files([("gen_PushUps_03", "PushUps", "meshes/gen_PushUps_03.npz", "kps/")])
```

`kps/` must contain `gen_PushUps_03/keypoints.npy`. Meshes come from `extract_mesh.py --keep_all`, keypoints from DWPose's `annotator/process_video.py`, both in this repo.

### Checking your setup

`examples/videos/` holds five TAG-Bench videos (one per generator, five different actions), and `examples/expected_scores.json` holds the scores the released model gives them. Score them and compare:

```bash
python score.py examples/videos --dwpose_python /path/to/dwpose-env/bin/python --out my_example_scores.json
python examples/check_scores.py my_example_scores.json
```

The action is inferred from each file name. Scores should agree within about 0.01: the person detectors can give slightly different results on different GPUs. Larger differences point to a different TokenHMR/DWPose version or setup.

### What the bundle contains

```python
import torch
b = torch.load("release/tag_scorer.pt", map_location="cpu")
b["model_kwargs"]          # model configuration (HumanActionScorer)
b["state_dict"]            # weights
b["stats"]                 # mean/std per feature for raw values (*_raw_*) and frame differences (*_diff_*)
b["centroids"], b["classes"]   # [10, 256] L2-normalised real-action centroids, row i = classes[i]
b["clip_len"], b["stride"]     # 32, 24
```

The statistics and centroids are computed on the real training videos listed in `metadata/real_train_videos.txt` (668 UCF101 videos; `metadata/real_val_videos.txt` lists the 169 validation videos). The released model and expected scores correspond to commit `f4f2f2a` of this repository.

### Evaluation protocol

- **Frames:** every frame at the video's native frame rate; no resampling or frame cap.
- **Per-frame features:** TokenHMR on the most confident person (SMPL pose, global orientation, shape and ViT features) and DWPose keypoints (18 body + 2×21 hand points), plus frame-to-frame differences of each, z-normalised with the bundle statistics.
- **Missing detections:** frames without a detected person get no mesh, and keypoint frames without a complete body and both hands are skipped; both sequences are windowed by row index. A video with no detections gets an error instead of a score.
- **Windows:** 32 frames with stride 24 (8-frame overlap). A video shorter than 32 frames gets one window, padded by repeating its nearest frame.
- **AC (S_cons):** L2 distance between the L2-normalised mean of the video's window embeddings and the centroid of its action class.
- **TC (S_temp):** mean distance between consecutive per-frame embeddings within a window, averaged over the video's windows.
- Both are distances, so lower is better; correlations with human ratings are computed on the negated scores.

## Setup

**Environments.** Two Python 3.10 environments are needed, because DWPose's onnxruntime-gpu needs CUDA 12 / cuDNN 9 while TokenHMR uses torch 2.1 + CUDA 11.8.

```bash
# TAG env: TokenHMR, training, evaluation, scoring
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r envs/requirements-tag.txt
# DWPose env
pip install -r envs/requirements-dwpose.txt     # then set LD_LIBRARY_PATH as described in the file
```

Watch out for:
- `numpy==1.23.5` is required, because `chumpy` (used to load SMPL) fails on newer numpy.
- `huggingface-hub` must stay below 1.0 for `transformers` 4.44.
- torch 2.1 has no kernels for Blackwell GPUs.
- Set `PYOPENGL_PLATFORM=egl` on headless machines.

**External code and weights:**

```bash
bash scripts/setup_external.sh     # clones TokenHMR + DWPose, applies modifications/, downloads DWPose weights
cd TokenHMR && bash fetch_demo_data.sh   # TokenHMR + SMPL weights: needs a free account at tokenhmr.is.tue.mpg.de
```

## Reproducing the paper

```bash
PY=/path/to/tag-env/bin/python DWPOSE_PY=/path/to/dwpose-env/bin/python bash scripts/reproduce.sh
```

`scripts/reproduce.sh` runs every step sequentially on one GPU. On an SGE cluster, `jobs/*.sh` run the same steps as parallel array jobs; adjust the `-P` project and GPU lines for your cluster. The steps:

1. **Data** (`scripts/download_data.sh`):
   - Downloads UCF101 and keeps the 10 classes (1,279 videos).
   - Downloads [TAG-Bench](https://huggingface.co/datasets/dghadiya/TAG-Bench-Video).
   - Links the 300 human-rated videos under their human-score names (`metadata/tagbench_human_scored_videos.csv`), so every score lines up with its rating.
2. **Keypoints:** DWPose for every video.
3. **Meshes:**
   - `extract_mesh.py --keep_all` runs TokenHMR on the most confident person in every frame and stores per-frame person counts.
   - No video is dropped, so all 300 benchmark videos get scores.
4. **Training set** (`scripts/build_real_subset.py --max_multi_frac 0.3`):
   - Drops multi-person real videos (more than one person in over 30% of frames).
   - Drops the UCF clips whose first frame seeded TAG-Bench (`metadata/tagbench_seed_clips.json`), leaving 837.
5. **Training:** `train.py` with the paper settings as defaults; the final epoch is the released checkpoint:
   - 32-frame windows with an 8-frame overlap (stride 24)
   - 90 epochs, AdamW with lr 3e-4 and weight decay 1e-4
   - supervised contrastive loss plus hard negatives (λ = 10)
   - Every default can be overridden through environment variables (`EPOCHS`, `STRIDE`, `SEED`, `REAL_MESHES`, ...).
6. **Evaluation:**
   - `eval.py` computes Spearman correlation with `TAG_final_human_scores.json`, using exact name matches only.
   - `export_model.py` writes the scoring bundle.
   - `tests/test_bundle_matches_eval.py` checks that the bundle reproduces `eval.py`'s scores exactly.

### Results on TAG-Bench (Spearman ρ with human scores, 300 videos)

| Model | S_cons vs human AC | S_temp vs human TC | S_cons vs human TC | S_temp vs human AC |
|---|---|---|---|---|
| TAG (paper, Table 1) | 0.61 | 0.64 | 0.45 | 0.53 |

The released checkpoint was trained with the defaults of `scripts/reproduce.sh` (90 epochs, final epoch used). `python tools/summarize_runs.py SAVE/<run>` prints these correlations for any training run.

## Repository layout

| Path | Purpose |
|---|---|
| `score.py`, `tag_scorer.py` | scoring CLI and library (bundle loading, AC/TC) |
| `train.py`, `model.py`, `losses.py`, `utils.py` | training |
| `eval.py`, `tools/` | scoring checkpoints against human ratings (`correlation.py`, `summarize_runs.py`) |
| `tests/` | check that the bundle reproduces `eval.py` |
| `export_model.py` | checkpoint → self-contained `tag_scorer.pt` |
| `extract_mesh.py`, `modifications/` | TokenHMR mesh extraction and the patches applied to TokenHMR / DWPose |
| `scripts/` | setup, data download, staging, training-set construction, full reproduction |
| `jobs/` | SGE array-job versions of the pipeline steps |
| `metadata/` | class list, human-score-name ↔ TAG-Bench file map, TAG-Bench seed clips, real train/val video lists |
| `examples/` | five TAG-Bench videos with the released model's expected scores |
| `envs/` | pinned requirements for the two environments |

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{thomas2025generative,
  title={Generative Action Tell-Tales: Assessing Human Motion in Synthesized Videos},
  author={Thomas, Xavier and Lim, Youngsun and Srinivasan, Ananya and Zheng, Audrey and Ghadiyaram, Deepti},
  journal={arXiv preprint arXiv:2512.01803},
  year={2025}
}
```
