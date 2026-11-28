"""
Package a trained checkpoint into a self-contained scoring bundle (tag_scorer.pt).

The bundle stores the model weights + config, the feature-normalisation statistics and the
real-action class centroids, all computed on the real training split exactly as train.py /
eval.py do, so scoring needs no UCF101 data.

    python export_model.py --ckpt SAVE/<run>/epoch090.pt --out release/tag_scorer.pt \
        [--real_meshes data/real_meshes_paper] [--real_kps data/real_kps] [--stride 24] [--seed 1337]
"""
import argparse, json, os

import torch

from eval import ACTION_CLASSES, infer_dims_from_stats
from model import HumanActionScorer
from tag_scorer import BUNDLE_VERSION, stats_to_dict
from utils import (NpzVideoDataset, build_train_centroids_subset, compute_stats_from_npz,
                   make_test_loader, train_test_split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="release/tag_scorer.pt")
    ap.add_argument("--real_meshes", default="data/real_meshes_paper")
    ap.add_argument("--real_kps", default="data/real_kps")
    ap.add_argument("--clip_len", type=int, default=32)
    ap.add_argument("--stride", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1337, help="seed of the training run (fixes its train split)")
    ap.add_argument("--meta", default=None, help="optional JSON file merged into bundle['meta']")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    real = NpzVideoDataset(a.real_meshes, filter_classes=ACTION_CLASSES)
    train_ds, _ = train_test_split(real, train_ratio=0.8, seed=a.seed)
    stats = compute_stats_from_npz(train_ds.items, keypoint_dir=a.real_kps)
    dims_raw, dims_diff = infer_dims_from_stats(stats)
    model_kwargs = dict(dims_map_raw=dims_raw, dims_map_diff=dims_diff,
                        d_model=256, latent_dim=128, time_layers=4, time_heads=8, dropout=0.1)

    model = HumanActionScorer(**model_kwargs)
    state = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device)

    classes = sorted({it.cls for it in real.items})
    label = {c: i for i, c in enumerate(classes)}
    loader = make_test_loader(train_ds, clip_len=a.clip_len, stride=a.stride, stats=stats, seed=a.seed,
                              batch_size=256, keypoint_dir=a.real_kps, num_workers=4)
    centroids, counts = build_train_centroids_subset(model, loader, label, device=device)

    meta = {"source_checkpoint": os.path.basename(a.ckpt), "train_videos": len(train_ds),
            "real_meshes": a.real_meshes, "seed": a.seed,
            "centroid_windows_per_class": dict(zip(classes, counts.cpu().tolist()))}
    if a.meta:
        meta.update(json.load(open(a.meta)))

    bundle = {
        "bundle_version": BUNDLE_VERSION,
        "state_dict": {k: v.cpu() for k, v in state.items()},
        "model_kwargs": model_kwargs,
        "stats": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in stats_to_dict(stats).items()},
        "centroids": centroids.cpu(),
        "classes": classes,
        "clip_len": a.clip_len,
        "stride": a.stride,
        "meta": meta,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save(bundle, a.out)
    print(f"saved {a.out}  classes={classes}  centroid windows={meta['centroid_windows_per_class']}")


if __name__ == "__main__":
    main()
