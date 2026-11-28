"""
TAG scorer: load a self-contained model bundle and compute the two TAG metrics.

  S_cons (Action Consistency, AC): L2 distance between the video's mean window embedding and
                                   the real-action centroid of its class. Lower = more consistent.
  S_temp (Temporal Coherence, TC): mean L2 distance between consecutive per-frame embeddings.
                                   Lower = smoother. Does not need the action class.

A bundle (see export_model.py) holds everything needed at inference time: model weights and
config, the feature-normalisation statistics and the class centroids computed on the real
UCF101 training videos. No training data is required to score.

Inputs per video are the outputs of the two extractors in this repo:
  meshes    : .npz from extract_mesh.py (TokenHMR: pose, betas, global_orient, vit)
  keypoints : keypoints.npy from DWPose (annotator/process_video.py), [N, 120]

Library use:
    scorer = TAGScorer.from_file("tag_scorer.pt")
    scorer.score_files([("my_video", "PushUps", "meshes/my_video.npz", "kps")])
"""
import os
import typing as T
from dataclasses import fields

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import HumanActionScorer
from utils import (ModalityStats, VideoItem, WindowDataset, NpzVideoDataset, match_action_class,
                   resolve_feature_path, safe_collate, sample_all_windows_npz, strip_video_ext)

BUNDLE_VERSION = 1


def stats_to_dict(stats: ModalityStats) -> dict:
    return {f.name: getattr(stats, f.name) for f in fields(ModalityStats)}


def stats_from_dict(d: dict) -> ModalityStats:
    return ModalityStats(**{f.name: d.get(f.name) for f in fields(ModalityStats)})


class TAGScorer:
    def __init__(self, bundle: dict, device: T.Optional[str] = None):
        if bundle.get("bundle_version") != BUNDLE_VERSION:
            raise ValueError(f"Unsupported bundle version {bundle.get('bundle_version')}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.classes: T.List[str] = list(bundle["classes"])
        self.clip_len: int = int(bundle["clip_len"])
        self.stride: int = int(bundle["stride"])
        self.stats = stats_from_dict(bundle["stats"])
        self.centroids = bundle["centroids"].float().cpu()          # [C, D], L2-normalised
        self.model = HumanActionScorer(**bundle["model_kwargs"])
        self.model.load_state_dict(bundle["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.meta = bundle.get("meta", {})

    def to(self, device: str) -> "TAGScorer":
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    @classmethod
    def from_file(cls, path: str, device: T.Optional[str] = None) -> "TAGScorer":
        return cls(torch.load(path, map_location="cpu"), device=device)

    def infer_class(self, name: str) -> T.Optional[str]:
        return match_action_class(name, self.classes)

    @torch.no_grad()
    def score_files(self, videos: T.Sequence[T.Tuple[str, T.Optional[str], str, str]],
                    batch_size: int = 64, num_workers: int = 0) -> T.Dict[str, dict]:
        """videos: (video_id, action or None, mesh_npz_path, keypoint_root).
        keypoint_root must contain <stem>/keypoints.npy (or <action>/<stem>/keypoints.npy), where
        <stem> is the mesh file name without '.npz'.
        Returns {video_id: {"action", "ac", "tc", "n_windows"}}; ac is None if the action is unknown
        or not one of the trained classes."""
        results: T.Dict[str, dict] = {}
        by_kp_root: T.Dict[str, list] = {}
        names = [os.path.basename(v[2]) for v in videos]
        dup = {x for x in names if names.count(x) > 1} | {v[0] for v in videos if [w[0] for w in videos].count(v[0]) > 1}
        if dup:  # windows are grouped by mesh file name, so names must be unique within a call
            raise ValueError(f"duplicate video ids / mesh file names: {sorted(dup)}")
        for vid, action, npz_path, kp_root in videos:
            if action is not None and action not in self.classes:
                action = self.infer_class(action)
            z = np.load(npz_path, mmap_mode="r")
            n = int(z["pose"].shape[0])
            if n == 0:
                results[vid] = {"action": action, "ac": None, "tc": None, "n_windows": 0,
                                "error": "no person detected"}
                continue
            kp_path = resolve_feature_path(kp_root, action or "_unknown", key_of(npz_path), "keypoints.npy")
            if not os.path.exists(kp_path) or np.load(kp_path, mmap_mode="r").shape[0] == 0:
                results[vid] = {"action": action, "ac": None, "tc": None, "n_windows": 0,
                                "error": "no keypoints (DWPose found no complete body + hands)"}
                continue
            item = VideoItem(cls=action or "_unknown", name=os.path.basename(npz_path),
                             path=npz_path, length=n, vit_dim=int(z["vit"].shape[1]))
            by_kp_root.setdefault(kp_root, []).append((vid, action, item))

        for kp_root, entries in by_kp_root.items():
            ds = NpzVideoDataset(root_dir=os.path.dirname(entries[0][2].path) or ".",
                                 items=[e[2] for e in entries])
            windows = WindowDataset(sample_all_windows_npz(ds, clip_len=self.clip_len, stride=self.stride),
                                    clip_len=self.clip_len, stats=self.stats, keypoint_dir=kp_root)
            loader = DataLoader(windows, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, collate_fn=safe_collate)
            name_to_vid = {e[2].name: (e[0], e[1]) for e in entries}
            seq: T.Dict[str, list] = {}
            tc: T.Dict[str, list] = {}
            for batch in loader:
                if batch is None:
                    continue
                feats, _, names = batch
                seq_emb, frame_emb, _ = self.model(feats.to(self.device))
                frames = frame_emb[:, 1:, :]                     # drop [CLS]
                step = (frames[:, 1:] - frames[:, :-1]).norm(dim=-1).mean(dim=-1)
                for name, s, t in zip(names, seq_emb.cpu(), step.cpu().tolist()):
                    seq.setdefault(name, []).append(s)
                    tc.setdefault(name, []).append(t)
            for name, (vid, action) in name_to_vid.items():
                if name not in seq:
                    results[vid] = {"action": action, "ac": None, "tc": None, "n_windows": 0,
                                    "error": "no windows"}
                    continue
                ac = None
                if action is not None:
                    z_mean = F.normalize(torch.stack(seq[name]).mean(0), dim=-1)
                    ac = float((z_mean - self.centroids[self.classes.index(action)]).norm())
                results[vid] = {"action": action, "ac": ac, "tc": float(np.mean(tc[name])),
                                "n_windows": len(seq[name])}
        return results


def key_of(path: str) -> str:
    """Video id used throughout: file name without a video/mesh extension (keeps dots in names)."""
    return strip_video_ext(path)
