"""Build a symlinked real-mesh training set from keep-all meshes (which store per-frame n_persons).
Paper rule (Sec 5.1/App C.2): discard a video if ANY frame has >1 person; exclude UCF clips whose
first frame seeded TAG-Bench. Usage: build_real_subset.py SRC DST [--keep_seeds] [--max_multi_frac F]"""
import os, sys, json, glob, argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--keep_seeds", action="store_true")
ap.add_argument("--max_multi_frac", type=float, default=0.0, help="allowed fraction of frames with >1 person (paper: 0)")
a = ap.parse_args()
seeds = set(json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "metadata", "tagbench_seed_clips.json"))))
kept = dropped_multi = dropped_seed = empty = 0; per = {}
for f in sorted(glob.glob(os.path.join(a.src, "*", "*.npz"))):
    cls, stem = f.split("/")[-2], os.path.basename(f)[:-4]
    n = np.load(f)["n_persons"]
    if (n >= 1).sum() == 0: empty += 1; continue
    if (n > 1).mean() > a.max_multi_frac: dropped_multi += 1; continue
    if not a.keep_seeds and stem in seeds: dropped_seed += 1; continue
    d = os.path.join(a.dst, cls); os.makedirs(d, exist_ok=True)
    t = os.path.join(d, os.path.basename(f))
    if not os.path.lexists(t): os.symlink(os.path.abspath(f), t)
    kept += 1; per[cls] = per.get(cls, 0) + 1
print(f"kept {kept} | multi-person {dropped_multi} | seed clips {dropped_seed} | no person {empty}")
print(per)
