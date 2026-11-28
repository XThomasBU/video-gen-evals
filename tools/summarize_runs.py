"""Spearman vs human scores for every scored checkpoint (<ckpt>_scores.json) of the given runs.
    python tools/summarize_runs.py SAVE/run1 SAVE/run2 ... [--only epoch090]"""
import sys, os, glob, json, re
from scipy.stats import spearmanr
args = [a for a in sys.argv[1:] if not a.startswith("--")]
only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hs = json.load(open(os.path.join(REPO, "TAG_final_human_scores.json")))
st = lambda k: re.sub(r"\.(mp4|npz)$", "", os.path.basename(k))
print(f"{'run':34s} {'checkpoint':34s} {'Scons-AC':>8s} {'Stemp-TC':>8s} {'Scons-TC':>8s} {'Stemp-AC':>8s} {'n':>4s}")
for run in args:
    for f in sorted(glob.glob(os.path.join(run, "*_scores.json"))):
        name = os.path.basename(f)[:-len("_scores.json")]
        if only and only not in name:
            continue
        sc = {st(k): v for k, v in json.load(open(f)).items()}
        keys = [k for k in hs if st(k) in sc]
        r = lambda m, h: -spearmanr([sc[st(k)][m] for k in keys], [hs[k][h] for k in keys])[0]
        print(f"{os.path.basename(run):34s} {name:34s} {r('ac','ac'):8.3f} {r('tc','tc'):8.3f} {r('ac','tc'):8.3f} {r('tc','ac'):8.3f} {len(keys):4d}")
