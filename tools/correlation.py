"""Spearman between eval.py's video_scores.json and human scores using EXACT name matches only
(no fuzzy/class-mean fallback). Sign-inverted like eval.py: scores are distances (lower = better)."""
import json, os, sys, collections
from scipy.stats import spearmanr
scores = json.load(open(sys.argv[1])); human = json.load(open(sys.argv[2]))
import re
# strip only real extensions: splitext would turn "Wan2.2_X" into "Wan2"
stem = lambda k: re.sub(r"\.(mp4|npz|avi)$", "", os.path.basename(k))
model = {stem(k): v for k, v in scores.items()}
for key in ("ac", "tc"):
    pairs = [(model[stem(h)][key], d[key]) for h, d in human.items() if stem(h) in model and key in d]
    rho, p = spearmanr([a for a, _ in pairs], [b for _, b in pairs])
    print(f"{key.upper()} strict Spearman: {-rho:.4f} (p={p:.2e}, n={len(pairs)}/{len(human)})")
    by = collections.defaultdict(list)
    for h, d in human.items():
        if stem(h) in model: by[h.split('_')[0]].append((model[stem(h)][key], d[key]))
    print("   per model: " + ", ".join(f"{m}={-spearmanr(*zip(*v))[0]:.3f}(n={len(v)})" for m, v in sorted(by.items())))
# cross terms (paper Table 1 also reports S_cons vs TC and S_temp vs AC)
for m, h in (("ac", "tc"), ("tc", "ac")):
    pairs = [(model[stem(k)][m], d[h]) for k, d in human.items() if stem(k) in model and h in d]
    print(f"strict cross: metric {m.upper()} vs human {h.upper()}: {-spearmanr(*zip(*pairs))[0]:.4f} (n={len(pairs)})")
