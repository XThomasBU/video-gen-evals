"""Link the 300 human-rated TAG-Bench videos into data/gen_videos/<action>/<human_score_key>.

TAG-Bench on Hugging Face stores videos as <Model>/v_<Action>_gXX_cYY.mp4, while the human scores
(TAG_final_human_scores.json) are keyed by names like Hunyuan_PushUps_03_2d063f70.mp4.
metadata/tagbench_human_scored_videos.csv maps one to the other. Naming the staged files by the
score key makes meshes, keypoints and scores line up with the human ratings exactly.

    python scripts/stage_tagbench.py [--tagbench data/TAG-Bench-Video] [--out data/gen_videos]
"""
import argparse, csv, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--tagbench", default=os.path.join(REPO, "data", "TAG-Bench-Video"))
ap.add_argument("--out", default=os.path.join(REPO, "data", "gen_videos"))
a = ap.parse_args()
rows = list(csv.DictReader(open(os.path.join(REPO, "metadata", "tagbench_human_scored_videos.csv"))))
missing = 0
for r in rows:
    src = os.path.abspath(os.path.join(a.tagbench, r["tagbench_path"]))
    if not os.path.exists(src):
        missing += 1; print("missing", src); continue
    d = os.path.join(a.out, r["action"]); os.makedirs(d, exist_ok=True)
    dst = os.path.join(d, r["human_score_key"])
    if not os.path.lexists(dst):
        os.symlink(src, dst)
print(f"staged {len(rows) - missing}/{len(rows)} videos into {a.out}")
sys.exit(1 if missing else 0)
