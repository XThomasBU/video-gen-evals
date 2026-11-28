"""
Score videos with TAG: S_cons (Action Consistency, AC) and S_temp (Temporal Coherence, TC).
Lower is better for both. AC needs the action class; TC does not.

    # a folder of videos, one action for all
    python score.py videos/ --action PushUps --bundle release/tag_scorer.pt

    # mixed actions: class inferred from each file name (e.g. "..._PushUps_...mp4"),
    # or given per video in a CSV with columns  video,action
    python score.py videos/ --actions_csv actions.csv --bundle release/tag_scorer.pt

    # already have meshes (.npz from extract_mesh.py) and DWPose keypoints
    python score.py --meshes_dir my_meshes --kps_dir my_kps --bundle release/tag_scorer.pt

Pipeline per video (cached in --work_dir, re-runs skip finished videos):
  1. TokenHMR meshes   extract_mesh.py --keep_all       (python: --python, default this interpreter)
  2. DWPose keypoints  annotator/process_video.py       (python: --dwpose_python)
  3. TAG model         tag_scorer.TAGScorer             (this interpreter)
Supported actions: the 10 UCF101 classes in metadata/classes.txt.
"""
import argparse, csv, glob, json, os, subprocess, sys

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
from tag_scorer import TAGScorer, key_of  # noqa: E402
from utils import VIDEO_FILE_EXTS as VIDEO_EXTS  # noqa: E402  (same list the extractors accept)


def find_videos(inputs):
    out = []
    for p in inputs:
        if os.path.isdir(p):
            out += [f for f in sorted(glob.glob(os.path.join(p, "**", "*"), recursive=True))
                    if f.lower().endswith(VIDEO_EXTS)]
        elif p.lower().endswith(VIDEO_EXTS):
            out.append(p)
        else:
            sys.exit(f"not a video or folder: {p}")
    return out


def run(cmd, cwd=None, env=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="video files and/or folders")
    ap.add_argument("--bundle", default=os.path.join(REPO, "release", "tag_scorer.pt"),
                    help="scoring bundle (download link in the README, or build with export_model.py)")
    ap.add_argument("--action", help="action class for all videos")
    ap.add_argument("--actions_csv", help="CSV with columns video,action (video = file name or stem)")
    ap.add_argument("--meshes_dir", help="skip extraction: folder of mesh .npz (searched recursively)")
    ap.add_argument("--kps_dir", help="skip extraction: folder with <stem>/keypoints.npy or <action>/<stem>/keypoints.npy")
    ap.add_argument("--work_dir", default="tag_work", help="cache for frames, meshes and keypoints")
    ap.add_argument("--python", default=sys.executable, help="interpreter with TokenHMR deps")
    ap.add_argument("--dwpose_python", default=sys.executable, help="interpreter with onnxruntime-gpu")
    ap.add_argument("--dwpose_dir", default=os.path.join(REPO, "DWPose-onnx", "ControlNet-v1-1-nightly"))
    ap.add_argument("--out", default="tag_scores.json")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    # load on CPU first: the extractors run as subprocesses and some GPUs allow one process only
    if not os.path.exists(a.bundle):
        sys.exit(f"bundle not found: {a.bundle}  ->  run: python scripts/download_model.py")
    scorer = TAGScorer.from_file(a.bundle, device="cpu")

    given = {}
    if a.actions_csv:
        for row in csv.DictReader(open(a.actions_csv)):
            given[key_of(row["video"])] = row["action"]

    def action_for(stem):
        act = a.action or given.get(stem) or scorer.infer_class(stem)
        if act and act not in scorer.classes:
            act = scorer.infer_class(act)
        return act

    def check_unique(paths, what):
        stems = [key_of(p) for p in paths]
        dup = sorted({x for x in stems if stems.count(x) > 1})
        if dup:  # results, meshes and keypoints are all keyed by file name
            sys.exit(f"duplicate {what} names (rename them first): {dup}")

    scores = {}
    if a.meshes_dir:
        if not a.kps_dir:
            sys.exit("--meshes_dir needs --kps_dir")
        meshes = sorted(glob.glob(os.path.join(a.meshes_dir, "**", "*.npz"), recursive=True))
        check_unique(meshes, "mesh file")
        todo = [(key_of(m), action_for(key_of(m)), m, a.kps_dir) for m in meshes]
    else:
        videos = find_videos(a.inputs)
        if not videos:
            sys.exit("no videos given")
        check_unique(videos, "video")
        work = os.path.abspath(a.work_dir)
        staged = os.path.join(work, "videos")
        mesh_root, kps_dir = os.path.join(work, "meshes"), os.path.join(work, "kps")
        plan = []  # (stem, action, staged action folder)
        for v in videos:  # <work>/videos/<action or _unknown>/<file>
            stem, act = key_of(v), action_for(key_of(v))
            folder = act or "_unknown"
            for old in glob.glob(os.path.join(staged, "*", os.path.basename(v))):
                if os.path.dirname(old) != os.path.join(staged, folder):
                    os.remove(old)  # staged under another action in an earlier run
            os.makedirs(os.path.join(staged, folder), exist_ok=True)
            dst = os.path.join(staged, folder, os.path.basename(v))
            if not os.path.lexists(dst):
                os.symlink(os.path.abspath(v), dst)
            plan.append((stem, act, folder))
        for folder in sorted({f for _, _, f in plan}):
            run([a.python, os.path.join(REPO, "extract_mesh.py"), "--keep_all", "--action", folder,
                 "--input_dir", staged, "--out_root", mesh_root, "--log_dir", os.path.join(work, "mesh_logs")],
                cwd=REPO)
        run([a.dwpose_python, "-m", "annotator.process_video"], cwd=a.dwpose_dir,
            env={"VID_DIR": staged, "POSE_SAVE_PATH": kps_dir, "FLAT": "1"})
        todo = []  # only this run's videos, never leftovers in the cache
        for stem, act, folder in plan:
            mesh = os.path.join(mesh_root, folder, stem + ".npz")
            if os.path.exists(mesh):
                todo.append((stem, act, mesh, kps_dir))
            else:
                scores[stem] = {"action": act, "ac": None, "tc": None, "n_windows": 0,
                                "error": "no person detected in any frame"}

    import torch
    scorer.to(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    scores.update(scorer.score_files(todo))
    for k, v in scores.items():
        if v.get("error"):
            print(f"[warn] {k}: {v['error']}")
    with open(a.out, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"wrote {len(scores)} scores to {a.out}  (lower = better; ac is null when the action is unknown)")


if __name__ == "__main__":
    main()
