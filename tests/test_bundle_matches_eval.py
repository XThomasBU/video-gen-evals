"""Bundle scorer must reproduce eval.py scores for the same checkpoint.
usage: python tests/test_bundle_matches_eval.py BUNDLE EVAL_SCORES_JSON GEN_MESHES KPS_DIR"""
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tag_scorer import TAGScorer, key_of
bundle, ref_json, gen, kps = sys.argv[1:5]
s = TAGScorer.from_file(bundle)
todo = [(key_of(m), s.infer_class(key_of(m)) or m.split('/')[-2], m, kps)
        for m in sorted(glob.glob(f"{gen}/**/*.npz", recursive=True))]
out, ref = s.score_files(todo), json.load(open(ref_json))
assert set(out) == set(ref), f"MISMATCH in videos: only bundle {sorted(set(out) - set(ref))[:5]}, only eval.py {sorted(set(ref) - set(out))[:5]}"
diffs = {m: max(abs(out[k][m] - ref[k][m]) for k in ref if out[k].get(m) is not None and ref[k].get(m) is not None)
         for m in ("ac", "tc")}
missing = [k for k in ref if out[k].get("ac") is None or out[k].get("tc") is None]
print(f"videos {len(out)} | max |dAC| {diffs['ac']:.2e} | max |dTC| {diffs['tc']:.2e} | unscored {len(missing)}")
assert not missing and diffs["ac"] < 1e-4 and diffs["tc"] < 1e-4, "MISMATCH"
print("PASS")
