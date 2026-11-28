"""
Compare score.py output on examples/videos with the released model's expected scores.

    python score.py examples/videos --out my_example_scores.json [--dwpose_python ...]
    python examples/check_scores.py my_example_scores.json
"""
import json, os, sys

TOL = 0.01  # detector outputs can differ slightly across GPUs


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    got = json.load(open(sys.argv[1]))
    expected = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "expected_scores.json")))
    ok = True
    for vid, exp in expected.items():
        res = got.get(vid)
        if res is None or res.get("ac") is None or res.get("tc") is None:
            print(f"MISSING  {vid}: {res}")
            ok = False
            continue
        d_ac, d_tc = abs(res["ac"] - exp["ac"]), abs(res["tc"] - exp["tc"])
        good = d_ac < TOL and d_tc < TOL
        ok &= good
        print(f"{'OK      ' if good else 'DIFFERS '} {vid:40s} ac {res['ac']:.4f} (expected {exp['ac']:.4f})"
              f"  tc {res['tc']:.4f} (expected {exp['tc']:.4f})")
    print("all scores match" if ok else f"some scores differ by more than {TOL}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
