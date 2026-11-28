"""
Download the released TAG scoring bundle (tag_scorer.pt, 129 MB) from Google Drive and verify it.

    python scripts/download_model.py            # -> release/tag_scorer.pt
    python scripts/download_model.py --out my/path/tag_scorer.pt
"""
import argparse, hashlib, os, re, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Google Drive share link of tag_scorer.pt ("Anyone with the link" can view).
DRIVE_URL = "https://drive.google.com/file/d/190GHeBRdS2CLlrsWSJWNtIiQQrd6gC0D/view?usp=sharing"
SHA256 = "02d979b971d0b5c337521b9a84ccbf371e940f4f89b7e3370f0665b8e8cf2e1f"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "release", "tag_scorer.pt"))
    ap.add_argument("--url", default=DRIVE_URL, help="override the Google Drive link")
    a = ap.parse_args()
    if os.path.exists(a.out) and sha256(a.out) == SHA256:
        print(f"{a.out} already present and verified")
        return
    if a.url.startswith("<"):
        sys.exit("DRIVE_URL is not set yet in scripts/download_model.py (or pass --url)")
    import gdown
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    m = re.search(r"/d/([\w-]+)|[?&]id=([\w-]+)", a.url)  # file id from any Drive share-link form
    if not m:
        sys.exit(f"cannot find a Google Drive file id in {a.url}")
    gdown.download(id=m.group(1) or m.group(2), output=a.out, quiet=False)
    got = sha256(a.out)
    if got != SHA256:
        sys.exit(f"checksum mismatch for {a.out}: got {got}, expected {SHA256}")
    print(f"downloaded and verified {a.out}")


if __name__ == "__main__":
    main()
