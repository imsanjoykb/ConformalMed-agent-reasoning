import pathlib, sys, urllib.request
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.utils.io import ROOT, config, sha256
if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "models"); out.mkdir(parents=True, exist_ok=True)
    for n, m in config()["models"].items():
        f = out / m["file"]
        if not f.exists(): print("downloading", n); urllib.request.urlretrieve(m["download"], f)
        ok = sha256(f) == m["sha256"]; print(n, f.name, "OK" if ok else "CHECKSUM MISMATCH"); assert ok
