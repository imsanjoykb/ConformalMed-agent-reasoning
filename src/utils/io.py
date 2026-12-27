"""Configuration, hashing and append-only JSONL checkpoints."""
import hashlib, json, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[2]

def config():
    return json.loads((ROOT / "configs/experiment.json").read_text())

def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()

def read_jsonl(path):
    """Read a checkpoint; a truncated last line (interrupted run) is ignored."""
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out

def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
        f.flush(); os.fsync(f.fileno())

def repair_jsonl(path):
    """Drop an incomplete trailing line so that appending stays well formed."""
    rows = read_jsonl(path)
    if os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
    return rows
