import hashlib
import json


def signature(root):
    digest = hashlib.sha256()
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.npy")):
            stat = path.stat()
            digest.update(f"{path.relative_to(root)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


def save_statistics(root, normalizer, months, window):
    payload = {"signature": signature(root), "months": months, "window": window,
               "normalizer": normalizer.state_dict()}
    (root / "grid/statistics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_statistics(root, months, window):
    path = root / "grid/statistics.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["months"] == months and payload["window"] == window and payload["signature"] == signature(root):
        return payload["normalizer"]
    return None
