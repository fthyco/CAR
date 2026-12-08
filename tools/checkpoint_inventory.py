"""Inventory local model files without loading or executing their contents."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, is_zipfile

EXTENSIONS = {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".pkl"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def container_hint(path):
    if path.suffix.lower() == ".safetensors":
        return "safetensors_suffix_unverified"
    if is_zipfile(path):
        with ZipFile(path) as archive:
            names = archive.namelist()
        if any(name.endswith("/constants.pkl") or name == "constants.pkl" for name in names):
            return "torchscript_zip_candidate"
        if any(name.endswith("/data.pkl") or name == "data.pkl" for name in names):
            return "pytorch_zip_candidate"
        return "other_zip"
    return "unknown_or_legacy"


def inventory(roots):
    files = set()
    for root in roots:
        root = Path(root).expanduser().resolve(strict=True)
        if root.is_file():
            files.add(root)
        elif root.is_dir():
            files.update(p.resolve() for p in root.rglob("*")
                         if p.is_file() and p.suffix.lower() in EXTENSIONS)
        else:
            raise ValueError(f"Unsupported path: {root}")
    records = []
    for path in sorted(files):
        before = path.stat()
        digest = sha256(path)
        hint = container_hint(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"File changed during inventory: {path}")
        records.append({
            "path": str(path), "bytes": after.st_size, "sha256": digest,
            "container_hint": hint, "architecture": None, "config": None,
            "training_objective": None, "training_step": None,
            "policy_trained": None, "value_trained": None,
            "representation_access": None,
        })
    return {"schema_version": 1, "verification": "hash_and_container_hint_only",
            "checkpoints": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Checkpoint files or directories")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = inventory(args.paths)
    if not result["checkpoints"]:
        parser.error("No checkpoint files found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(f"Inventoried {len(result['checkpoints'])} files: {args.out}")


if __name__ == "__main__":
    main()
