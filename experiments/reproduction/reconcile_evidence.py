"""Archive original CAR evidence without retraining or modifying source results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evidence_manifest.json"
TAG = "evidence-48051374352-48279785673"
REPO = os.environ.get("GITHUB_REPOSITORY", "fthyco/CAR")
PART_BYTES = 1900 * 1024 * 1024

def gh(*args, **kwargs):
    return subprocess.run(["gh", *args], check=True, **kwargs)

def api_json(endpoint, *args):
    return json.loads(gh("api", endpoint, *args, capture_output=True).stdout)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def download(item, directory):
    path = directory / (str(item["id"]) + "-" + item["name"] + ".zip")
    with path.open("wb") as out:
        gh("api", f"repos/{REPO}/actions/artifacts/{item['id']}/zip", stdout=out)
    if path.stat().st_size != item["bytes"] or "sha256:" + sha256(path) != item["digest"]:
        raise RuntimeError(f"Source size or SHA-256 mismatch: {item['name']}")
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failed: {bad}")
    return path

def asset_info(path):
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}

def upload(path):
    gh("release", "upload", TAG, str(path), "--repo", REPO, "--clobber")

def prepare(m):
    # Check exact live inventory against the frozen manifest before archiving.
    for run in m["runs"]:
        pages = api_json(f"repos/{REPO}/actions/runs/{run['run_id']}/artifacts?per_page=100", "--paginate", "--slurp")
        live = {x["id"]: x for p in pages for x in p["artifacts"]}
        if set(live) != {x["id"] for x in run["artifacts"]}:
            raise RuntimeError(f"Live artifact inventory differs for run {run['run_id']}")
        for item in run["artifacts"]:
            x = live[item["id"]]
            if x["expired"] or (x["name"], x["size_in_bytes"], x["digest"]) != (item["name"], item["bytes"], item["digest"]):
                raise RuntimeError(f"Live artifact metadata differs: {item['name']}")
    # The aggregate JSONs are byte-for-byte originals; never reserialize.
    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)
    items = {a["id"]: a for r in m["runs"] for a in r["artifacts"]}
    with tempfile.TemporaryDirectory() as temp:
        for agg in m["aggregates"]:
            p = download(items[agg["artifact_id"]], Path(temp))
            with zipfile.ZipFile(p) as z:
                data = z.read(agg["filename"])
            if len(data) != agg["bytes"] or hashlib.sha256(data).hexdigest() != agg["sha256"]:
                raise RuntimeError(f"Aggregate digest mismatch: {agg['filename']}")
            if json.loads(data).get("complete") is not True:
                raise RuntimeError(f"Incomplete aggregate: {agg['filename']}")
            target = result_dir / agg["filename"]
            if target.exists() and target.read_bytes() != data:
                raise RuntimeError(f"Refusing to replace differing archived aggregate: {target}")
            target.write_bytes(data)
    # Preserve raw artifacts in a draft release, not in Git history.
    r = subprocess.run(["gh", "release", "view", TAG, "--repo", REPO, "--json", "isDraft"], capture_output=True)
    if r.returncode:
        gh("release", "create", TAG, "--repo", REPO, "--draft", "--target",
           os.environ["GITHUB_SHA"], "--title", "CAR original experimental evidence",
           "--notes", "Draft preservation archive: original verified ZIPs from both research campaigns. Not a publication or a new experiment.")
    elif not json.loads(r.stdout)["isDraft"]:
        raise RuntimeError("Refusing to overwrite a published release")

def archive_batch(m, batch):
    items = [(r["run_id"], a) for r in m["runs"] for a in r["artifacts"]]
    # Stride distribution limits each job's disk footprint; one ZIP at a time.
    rows = []
    for run, item in items[batch::16]:
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            source = download(item, directory)
            assets = []
            if source.stat().st_size <= PART_BYTES:
                assets.append(asset_info(source))
                upload(source)
            else:
                with source.open("rb") as f:
                    i = 0
                    while True:
                        part = directory / f"{source.name}.part-{i:03d}"
                        with part.open("wb") as out:
                            remaining = PART_BYTES
                            while remaining:
                                b = f.read(min(8 * 1024 * 1024, remaining))
                                if not b:
                                    break
                                out.write(b)
                                remaining -= len(b)
                        if not part.stat().st_size:
                            part.unlink()
                            break
                        assets.append(asset_info(part))
                        upload(part)
                        part.unlink()
                        i += 1
            rows.append({"run_id": run, "artifact_id": item["id"], "source_zip_bytes": item["bytes"],
                         "source_zip_sha256": item["digest"].removeprefix("sha256:"),
                         "zip_crc_verified": True, "assets": assets})
    p = Path(f"archive-batch-{batch:02d}.json")
    p.write_text(json.dumps(rows, indent=2) + "\n")
    upload(p)

def finalize(m):
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        gh("release", "download", TAG, "--repo", REPO, "--pattern", "archive-batch-*.json", "--dir", str(directory))
        rows = [r for p in sorted(directory.glob("archive-batch-*.json")) for r in json.loads(p.read_text())]
        expected = {(r["run_id"], a["id"]): a for r in m["runs"] for a in r["artifacts"]}
        if len(rows) != len(expected) or {(r["run_id"], r["artifact_id"]) for r in rows} != set(expected):
            raise RuntimeError("Incomplete or duplicate preservation records")
        pages = api_json(f"repos/{REPO}/releases?per_page=100", "--paginate", "--slurp")
        release = next(r for p in pages for r in p if r["tag_name"] == TAG and r["draft"])
        pages = api_json(f"repos/{REPO}/releases/{release['id']}/assets?per_page=100", "--paginate", "--slurp")
        live = {x["name"]: x for p in pages for x in p}
        for row in rows:
            item = expected[(row["run_id"], row["artifact_id"])]
            if row["source_zip_bytes"] != item["bytes"] or row["source_zip_sha256"] != item["digest"].removeprefix("sha256:") or not row["zip_crc_verified"]:
                raise RuntimeError("Source verification record mismatch")
            if sum(a["bytes"] for a in row["assets"]) != item["bytes"]:
                raise RuntimeError("Split size mismatch")
            for a in row["assets"]:
                x = live[a["name"]]
                if x["size"] != a["bytes"] or x.get("digest") != "sha256:" + a["sha256"]:
                    raise RuntimeError(f"Release digest/size mismatch: {a['name']}")
        out = ROOT / "results" / "raw-archive-verification.json"
        out.write_text(json.dumps({"complete": True, "release_id": release["id"], "release_tag": TAG,
                                  "release_is_draft": True, "artifact_count": len(rows),
                                  "verification": "Original ZIP SHA-256 and CRC, release asset size and SHA-256",
                                  "artifacts": rows}, indent=2) + "\n")
        upload(out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prepare", "batch", "finalize"])
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if args.phase == "prepare":
        prepare(manifest)
    elif args.phase == "batch":
        assert args.batch is not None and 0 <= args.batch < 16
        archive_batch(manifest, args.batch)
    else:
        finalize(manifest)
