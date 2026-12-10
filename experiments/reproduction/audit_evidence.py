"""Read-only local evidence audit; optional release verification and input preservation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("GITHUB_REPOSITORY", "fthyco/CAR")

def read(path):
    return json.loads(path.read_text())

def require(condition, message):
    if not condition:
        raise ValueError(message)

def gh(*args, **kwargs):
    return subprocess.run(["gh", *args], check=True, **kwargs)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def git_blob(path):
    return subprocess.check_output(["git", "hash-object", str(path)], text=True).strip()

def local():
    m = read(ROOT / "evidence_manifest.json")
    v = read(ROOT / m["archive_verification"])
    require(v["complete"] and v["artifact_count"] == 128 and v["release_id"] == m["release"]["id"], "Bad archive receipt")
    source = {(r["run_id"], a["id"]): a for r in m["runs"] for a in r["artifacts"]}
    require(len(source) == 128 and sum(len(r["artifacts"]) for r in m["runs"]) == 128, "Duplicate or missing source artifacts")
    rows = {(r["run_id"], r["artifact_id"]): r for r in v["artifacts"]}
    require(len(v["artifacts"]) == 128 and rows.keys() == source.keys(), "Archive/source inventory mismatch")
    assets = {}
    for key, row in rows.items():
        a = source[key]
        require(row["zip_crc_verified"] and row["source_zip_bytes"] == a["bytes"] and row["source_zip_sha256"] == a["digest"].removeprefix("sha256:"), str(key))
        require(sum(x["bytes"] for x in row["assets"]) == a["bytes"], "Split size mismatch")
        for x in row["assets"]:
            require(x["name"] not in assets, "Duplicate release asset")
            assets[x["name"]] = x
    for a in m["aggregates"]:
        p = ROOT / "results" / a["filename"]
        require(p.stat().st_size == a["bytes"] and digest(p) == a["sha256"], f"Aggregate mismatch: {p}")
        require(read(p)["complete"] is True, f"Incomplete aggregate: {p}")
    for r in m["runs"]:
        for path, sha in r["source_python_blobs"].items():
            require(git_blob(ROOT.parent / path) == sha, f"Source code differs: {path}")
        wf = r["workflow"]
        require(git_blob(ROOT / wf["path"]) == wf["blob_sha"], "Historical workflow differs")
    c = read(ROOT / "results/campaign-evidence.json")
    f = read(ROOT / "results/final-evidence.json")
    require(all(k in c for k in ("P2", "P3_P4", "P5_P6", "P7", "P8")), "Missing campaign section")
    require(len(f["search_summary"]) == 73 and len(f["contrasts"]) == 840 and f["source_run"] == 48051374352, "Final evidence structure mismatch")
    print(f"Verified both aggregates, {len(rows)} source ZIP records, {len(assets)} unique release assets and all pinned Python sources/workflows")
    return m, assets

def release_assets(release_id):
    pages = json.loads(gh("api", f"repos/{REPO}/releases/{release_id}/assets?per_page=100",
                          "--paginate", "--slurp", capture_output=True).stdout)
    return {a["name"]: a for page in pages for a in page}

def verify_asset(live, name, size, sha):
    a = live.get(name)
    require(a and a["size"] == size and a.get("digest") == sha, f"Release asset mismatch: {name}")

def preserve_inputs(m, assets):
    release = json.loads(gh("api", f"repos/{REPO}/releases/{m['release']['id']}", capture_output=True).stdout)
    require(release["draft"] and release["tag_name"] == m["release"]["tag"], "Expected draft release not found")
    live = release_assets(release["id"])
    for name, a in assets.items():
        verify_asset(live, name, a["bytes"], "sha256:" + a["sha256"])
    records = []
    for d in m["dependencies"]:
        name = f"{d['id']}-{d['name']}.zip"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / name
            if name in live:
                verify_asset(live, name, d["bytes"], d["digest"])
                # Download an existing release asset for CRC verification, even after source expiry.
                with p.open("wb") as out:
                    gh("api", f"repos/{REPO}/releases/assets/{live[name]['id']}",
                       "-H", "Accept: application/octet-stream", stdout=out)
            else:
                with p.open("wb") as out:
                    gh("api", f"repos/{REPO}/actions/artifacts/{d['id']}/zip", stdout=out)
            require(p.stat().st_size == d["bytes"] and "sha256:" + digest(p) == d["digest"], f"Input digest mismatch: {name}")
            with zipfile.ZipFile(p) as z:
                require(z.testzip() is None, f"Input ZIP CRC mismatch: {name}")
            if name not in live:
                gh("release", "upload", release["tag_name"], str(p), "--repo", REPO)
            records.append({"run_id": d["run_id"], "artifact_id": d["id"], "name": name,
                            "bytes": d["bytes"], "sha256": d["digest"].removeprefix("sha256:"), "zip_crc_verified": True})
    live = release_assets(release["id"])
    for a in records:
        verify_asset(live, a["name"], a["bytes"], "sha256:" + a["sha256"])
    receipt = {"complete": True, "release_id": release["id"], "artifact_count": len(records), "artifacts": records}
    (ROOT / m["dependency_verification"]).write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Verified {len(assets)} original release parts and {len(records)} source input archives")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-inputs", action="store_true")
    args = parser.parse_args()
    m, assets = local()
    if args.archive_inputs:
        preserve_inputs(m, assets)
