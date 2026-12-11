"""Preserve and verify the exact third CAR campaign; never retrain or rewrite evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("GITHUB_REPOSITORY", "fthyco/CAR")
RUN = 48576589074
SOURCE = "83c1d360f3f103f972d2aa139458bdb744485fdf"
RELEASE = 476809196
TAG = "evidence-48051374352-48279785673"
AGG_ID = 16444497487
AGG_SHA = "6d9e50e678399670faeac3ff69926f6adbc3a1cc55c63c778c53b0407f5e7ad9"
ZIP_SHA = "ec0f279ea56de9b72d0c43e422b7a7d0c8d0f0882303f6886ac5ec9837b6fe48"
SEEDS = [42, 123, 456, 789, 1000]
FILES = {
    "experiments/tmlr_confirmation.py": "d42d7c8f3ced78a4bb150d2817983b9a31bcbbad",
    "experiments/TMLR_CONFIRMATION.md": "b34a89d4fc5d769424c373d48530caef043ada8b",
    "experiments/reproduction/tmlr-confirmation.yml": "b4dc49ab90606775545c77421ae3407b920b5d8f",
    "experiments/reproduction/archive-final-evidence.yml": "4d0b4bf7bfbc4200f091bb4809a7a57c88d600f8",
}
MANIFEST = ROOT / "confirmation_manifest.json"
AGG = ROOT / "results/tmlr-confirmation.json"
RECEIPT = ROOT / "results/confirmation-archive-verification.json"

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def gh(*args, **kw):
    return subprocess.run(["gh", *args], check=True, **kw)

def api(endpoint, *args):
    return json.loads(gh("api", endpoint, *args, capture_output=True).stdout)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def write_exact(path, data):
    if path.exists():
        require(path.read_bytes() == data, f"Existing evidence differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode()

def expected_names():
    return {"tmlr-confirmation-evidence", "confirmation-v1-data"} | {
        f"study-{kind}-{seed}" for kind in ("CAR", "Global") for seed in (789, 1000)
    } | {f"confirmation-v1-reference-{i}" for i in range(16)} | {
        f"confirmation-v1-outcomes-{s}-{i}" for s in SEEDS for i in range(16)
    }

def live_assets():
    r = api(f"repos/{REPO}/releases/{RELEASE}")
    require(r["draft"] and r["tag_name"] == TAG, "Unexpected archive release")
    pages = api(f"repos/{REPO}/releases/{RELEASE}/assets?per_page=100", "--paginate", "--slurp")
    return {a["name"]: a for p in pages for a in p}

def asset_name(a):
    return f"{a['id']}-{a['name']}.zip"

def check_asset(a, live):
    x = live.get(asset_name(a))
    require(x and x["size"] == a["size_in_bytes"] and x.get("digest") == a["digest"], f"Release mismatch: {a['name']}")

def verify_sources():
    for path, expected in FILES.items():
        got = subprocess.check_output(["git", "hash-object", path], text=True).strip()
        require(got == expected, f"Source changed: {path}")

def verify_aggregate():
    require(AGG.stat().st_size == 8668 and sha(AGG) == AGG_SHA, "Aggregate byte digest mismatch")
    d = json.loads(AGG.read_text())
    require(d["complete"] is True and d["protocol"] == "CAR-independent-confirmation-v1", "Incomplete aggregate")
    require(d["commit"] == SOURCE and d["seeds"] == SEEDS and d["positions"] == 1024 and d["games"] == 558 and len(d["contrasts"]) == 11, "Unexpected aggregate structure")

def verify_inventory(items):
    require(len(items) == 102 and {a["name"] for a in items} == expected_names(), "Missing or unexpected artifact names")
    require(len({a["id"] for a in items}) == 102, "Duplicate artifact IDs")
    require(all(a["digest"].startswith("sha256:") and a["size_in_bytes"] > 0 for a in items), "Missing digest or size")
    agg = next(a for a in items if a["name"] == "tmlr-confirmation-evidence")
    require(agg["id"] == AGG_ID and agg["digest"] == "sha256:" + ZIP_SHA, "Aggregate artifact provenance mismatch")

def audit():
    verify_sources()
    verify_aggregate()
    m = json.loads(MANIFEST.read_text())
    require(m["run_id"] == RUN and m["source_commit"] == SOURCE and m["release_id"] == RELEASE and m["source_blobs"] == FILES and m["aggregate_sha256"] == AGG_SHA, "Manifest provenance mismatch")
    items = m["artifacts"]
    verify_inventory(items)
    v = json.loads(RECEIPT.read_text())
    require(v["complete"] is True and v["artifact_count"] == 102 and v["release_id"] == RELEASE, "Incomplete receipt")
    rows = {a["id"]: a for a in v["artifacts"]}
    require(len(v["artifacts"]) == len(rows) == 102 and set(rows) == {a["id"] for a in items}, "Receipt inventory mismatch")
    live = live_assets()
    for a in items:
        row = rows[a["id"]]
        require(row["zip_crc_verified"] is True and row["sha256"] == a["digest"].removeprefix("sha256:") and row["bytes"] == a["size_in_bytes"] and row["asset"] == asset_name(a), "Receipt mismatch")
        check_asset(a, live)
    print("Verified 102 third-campaign artifacts, exact aggregate and source blobs")

def archive():
    verify_sources()
    run = api(f"repos/{REPO}/actions/runs/{RUN}")
    require(run["head_sha"] == SOURCE and run["conclusion"] == "success", "Source run not successful or wrong commit")
    pages = api(f"repos/{REPO}/actions/runs/{RUN}/artifacts?per_page=100", "--paginate", "--slurp")
    raw = [a for p in pages for a in p["artifacts"]]
    require(all(not a["expired"] for a in raw), "Expired source artifacts")
    items = sorted(({k:a[k] for k in ("id","name","size_in_bytes","digest","expires_at")} for a in raw), key=lambda a:a["id"])
    verify_inventory(items)
    live = live_assets()
    def preserve(a):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / asset_name(a)
            if p.name in live:
                check_asset(a, live)
                with p.open("wb") as out:
                    gh("api", f"repos/{REPO}/releases/assets/{live[p.name]['id']}", "-H", "Accept: application/octet-stream", stdout=out)
            else:
                with p.open("wb") as out:
                    gh("api", f"repos/{REPO}/actions/artifacts/{a['id']}/zip", stdout=out)
            require(p.stat().st_size == a["size_in_bytes"] and "sha256:" + sha(p) == a["digest"], f"ZIP digest mismatch: {p.name}")
            with zipfile.ZipFile(p) as z:
                require(z.testzip() is None, f"CRC mismatch: {p.name}")
                if a["id"] == AGG_ID:
                    data = z.read("tmlr-confirmation.json")
                    require(hashlib.sha256(data).hexdigest() == AGG_SHA, "Aggregate differs")
                    write_exact(AGG, data)
            if p.name not in live:
                gh("release", "upload", TAG, str(p), "--repo", REPO)
            return {"id":a["id"], "asset":p.name, "bytes":a["size_in_bytes"], "sha256":a["digest"].removeprefix("sha256:"), "zip_crc_verified":True}
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(preserve, items))
    verify_aggregate()
    live = live_assets()
    for a in items:
        check_asset(a, live)
    write_exact(MANIFEST, json_bytes({"run_id":RUN, "source_commit":SOURCE, "release_id":RELEASE, "source_blobs":FILES, "aggregate_sha256":AGG_SHA, "artifacts":items}))
    write_exact(RECEIPT, json_bytes({"complete":True,"release_id":RELEASE,"artifact_count":102,"artifacts":rows}))
    audit()
    readme = ROOT.parent / "README.md"
    content = readme.read_text()
    content = content.replace("both completed campaigns", "all three completed campaigns")
    row = "| Prospective confirmation | [Protocol](experiments/TMLR_CONFIRMATION.md) | [tmlr-confirmation.json](experiments/results/tmlr-confirmation.json) | [48576589074](https://github.com/fthyco/CAR/actions/runs/48576589074) |"
    if row not in content:
        content = content.replace("\n## Evidence and reproducibility", "\n" + row + "\n\n## Evidence and reproducibility")
    line = "- [Confirmation manifest](experiments/confirmation_manifest.json) and [archive receipt](experiments/results/confirmation-archive-verification.json): exact new-game aggregate and 102 original source ZIPs in the same draft release."
    if line not in content:
        content = content.replace("\n- [Canonical manifest]", "\n" + line + "\n- [Canonical manifest]")
    readme.write_text(content)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    audit() if args.audit_only else archive()
