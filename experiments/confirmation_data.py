"""P8: fresh game groups from pinned raw corpus, excluding all old groups."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import heapq
import json
import multiprocessing as mp
from pathlib import Path
from car_v2.contracts import Position
from car_v2.training import TrainingExample
from .data_pipeline import (SOURCE,REVISION,RAW_PATH,RAW_SHA,RELEASE_SHA,verified,download_release,
    recover_groups,select,position_key,init_engine,annotate,engine_identity,digest,canonical,write_atomic)
from .representation_pilot import DATA_HASHES

def new_groups(raw,old,excluded_ids,limit=4096):
    # Fixed hash sampling over previously unused game identities, not labels.
    heap=[];seen=set()
    with Path(raw).open(encoding="utf-8") as f:
        for i,line in enumerate(x for x in f if x.strip()):
            if i in old:continue
            row=json.loads(line);g=str(row["game-id"])
            if not g or g in excluded_ids or g in seen:continue
            seen.add(g)
            rank=int.from_bytes(sha256(("CAR-confirm-v1:"+g).encode()).digest(),"big")
            item=(-rank,i)
            if len(heap)<limit:heapq.heappush(heap,item)
            elif item>heap[0]:heapq.heapreplace(heap,item)
    return {i for _,i in heap}

def load_confirmation(root):
    root=Path(root)
    m=json.loads((root/"manifest.json").read_text())
    path=root/"test.jsonl"
    if m["purpose"]!="independent-game-groups" or digest(path)!=m["sha256"]:
        raise ValueError("Confirmation identity mismatch")
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    if len(rows)!=m["rows"]:raise ValueError("Confirmation count")
    result=tuple(TrainingExample(r["sample_id"],r["game_id"],
        Position(r["initial_fen"],tuple(r["moves"])),r["target_action"],r["target_value"]) for r in rows)
    for e in result:e.validate()
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--count",type=int,default=2048)
    a=p.parse_args()
    from huggingface_hub import hf_hub_download
    raw=verified(hf_hub_download(SOURCE,RAW_PATH,repo_type="dataset",revision=REVISION),RAW_SHA)
    a.out.mkdir(parents=True,exist_ok=False)
    archive=download_release(a.out/"source.zip")
    old=set().union(*recover_groups(archive).values())
    excluded_ids=set();keys=set()
    for s,h in DATA_HASHES.items():
        path=a.data/f"{s}.jsonl"
        if digest(path)!=h:raise ValueError("Development data changed")
        for l in path.read_text().splitlines():
            row=json.loads(l);excluded_ids.add(row["game_id"]);keys.add(row["position_key"])
    # Exclude IDs of all historical groups, including old test groups.
    with raw.open(encoding="utf-8") as f:
        for i,line in enumerate(x for x in f if x.strip()):
            if i in old:excluded_ids.add(str(json.loads(line)["game-id"]))
    new=new_groups(raw,old,excluded_ids)
    if not new or new&old:raise RuntimeError("No eligible unseen game groups")
    rows=select(raw,{"test":new},"test",a.count,20261208,keys)
    if any(r["game_id"] in excluded_ids or r["position_key"] in keys or r["raw_game_index"] in old for r in rows):
        raise RuntimeError("Confirmation overlap")
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn"),
             initializer=init_engine,initargs=(str(a.engine),32000)) as pool:
        labeled=list(pool.map(annotate,rows,chunksize=8))
    path=a.out/"test.jsonl"
    write_atomic(path,"".join(canonical(r)+"\n" for r in labeled))
    manifest={"purpose":"independent-game-groups","source":SOURCE,"revision":REVISION,
              "raw_sha256":RAW_SHA,"historical_release_sha256":RELEASE_SHA,
              "excluded_groups":len(old),"eligible_sampled_groups":len(new),
              "rows":len(labeled),"games":len({r["game_id"] for r in labeled}),
              "sha256":digest(path),"development_hashes":DATA_HASHES,
              "engine":engine_identity(a.engine,32000)}
    write_atomic(a.out/"manifest.json",canonical(manifest)+"\n")
    archive.unlink()
    print(manifest,flush=True)

if __name__=="__main__":main()
