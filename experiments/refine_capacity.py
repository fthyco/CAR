"""Refine native Chessformer size using parameter counts, not accuracy."""
import argparse
import json
from pathlib import Path
import os
import torch
from .capacity_audit import cf_adapter, measure
from .t0 import CF_CONFIG, DATA_HASHES
from .data_loader import load_split
from .data_pipeline import digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(a.data/"train.jsonl")!=DATA_HASHES["train"]:
        raise ValueError("Pilot data identity mismatch")
    rows=load_split(a.data,"train")
    target=382370
    candidates=[]
    for width in (112,116,120,124,128):
        config={**CF_CONFIG,"dim_vit":width,"head_hid_dim":width,
                "dim_emb":width//2,"num_blocks":2,"num_heads":4,
                "gab_gen_size":16,"gab_intermediate_dim":width//2}
        r={"config":config,**measure(cf_adapter(config),rows,3)}
        r["relative_parameter_gap"]=abs(r["gradient_connected_parameters"]-target)/target
        candidates.append(r)
        print(width,json.dumps(r),flush=True)
    best=min(candidates,key=lambda x:(x["relative_parameter_gap"],x["config"]["dim_vit"]))
    report={"protocol":"T1-refinement-v1","code_commit":os.getenv("GITHUB_SHA"),
            "target":target,"candidates":candidates,"selected":best,
            "within_10pct":best["relative_parameter_gap"]<=.1}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("selected",json.dumps(best),flush=True)
    if not report["within_10pct"]:
        raise SystemExit("No candidate within declared parameter tolerance")

if __name__=="__main__":
    main()
