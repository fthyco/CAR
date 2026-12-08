"""Development-only sizing and throughput audit; no validation-based ranking.

Keep the four CAR factorial arms and SquarePair on the same board-backbone
configuration. Select a native Chessformer candidate by active parameter
proximity, not predictive performance. The small SquarePair contrast is
deliberately not represented as parameter matched.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from car_v2.adapters import CARAdapter
from car_v2.chessformer_adapter import ChessformerAdapter, SOURCE_REVISION
from car_v2.contracts import EvaluationContext
from car_v2.controlled_models import make_controlled_model
from car_v2.encoding import CARCodec
from car_v2.training import supervised_loss
from .data_loader import load_split
from .t0 import CAR_CONFIG, CF_CONFIG, DATA_HASHES
from .data_pipeline import digest


def car_adapter(kind):
    torch.manual_seed(42)
    return CARAdapter(make_controlled_model(kind, **deepcopy(CAR_CONFIG)), kind, CARCodec(None))


def cf_adapter(config):
    from maia3.models import MAIA3Model
    torch.manual_seed(42)
    return ChessformerAdapter(MAIA3Model(SimpleNamespace(**config)), "Chessformer", 0, 2)


def measure(adapter, examples, repeats):
    ctx = EvaluationContext()
    batch, _ = adapter.encode_batch(tuple(e.position for e in examples),ctx)
    model = adapter.model
    model.train()
    def backward():
        model.zero_grad(set_to_none=True)
        p,v,_,_ = supervised_loss(adapter,examples,ctx)
        (p+v).backward()
    backward()
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    active = sum(p.numel() for p in model.parameters() if p.requires_grad and p.grad is not None)
    # End-to-end backward includes the shared trainer's native encoding.
    times = []
    for _ in range(repeats):
        t = perf_counter()
        backward()
        times.append(perf_counter()-t)
    model.eval()
    with torch.inference_mode():
        adapter.forward_batch(batch)
        forward = []
        for _ in range(repeats):
            t = perf_counter()
            adapter.forward_batch(batch)
            forward.append(perf_counter()-t)
    return {"trainable_parameters":total,"gradient_connected_parameters":active,
            "batch_size":len(examples),"train_forward_backward_median_s":median(times),
            "tensor_forward_median_s":median(forward)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(a.data/"train.jsonl") != DATA_HASHES["train"]:
        raise ValueError("Unregistered pilot data")
    examples=load_split(a.data,"train")
    controls=[]
    for kind in ("CAR","CAR-Global","CAR-StateValue","CAR-Global-StateValue","SquarePair"):
        row={"kind":kind,"config":CAR_CONFIG,**measure(car_adapter(kind),examples,3)}
        controls.append(row)
        print(kind,row,flush=True)
    target=controls[0]["gradient_connected_parameters"]
    candidates=[]
    for width in (32,48,64,80,96,128):
        for depth in (2,4,6):
            config={**CF_CONFIG,"dim_vit":width,"head_hid_dim":width,
                    "dim_emb":width//2,"num_blocks":depth,"num_heads":4,
                    "gab_gen_size":16 if width>=64 else 8,
                    "gab_intermediate_dim":width//2}
            row={"kind":"Chessformer","config":config,**measure(cf_adapter(config),examples,3)}
            row["relative_parameter_gap"]=abs(row["gradient_connected_parameters"]-target)/target
            candidates.append(row)
            print("Chessformer",width,depth,row["relative_parameter_gap"],flush=True)
    chosen=min(candidates,key=lambda x:(x["relative_parameter_gap"],x["train_forward_backward_median_s"]))
    report={"protocol":"T1-sizing-v1","code_commit":os.environ.get("GITHUB_SHA"),
            "source_revision":SOURCE_REVISION,"data_sha256":DATA_HASHES["train"],
            "torch":str(torch.__version__),"platform":platform.platform(),"threads":1,
            "controls":controls,"candidates":candidates,"chosen_native_chessformer":chosen,
            "within_10pct_active_parameters":chosen["relative_parameter_gap"]<=.1,
            "note":"Gradient-connected counts exclude disconnected heads, not unused rows of embeddings. Times are descriptive CPU microbenchmarks, not FLOPs or equal-compute proof. No model quality used for selection."}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("selected",json.dumps(chosen),flush=True)


if __name__=="__main__":
    main()
