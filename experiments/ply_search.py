"""Paired development pilot: Chessformer vs native PlyAttention in unified PUCT.

The only architecture change is the native policy head, including its action
constructor and cross-attention. Copy identical random backbone/value tensors
before training; train both from scratch on the same sample sequence.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from car_v2.chessformer_adapter import ChessformerAdapter,SOURCE_REVISION
from car_v2.plyattention_adapter import PlyAttentionAdapter
from car_v2.contracts import EvaluationContext,SearchConfig
from car_v2.training import Trainer,TrainingConfig
from car_v2.search import search
from .data_loader import load_split
from .data_pipeline import digest
from .t1 import DATA_HASHES,metrics,subset

KINDS=("Chessformer","PlyAttention")
SCHEDULE=(0,100,200,400,800,1000)


def make_adapter(kind,seed,config):
    from maia3.models import MAIA3Model
    from maia3.models_cf_cah import MAIA3CahModel
    torch.manual_seed(seed)
    base=MAIA3Model(SimpleNamespace(**config))
    if kind=="Chessformer":
        return ChessformerAdapter(base,kind,0,2)
    if kind!="PlyAttention":
        raise ValueError("Unknown model")
    torch.manual_seed(seed)
    model=MAIA3CahModel(SimpleNamespace(**config))
    # The two source implementations have distinct policy heads.
    shared={k:v for k,v in base.state_dict().items()
            if not k.startswith(("proj_sq_from.","proj_sq_to.","promo_bias_proj."))}
    dest=model.state_dict()
    expected={k for k in dest if not k.startswith("policy_head.")}
    if set(shared)!=expected or any(shared[k].shape!=dest[k].shape for k in shared):
        raise ValueError("Native backbone/value layouts differ")
    dest.update(shared)
    model.load_state_dict(dest,strict=True)
    return PlyAttentionAdapter(model,kind,0,2)


def shared_digest(model):
    h=sha256()
    for k,v in sorted(model.state_dict().items()):
        if not k.startswith(("proj_sq_from.","proj_sq_to.","promo_bias_proj.","policy_head.")):
            h.update(k.encode()+b"\0"+v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for split,h in DATA_HASHES.items():
        if digest(args.data/f"{split}.jsonl")!=h:
            raise ValueError("Unregistered data")
    train_rows,val=load_split(args.data,"train"),load_split(args.data,"val")
    cap=json.loads(args.capacity.read_text())
    if not cap["within_10pct"]:raise ValueError("Prior capacity gate failed")
    config=cap["selected"]["config"]
    cfg=TrainingConfig(steps=1000,seed=42,batch_size=32)
    ctx=EvaluationContext()
    adapter=make_adapter(args.kind,cfg.seed,config)
    initial=shared_digest(adapter.model)
    trainer=Trainer(adapter,train_rows,cfg,ctx,"PlySearch-pilot-v1")
    tr=subset(train_rows,256,"T1-train")
    va=subset(val,1000,"T1-val")
    order=sha256()
    records,checkpoints=[],[]
    start=perf_counter()
    def snapshot(step):
        path=out/f"step-{step:04d}.pt"
        trainer.save(path)
        entry={"step":step,"train_probe":metrics(adapter,tr,ctx),
               "validation_probe":metrics(adapter,va,ctx)}
        records.append(entry)
        checkpoints.append({"step":step,"file":path.name,"sha256":digest(path)})
        print(args.kind,json.dumps(entry),flush=True)
    def callback(row):
        order.update(json.dumps(row["sample_ids"],separators=(",",":")).encode()+b"\n")
        if row["step"] in SCHEDULE:snapshot(row["step"])
        elif row["step"]%100==0:print(args.kind,"step",row["step"],flush=True)
    snapshot(0)
    trainer.train_until(1000,callback)
    final=metrics(adapter,val,ctx)
    restored=make_adapter(args.kind,cfg.seed,config)
    reload=Trainer(restored,train_rows,cfg,ctx,"PlySearch-pilot-v1")
    reload.restore(out/"step-1000.pt")
    for k,v in adapter.model.state_dict().items():
        torch.testing.assert_close(v,restored.model.state_dict()[k],atol=0,rtol=0)
    restored.model.eval()
    example=va[0]
    smoke=search(example.position,restored,ctx,SearchConfig(8),(0,8))
    assert all(s.selected_action in example.position.legal_actions() and
               sum(e.visits for e in s.edges)==s.simulations for s in smoke.snapshots)
    report={"protocol":"PlySearch-pilot-v1","kind":args.kind,"code_commit":os.getenv("GITHUB_SHA"),
            "source_revision":SOURCE_REVISION,"data_hashes":DATA_HASHES,"model_config":config,
            "capacity_sha256":digest(args.capacity),"initial_shared_sha256":initial,
            "sample_order_sha256":order.hexdigest(),"training":asdict(cfg),"context":asdict(ctx),
            "parameters":sum(p.numel() for p in adapter.model.parameters() if p.requires_grad),
            "records":records,"final_validation":final,"checkpoints":checkpoints,
            "checkpoint_roundtrip":True,"search_smoke":True,"wall_seconds":perf_counter()-start}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(args.kind,"final",json.dumps(final),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--capacity",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    train(p.parse_args())

if __name__=="__main__":
    main()
