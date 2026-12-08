"""T1: fixed paired pilot on verified full development data, no test data."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import torch
from car_v2.adapters import CARAdapter
from car_v2.chessformer_adapter import ChessformerAdapter, SOURCE_REVISION
from car_v2.contracts import EvaluationContext, SearchConfig
from car_v2.controlled_models import make_controlled_model
from car_v2.encoding import CARCodec
from car_v2.search import search
from car_v2.training import Trainer, TrainingConfig, supervised_loss
from .data_loader import load_split
from .data_pipeline import digest
from .t0 import KINDS, CAR_CONFIG, grad_groups

DATA_HASHES={"train":"df4767adb4615c4436a92a723b0bf751104d93bb2c6eae9bf1b76197d2f1eefe",
             "val":"88e6042700e6b8fa7d88014a9a63e63735d8bf1c277f9df24dcb552fbd35f270"}
SCHEDULE=(0,100,200,400,800,1000)

def make_adapter(kind, seed, cf_config):
    torch.manual_seed(seed)
    if kind=="Chessformer":
        from maia3.models import MAIA3Model
        return ChessformerAdapter(MAIA3Model(SimpleNamespace(**cf_config)),kind,0,2)
    return CARAdapter(make_controlled_model(kind,**CAR_CONFIG),kind,CARCodec(None))

@torch.no_grad()
def metrics(adapter, rows, ctx):
    mode=adapter.model.training
    adapter.model.eval()
    result={"policy_nll":0.,"value_mse":0.,"accuracy":0.,"brier":0.}
    try:
        for lo in range(0,len(rows),32):
            batch=rows[lo:lo+32]
            nll,mse,logits,labels=supervised_loss(adapter,batch,ctx)
            probs=logits.softmax(1)
            brier=(probs.square().sum(1)-2*probs.gather(1,labels[:,None]).squeeze(1)+1).mean()
            for k,v in zip(result,(nll,mse,(logits.argmax(1)==labels).float().mean(),brier)):
                result[k]+=float(v)*len(batch)
        return {k:v/len(rows) for k,v in result.items()}
    finally:
        adapter.model.train(mode)

def subset(rows, size, tag):
    return tuple(sorted(rows,key=lambda r:sha256((tag+":"+r.sample_id).encode()).digest())[:size])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--capacity",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for split,h in DATA_HASHES.items():
        if digest(a.data/f"{split}.jsonl")!=h:
            raise ValueError("Unregistered development data")
    train,val=load_split(a.data,"train"),load_split(a.data,"val")
    if len(train)!=50000 or len(val)!=5000 or {r.game_id for r in train}&{r.game_id for r in val}:
        raise ValueError("Data size or split mismatch")
    cap=json.loads(a.capacity.read_text())
    if not cap["within_10pct"]:
        raise ValueError("Capacity gate failed")
    cf_config=cap["selected"]["config"]
    cfg=TrainingConfig(steps=1000,seed=42,batch_size=32)
    ctx=EvaluationContext()
    adapter=make_adapter(a.kind,cfg.seed,cf_config)
    trainer=Trainer(adapter,train,cfg,ctx,"T1-paired-development-v1")
    training_probe=subset(train,256,"T1-train")
    val_probe=subset(val,1000,"T1-val")
    order=sha256()
    checkpoints=[]
    records=[]
    gradients=[]
    step_times=[]
    started=perf_counter()

    def snapshot(step):
        path=a.out/f"step-{step:04d}.pt"
        trainer.save(path)
        entry={"step":step,"train_probe":metrics(adapter,training_probe,ctx),
               "validation_probe":metrics(adapter,val_probe,ctx)}
        records.append(entry)
        checkpoints.append({"step":step,"file":path.name,"sha256":digest(path)})
        print(a.kind,json.dumps(entry),flush=True)

    snapshot(0)
    last=perf_counter()
    def on_step(row):
        nonlocal last
        step_times.append(perf_counter()-last)
        order.update(json.dumps(row["sample_ids"],separators=(",",":")).encode()+b"\n")
        if row["step"]==1:
            gradients.append(grad_groups(adapter))
        with (a.out/"steps.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        if row["step"] in SCHEDULE:
            snapshot(row["step"])
        elif row["step"]%50==0:
            print(a.kind,"step",row["step"],"loss",row["loss"],flush=True)
        last=perf_counter()

    trainer.train_until(1000,on_step)
    final_validation=metrics(adapter,val,ctx)
    restored=make_adapter(a.kind,cfg.seed,cf_config)
    new_trainer=Trainer(restored,train,cfg,ctx,"T1-paired-development-v1")
    new_trainer.restore(a.out/"step-1000.pt")
    for name,tensor in adapter.model.state_dict().items():
        torch.testing.assert_close(tensor,restored.model.state_dict()[name],rtol=0,atol=0)
    restored.model.eval()
    smoke=[]
    for e in subset(val,8,"T1-search"):
        t=perf_counter()
        result=search(e.position,restored,ctx,SearchConfig(25),(0,8,25))
        for s in result.snapshots:
            if s.selected_action not in e.position.legal_actions() or sum(edge.visits for edge in s.edges)!=s.simulations:
                raise RuntimeError("Search invariant failed")
        smoke.append({"sample_id":e.sample_id,"seconds":perf_counter()-t,
                      "snapshots":[asdict(s) for s in result.snapshots]})
    gates={"gradient_flow":all(x>0 for x in gradients[0].values()),
           "checkpoint_roundtrip":new_trainer.step==1000 and torch.equal(new_trainer.rng_state,trainer.rng_state),
           "search_smoke":True}
    report={"protocol":"T1-paired-development-v1","kind":a.kind,"code_commit":os.getenv("GITHUB_SHA"),
            "data_run":48036750394,"data_hashes":DATA_HASHES,"capacity_sha256":digest(a.capacity),
            "source_revision":SOURCE_REVISION if a.kind=="Chessformer" else None,
            "model_config":cf_config if a.kind=="Chessformer" else CAR_CONFIG,
            "training":asdict(cfg),"context":asdict(ctx),"sample_order_sha256":order.hexdigest(),
            "parameters":sum(p.numel() for p in adapter.model.parameters() if p.requires_grad),
            "first_step_gradients":gradients[0],"records":records,"final_validation":final_validation,
            "checkpoints":checkpoints,"search_smoke":smoke,"gates":gates,
            "mean_step_seconds":mean(step_times),"wall_seconds":perf_counter()-started,
            "torch":str(torch.__version__),"platform":platform.platform(),"threads":1}
    (a.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(a.kind,"final validation",json.dumps(final_validation),"gates",gates,flush=True)
    if not all(gates.values()):
        raise SystemExit("T1 technical gate failed")

if __name__=="__main__":
    main()
