"""Paired CNN readout pilot; frozen layer-wise readouts measure transferable information."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from car_v2.adapters import CARAdapter
from car_v2.contracts import EvaluationContext
from car_v2.model import RepresentationModel,ModelConfig,KINDS
from car_v2.training import Trainer,TrainingConfig,supervised_loss
from .data_loader import load_split
from .data_pipeline import digest

DATA_HASHES={"train":"df4767adb4615c4436a92a723b0bf751104d93bb2c6eae9bf1b76197d2f1eefe",
             "val":"88e6042700e6b8fa7d88014a9a63e63735d8bf1c277f9df24dcb552fbd35f270"}
CFG=ModelConfig(width=32,blocks=4,heads=4)
CTX=EvaluationContext()
SCHEDULE=(0,100,200,400,800,1000)

def subset(rows,n,tag):
    return tuple(sorted(rows,key=lambda e:sha256((tag+":"+e.sample_id).encode()).digest())[:n])

def tensor_digest(state):
    h=sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode()+b"\0"+v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def make(kind,seed,depth=None):
    torch.manual_seed(seed)
    return RepresentationModel(CFG,kind,depth)

@torch.no_grad()
def metrics(adapter,rows):
    mode=adapter.model.training
    adapter.model.eval()
    sums=dict(policy_nll=0.,value_mse=0.,accuracy=0.,brier=0.)
    try:
        for i in range(0,len(rows),32):
            b=rows[i:i+32]
            nll,mse,logits,labels=supervised_loss(adapter,b,CTX)
            p=logits.softmax(1)
            vals=(nll,mse,(logits.argmax(1)==labels).float().mean(),
                  (p.square().sum(1)-2*p.gather(1,labels[:,None]).squeeze(1)+1).mean())
            for k,v in zip(sums,vals):sums[k]+=float(v)*len(b)
        return {k:v/len(rows) for k,v in sums.items()}
    finally:
        adapter.model.train(mode)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for split,h in DATA_HASHES.items():
        if digest(a.data/f"{split}.jsonl")!=h:raise ValueError("Data identity mismatch")
    train,val=load_split(a.data,"train"),load_split(a.data,"val")
    if len(train)!=50000 or len(val)!=5000 or {r.game_id for r in train}&{r.game_id for r in val}:
        raise ValueError("Data split mismatch")
    model=make(a.kind,a.seed)
    initial=tensor_digest(model.backbone.state_dict())
    initial_shared=tensor_digest({k:v for k,v in model.state_dict().items()
            if not k.startswith(("policy.attn.","policy.query_norm."))})
    adapter=CARAdapter(model,a.kind)
    cfg=TrainingConfig(steps=1000,seed=a.seed,batch_size=32)
    trainer=Trainer(adapter,train,cfg,CTX,"CNN-readout-pilot-v1")
    vp=subset(val,1000,"representation-val")
    tp=subset(train,256,"representation-train")
    checkpoints,curve=[],[]
    order=sha256()
    started=perf_counter()

    def save(step):
        path=a.out/f"step-{step:04d}.pt"
        trainer.save(path)
        checkpoints.append({"step":step,"sha256":digest(path),"file":path.name})
        row={"step":step,"train":metrics(adapter,tp),"validation":metrics(adapter,vp)}
        curve.append(row)
        print(a.kind,json.dumps(row),flush=True)
    def callback(r):
        order.update(json.dumps(r["sample_ids"],separators=(",",":")).encode()+b"\n")
        if r["step"]%100==0:print("step",r["step"],"loss",r["loss"],flush=True)
    save(0)
    for step in SCHEDULE[1:]:
        trainer.train_until(step,callback)
        save(step)
    direct=metrics(adapter,val)
    frozen_hash=tensor_digest(model.backbone.state_dict())
    probes=[]
    probe_train=subset(train,8192,"representation-probe-train")
    for depth in range(CFG.blocks+1):
        # Identical new local readouts; the only source-specific tensors are
        # the frozen CNN features learned with each original readout.
        probe=make("Local",a.seed+10000,depth)
        probe.backbone.load_state_dict(model.backbone.state_dict())
        probe.backbone.requires_grad_(False)
        before=tensor_digest({k:v for k,v in probe.state_dict().items() if not k.startswith("backbone.")})
        padapter=CARAdapter(probe,f"frozen-{a.kind}-{depth}")
        pcfg=TrainingConfig(steps=400,seed=a.seed+20000,batch_size=32)
        pt=Trainer(padapter,probe_train,pcfg,CTX,"CNN-frozen-probe-v1")
        init=metrics(padapter,vp)
        porder=sha256()
        def probe_step(r):
            porder.update(json.dumps(r["sample_ids"],separators=(",",":")).encode()+b"\n")
        pt.train_until(400,probe_step)
        after=tensor_digest(probe.backbone.state_dict())
        if after!=frozen_hash:raise RuntimeError("Frozen backbone changed")
        result={"depth":depth,"initial_readout_sha256":before,"sample_order_sha256":porder.hexdigest(),
                "initial_validation":init,"final_validation":metrics(padapter,vp),
                "frozen_backbone_sha256":after}
        if depth==CFG.blocks:
            result["full_validation"]=metrics(padapter,val)
            path=a.out/"frozen-final.pt"
            pt.save(path)
            result["checkpoint_sha256"]=digest(path)
        probes.append(result)
        print("frozen",a.kind,json.dumps(result),flush=True)
    report={"protocol":"CNN-readout-pilot-v1","kind":a.kind,"seed":a.seed,
            "code_commit":os.getenv("GITHUB_SHA"),"config":asdict(CFG),
            "data_hashes":DATA_HASHES,"training":asdict(cfg),
            "initial_backbone_sha256":initial,"initial_shared_sha256":initial_shared,
            "sample_order_sha256":order.hexdigest(),"final_backbone_sha256":frozen_hash,
            "parameters":sum(x.numel() for x in model.parameters()),
            "backbone_parameters":sum(x.numel() for x in model.backbone.parameters()),
            "curve":curve,"full_validation":direct,"checkpoints":checkpoints,"probes":probes,
            "wall_seconds":perf_counter()-started}
    (a.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("final",a.kind,json.dumps(direct),flush=True)

if __name__=="__main__":
    main()
