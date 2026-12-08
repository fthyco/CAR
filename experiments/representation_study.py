"""Multi-seed development study with paired readouts and untrained controls.

No architecture search or validation-based selection. All learned CNNs are
evaluated using identical fresh readouts at prespecified depths and steps.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from car_v2.adapters import CARAdapter
from car_v2.model import KINDS
from car_v2.training import Trainer,TrainingConfig
from .data_loader import load_split
from .data_pipeline import digest
from .representation_pilot import DATA_HASHES,CFG,CTX,make,metrics,subset,tensor_digest

STEPS=(0,100,200,400,800,1000,2000,4000,8000)
PROBE_STEPS=(1000,4000,8000)
SEEDS=(42,123,456)
PROBE_STEPS_COUNT=400


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--stop-attention-gradient",action="store_true")
    p.add_argument("--smoke",action="store_true",help="Only verified 32/8 pilot data; not scientific evidence")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data_hashes={s:digest(a.data/f"{s}.jsonl") for s in ("train","val")}
    if not a.smoke and data_hashes!=DATA_HASHES:raise ValueError("Dataset mismatch")
    schedule=(0,2,4) if a.smoke else STEPS
    probe_at=(2,4) if a.smoke else PROBE_STEPS
    probe_count=2 if a.smoke else PROBE_STEPS_COUNT
    train,val=load_split(a.data,"train"),load_split(a.data,"val")
    if (len(train),len(val))!=((32,8) if a.smoke else (50000,5000)) or {r.game_id for r in train}&{r.game_id for r in val}:
        raise ValueError("Invalid splits")
    m=make(a.kind,a.seed)
    if a.stop_attention_gradient:
        if a.kind!="CAR":raise ValueError("Only CAR supports the gradient intervention")
        from .campaign_learning import stop_attention_gradient
        stop_attention_gradient(m)
    label="CAR-Stop" if a.stop_attention_gradient else a.kind
    initial=tensor_digest(m.backbone.state_dict())
    shared=tensor_digest({k:v for k,v in m.state_dict().items()
                          if not k.startswith(("policy.attn.","policy.query_norm."))})
    adapter=CARAdapter(m,label)
    cfg=TrainingConfig(steps=schedule[-1],seed=a.seed,batch_size=32)
    trainer=Trainer(adapter,train,cfg,CTX,"CNN-readout-study-v1")
    vp=subset(val,1000,"representation-val")
    tp=subset(train,256,"representation-train")
    probe_train=subset(train,8192,"representation-probe-train")
    order=sha256()
    records,checks,probes=[],[],[]
    started=perf_counter()

    def probe(step):
        frozen=tensor_digest(m.backbone.state_dict())
        for depth in range(CFG.blocks+1):
            q=make("Local",a.seed+10000,depth)
            q.backbone.load_state_dict(m.backbone.state_dict(),strict=True)
            q.backbone.requires_grad_(False)
            before=tensor_digest({k:v for k,v in q.state_dict().items() if not k.startswith("backbone.")})
            pa=CARAdapter(q,f"frozen-{a.kind}-{step}-{depth}")
            pcfg=TrainingConfig(steps=probe_count,seed=a.seed+20000,batch_size=32)
            pt=Trainer(pa,probe_train,pcfg,CTX,"CNN-readout-study-frozen-v1")
            ph=sha256()
            def cb(r):
                ph.update(json.dumps(r["sample_ids"],separators=(",",":")).encode()+b"\n")
            pt.train_until(probe_count,cb)
            if tensor_digest(q.backbone.state_dict())!=frozen:
                raise RuntimeError("Frozen representation changed")
            row={"step":step,"depth":depth,"initial_readout_sha256":before,
                 "sample_order_sha256":ph.hexdigest(),"backbone_sha256":frozen,
                 "validation_probe":metrics(pa,vp),"full_validation":metrics(pa,val)}
            if depth==CFG.blocks:
                path=a.out/f"frozen-{step:04d}.pt"
                pt.save(path)
                row.update(checkpoint=path.name,checkpoint_sha256=digest(path))
            probes.append(row)
            print("frozen",a.kind,a.seed,json.dumps(row),flush=True)

    def snapshot(step):
        path=a.out/f"step-{step:04d}.pt"
        trainer.save(path)
        checks.append({"step":step,"file":path.name,"sha256":digest(path)})
        row={"step":step,"train":metrics(adapter,tp),"validation":metrics(adapter,vp)}
        if step in (0,*probe_at):row["full_validation"]=metrics(adapter,val)
        records.append(row)
        print("native",a.kind,a.seed,json.dumps(row),flush=True)
    def cb(row):
        order.update(json.dumps(row["sample_ids"],separators=(",",":")).encode()+b"\n")
        if row["step"]%200==0:print("step",a.kind,a.seed,row["step"],row["loss"],flush=True)
    snapshot(0)
    # Shared untrained CNN per seed: exactly one control, not three replicas.
    if a.kind=="Local":probe(0)
    for step in schedule[1:]:
        trainer.train_until(step,cb)
        snapshot(step)
        if step in probe_at:probe(step)
    report={"protocol":"CNN-readout-study-v1","kind":label,"seed":a.seed,
            "code_commit":os.getenv("GITHUB_SHA"),"data_hashes":data_hashes,"profile":"smoke" if a.smoke else "full",
            "config":asdict(CFG),"training":asdict(cfg),"initial_backbone_sha256":initial,
            "initial_shared_sha256":shared,"sample_order_sha256":order.hexdigest(),
            "parameters":sum(p.numel() for p in m.parameters()),
            "backbone_parameters":sum(p.numel() for p in m.backbone.parameters()),
            "records":records,"checkpoints":checks,"probes":probes,
            "wall_seconds":perf_counter()-started}
    (a.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print("complete",a.kind,a.seed,flush=True)


if __name__=="__main__":
    main()
