"""Development-only diagnostic of T1 checkpoints; no weight updates.

Board-token permutation is an out-of-distribution sensitivity probe, not
a causal estimate of architectural superiority. BN recalibration uses
training data only and operates on a disposable model copy.
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import torch
from torch import nn
from car_v2.contracts import EvaluationContext
from car_v2.training import supervised_loss
from .data_pipeline import digest
from .data_loader import load_split
from .t1 import DATA_HASHES, make_adapter, metrics, subset

KINDS=("CAR","CAR-Global","CAR-StateValue","CAR-Global-StateValue","SquarePair")


@contextmanager
def board_shuffle(module):
    def hook(_module, _args, output):
        spatial, tokens=output
        return spatial, tokens.roll(1, dims=0)
    handle=module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def native(adapter):
    return getattr(adapter.model,"native",adapter.model)


@torch.no_grad()
def sensitivity(adapter, rows, ctx):
    adapter.model.eval()
    module=native(adapter).board_encoder
    totals={k:0. for k in ("policy_nll","shuffled_policy_nll","policy_js",
                          "value_mse","shuffled_value_mse","value_change",
                          "saturated_fraction","value_mean","value_square_mean")}
    for lo in range(0,len(rows),32):
        block=rows[lo:lo+32]
        batch,_=adapter.encode_batch(tuple(e.position for e in block),ctx)
        logits,v=adapter.forward_batch(batch)
        with board_shuffle(module):
            z,w=adapter.forward_batch(batch)
        p,q=logits.softmax(1),z.softmax(1)
        mid=(p+q)/2
        js=.5*((p*(p.clamp_min(1e-12).log()-mid.clamp_min(1e-12).log())).sum(1)
               +(q*(q.clamp_min(1e-12).log()-mid.clamp_min(1e-12).log())).sum(1))
        labels=torch.tensor([actions.index(e.target_action) for actions,e in zip(batch.actions,block)])
        y=torch.tensor([e.target_value for e in block]).view(-1,1)
        values=(nn.functional.cross_entropy(logits,labels),
                nn.functional.cross_entropy(z,labels),js.mean(),(v-y).square().mean(),
                (w-y).square().mean(),(v-w).abs().mean(),(v.abs()>.95).float().mean(),
                v.mean(),v.square().mean())
        for k,x in zip(totals,values):
            totals[k]+=float(x)*len(block)
    out={k:v/len(rows) for k,v in totals.items()}
    out["shuffle_nll_delta"]=out["shuffled_policy_nll"]-out["policy_nll"]
    out["shuffle_value_mse_delta"]=out["shuffled_value_mse"]-out["value_mse"]
    out["value_std"]=(max(0.,out["value_square_mean"]-out["value_mean"]**2))**.5
    return out


def gradient_diagnostics(adapter, rows, ctx):
    adapter.model.eval()
    m=native(adapter)
    groups={"board_encoder":m.board_encoder}
    for name in ("move_encoder","move_self_attention","interactor"):
        if hasattr(m,name):
            groups[name]=getattr(m,name)
    result=[]
    for lo in range(0,len(rows),32):
        p,v,_,_=supervised_loss(adapter,rows[lo:lo+32],ctx)
        named=[(name,param) for name,module in groups.items()
               for param in module.parameters() if param.requires_grad]
        params=[param for _,param in named]
        pg=torch.autograd.grad(p,params,retain_graph=True,allow_unused=True)
        vg=torch.autograd.grad(v,params,allow_unused=True)
        row={}
        for name in groups:
            a,b,dot=0.,0.,0.
            for (n,_),x,y in zip(named,pg,vg):
                if n!=name:
                    continue
                if x is not None:a+=float(x.square().sum())
                if y is not None:b+=float(y.square().sum())
                if x is not None and y is not None:dot+=float((x*y).sum())
            row[name]={"policy_norm":a**.5,"value_norm":b**.5,
                       "cosine":dot/(a*b)**.5 if a>0 and b>0 else None}
        result.append(row)
    return result


@torch.no_grad()
def recalibrate(adapter,train,ctx):
    # All learnable tensors remain fixed. Only BN running buffers are replaced.
    copy=deepcopy(adapter)
    copy.model.eval()
    bn=[m for m in copy.model.modules() if isinstance(m,nn.BatchNorm2d)]
    for m in bn:
        m.reset_running_stats()
        m.momentum=None
        m.train()
    for lo in range(0,len(train),32):
        batch,_=copy.encode_batch(tuple(e.position for e in train[lo:lo+32]),ctx)
        copy.forward_batch(batch)
    copy.model.eval()
    for (n,p),(n2,q) in zip(adapter.model.named_parameters(),copy.model.named_parameters()):
        assert n==n2
        torch.testing.assert_close(p,q,atol=0,rtol=0)
    return copy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind",choices=KINDS,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for split,h in DATA_HASHES.items():
        if digest(a.data/f"{split}.jsonl")!=h:raise ValueError("Data mismatch")
    train=load_split(a.data,"train")
    val=load_split(a.data,"val")
    probe=subset(val,512,"T1-diagnostic-val")
    calibration=subset(train,2048,"T1-BN-calibration")
    grad_probe=subset(train,128,"T1-grad-probe")
    ctx=EvaluationContext()
    source=json.loads((a.weights/"report.json").read_text())
    if source["kind"]!=a.kind or source["data_hashes"]!=DATA_HASHES or source["code_commit"]!="1193f170392bce2ed691ef33ae1c1922f5672749":
        raise ValueError("Unexpected T1 report identity")
    results=[]
    for step in (0,100,400,1000):
        item=next(c for c in source["checkpoints"] if c["step"]==step)
        path=a.weights/item["file"]
        if digest(path)!=item["sha256"]:raise ValueError("Checkpoint mismatch")
        checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        if checkpoint["step"]!=step:raise ValueError("Wrong checkpoint step")
        adapter=make_adapter(a.kind,42,{})
        adapter.model.load_state_dict(checkpoint["model"],strict=True)
        adapter.model.eval()
        baseline=sensitivity(adapter,probe,ctx)
        row={"step":step,"checkpoint_sha256":item["sha256"],"baseline":baseline,
             "gradient_batches":gradient_diagnostics(adapter,grad_probe,ctx)}
        if step in (400,1000):
            recalibrated=recalibrate(adapter,calibration,ctx)
            row["bn_recalibrated"]=sensitivity(recalibrated,probe,ctx)
        results.append(row)
        print(a.kind,json.dumps(row,allow_nan=False),flush=True)
    report={"protocol":"T1-diagnostics-v1","code_commit":os.getenv("GITHUB_SHA"),
            "source_run":48039414066,"kind":a.kind,"data_hashes":DATA_HASHES,
            "validation_probe":len(probe),"calibration_train_rows":len(calibration),
            "gradient_train_rows":len(grad_probe),"results":results}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
