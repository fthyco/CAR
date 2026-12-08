"""P3/P4: layer geometry, semantic probes and gradient diagnostics.

Probes use only training rows to fit ridge weights. The same fixed feature
and target definitions apply to all architectures; no validation selection.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path
import chess
import torch
from car_v2.adapters import CARAdapter
from car_v2.training import supervised_loss
from .representation_pilot import CFG,CTX,make,subset,tensor_digest,DATA_HASHES
from .data_loader import load_split
from .data_pipeline import digest

PIECE_VALUES={1:1,2:3,3:3,4:5,5:9,6:0}
NAMES=("material_balance","white_mobility","black_mobility","white_king_pressure",
       "black_king_pressure","white_attacked_pieces","black_attacked_pieces","engine_value")

def labels(e):
    b=e.position.board()
    attacks=torch.tensor([[float(bool(b.attackers(c,s))) for c in (True,False)]
                          for s in range(64)])
    material=sum((1 if p.color else -1)*PIECE_VALUES[p.piece_type] for p in b.piece_map().values())
    mobility=[]
    for c in (True,False):
        q=b.copy(stack=False)
        if q.turn!=c:q.ep_square=None
        q.turn=c
        mobility.append(q.pseudo_legal_moves.count())
    pressure=[]
    hanging=[]
    for c in (True,False):
        king=b.king(c)
        ring=chess.SquareSet(chess.BB_KING_ATTACKS[king])|chess.SquareSet.from_square(king)
        pressure.append(sum(len(b.attackers(not c,s)) for s in ring))
        hanging.append(sum(bool(b.attackers(not c,s)) for s,p in b.piece_map().items() if p.color==c))
    return torch.tensor([material,*mobility,*pressure,*hanging,e.target_value]),attacks

def targets(rows):
    pairs=[labels(e) for e in rows]
    return torch.stack([p[0] for p in pairs]),torch.stack([p[1] for p in pairs])

@torch.inference_mode()
def features(model,rows):
    a=CARAdapter(model,"geometry")
    model.eval()
    out=[[] for _ in range(CFG.blocks+1)]
    for lo in range(0,len(rows),32):
        batch,_=a.encode_batch(tuple(e.position for e in rows[lo:lo+32]),CTX)
        for depth,x in enumerate(model.backbone.layers(batch.board)):
            out[depth].append(x.flatten(2).transpose(1,2).cpu())
    return [torch.cat(x) for x in out]

def geometry(x):
    t=x.reshape(-1,x.shape[-1]).double()
    t=t-t.mean(0)
    cov=t.T@t/max(1,len(t)-1)
    eig=torch.linalg.eigvalsh(cov).clamp_min(0).flip(0)
    p=eig/eig.sum().clamp_min(1e-20)
    rank=float(torch.exp(-(p*p.clamp_min(1e-20).log()).sum()))
    std=cov.diag().clamp_min(1e-20).sqrt()
    corr=cov/(std[:,None]*std[None,:])
    n=len(std)
    redundancy=float((corr-torch.diag(corr.diag())).abs().sum()/max(1,n*(n-1)))
    spatial=float(x.double().mean(0).var(0,unbiased=False).sum()/t.var(0,unbiased=False).sum().clamp_min(1e-20))
    return {"effective_rank":rank,"squared_singular_spectrum":eig.tolist(),
            "mean_absolute_offdiag_correlation":redundancy,"spatial_mean_variance_fraction":spatial}

def cka(x,y):
    a=x.reshape(-1,x.shape[-1]).double()
    b=y.reshape(-1,y.shape[-1]).double()
    a=a-a.mean(0);b=b-b.mean(0)
    return float((a.T@b).square().sum()/((a.T@a).norm()*(b.T@b).norm()).clamp_min(1e-20))

def ridge(x,y,z,w):
    x=x.double();y=y.double();z=z.double();w=w.double()
    mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-6)
    x=(x-mu)/sd;z=(z-mu)/sd
    ym=y.mean(0)
    beta=torch.linalg.solve(x.T@x+torch.eye(x.shape[1],dtype=x.dtype)*len(x)*.01,x.T@(y-ym))
    pred=z@beta+ym
    mse=(pred-w).square().mean(0)
    baseline=(w-ym).square().mean(0)
    r2=1-mse/baseline.clamp_min(1e-12)
    return {"mse":mse.tolist(),"baseline_mse":baseline.tolist(),"skill":r2.tolist()}

def semantic(a,b,yt,yv):
    global_y,local_y=yt;global_v,local_v=yv
    return {"global":dict(zip(NAMES, map(list,zip(*ridge(a.mean(1),global_y,b.mean(1),global_v).values())))),
            "square_control":ridge(a.reshape(-1,a.shape[-1]),local_y.reshape(-1,2),
                                    b.reshape(-1,b.shape[-1]),local_v.reshape(-1,2)),
            "global_metric_order":["mse","baseline_mse","skill"],
            "square_control_order":["white","black"]}

def gradients(model,rows):
    model.eval()
    a=CARAdapter(model,"gradient")
    groups=[model.backbone.stem,*model.backbone.blocks]
    params=[p for g in groups for p in g.parameters()]
    p,v,_,_=supervised_loss(a,rows,CTX)
    pg=torch.autograd.grad(p,params,retain_graph=True)
    vg=torch.autograd.grad(v,params)
    out=[];i=0
    for g in groups:
        n=len(list(g.parameters()))
        x=torch.cat([z.flatten() for z in pg[i:i+n]])
        y=torch.cat([z.flatten() for z in vg[i:i+n]])
        out.append({"policy_norm":float(x.norm()),"value_norm":float(y.norm()),
                    "cosine":float(torch.nn.functional.cosine_similarity(x,y,dim=0))})
        i+=n
    return out

def read_model(folder,step,frozen=False):
    r=json.loads((folder/"report.json").read_text())
    kind="CAR" if r["kind"]=="CAR-Stop" else r["kind"]
    if frozen:
        item=next(q for q in r["probes"] if q["step"]==step and q["depth"]==CFG.blocks)
        file,expected=item["checkpoint"],item["checkpoint_sha256"]
        model=make("Local",r["seed"]+10000,CFG.blocks)
    else:
        item=next(q for q in r["checkpoints"] if q["step"]==step)
        file,expected=item["file"],item["sha256"]
        model=make(kind,r["seed"])
    path=folder/file
    if digest(path)!=expected:raise ValueError("Checkpoint hash mismatch")
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"],strict=True)
    model.eval()
    return model,r

def analyze(models,train,val):
    yt,yv=targets(train),targets(val)
    ft,fv={},{}
    rows={}
    for name,m in models.items():
        ft[name]=features(m,train);fv[name]=features(m,val)
        if name=="CAR-Stop":
            from .campaign_learning import stop_attention_gradient
            stop_attention_gradient(m)
        rows[name]={"layers":[{"depth":i,**geometry(x),"content":semantic(ft[name][i],x,yt,yv)}
                              for i,x in enumerate(fv[name])],
                    "gradients":gradients(m,train[:min(32,len(train))])}
    pairs={f"{a}/{b}":[cka(x,y) for x,y in zip(fv[a],fv[b])] for a,b in combinations(models,2)}
    return {"models":rows,"cka":pairs,"train_rows":len(train),"evaluation_rows":len(val)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--confirmation",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    tr=subset(load_split(a.data,"train"),2048,"semantic-train-v1")
    if a.confirmation:
        from .confirmation_data import load_confirmation
        va=subset(load_confirmation(a.confirmation),1024,"semantic-confirmation-v1")
    else:va=subset(load_split(a.data,"val"),1024,"semantic-val-v1")
    stages=(8000,) if a.confirmation else (0,1000,4000,8000)
    result={}
    for step in stages:
        models={k:read_model(a.models/f"study-{k}-{a.seed}",step)[0] for k in ("Local","Global","CAR","CAR-Stop")}
        result[str(step)]=analyze(models,tr,va)
        print("analysis",a.seed,step,flush=True)
    a.out.write_text(json.dumps({"seed":a.seed,"analysis":result},allow_nan=False)+"\n")

if __name__=="__main__":main()
