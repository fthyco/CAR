"""P6 gradient-path intervention; P7 matched direct/fixed/on-policy learning."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from car_v2.adapters import CARAdapter
from car_v2.contracts import SearchConfig
from car_v2.search import search
from car_v2.training import EpochSampler,Trainer,TrainingConfig
from .representation_pilot import CFG,CTX,make,metrics,subset,tensor_digest,DATA_HASHES
from .data_loader import load_split
from .data_pipeline import digest

def stop_attention_gradient(model):
    """Preserve forward function and attention parameter gradients; detach only
    input feature paths into attention, not residual/local/value paths."""
    if model.kind!="CAR":raise ValueError("CAR only")
    def norm_pre(_m,args):return (args[0].detach(),)
    def attn_pre(_m,args):return (args[0],args[1].detach(),args[2].detach())
    model.policy.query_norm.register_forward_pre_hook(norm_pre)
    model.policy.attn.register_forward_pre_hook(attn_pre)
    return model

def targets(adapter,rows,budget):
    adapter.model.eval()
    out={}
    for e in rows:
        s=search(e.position,adapter,CTX,SearchConfig(budget),(budget,)).snapshots[-1]
        if sum(x.visits for x in s.edges)!=budget:raise ValueError("Incomplete target search")
        out[e.sample_id]={x.action:x.visits/budget for x in s.edges}
    return out

def train_round(adapter,rows,policy,steps,seed,optimizer,batch_size=32):
    sampler=EpochSampler(len(rows),batch_size,seed)
    adapter.model.train()
    order=sha256()
    for i in range(steps):
        rr=tuple(rows[j] for j in sampler.batch(i))
        batch,actions=adapter.encode_batch(tuple(e.position for e in rr),CTX)
        z,v=adapter.forward_batch(batch)
        target=torch.zeros_like(z)
        for j,(e,aa) in enumerate(zip(rr,actions)):
            weights=policy[e.sample_id] if policy is not None else {e.target_action:1.}
            if not set(weights)<=set(aa) or abs(sum(weights.values())-1)>1e-6:raise ValueError("Invalid target")
            target[j,:len(aa)]=torch.tensor([weights.get(x,0.) for x in aa])
        logp=z.log_softmax(1).masked_fill(batch.padding,0.)
        loss=-(target*logp).sum(1).mean()+F.mse_loss(v,torch.tensor([e.target_value for e in rr]).view(-1,1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if not torch.isfinite(loss) or not all(torch.isfinite(p).all() for p in adapter.model.parameters()):
            raise FloatingPointError("Invalid update")
        order.update(json.dumps([e.sample_id for e in rr]).encode()+b"\n")
    return order.hexdigest()

def run_learning(models,train,val,seed,out,rounds=2,n=256,budget=32,steps=256,probe_steps=400):
    out.mkdir(parents=True,exist_ok=True)
    teacher=CARAdapter(models["Local"],"fixed-teacher")
    fixed=[]
    subsets=[]
    for r in range(rounds):
        rr=subset(train,n,f"P7-fixed-{r}")
        subsets.append(rr)
        fixed.append(targets(teacher,rr,budget))
    (out/"fixed-targets.json").write_text(json.dumps(fixed,sort_keys=True)+"\n")
    reports=[]
    for kind,source in models.items():
        for mode in ("direct","fixed","onpolicy"):
            m=make(kind,seed)
            m.load_state_dict(source.state_dict(),strict=True)
            a=CARAdapter(m,kind)
            opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
            initial=tensor_digest(m.state_dict())
            rounds_report=[]
            for r,rr in enumerate(subsets):
                policy=None if mode=="direct" else fixed[r] if mode=="fixed" else targets(a,rr,budget)
                if mode=="onpolicy":
                    (out/f"{kind}-{mode}-round{r}-targets.json").write_text(json.dumps(policy,sort_keys=True)+"\n")
                h=train_round(a,rr,policy,steps,seed+9000+r,opt)
                rounds_report.append({"round":r,"order":h,"validation":metrics(a,val)})
            path=out/f"{kind}-{mode}.pt"
            torch.save({"model":m.state_dict()},path)
            probe=make("Local",seed+10000,CFG.blocks)
            probe.backbone.load_state_dict(m.backbone.state_dict())
            probe.backbone.requires_grad_(False)
            before=tensor_digest(probe.backbone.state_dict())
            pa=CARAdapter(probe,"learning-frozen")
            pc=TrainingConfig(steps=probe_steps,seed=seed+20000,batch_size=32)
            pt=Trainer(pa,subset(train,8192,"representation-probe-train"),pc,CTX,"search-learning-probe")
            pt.train_until(probe_steps)
            assert tensor_digest(probe.backbone.state_dict())==before
            fp=out/f"{kind}-{mode}-frozen.pt"
            pt.save(fp)
            reports.append({"kind":kind,"mode":mode,"initial_sha256":initial,"rounds":rounds_report,
                            "checkpoint":path.name,"sha256":digest(path),"frozen_checkpoint":fp.name,
                            "frozen_sha256":digest(fp),"frozen_validation":metrics(pa,val)})
            print("learning",seed,kind,mode,flush=True)
    for kind in models:
        rr=[r for r in reports if r["kind"]==kind]
        assert len({r["initial_sha256"] for r in rr})==1
    assert len({tuple(x["order"] for x in r["rounds"]) for r in reports})==1
    report={"seed":seed,"rounds":rounds,"positions_per_round":n,"search_budget":budget,
            "steps_per_round":steps,"fixed_target_sha256":digest(out/"fixed-targets.json"),"models":reports}
    (out/"learning.json").write_text(json.dumps(report,allow_nan=False)+"\n")
    return report

def main():
    from .campaign_analysis import read_model
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    for s,h in DATA_HASHES.items():
        if digest(a.data/f"{s}.jsonl")!=h:raise ValueError("Data mismatch")
    models={k:read_model(a.models/f"study-{k}-{a.seed}",8000)[0] for k in ("Local","Global","CAR")}
    run_learning(models,load_split(a.data,"train"),load_split(a.data,"val"),a.seed,a.out)

if __name__=="__main__":main()
