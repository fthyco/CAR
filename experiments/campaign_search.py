"""P5/P6/P8: paired native/frozen search, inference interventions and reference."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from math import log
from pathlib import Path
from statistics import mean
from time import perf_counter
import chess
import chess.engine
import torch
from car_v2.adapters import CARAdapter
from car_v2.contracts import SearchConfig
from car_v2.search import search
from .campaign_analysis import read_model
from .representation_pilot import DATA_HASHES,CTX,make,subset,metrics
from .data_loader import load_split
from .data_pipeline import digest,engine_identity

BUDGETS=(0,25,50,100,200,400,800)
KINDS=("Local","Global","CAR","CAR-Stop")
NODES=32000

class Intervention:
    """Change the attention query at root/internal/all nodes; random control
    uses a deterministic perturbation with the same context-delta norm.
    """
    def __init__(self,adapter,root,scope,mode):
        self.adapter=adapter;self.root=root;self.scope=scope;self.mode=mode
        self.identity=f"{adapter.identity}/{scope}/{mode}"
        self.calls=0
    def evaluate(self,position,context):
        self.calls+=1
        at_root=position==self.root
        apply=self.scope=="all" or (self.scope=="root" and at_root) or (self.scope=="internal" and not at_root)
        if not apply:return self.adapter.evaluate(position,context)
        m=self.adapter.model
        def hook(module,args,output):
            q,k,v=args
            global_q=m.policy.query_norm(k.mean(1,keepdim=True)).expand_as(q)
            changed,_=module.forward(global_q,k,v,need_weights=False)
            original,weights=output
            if self.mode=="global":return changed,weights
            seed=int.from_bytes(sha256(repr(position).encode()).digest()[:8],"big")%(2**63)
            g=torch.Generator().manual_seed(seed)
            noise=torch.randn(original.shape,generator=g,dtype=original.dtype)
            noise=noise/noise.norm(dim=-1,keepdim=True).clamp_min(1e-12)
            noise=noise*(changed-original).norm(dim=-1,keepdim=True)
            return original+noise,weights
        h=m.policy.attn.register_forward_hook(hook)
        try:return self.adapter.evaluate(position,context)
        finally:h.remove()

class Counted:
    def __init__(self,adapter):
        self.adapter=adapter;self.identity=adapter.identity;self.calls=0
    def evaluate(self,position,context):
        self.calls+=1
        return self.adapter.evaluate(position,context)

def entropy(xs):
    return -sum(x*log(x) for x in xs if x>0)

def run_search(position,adapter,budgets):
    a=Counted(adapter)
    elapsed={};events=[];start=perf_counter()
    def observer(event):
        events.append(event)
        if event.simulation in budgets:elapsed[event.simulation]=perf_counter()-start
    result=search(position,a,CTX,SearchConfig(budgets[-1]),budgets,observer)
    if a.calls!=result.evaluator_requests:raise RuntimeError("Evaluation accounting")
    out=[]
    for s in result.snapshots:
        row=asdict(s)
        if sum(e.visits for e in s.edges)!=s.simulations:raise RuntimeError("Visit accounting")
        p=[e.prior for e in s.edges]
        visits=[e.visits/s.simulations for e in s.edges] if s.simulations else p
        mid=[(x+y)/2 for x,y in zip(p,visits)]
        row.update({"seconds":elapsed.get(s.simulations,0. if s.simulations==0 else perf_counter()-start),
                    "actual_network_requests":s.evaluator_requests,
                    "visit_entropy":entropy(visits),"effective_branching":float(torch.exp(torch.tensor(entropy(visits)))),
                    "prior_visit_js":entropy(mid)-.5*(entropy(p)+entropy(visits)),
                    "visited_actions":sum(e.visits>0 for e in s.edges)})
        out.append(row)
    first={}
    for event in events:
        if event.path:first.setdefault(event.path[0],event.simulation)
    return {"snapshots":out,"first_visit":first,"seconds_total":perf_counter()-start}

def score_position(e,adapters,engine,budgets=BUDGETS,interventions=False,nodes=NODES):
    b=e.position.board()
    results={k:run_search(e.position,a,budgets if not k.startswith("learning/") else tuple(x for x in budgets if x<=200))
             for k,a in adapters.items()}
    if interventions:
        for scope in ("root","internal","all"):
            for mode in ("global","noise"):
                a=Intervention(adapters["CAR/native"],e.position,scope,mode)
                results[f"intervention/{scope}/{mode}"]=run_search(e.position,a,(0,25,50,100))
    # All selected candidates + unconstrained engine PV; additionally every
    # visited root action at final budget to measure Q error. Common cache.
    candidates={s["selected_action"] for r in results.values() for s in r["snapshots"]}
    candidates.update(x["action"] for r in results.values() for x in r["snapshots"][-1]["edges"] if x["visits"])
    best=engine.analyse(b,chess.engine.Limit(nodes=nodes),game=object())
    ref=best["pv"][0].uci();candidates.add(ref)
    quality={}
    for a in sorted(candidates):
        move=chess.Move.from_uci(a)
        if move not in b.legal_moves:raise ValueError("Illegal reference")
        info=engine.analyse(b,chess.engine.Limit(nodes=nodes),root_moves=[move],game=object())
        quality[a]=info["score"].pov(b.turn).wdl(model="sf",ply=b.ply()).expectation()
    ceiling=max(quality.values())
    for r in results.values():
        initial=quality[r["snapshots"][0]["selected_action"]]
        for s in r["snapshots"]:
            q=quality[s["selected_action"]]
            err=[abs((edge["q"]+1)/2-quality[edge["action"]]) for edge in s["edges"]
                 if edge["q"] is not None and edge["action"] in quality]
            s.update(utility=q-initial,candidate_regret=ceiling-q,reference_regret=quality[ref]-q,
                     reference_agreement=s["selected_action"]==ref,q_mae=mean(err) if err else None,
                     first_reference_visit=r["first_visit"].get(ref) if r["first_visit"].get(ref,10**9)<=s["simulations"] else None)
    return {"sample_id":e.sample_id,"game_id":e.game_id,"reference":ref,"quality":quality,"models":results}

def load_adapters(models,seed,learning=None,step=8000,data_hashes=DATA_HASHES):
    adapters={}
    for k in KINDS:
        folder=models/f"study-{k}-{seed}"
        for mode in ("native","frozen"):
            model,r=read_model(folder,step,mode=="frozen")
            if r["data_hashes"]!=data_hashes or r["seed"]!=seed or r["kind"]!=k:raise ValueError("Report identity")
            adapters[f"{k}/{mode}"]=CARAdapter(model,f"{k}/{mode}")
    if learning:
        folder=learning/f"learning-{seed}"
        report=json.loads((folder/"learning.json").read_text())
        for r in report["models"]:
            path=folder/r["checkpoint"]
            if digest(path)!=r["sha256"]:raise ValueError("Learning checkpoint mismatch")
            m=make(r["kind"],seed)
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"],strict=True)
            m.eval()
            key=f"learning/{r['kind']}/{r['mode']}"
            adapters[key]=CARAdapter(m,key)
            fp=folder/r["frozen_checkpoint"]
            if digest(fp)!=r["frozen_sha256"]:raise ValueError("Frozen learning checkpoint mismatch")
            q=make("Local",seed+10000)
            q.load_state_dict(torch.load(fp,map_location="cpu",weights_only=True)["model"],strict=True)
            q.eval()
            adapters[key+"/frozen"]=CARAdapter(q,key+"/frozen")
    return adapters

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--learning",type=Path)
    p.add_argument("--confirmation",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--shard",type=int,required=True)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(a.data/"val.jsonl")!=DATA_HASHES["val"]:raise ValueError("Data mismatch")
    if a.confirmation:
        from .confirmation_data import load_confirmation
        rows=load_confirmation(a.confirmation);split="confirmation";n=128
    else:rows=load_split(a.data,"val");split="development";n=64
    rows=subset(rows,n,f"campaign-search-{split}-v1")
    if not 0<=a.shard<n//16:raise ValueError("Invalid shard")
    chunk=rows[a.shard*16:(a.shard+1)*16]
    adapters=load_adapters(a.models,a.seed,a.learning)
    out=[]
    with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as engine:
        engine.configure({"Threads":1,"Hash":32})
        for i,e in enumerate(chunk):
            out.append(score_position(e,adapters,engine,interventions=(not a.confirmation and a.shard==0)))
            print("search",split,a.seed,a.shard,i+1,len(chunk),flush=True)
    report={"split":split,"seed":a.seed,"shard":a.shard,"engine":engine_identity(a.engine,NODES),
            "data_sha256":digest(a.confirmation/"test.jsonl") if a.confirmation else DATA_HASHES["val"],
            "positions":out}
    a.out.write_text(json.dumps(report,allow_nan=False)+"\n")

if __name__=="__main__":main()
