"""Factorial policy/value intervention on saved CAR and Global checkpoints."""
import argparse
import json
from pathlib import Path
from statistics import mean
import chess.engine
import torch
from car_v2.adapters import CARAdapter
from car_v2.evaluation import ComposedEvaluator
from .checkpoint_study import (
    STEPS, SEEDS, SOURCE_RUN, SOURCE_COMMIT, CTX, NODES, digest,
    checked_model, load_confirmation, subset, score, paired_stats, engine_identity,
)

ARMS=("CAR","Global")
BUDGETS=(0,25,50,100,200,400)

def adapters_for(root,seed):
    result={}
    for t in STEPS:
        for mode in ("native","frozen"):
            if t==0 and mode=="frozen":
                m,_=checked_model(root,seed,"Local",0,True)
                a=CARAdapter(m,"shared/frozen/0")
                result["shared/shared/frozen/0"]=ComposedEvaluator(a,a)
                continue
            providers={}
            for kind in ARMS:
                m,_=checked_model(root,seed,kind,t,mode=="frozen")
                providers[kind]=CARAdapter(m,f"{kind}/{mode}/{t}")
            for p in ARMS:
                for v in ARMS:
                    result[f"{p}/{v}/{mode}/{t}"]=ComposedEvaluator(providers[p],providers[v])
    return result

def evaluate_position(e,adapters,engine,budgets=BUDGETS,nodes=NODES):
    row=score(e,adapters,engine,budgets,nodes)
    for k,snapshots in row["models"].items():
        p,v,_,_=k.split("/")
        for s in snapshots:
            # The original field counts joint evaluator requests, not forwards.
            s["evaluator_requests"]=s.pop("network_requests")
            s["model_forwards"]=s["evaluator_requests"]*(1 if p==v else 2)
    return row

def smoke(root,seed,rows,engine):
    arms=adapters_for(root,seed)
    assert len(arms)==29
    e=subset(rows,1,"policy-value-smoke")[0]
    for t in STEPS[1:]:
        for mode in ("native","frozen"):
            for p in ARMS:
                for v in ARMS:
                    a=arms[f"{p}/{v}/{mode}/{t}"]
                    r=a.evaluate(e.position,CTX)
                    assert r.policy==a.policy_provider.evaluate(e.position,CTX).policy
                    assert r.value==a.value_provider.evaluate(e.position,CTX).value
    row=evaluate_position(e,arms,engine,(0,2),256)
    assert set(row["models"])==set(arms)
    for k,s in row["models"].items():
        p,v,_,_=k.split("/")
        assert s[0]["model_forwards"]==(1 if p==v else 2)
    # At zero simulations changing the value provider cannot change the policy choice.
    for t in STEPS:
        for m in ("native","frozen"):
            if t==0 and m=="frozen":continue
            for p in ARMS:
                a,b=[row["models"][f"{p}/{v}/{m}/{t}"][0] for v in ARMS]
                assert a["quality"]==b["quality"] and a["utility"]==b["utility"]==0
    return {"passed":True,"arms":len(arms)}

def aggregate(root):
    reports=[json.loads(p.read_text()) for p in root.rglob("cross.json")]
    if len(reports)!=24 or {(r["seed"],r["shard"]) for r in reports}!={(s,j) for s in SEEDS for j in range(8)}:
        raise ValueError("Incomplete factorial jobs")
    if len({r["data_sha256"] for r in reports})!=1 or len({json.dumps(r["engine"],sort_keys=True) for r in reports})!=1:
        raise ValueError("Inconsistent data or engine")
    if any(r["source_run"]!=SOURCE_RUN or r["source_commit"]!=SOURCE_COMMIT or len(r["positions"])!=16 for r in reports):
        raise ValueError("Invalid provenance or shard size")
    by_seed={s:{p["sample_id"]:p for r in reports if r["seed"]==s for p in r["positions"]} for s in SEEDS}
    ids=sorted(by_seed[SEEDS[0]])
    if len(ids)!=128 or any(set(v)!=set(ids) for v in by_seed.values()):
        raise ValueError("Unpaired or duplicate positions")
    keys={f"{p}/{v}/{m}/{t}" for p in ARMS for v in ARMS for m in ("native","frozen") for t in STEPS if not (m=="frozen" and t==0)}
    keys.add("shared/shared/frozen/0")
    index={}
    for s,ps in by_seed.items():
        index[s]={}
        for i,p in ps.items():
            if set(p["models"])!=keys:raise ValueError("Missing factorial arm")
            index[s][i]={k:{x["budget"]:x for x in v} for k,v in p["models"].items()}
            if any(set(v)!=set(BUDGETS) for v in index[s][i].values()):raise ValueError("Missing budget")
    summary={}
    for k in sorted(keys):
        summary[k]={}
        for b in BUDGETS:
            rows=[index[s][i][k][b] for s in SEEDS for i in ids]
            summary[k][str(b)]={f:mean(x[f] for x in rows if x[f] is not None) if any(x[f] is not None for x in rows) else None for f in rows[0] if f!="budget"}
    effects={}
    # Balanced factorial main effects and interaction, retaining paired game clusters.
    coefficients={
        "policy_CAR_minus_Global":(.5,.5,-.5,-.5),
        "value_CAR_minus_Global":(.5,-.5,.5,-.5),
        "interaction":(1.,-1.,-1.,1.),
        "native_pair_difference":(1.,0.,0.,-1.),
    }
    for t in STEPS:
        for m in ("native","frozen"):
            if t==0 and m=="frozen":continue
            names=[f"{p}/{v}/{m}/{t}" for p in ARMS for v in ARMS]
            for b in (0,200,400):
                for field in ("quality","utility","candidate_regret","reference_regret"):
                    for effect,weights in coefficients.items():
                        vals={s:{i:(by_seed[s][i]["game_id"],sum(w*index[s][i][k][b][field] for w,k in zip(weights,names))) for i in ids} for s in SEEDS}
                        effects[f"{m}/{t}/{b}/{field}/{effect}"]=paired_stats(vals)
    return {"complete":True,"protocol":"CAR-policy-value-factorial-v1","source_run":SOURCE_RUN,
        "source_commit":SOURCE_COMMIT,"seeds":SEEDS,"steps":STEPS,"positions":len(ids),
        "data_sha256":reports[0]["data_sha256"],"engine":reports[0]["engine"],
        "summary":summary,"factorial_effects":effects,
        "primary":"frozen readout at 8000 steps and 400 simulations: CAR minus Global policy/value main effects and interaction on absolute WDL quality",
        "limitations":"Exploratory same held-out sample; crossed evaluators can be off-distribution combinations. Equal simulations, not equal forward count or time. Separate models used for policy/value, not swapping heads on a single backbone. Bootstrap conditional on fitted seeds."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("smoke","search","aggregate"),required=True)
    p.add_argument("--models",type=Path)
    p.add_argument("--confirmation",type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--shard",type=int,choices=range(8))
    p.add_argument("--engine",type=Path)
    p.add_argument("--collected",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.mode=="aggregate":
        result=aggregate(a.collected)
    else:
        rows=load_confirmation(a.confirmation)
        with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as engine:
            engine.configure({"Threads":1,"Hash":32})
            if a.mode=="smoke":
                result=smoke(a.models,a.seed,rows,engine)
            else:
                chunk=subset(rows,128,"campaign-search-confirmation-v1")[a.shard*16:(a.shard+1)*16]
                if len(chunk)!=16:raise ValueError("Bad shard")
                adapters=adapters_for(a.models,a.seed)
                result={"seed":a.seed,"shard":a.shard,"source_run":SOURCE_RUN,"source_commit":SOURCE_COMMIT,
                    "data_sha256":digest(a.confirmation/"test.jsonl"),"engine":engine_identity(a.engine,NODES),"positions":[]}
                for i,e in enumerate(chunk):
                    result["positions"].append(evaluate_position(e,adapters,engine))
                    print("policy-value",a.seed,a.shard,i+1,len(chunk),flush=True)
    a.out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":
    main()
