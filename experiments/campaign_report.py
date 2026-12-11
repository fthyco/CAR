"""P8: fixed contrasts, game-cluster uncertainty and campaign completeness."""
import argparse
import json
from pathlib import Path
from statistics import mean,stdev
from collections import defaultdict
import numpy as np
import torch
from car_v2.training import supervised_loss
from .campaign_search import load_adapters
from .confirmation_data import load_confirmation
from .representation_pilot import CTX
from .data_pipeline import digest

SEEDS=(42,123,456)

def predictive(models,learning,confirmation,seed):
    adapters=load_adapters(models,seed,learning)
    rows=load_confirmation(confirmation)
    out={}
    for k,a in adapters.items():
        values=[]
        with torch.no_grad():
            for i in range(0,len(rows),32):
                rr=rows[i:i+32]
                batch,aa=a.encode_batch(tuple(e.position for e in rr),CTX)
                z,v=a.forward_batch(batch)
                target=torch.tensor([x.index(e.target_action) for x,e in zip(aa,rr)])
                nll=-z.log_softmax(1).gather(1,target[:,None]).squeeze(1)
                p=z.softmax(1)
                vm=(v.flatten()-torch.tensor([e.target_value for e in rr])).square()
                brier=p.square().sum(1)-2*p.gather(1,target[:,None]).flatten()+1
                for j,e in enumerate(rr):
                    values.append({"sample_id":e.sample_id,"game_id":e.game_id,
                        "nll":float(nll[j]),"accuracy":float(z[j].argmax()==target[j]),
                        "value_mse":float(vm[j]),"brier":float(brier[j])})
        out[k]=values
    return {"seed":seed,"data_sha256":digest(confirmation/"test.jsonl"),"models":out}

def paired_stats(per_seed):
    # All seeds use the same positions. Resample games, not seed-position rows.
    identities=[set(v) for v in per_seed.values()]
    if any(x!=identities[0] for x in identities):raise ValueError("Unpaired positions")
    ids=sorted(identities[0])
    if not ids:raise ValueError("Empty contrast")
    seed_means=[mean(v[k][1] for k in ids) for v in per_seed.values()]
    by_game=defaultdict(list)
    for k in ids:
        games={v[k][0] for v in per_seed.values()}
        assert len(games)==1
        by_game[games.pop()].append(mean(v[k][1] for v in per_seed.values()))
    sums=np.array([sum(x) for x in by_game.values()])
    counts=np.array([len(x) for x in by_game.values()])
    rng=np.random.default_rng(20261208)
    boot=[]
    for _ in range(2000):
        idx=rng.integers(0,len(sums),len(sums))
        boot.append(float(sums[idx].sum()/counts[idx].sum()))
    return {"mean":mean(seed_means),"seed_means":seed_means,"seed_sd":stdev(seed_means) if len(seed_means)>1 else 0.,
            "game_cluster_ci95":np.quantile(boot,[.025,.975]).tolist(),
            "positions":len(ids),"games":len(by_game),
            "note":"CI conditional on trained seeds; seed SD reported separately"}

def summarize_search(reports,split):
    chosen=[r for r in reports if r["split"]==split]
    shards=4 if split=="development" else 8
    assert len(chosen)==len(SEEDS)*shards
    assert {(r["seed"],r["shard"]) for r in chosen}=={(s,i) for s in SEEDS for i in range(shards)}
    assert len({r["data_sha256"] for r in chosen})==1
    assert all(len(r["positions"])==16 for r in chosen)
    by_seed={s:[p for r in chosen if r["seed"]==s for p in r["positions"]] for s in SEEDS}
    assert all(len({p["sample_id"] for p in ps})==shards*16 for ps in by_seed.values())
    assert len({frozenset(p["sample_id"] for p in ps) for ps in by_seed.values()})==1
    keys=sorted(set().union(*(p["models"].keys() for ps in by_seed.values() for p in ps)))
    summary={}
    for k in keys:
        summaries=[]
        for budget in (0,25,50,100,200,400,800):
            ss=[x for ps in by_seed.values() for p in ps if k in p["models"]
                for x in p["models"][k]["snapshots"] if x["simulations"]==budget]
            if not ss:continue
            fields=("utility","candidate_regret","reference_regret","visit_entropy","effective_branching",
                    "prior_visit_js","visited_actions","max_depth","actual_network_requests","seconds","reference_agreement","q_mae")
            row={"budget":budget,"observations":len(ss),"improved":sum(x["utility"]>0 for x in ss),
                 "worsened":sum(x["utility"]<0 for x in ss)}
            for f in fields:
                vals=[x[f] for x in ss if x[f] is not None]
                row[f]=mean(vals) if vals else None
            summaries.append(row)
        summary[k]=summaries
    def contrast(a,b,budget,field,matched=False):
        values={}
        for s,ps in by_seed.items():
            rows={}
            for p in ps:
                if not {a,b}<=p["models"].keys():continue
                aa=p["models"][a]["snapshots"];bb=p["models"][b]["snapshots"]
                if matched and abs(aa[0]["candidate_regret"]-bb[0]["candidate_regret"])>.05:continue
                x=next((x for x in aa if x["simulations"]==budget),None)
                y=next((x for x in bb if x["simulations"]==budget),None)
                if x is not None and y is not None:rows[p["sample_id"]]=(p["game_id"],x[field]-y[field])
            values[s]=rows
        if matched:
            common=set.intersection(*(set(x) for x in values.values()))
            values={s:{k:v[k] for k in common} for s,v in values.items()}
        if not all(values.values()):return None
        return paired_stats(values)
    contrasts={}
    for a,b,budget in [("CAR/frozen","Global/frozen",400),("CAR/native","Global/native",400),
                       ("CAR/frozen","Local/frozen",400),("CAR-Stop/frozen","CAR/frozen",400)]:
        for field in ("utility","candidate_regret"):
            contrasts[f"{a}-{b}/{budget}/{field}"]=contrast(a,b,budget,field)
            contrasts[f"{a}-{b}/{budget}/{field}/matched"]=contrast(a,b,budget,field,True)
    if split=="development":
        for scope in ("root","internal","all"):
            for mode in ("global","noise"):
                a=f"intervention/{scope}/{mode}"
                contrasts[a]=contrast(a,"CAR/native",100,"utility")
    else:
        for k in ("Local","Global","CAR"):
            for mode in ("fixed","onpolicy"):
                for tail in ("","/frozen"):
                    a=f"learning/{k}/{mode}{tail}";b=f"learning/{k}/direct{tail}"
                    contrasts[a]=contrast(a,b,200,"utility")
    return {"summary":summary,"contrasts":contrasts}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--collected",type=Path)
    p.add_argument("--models",type=Path)
    p.add_argument("--learning",type=Path)
    p.add_argument("--confirmation",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.seed is not None:
        report=predictive(a.models,a.learning,a.confirmation,a.seed)
    else:
        root=a.collected
        search_reports=[json.loads(x.read_text()) for x in root.rglob("search.json")]
        prediction=[json.loads(x.read_text()) for x in root.rglob("prediction.json")]
        assert len(prediction)==3 and {x["seed"] for x in prediction}==set(SEEDS)
        assert len({x["data_sha256"] for x in prediction})==1
        pc={}
        for k in ("nll","accuracy","value_mse","brier"):
            for left,right in [("CAR/frozen","Global/frozen"),("CAR/frozen","Local/frozen"),("CAR-Stop/frozen","CAR/frozen")]:
                by_seed={}
                for r in prediction:
                    x={e["sample_id"]:e for e in r["models"][left]}
                    y={e["sample_id"]:e for e in r["models"][right]}
                    assert x.keys()==y.keys()
                    by_seed[r["seed"]]={i:(e["game_id"],e[k]-y[i][k]) for i,e in x.items()}
                pc[f"{left}-{right}/{k}"]=paired_stats(by_seed)
        geometry=[json.loads(x.read_text()) for x in root.rglob("analysis.json")]
        assert len(geometry)==6
        learning=[json.loads(x.read_text()) for x in root.rglob("learning.json")]
        assert len(learning)==3
        study=list(root.rglob("study-summary.json"))
        assert len(study)==1
        report={"protocol":"CAR-full-campaign-v1","complete":True,"P2":json.loads(study[0].read_text()),
                "P3_P4":geometry,"P5_P6":summarize_search(search_reports,"development"),
                "P7":learning,"P8":{"predictive":pc,"search":summarize_search(search_reports,"confirmation")},
                "primary":"CAR minus Global, frozen readout NLL and WDL search utility at 400 simulations",
                "limitations":"Three training seeds; reference regret relative to evaluated candidates; cluster intervals conditional on fitted models; same pinned source distribution."}
    a.out.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":main()
