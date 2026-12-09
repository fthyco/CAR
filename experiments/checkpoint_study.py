"""Longitudinal CAR study: reuse the completed P2–P8 checkpoints.
Run with --mode geometry, search, smoke, or aggregate. No training.
Original source commit: 77f74942bf0a8057c29ffce9ef1c7637a49e62cd.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json
from math import log
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import chess
import chess.engine
import numpy as np
import torch
from car_v2.adapters import CARAdapter
from car_v2.contracts import EvaluationContext, Position, SearchConfig
from car_v2.model import RepresentationModel, ModelConfig
from car_v2.search import search
from car_v2.training import TrainingExample

CFG=ModelConfig(width=32,blocks=4,heads=4)
CTX=EvaluationContext()
STEPS=(0,1000,4000,8000)
SEEDS=(42,123,456)
KINDS=("Local","Global","CAR","CAR-Stop")
BUDGETS=(0,25,50,100,200,400,800)
NODES=32000
DATA_HASHES={"train":"df4767adb4615c4436a92a723b0bf751104d93bb2c6eae9bf1b76197d2f1eefe","val":"88e6042700e6b8fa7d88014a9a63e63735d8bf1c277f9df24dcb552fbd35f270"}
SOURCE_RUN=48051374352
SOURCE_COMMIT="77f74942bf0a8057c29ffce9ef1c7637a49e62cd"


def digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def engine_identity(path, nodes):
    with chess.engine.SimpleEngine.popen_uci(str(path)) as engine:
        identity = dict(engine.id)
    return {"binary_sha256": digest(path), "uci": identity, "nodes": nodes,
            "threads": 1, "hash_mib": 32, "python_chess": chess.__version__,
            "value": "2*Score.wdl(model=sf,ply=root_ply).expectation()-1; side to move"}


def subset(rows,n,tag):
    return tuple(sorted(rows,key=lambda e:sha256((tag+":"+e.sample_id).encode()).digest())[:n])


def make(kind,seed,depth=None):
    torch.manual_seed(seed)
    return RepresentationModel(CFG,kind,depth)


def tensor_digest(state):
    h=sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode()+b"\0"+v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_confirmation(root):
    root=Path(root)
    m=json.loads((root/"manifest.json").read_text())
    path=root/"test.jsonl"
    if m["purpose"]!="independent-game-groups" or digest(path)!=m["sha256"]:
        raise ValueError("Confirmation identity mismatch")
    rows=[json.loads(l) for l in path.read_text().splitlines()]
    if len(rows)!=m["rows"]:raise ValueError("Confirmation count")
    result=tuple(TrainingExample(r["sample_id"],r["game_id"],
        Position(r["initial_fen"],tuple(r["moves"])),r["target_action"],r["target_value"]) for r in rows)
    for e in result:e.validate()
    return result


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


def checked_model(root, seed, kind, step, frozen=False):
    # At step 0 only Local has a stored frozen control; all CNNs start identically.
    actual="Local" if frozen and step==0 else kind
    model,r=read_model(root/f"study-{actual}-{seed}",step,frozen)
    if r["kind"]!=actual or r["seed"]!=seed or r["data_hashes"]!=DATA_HASHES or r["code_commit"]!=SOURCE_COMMIT or r["profile"]!="full":
        raise ValueError("Checkpoint provenance mismatch")
    return model,r

def adapters_for(root,seed):
    out={}
    for kind in KINDS:
        for step in STEPS:
            for mode in ("native","frozen"):
                if step==0 and mode=="frozen" and kind!="Local":
                    continue
                m,r=checked_model(root,seed,kind,step,mode=="frozen")
                key=f"{kind}/{mode}/{step}"
                out[key]=CARAdapter(m,key)
    return out

def longitudinal(root,seed,rows):
    out={}
    all_initial=[]
    for kind in KINDS:
        fs={}
        for step in STEPS:
            m,r=checked_model(root,seed,kind,step)
            if step==0:all_initial.append(tensor_digest(m.backbone.state_dict()))
            fs[step]=features(m,rows)
        out[kind]={"geometry":{str(t):[geometry(x) for x in fs[t]] for t in STEPS},
                   "temporal_cka":{f"{a}/{b}":[cka(x,y) for x,y in zip(fs[a],fs[b])] for a,b in combinations(STEPS,2)}}
    if len(set(all_initial))!=1:raise ValueError("Unpaired initial backbones")
    return out

def score(e,adapters,engine,budgets=BUDGETS,nodes=NODES):
    board=e.position.board()
    results={k:run_search(e.position,a,budgets) for k,a in adapters.items()}
    candidates={s["selected_action"] for r in results.values() for s in r["snapshots"]}
    candidates.update(x["action"] for r in results.values() for x in r["snapshots"][-1]["edges"] if x["visits"])
    ref=engine.analyse(board,chess.engine.Limit(nodes=nodes),game=object())["pv"][0].uci()
    candidates.add(ref)
    quality={}
    for a in sorted(candidates):
        move=chess.Move.from_uci(a)
        if move not in board.legal_moves:raise ValueError("Illegal action")
        v=engine.analyse(board,chess.engine.Limit(nodes=nodes),root_moves=[move],game=object())["score"]
        quality[a]=v.pov(board.turn).wdl(model="sf",ply=board.ply()).expectation()
    ceiling=max(quality.values())
    compact={}
    for k,r in results.items():
        initial=quality[r["snapshots"][0]["selected_action"]]
        compact[k]=[]
        for s in r["snapshots"]:
            q=quality[s["selected_action"]]
            errors=[abs((edge["q"]+1)/2-quality[edge["action"]]) for edge in s["edges"] if edge["q"] is not None and edge["action"] in quality]
            compact[k].append({"budget":s["simulations"],"utility":q-initial,"quality":q,"candidate_regret":ceiling-q,
                "reference_regret":quality[ref]-q,"q_mae":mean(errors) if errors else None,
                "reference_agreement":s["selected_action"]==ref,"seconds":s["seconds"],
                "network_requests":s["actual_network_requests"],"effective_branching":s["effective_branching"]})
    return {"sample_id":e.sample_id,"game_id":e.game_id,"reference":ref,"models":compact}

def aggregate(root):
    gs=[json.loads(p.read_text()) for p in root.rglob("geometry.json")]
    ss=[json.loads(p.read_text()) for p in root.rglob("search.json")]
    if len(gs)!=3 or {g["seed"] for g in gs}!=set(SEEDS):raise ValueError("Incomplete geometry")
    if len(ss)!=24 or {(r["seed"],r["shard"]) for r in ss}!={(s,j) for s in SEEDS for j in range(8)}:raise ValueError("Incomplete search")
    if len({r["data_sha256"] for r in gs+ss})!=1:raise ValueError("Dataset mismatch")
    if len({json.dumps(r["engine"],sort_keys=True) for r in ss})!=1:raise ValueError("Engine mismatch")
    by_seed={s:{p["sample_id"]:p for r in ss if r["seed"]==s for p in r["positions"]} for s in SEEDS}
    ids=set(by_seed[SEEDS[0]])
    if len(ids)!=128 or any(set(v)!=ids for v in by_seed.values()) or any(len(r["positions"])!=16 for r in ss):raise ValueError("Missing paired positions")
    expected={f"{k}/{m}/{t}" for k in KINDS for m in ("native","frozen") for t in STEPS if not(t==0 and m=="frozen" and k!="Local")}
    indexed={}
    for s,ps in by_seed.items():
        indexed[s]={}
        for i,p in ps.items():
            if set(p["models"])!=expected:raise ValueError("Missing model")
            indexed[s][i]={k:{x["budget"]:x for x in v} for k,v in p["models"].items()}
            if any(set(v)!=set(BUDGETS) for v in indexed[s][i].values()):raise ValueError("Missing budgets")
    def key(k,m,t):return f"{'Local' if t==0 and m=='frozen' else k}/{m}/{t}"
    summary={}
    for k in sorted(expected):
        summary[k]={}
        for b in BUDGETS:
            rows=[indexed[s][i][k][b] for s in SEEDS for i in ids]
            summary[k][str(b)]={f:mean(x[f] for x in rows if x[f] is not None) if any(x[f] is not None for x in rows) else None for f in rows[0] if f!="budget"}
    contrasts={}
    for k in KINDS:
        for m in ("native","frozen"):
            for a,b in zip(STEPS,STEPS[1:]):
                for budget in (400,800):
                    for f in ("utility","quality","candidate_regret"):
                        contrasts[f"{k}/{m}/{b}-{a}/{budget}/{f}"]=paired_stats({s:{i:(by_seed[s][i]["game_id"],indexed[s][i][key(k,m,b)][budget][f]-indexed[s][i][key(k,m,a)][budget][f]) for i in ids} for s in SEEDS})
    for t in STEPS[1:]:
        for budget in (400,800):
            for f in ("utility","quality","candidate_regret"):
                contrasts[f"CAR-Global/frozen/{t}/{budget}/{f}"]=paired_stats({s:{i:(by_seed[s][i]["game_id"],indexed[s][i][key("CAR","frozen",t)][budget][f]-indexed[s][i][key("Global","frozen",t)][budget][f]) for i in ids} for s in SEEDS})
    geom={k:{pair:[mean(g["models"][k]["temporal_cka"][pair][d] for g in gs) for d in range(5)] for pair in gs[0]["models"][k]["temporal_cka"]} for k in KINDS}
    return {"complete":True,"protocol":"CAR-checkpoint-study-v1","source_run":SOURCE_RUN,"source_commit":SOURCE_COMMIT,"data_sha256":gs[0]["data_sha256"],"seeds":SEEDS,"steps":STEPS,"positions":len(ids),"engine":ss[0]["engine"],"temporal_cka_mean":geom,"geometry_per_seed":gs,"search_summary":summary,"contrasts":contrasts,"limitations":"Exploratory reuse of confirmation split; game-cluster intervals conditional on three fitted seeds; same simulations, not wall time. Shared step-zero frozen control. Gain is relative to each checkpoint's own raw policy; absolute quality and common-candidate regret also reported."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("geometry","search","smoke","aggregate"),required=True)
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
    if a.mode=="aggregate":result=aggregate(a.collected)
    else:
        rows=load_confirmation(a.confirmation)
        meta={"seed":a.seed,"data_sha256":digest(a.confirmation/"test.jsonl"),"source_run":SOURCE_RUN}
        if a.mode=="geometry":
            result={**meta,"models":longitudinal(a.models,a.seed,subset(rows,1024,"semantic-confirmation-v1"))}
        elif a.mode=="smoke":
            test=longitudinal(a.models,a.seed,subset(rows,2,"checkpoint-smoke"))
            assert all(len(v["temporal_cka"])==6 for v in test.values())
            adapters=adapters_for(a.models,a.seed)
            assert len(adapters)==29
            with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as engine:
                engine.configure({"Threads":1,"Hash":32})
                score(subset(rows,1,"checkpoint-smoke")[0],adapters,engine,(0,2),256)
            result={"passed":True}
        else:
            chunk=subset(rows,128,"campaign-search-confirmation-v1")[a.shard*16:(a.shard+1)*16]
            if len(chunk)!=16:raise ValueError("Bad shard")
            adapters=adapters_for(a.models,a.seed)
            result={**meta,"shard":a.shard,"engine":engine_identity(a.engine,NODES),"positions":[]}
            with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as engine:
                engine.configure({"Threads":1,"Hash":32})
                for i,e in enumerate(chunk):
                    result["positions"].append(score(e,adapters,engine))
                    print("checkpoint-search",a.seed,a.shard,i+1,len(chunk),flush=True)
    a.out.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")

if __name__=="__main__":
    main()
