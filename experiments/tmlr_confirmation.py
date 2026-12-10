"""Independent confirmation of the two CAR paper claims."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import chess
import chess.engine
import numpy as np
import torch
from car_v2.adapters import CARAdapter
from car_v2.contracts import SearchConfig
from car_v2.search import search
from .representation_pilot import DATA_HASHES, CFG, CTX, tensor_digest
from .data_pipeline import (SOURCE, REVISION, RAW_PATH, RAW_SHA, RELEASE_SHA, verified,
    download_release, recover_groups, select, init_engine, annotate, engine_identity,
    digest, canonical, write_atomic)
from .confirmation_data import new_groups, load_confirmation
from .campaign_analysis import read_model
from .checkpoint_study import checked_model, SOURCE_COMMIT
from .final_study import reference
OLD=(42,123,456)
NEW=(789,1000)
SEEDS=OLD+NEW
ARMS=(("Global",4000),("Global",8000),("CAR",8000))
N=1024
SHARDS=16
BUDGET=400
NODES=32000
ENDPOINTS=("nll_gap","mse_gap","matched_utility_gap","raw_delta","search_delta","utility_delta")
MARGINS={"nll_gap":.02,"mse_gap":.01}
BOOT=20000

def check(ok,msg):
    if not ok: raise ValueError(msg)

def write(path,obj):
    write_atomic(path,canonical(obj)+"\n")

def prepare(data,historical,out,engine):
    from huggingface_hub import hf_hub_download
    for s,h in DATA_HASHES.items(): check(digest(data/f"{s}.jsonl")==h,"Development checksum")
    check(len(load_confirmation(historical))==2048,"Historical cohort")
    raw=verified(hf_hub_download(SOURCE,RAW_PATH,repo_type="dataset",revision=REVISION),RAW_SHA)
    out.mkdir(parents=True,exist_ok=False)
    archive=download_release(out/"source.zip")
    old=set().union(*recover_groups(archive).values())
    excluded,keys=set(),set()
    for path in (data/"train.jsonl",data/"val.jsonl",historical/"test.jsonl"):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            excluded.add(r["game_id"]);keys.add(r["position_key"]);old.add(r["raw_game_index"])
    with raw.open(encoding="utf-8") as f:
        for i,line in enumerate(x for x in f if x.strip()):
            if i in old: excluded.add(str(json.loads(line)["game-id"]))
    groups=new_groups(raw,old,excluded,limit=4096)
    check(bool(groups) and not groups&old,"Fresh groups")
    rows=select(raw,{"test":groups},"test",N,20261210,keys)
    check(len(rows)==N and len({r["position_key"] for r in rows})==N,"Sample count")
    check(all(r["game_id"] not in excluded and r["position_key"] not in keys and r["raw_game_index"] not in old for r in rows),"Historical overlap")
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn"),
            initializer=init_engine,initargs=(str(engine),NODES)) as pool:
        labeled=list(pool.map(annotate,rows,chunksize=8))
    p=out/"test.jsonl"
    write_atomic(p,"".join(canonical(r)+"\n" for r in labeled))
    write(out/"manifest.json",{"purpose":"independent-game-groups","rows":N,
        "games":len({r["game_id"] for r in rows}),"sha256":digest(p),"source":SOURCE,
        "revision":REVISION,"raw_sha256":RAW_SHA,"historical_release_sha256":RELEASE_SHA,
        "historical_confirmation_sha256":digest(historical/"test.jsonl"),"development_hashes":DATA_HASHES,
        "excluded_games":len(excluded),"excluded_positions":len(keys),"selection_seed":20261210,
        "engine":engine_identity(engine,NODES),"commit":os.getenv("GITHUB_SHA")})
    archive.unlink()

def load_models(root,seed):
    reports={}; adapters={}
    for k,t in ARMS:
        if seed in OLD: m,r=checked_model(root,seed,k,t,True)
        else:
            m,r=read_model(root/f"study-{k}-{seed}",t,True)
            check(r["kind"]==k and r["seed"]==seed and r["profile"]=="full"
                  and r["data_hashes"]==DATA_HASHES and r["code_commit"]==os.getenv("GITHUB_SHA"),"New checkpoint provenance")
        check(r["training"]["steps"]==8000,"Training budget")
        q=next(x for x in r["probes"] if x["step"]==t and x["depth"]==CFG.blocks)
        check(tensor_digest(m.backbone.state_dict())==q["backbone_sha256"],"Frozen backbone hash")
        reports[k,t]=(r,q)
        adapters[f"{k}/{t}"]=CARAdapter(m,f"{k}/{t}")
    g,c=reports["Global",8000],reports["CAR",8000]
    for f in ("initial_backbone_sha256","initial_shared_sha256","sample_order_sha256","config","training","parameters"):
        check(g[0][f]==c[0][f],"Unpaired "+f)
    for _,q in reports.values():
        for f in ("initial_readout_sha256","sample_order_sha256"): check(q[f]==g[1][f],"Unpaired probe "+f)
    provenance={f"{k}/{t}":{"code_commit":r["code_commit"],"sha256":q["checkpoint_sha256"],
                 "backbone_sha256":q["backbone_sha256"]} for (k,t),(r,q) in reports.items()}
    return adapters,provenance

def chunk(data,shard):
    rows=load_confirmation(data)
    check(len(rows)==N and 0<=shard<SHARDS,"Shard identity")
    w=N//SHARDS
    return rows[shard*w:(shard+1)*w]

def references(data,shard,engine,out):
    rows=[]
    with chess.engine.SimpleEngine.popen_uci(str(engine)) as e:
        e.configure({"Threads":1,"Hash":32})
        for x in chunk(data,shard):
            r=reference(x,e,NODES)
            check(set(r["quality"])==set(x.position.legal_actions()),"Full legal reference")
            rows.append({"id":x.sample_id,"game":x.game_id,**r})
    write(out,{"shard":shard,"data_sha256":digest(data/"test.jsonl"),
        "engine":engine_identity(engine,NODES),"positions":rows})

def score(x,adapter,quality,budget):
    ev=adapter.evaluate(x.position,CTX)
    p=dict(zip(ev.policy.actions,ev.policy.priors))
    check(x.target_action in p and p[x.target_action]>0,"Target probability")
    s=search(x.position,adapter,CTX,SearchConfig(budget),(0,budget))
    check(s.simulations_completed==budget and len(s.snapshots)==2,"Incomplete search")
    a,b=[z.selected_action for z in s.snapshots]
    raw,post=quality[a],quality[b]
    return {"nll":float(-np.log(p[x.target_action])),"mse":(ev.value-x.target_value)**2,
            "raw":raw,"post":post,"utility":post-raw,"regret":max(quality.values())-post,
            "raw_action":a,"search_action":b,"requests":s.evaluator_requests}

def evaluate(data,root,ref,seed,shard,out):
    adapters,provenance=load_models(root,seed)
    refs=json.loads(ref.read_text())
    dh=digest(data/"test.jsonl")
    check(refs["shard"]==shard and refs["data_sha256"]==dh,"Reference identity")
    rows=chunk(data,shard)
    check([r["id"] for r in refs["positions"]]==[r.sample_id for r in rows],"Reference order")
    outrows=[]
    for x,r in zip(rows,refs["positions"]):
        check(r["game"]==x.game_id,"Game mismatch")
        outrows.append({"id":x.sample_id,"game":x.game_id,
            "arms":{k:score(x,a,r["quality"],BUDGET) for k,a in adapters.items()}})
        print("search",seed,shard,len(outrows),flush=True)
    write(out,{"seed":seed,"shard":shard,"data_sha256":dh,"reference_sha256":digest(ref),
        "provenance":provenance,"positions":outrows})

def differences(r):
    a=r["arms"]["Global/4000"];g=r["arms"]["Global/8000"];c=r["arms"]["CAR/8000"]
    return {"nll_gap":c["nll"]-g["nll"],"mse_gap":c["mse"]-g["mse"],
        "matched_utility_gap":c["utility"]-g["utility"],"utility_gap":c["utility"]-g["utility"],
        "raw_delta":g["raw"]-a["raw"],"search_delta":g["post"]-a["post"],
        "utility_delta":g["utility"]-a["utility"],"regret_gap":c["regret"]-g["regret"],
        "post_gap":c["post"]-g["post"],"matched":abs(c["raw"]-g["raw"])<=.05+1e-12}

def stats(x,games,primary):
    # x: seed x aligned position matrix. Resample complete game clusters.
    check(x.shape[1]==len(games) and np.isfinite(x).all(),"Nonfinite or misaligned data")
    if not len(games): return {"positions":0,"games":0,"status":"inconclusive-empty"}
    groups=defaultdict(list)
    for i,g in enumerate(games): groups[g].append(i)
    idx=list(groups.values())
    counts=np.array([len(i) for i in idx])
    sums=np.array([x[:,i].mean(axis=0).sum() for i in idx])
    rng=np.random.default_rng(20261210)
    draws=[]
    for _ in range(BOOT//200):
        j=rng.integers(0,len(idx),size=(200,len(idx)))
        draws.extend((sums[j].sum(1)/counts[j].sum(1)).tolist())
    q=.05/(2*len(ENDPOINTS)) if primary else .025
    lo,hi=np.quantile(draws,[q,1-q])
    means=x.mean(1)
    return {"mean":float(means.mean()),"interval":[float(lo),float(hi)],
        "confidence":1-2*q,"positions":len(games),"games":len(idx),
        "seed_means":dict(zip(map(str,SEEDS),means.tolist())),
        "new_seed_mean":float(means[-2:].mean()),"old_seed_mean":float(means[:3].mean()),
        "conditional_on_fitted_seeds":True}

def aggregate(data,collected,out):
    rows=load_confirmation(data)
    dh=digest(data/"test.jsonl")
    reports=[json.loads(p.read_text()) for p in collected.rglob("outcomes.json")]
    check(len(reports)==len(SEEDS)*SHARDS and {(r["seed"],r["shard"]) for r in reports}==
        {(s,j) for s in SEEDS for j in range(SHARDS)},"Missing/duplicate shard")
    expected=[r.sample_id for r in rows]; games=[r.game_id for r in rows]
    matrices={}; provenance={}
    for s in SEEDS:
        rr=sorted((r for r in reports if r["seed"]==s),key=lambda r:r["shard"])
        check(all(r["data_sha256"]==dh for r in rr),"Data mismatch")
        check(len({canonical(r["provenance"]) for r in rr})==1,"Checkpoint mismatch across shards")
        provenance[str(s)]=rr[0]["provenance"]
        for j,r in enumerate(rr):
            check(len(r["positions"])==N//SHARDS,"Shard size")
            check(len({z["reference_sha256"] for z in reports if z["shard"]==j})==1,"Reference differs across seeds")
        p=[x for r in rr for x in r["positions"]]
        check([x["id"] for x in p]==expected and [x["game"] for x in p]==games,"Position/game order")
        matrices[s]=[differences(x) for x in p]
    def mat(k): return np.array([[r[k] for r in matrices[s]] for s in SEEDS])
    matched=mat("matched").all(0)
    result={}
    for k in (*ENDPOINTS,"utility_gap","regret_gap","post_gap","matched_regret_gap","matched_post_gap"):
        use=matched if k.startswith("matched_") else np.ones(N,dtype=bool)
        source=k.removeprefix("matched_") if k not in ENDPOINTS else k
        result[k]=stats(mat(source)[:,use],np.array(games)[use],k in ENDPOINTS)
        if k not in ENDPOINTS:continue
        r=result[k]
        if "interval" not in r:r["passes"]=False;continue
        lo,hi=r["interval"]
        if k in MARGINS:r["passes"]=bool(lo>-MARGINS[k] and hi<MARGINS[k])
        elif k in ("matched_utility_gap","raw_delta"):r["passes"]=bool(hi<0)
        else:r["passes"]=bool(lo>0)
    write(out,{"protocol":"CAR-independent-confirmation-v1","complete":True,"commit":os.getenv("GITHUB_SHA"),
        "seeds":SEEDS,"new_seeds":NEW,"data_sha256":dh,"positions":N,"games":len(set(games)),
        "matched_positions":int(matched.sum()),"matched_games":len(set(np.array(games)[matched])),
        "provenance":provenance,"margins":MARGINS,"contrasts":result,
        "predictive_search_gap_confirmed":all(result[k]["passes"] for k in ENDPOINTS[:3]),
        "longitudinal_divergence_confirmed":all(result[k]["passes"] for k in ENDPOINTS[3:])})

def smoke(root,historical,engine):
    a,_=load_models(root,42)
    x=load_confirmation(historical)[0]
    with chess.engine.SimpleEngine.popen_uci(str(engine)) as e:
        e.configure({"Threads":1,"Hash":32})
        r=reference(x,e,256)
    for m in a.values(): print(score(x,m,r["quality"],2))
    games=["a","b","b"];z=stats(np.zeros((5,3)),games,True)
    check(z["interval"]==[0.,0.] and z["games"]==2,"Bootstrap smoke")
    print("confirmation smoke passed")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("prepare","reference","evaluate","aggregate","smoke"))
    for k in ("data","historical","out","engine","models","ref","collected"):p.add_argument("--"+k,type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS);p.add_argument("--shard",type=int,choices=range(SHARDS))
    a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.mode=="prepare":prepare(a.data,a.historical,a.out,a.engine)
    elif a.mode=="reference":references(a.data,a.shard,a.engine,a.out)
    elif a.mode=="evaluate":evaluate(a.data,a.models,a.ref,a.seed,a.shard,a.out)
    elif a.mode=="aggregate":aggregate(a.data,a.collected,a.out)
    else:smoke(a.models,a.historical,a.engine)
if __name__=="__main__":main()
