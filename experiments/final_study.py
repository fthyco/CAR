"""Raw representation and search capture; all scientific aggregation is offline."""
import argparse
import gzip
from hashlib import sha256
import json
from dataclasses import asdict
from pathlib import Path
from itertools import combinations
from statistics import mean
from time import perf_counter
import chess
import chess.engine
import numpy as np
import torch
import torch.nn.functional as F
from car_v2.adapters import CARAdapter
from car_v2.contracts import Position, SearchConfig, Evaluation, Policy
from car_v2.training import TrainingExample
from car_v2.search import search
from .checkpoint_study import (CFG,CTX,SEEDS,KINDS,SOURCE_RUN,SOURCE_COMMIT,DATA_HASHES,NODES,
    checked_model,load_confirmation,subset,digest,engine_identity,tensor_digest,paired_stats)

NATIVE=(0,100,200,400,800,1000,2000,4000,8000)
FROZEN=(0,1000,4000,8000)
BUDGETS=(0,25,50,100,200,400,800)
CROSS=("CAR","Global")
SHARDS=16
SCHEMA="CAR-final-v1"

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


def stop_attention_gradient(model):
    """Preserve forward function and attention parameter gradients; detach only
    input feature paths into attention, not residual/local/value paths."""
    if model.kind!="CAR":raise ValueError("CAR only")
    def norm_pre(_m,args):return (args[0].detach(),)
    def attn_pre(_m,args):return (args[0],args[1].detach(),args[2].detach())
    model.policy.query_norm.register_forward_pre_hook(norm_pre)
    model.policy.attn.register_forward_pre_hook(attn_pre)
    return model


def write_json(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n")

def load_train(root):
    p=root/"train.jsonl"
    if digest(p)!=DATA_HASHES["train"]:raise ValueError("Training data mismatch")
    rows=tuple(TrainingExample(r["sample_id"],r["game_id"],Position(r["initial_fen"],tuple(r["moves"])),r["target_action"],r["target_value"]) for r in map(json.loads,p.read_text().splitlines()))
    if len(rows)!=50000:raise ValueError("Training row count")
    return subset(rows,2048,"semantic-train-v1")

def model_key(k,m,t):return f"{k}/{m}/{t}"

def model_specs():
    return [(k,m,t) for k in KINDS for m,steps in (("native",NATIVE),("frozen",FROZEN)) for t in steps if not (m=="frozen" and t==0 and k!="Local")]

def arm_specs():
    out=[(model_key(k,m,t),model_key(k,m,t),model_key(k,m,t),BUDGETS) for k,m,t in model_specs()]
    for m,steps in (("native",NATIVE),("frozen",FROZEN[1:])):
        for t in steps:
            for p,v in (CROSS,CROSS[::-1]):
                out.append((f"{p}+{v}/{m}/{t}",model_key(p,m,t),model_key(v,m,t),BUDGETS[:-1]))
    return out

def rows_meta(rows):
    return [{"sample_id":e.sample_id,"game_id":e.game_id,"initial_fen":e.position.initial_fen,"moves":e.position.moves,"actions":e.position.legal_actions(),"target_action":e.target_action,"target_value":e.target_value} for e in rows]

def capture(model,rows,gradient=False):
    adapter=CARAdapter(model,"capture")
    stacks={k:[] for k in ("board","action","attention","logits","value","policy_grad","value_grad","target_logit_grad")}
    offsets=[0]
    for lo in range(0,len(rows),32):
        rr=rows[lo:lo+32]
        with torch.set_grad_enabled(gradient):
            batch,actions=adapter.encode_batch(tuple(e.position for e in rr),CTX)
            x=list(model.backbone.layers(batch.board))
            b=x[-1].flatten(2).transpose(1,2)
            stacks["board"].append(torch.stack([v.flatten(2).transpose(1,2) for v in x],1).detach().numpy())
            if not gradient:continue
            logits,m,_=model.policy(b,batch.source,batch.destination,batch.promotion,batch.padding)
            value=model.value(b.mean(1))
            target=torch.tensor([a.index(e.target_action) for a,e in zip(actions,rr)])
            loss=F.cross_entropy(logits,target,reduction="sum")
            vloss=(value.flatten()-torch.tensor([e.target_value for e in rr])).square().sum()
            chosen=logits.gather(1,target[:,None]).sum()
            for key,obj in (("policy_grad",loss),("value_grad",vloss),("target_logit_grad",chosen)):
                grads=torch.autograd.grad(obj,x,retain_graph=True)
                stacks[key].append(torch.stack([g.flatten(2).transpose(1,2) for g in grads],1).detach().numpy())
            with torch.no_grad():
                check,_,w=model.policy(b.detach(),batch.source,batch.destination,batch.promotion,batch.padding,return_attention=True)
                assert torch.allclose(check[~batch.padding],logits.detach()[~batch.padding],atol=1e-5,rtol=1e-5)
                native_logits,native_value=model(batch)
                assert torch.allclose(native_logits[~batch.padding],logits.detach()[~batch.padding],atol=1e-5,rtol=1e-5)
                assert torch.allclose(native_value,value.detach(),atol=1e-5,rtol=1e-5)
            for i,aa in enumerate(actions):
                n=len(aa);offsets.append(offsets[-1]+n)
                stacks["action"].append(m[i,:n].detach().numpy())
                stacks["logits"].append(logits[i,:n].detach().numpy())
                if w is not None:stacks["attention"].append(w[i,:,:n,:].transpose(0,1).detach().numpy())
            stacks["value"].append(value.detach().numpy().flatten())
    out={k:np.concatenate(v,axis=0) for k,v in stacks.items() if v}
    if gradient:out["offsets"]=np.asarray(offsets,dtype=np.int64)
    if any(not np.isfinite(v).all() for v in out.values()):raise ValueError("Nonfinite capture")
    return out

def extract(root,seed,kind,train,rows,out,small=False):
    out.mkdir(parents=True,exist_ok=True)
    yt=targets(train);yv=targets(rows)
    np.savez_compressed(out/"labels.npz",train_global=yt[0].numpy(),train_local=yt[1].numpy(),eval_global=yv[0].numpy(),eval_local=yv[1].numpy())
    write_json(out/"rows.json",{"schema":SCHEMA,"seed":seed,"kind":kind,"train":rows_meta(train),"eval":rows_meta(rows)})
    for k,m,t in model_specs():
        if k!=kind:continue
        model,r=checked_model(root,seed,k,t,m=="frozen")
        if k=="CAR-Stop" and m=="native":stop_attention_gradient(model)
        vals=capture(model,rows,True)
        if m=="native":vals["train_board"]=capture(model,train,False)["board"]
        # Only identical final-depth frozen backbones may be reused for train features.
        vals["backbone_hash"]=np.asarray(tensor_digest(model.backbone.state_dict()))
        np.savez_compressed(out/f"{m}-{t:04d}.npz",**vals)
        print("capture",seed,k,m,t,flush=True)

class Recorder:
    def __init__(self,p,v):
        self.p,self.v=p,v
        self.identity=f"{p.identity}+{v.identity}"
        self.evaluations=[]
    def evaluate(self,position,context):
        a=self.p.evaluate(position,context)
        b=a if self.p is self.v else self.v.evaluate(position,context)
        r=Evaluation(a.policy,b.value)
        self.evaluations.append({"history":position.moves,"actions":r.policy.actions,"priors":r.policy.priors,"value":r.value})
        return r

def record_arm(e,p,v,budgets):
    r=Recorder(p,v);events=[];times={};start=perf_counter()
    def observe(ev):
        events.append([ev.simulation,ev.path,ev.leaf_value,ev.terminal,ev.evaluator_requests])
        if ev.simulation in budgets:times[ev.simulation]=perf_counter()-start
    result=search(e.position,r,CTX,SearchConfig(budgets[-1]),budgets,observe)
    if len(r.evaluations)!=result.evaluator_requests or len(events)!=budgets[-1]:raise ValueError("Incomplete trace")
    if any(sum(edge.visits for edge in s.edges)!=s.simulations for s in result.snapshots):raise ValueError("Visit accounting")
    return {"snapshots":[asdict(s) for s in result.snapshots],"evaluations":r.evaluations,"events":events,
            "elapsed":times,"seconds_total":perf_counter()-start,"forwards_per_request":1 if p is v else 2}

def reference(e,engine,nodes):
    b=e.position.board()
    ref=engine.analyse(b,chess.engine.Limit(nodes=nodes),game=object())["pv"][0].uci()
    quality={}
    for a in e.position.legal_actions():
        info=engine.analyse(b,chess.engine.Limit(nodes=nodes),root_moves=[chess.Move.from_uci(a)],game=object())
        quality[a]=info["score"].pov(b.turn).wdl(model="sf",ply=b.ply()).expectation()
    return {"reference":ref,"quality":quality}

def trace_filename(sample_id):
    # Sample IDs are full Lichess URLs plus ply, not filesystem names.
    return sha256(sample_id.encode('utf-8')).hexdigest()+'.jsonl.gz'

def search_capture(root,seed,rows,engine,out,small=False):
    out.mkdir(parents=True,exist_ok=True)
    specs=arm_specs()
    providers={}
    for k,m,t in model_specs():
        key=model_key(k,m,t)
        if not any(key in x[1:3] for x in specs):continue
        model,_=checked_model(root,seed,k,t,m=="frozen")
        providers[key]=CARAdapter(model,key)
    for e in rows:
        # Stream one arm at a time: no all-tree in-memory archive.
        path=out/trace_filename(e.sample_id)
        if path.exists():raise ValueError("Duplicate trace filename")
        with gzip.open(path,"wt",compresslevel=4) as f:
            def emit(obj):f.write(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n")
            emit({"type":"root","schema":SCHEMA,"seed":seed,"source_run":SOURCE_RUN,"source_commit":SOURCE_COMMIT,
                  "position":rows_meta((e,))[0],**reference(e,engine,256 if small else NODES)})
            for name,p,v,budgets in specs:
                trace=record_arm(e,providers[p],providers[v],(0,2) if small else budgets)
                emit({"type":"arm","name":name,"policy":p,"value":v,**trace})
        print("search",seed,e.sample_id,len(specs),flush=True)
    return len(specs)

def entropy(p):
    p=np.asarray(p,dtype=np.float64);p=p[p>0]
    return float(-(p*np.log(p)).sum())

def analyze_trace(root,arm):
    quality=root["quality"];ref=root["reference"];best=max(quality.values())
    snaps=arm["snapshots"];initial=quality[snaps[0]["selected_action"]]
    first={}
    for sim,path,_,_,_ in arm["events"]:
        if path:first.setdefault(path[0],sim)
    rows={}
    for s in snaps:
        b=s["simulations"];q=quality[s["selected_action"]]
        p=np.asarray([e["prior"] for e in s["edges"]]);v=np.asarray([e["visits"] for e in s["edges"]])/b if b else p
        errors=[abs((e["q"]+1)/2-quality[e["action"]]) for e in s["edges"] if e["q"] is not None]
        rows[str(b)]={"quality":q,"utility":q-initial,"candidate_regret":best-q,"reference_regret":quality[ref]-q,
          "q_mae":mean(errors) if errors else None,"reference_agreement":s["selected_action"]==ref,
          "branching":float(np.exp(entropy(v))),"visit_entropy":entropy(v),"prior_visit_js":entropy((p+v)/2)-.5*(entropy(p)+entropy(v)),
          "max_depth":s["max_depth"],"first_reference_visit":first.get(ref) if first.get(ref,10**9)<=b else None,
          "requests":s["evaluator_requests"],"forwards":s["evaluator_requests"]*arm["forwards_per_request"],
          "seconds":arm["elapsed"].get(str(b),0.)}
    return rows

def analyze_rep(repdir,search_ids):
    out={};sample_features={};boards={};hashes={}
    for folder in sorted(p for p in repdir.iterdir() if p.is_dir()):
        meta=json.loads((folder/"rows.json").read_text());k=meta["kind"]
        ids=[x["sample_id"] for x in meta["eval"]]
        with np.load(folder/"labels.npz") as z:yt=(torch.from_numpy(z["train_global"]),torch.from_numpy(z["train_local"]));yv=(torch.from_numpy(z["eval_global"]),torch.from_numpy(z["eval_local"]))
        for path in sorted(folder.glob("*.npz")):
            if path.name=="labels.npz":continue
            mode,st=path.stem.split("-");t=int(st);key=model_key(k,mode,t)
            with np.load(path) as z:
                b=torch.from_numpy(z["board"]);pg=z["policy_grad"];vg=z["value_grad"];jg=z["target_logit_grad"]
                hashes[key]=str(z["backbone_hash"])
                if mode=="native":
                    train=torch.from_numpy(z["train_board"])
                    # Store only compact centered Gram sufficient statistics later? retain eval tensors for CKA.
                    boards[key]=b
                    g=[{**geometry(b[:,d]),"semantic":semantic(train[:,d],b[:,d],yt,yv)} for d in range(5)]
                else:g=[geometry(b[:,d]) for d in range(5)]
                pf=pg.reshape(len(ids),5,-1);vf=vg.reshape(len(ids),5,-1);jf=jg.reshape(len(ids),5,-1)
                pn=np.linalg.norm(pf,axis=-1);vn=np.linalg.norm(vf,axis=-1)
                cos=(pf*vf).sum(-1)/np.maximum(pn*vn,1e-20)
                out[key]={"layers":g,"gradient":{"policy_norm":pn.mean(0).tolist(),"value_norm":vn.mean(0).tolist(),"cosine":cos.mean(0).tolist(),"target_logit_sensitivity":np.linalg.norm(jf,axis=-1).mean(0).tolist()}}
                sample_features[key]={}
                off=z["offsets"];lg=z["logits"];val=z["value"];act=z["action"];att=z["attention"] if "attention" in z else None
                for i,sid in enumerate(ids):
                    if sid not in search_ids:continue
                    a,c=off[i:i+2];q=lg[a:c].astype(np.float64);p=np.exp(q-q.max());p/=p.sum()
                    j=meta["eval"][i]["actions"].index(meta["eval"][i]["target_action"])
                    ar=act[a:c];rank=geometry(b[i:i+1,-1])["effective_rank"]
                    sample_features[key][sid]={"rank":rank,"policy_entropy":entropy(p),"nll":float(-np.log(max(p[j],1e-300))),
                       "value_error":float((val[i]-meta["eval"][i]["target_value"])**2),"policy_grad":float(pn[i,-1]),"value_grad":float(vn[i,-1]),
                       "grad_cosine":float(cos[i,-1]),"action_dispersion":float(ar.var(0).sum())}
                    if att is not None:sample_features[key][sid]["attention_entropy"]=float(np.mean([entropy(row) for row in att[a:c].reshape(-1,64)]))
    expected={model_key(k,m,t) for k,m,t in model_specs()}
    if set(out)!=expected:raise ValueError("Missing representation archives")
    for k,m,t in model_specs():
        if m=="frozen" and hashes[model_key(k,m,t)]!=hashes[model_key(k,"native",t)]:raise ValueError("Frozen backbone mismatch")
    cka_out={}
    for k in KINDS:
        for a,b in combinations(NATIVE,2):
            x,y=boards[model_key(k,"native",a)],boards[model_key(k,"native",b)]
            cka_out[f"{k}/{a}-{b}"]=[cka(x[:,d],y[:,d]) for d in range(5)]
    for t in NATIVE:
        for a,b in combinations(KINDS,2):
            x,y=boards[model_key(a,"native",t)],boards[model_key(b,"native",t)]
            cka_out[f"{a}-{b}/{t}"]=[cka(x[:,d],y[:,d]) for d in range(5)]
    return out,cka_out,sample_features

def analyze_seed(repdir,searchdir,seed):
    positions={}
    expected={x[0]:x[3] for x in arm_specs()}
    for path in sorted(searchdir.rglob("*.jsonl.gz")):
        with gzip.open(path,"rt") as f:
            root=json.loads(next(f));sid=root["position"]["sample_id"]
            if root["seed"]!=seed or root["source_run"]!=SOURCE_RUN or root["source_commit"]!=SOURCE_COMMIT or sid in positions or path.name!=trace_filename(sid):raise ValueError("Search identity")
            arms={}
            for line in f:
                a=json.loads(line)
                if a["name"] in arms:raise ValueError("Duplicate arm")
                arms[a["name"]]=analyze_trace(root,a)
                if set(map(int,arms[a["name"]]))!=set(expected[a["name"]]):raise ValueError("Budget mismatch")
            if set(arms)!=set(expected):raise ValueError("Missing search arms")
            positions[sid]={"game_id":root["position"]["game_id"],"arms":arms}
    if len(positions)!=128:raise ValueError("Missing positions")
    geometry,cka_rows,features=analyze_rep(repdir,set(positions))
    return {"schema":SCHEMA,"seed":seed,"positions":positions,"representation":geometry,"cka":cka_rows,"sample_features":features}

def aggregate(root):
    reports=[json.loads(p.read_text()) for p in root.rglob("seed-analysis.json")]
    if len(reports)!=3 or {r["seed"] for r in reports}!=set(SEEDS):raise ValueError("Missing seeds")
    by={r["seed"]:r for r in reports};ids=sorted(reports[0]["positions"])
    if len(ids)!=128 or any(set(r["positions"])!=set(ids) for r in reports):raise ValueError("Unpaired positions")
    def rows(k,b,field):
        return {s:{i:(by[s]["positions"][i]["game_id"],by[s]["positions"][i]["arms"][k][str(b)][field]) for i in ids} for s in SEEDS}
    def contrast(terms,b,f):
        vals=[(w,rows(k,b,f)) for w,k in terms]
        return paired_stats({s:{i:(vals[0][1][s][i][0],sum(w*r[s][i][1] for w,r in vals)) for i in ids} for s in SEEDS})
    summary={};effects={}
    for k,_,_,budgets in arm_specs():
        summary[k]={}
        for b in budgets:
            rr=[by[s]["positions"][i]["arms"][k][str(b)] for s in SEEDS for i in ids]
            summary[k][str(b)]={f:mean(x[f] for x in rr if x[f] is not None) if any(x[f] is not None for x in rr) else None for f in rr[0]}
    for m,steps in (("native",NATIVE),("frozen",FROZEN)):
        for k in KINDS:
            for a,b in zip(steps,steps[1:]):
                aa=model_key("Local" if m=="frozen" and a==0 else k,m,a);bb=model_key(k,m,b)
                for budget in (400,800):
                    for f in ("quality","utility","candidate_regret"):
                        effects[f"temporal/{k}/{m}/{b}-{a}/{budget}/{f}"]=contrast([(1,bb),(-1,aa)],budget,f)
        for t in steps:
            if m=="frozen" and t==0:continue
            cc=model_key("CAR",m,t);gg=model_key("Global",m,t);cg=f"CAR+Global/{m}/{t}";gc=f"Global+CAR/{m}/{t}"
            for b in (0,200,400):
                for f in ("quality","utility","candidate_regret","reference_regret"):
                    for name,ww in (("policy",(.5,.5,-.5,-.5)),("value",(.5,-.5,.5,-.5)),("interaction",(1,-1,-1,1)),("diagonal",(1,0,0,-1))):
                        effects[f"factorial/{m}/{t}/{b}/{f}/{name}"]=contrast(list(zip(ww,(cc,cg,gc,gg))),b,f)
    # Within each fixed seed/model/time cell, partial correlation controls raw-policy NLL and value error.
    links={}
    for k,_,_,budgets in arm_specs():
        if "+" in k:continue
        per_seed={}
        for s in SEEDS:
            d=by[s]["sample_features"][k];p=by[s]["positions"]
            controls=np.array([[1,d[i]["nll"],d[i]["value_error"]] for i in ids])
            def resid(x):return x-controls@np.linalg.lstsq(controls,x,rcond=None)[0]
            def corr(a,b):
                a=resid(a);b=resid(b);den=np.linalg.norm(a)*np.linalg.norm(b)
                return float(a@b/den) if den>1e-12 else None
            per_seed[s]={}
            for f in d[ids[0]]:
                if f in ("nll","value_error"):continue
                x=np.array([d[i][f] for i in ids])
                per_seed[s][f]={y:corr(x,np.array([p[i]["arms"][k]["400"][y] for i in ids])) for y in ("quality","utility","candidate_regret")}
        links[k]=per_seed
    return {"complete":True,"protocol":SCHEMA,"source_run":SOURCE_RUN,"source_commit":SOURCE_COMMIT,"seeds":SEEDS,"native_steps":NATIVE,"frozen_steps":FROZEN,"positions":128,
       "search_summary":summary,"contrasts":effects,"representation_by_seed":{s:by[s]["representation"] for s in SEEDS},
       "cka_by_seed":{s:by[s]["cka"] for s in SEEDS},"representation_search_partial_correlations":links,
       "limitations":"Exploratory reused confirmation set. Game-cluster intervals conditional on three fitted seeds. Crossed providers require two forwards; 400 maximum for crosses, 800 diagonal. Partial correlations descriptive, not causal. Jacobian slices are target-logit and loss gradients, not full Jacobian. Leaf outputs and simulation paths retained, not latent activations at every expanded node."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("extract","search","smoke","analyze","aggregate"),required=True)
    for x in ("models","confirmation","development","engine","out","repdir","searchdir","collected"):p.add_argument("--"+x,type=Path)
    p.add_argument("--seed",type=int,choices=SEEDS);p.add_argument("--kind",choices=KINDS);p.add_argument("--shard",type=int,choices=range(SHARDS))
    a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    if a.mode=="aggregate":write_json(a.out,aggregate(a.collected));return
    if a.mode=="analyze":write_json(a.out,analyze_seed(a.repdir,a.searchdir,a.seed));return
    rows=load_confirmation(a.confirmation)
    if a.mode in ("extract","smoke"):
        train=load_train(a.development)
        if a.mode=="extract":extract(a.models,a.seed,a.kind,train,representation_rows(rows),a.out);return
        # Real saved-checkpoint test; compare trace and extracted outputs.
        evalrows=representation_rows(rows)[:2]
        for k in KINDS:
            extract(a.models,a.seed,k,train[:2],evalrows,a.out/"rep"/k,True)
        g,ck,features=analyze_rep(a.out/"rep",{e.sample_id for e in evalrows})
        assert len(g)==49 and len(ck)==198 and len(features)==49
        with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as eng:
            eng.configure({"Threads":1,"Hash":32})
            n=search_capture(a.models,a.seed,evalrows[:1],eng,a.out/"search",True)
        path=next((a.out/"search").glob("*.gz"))
        with gzip.open(path,"rt") as f:
            root=json.loads(next(f));arms=[json.loads(l) for l in f]
        assert len(arms)==n==73 and all(len(x["events"])==2 for x in arms)
        assert path.name==trace_filename(root["position"]["sample_id"])
        assert all(analyze_trace(root,x)["0"]["utility"]==0 for x in arms)
        return
    chunk=subset(rows,128,"campaign-search-confirmation-v1")[a.shard*8:(a.shard+1)*8]
    if len(chunk)!=8:raise ValueError("Shard size")
    with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as eng:
        eng.configure({"Threads":1,"Hash":32})
        search_capture(a.models,a.seed,chunk,eng,a.out)

def representation_rows(rows):
    # Include every search position, then fill to 1024 by fixed independent hash.
    search_rows=subset(rows,128,"campaign-search-confirmation-v1")
    seen={e.sample_id for e in search_rows}
    return search_rows+subset([e for e in rows if e.sample_id not in seen],896,"semantic-confirmation-v1")

if __name__=="__main__":main()
