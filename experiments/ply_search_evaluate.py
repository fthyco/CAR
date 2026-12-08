"""Paired downstream search pilot with independent forced-root engine scores."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
import chess
import chess.engine
import torch
from car_v2.contracts import EvaluationContext,SearchConfig
from car_v2.search import search
from .data_loader import load_split
from .data_pipeline import digest,engine_identity
from .ply_search import make_adapter,KINDS
from .t1 import DATA_HASHES,subset

BUDGETS=(0,25,50,100,200)
NODES=32000

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(a.data/"val.jsonl")!=DATA_HASHES["val"]:raise ValueError("Wrong data")
    rows=subset(load_split(a.data,"val"),32,"PlySearch-fixed-probe-v1")
    reports={}
    adapters={}
    for kind in KINDS:
        folder=a.models/f"ply-search-{kind}"
        r=json.loads((folder/"report.json").read_text())
        if r["kind"]!=kind or r["data_hashes"]!=DATA_HASHES:raise ValueError("Report identity mismatch")
        ck=next(c for c in r["checkpoints"] if c["step"]==1000)
        path=folder/ck["file"]
        if digest(path)!=ck["sha256"]:raise ValueError("Checkpoint mismatch")
        adapter=make_adapter(kind,42,r["model_config"])
        adapter.model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"],strict=True)
        adapter.model.eval()
        reports[kind]=r
        adapters[kind]=adapter
    for k in ("initial_shared_sha256","sample_order_sha256","model_config","training","context","code_commit","source_revision"):
        if reports[KINDS[0]][k]!=reports[KINDS[1]][k]:raise ValueError("Unpaired "+k)
    ctx=EvaluationContext()
    identity=engine_identity(a.engine,NODES)
    results=[]
    with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as engine:
        engine.configure({"Threads":1,"Hash":32})
        for e in rows:
            board=e.position.board()
            outputs={}
            candidates=set()
            for kind,adapter in adapters.items():
                t=perf_counter()
                r=search(e.position,adapter,ctx,SearchConfig(BUDGETS[-1]),BUDGETS)
                outputs[kind]={"seconds":perf_counter()-t,
                    "snapshots":[asdict(s) for s in r.snapshots]}
                candidates.update(s.selected_action for s in r.snapshots)
            # Deep PV enters the common candidate set. Evaluate every candidate
            # with the same forced-root protocol, not different score sources.
            best=engine.analyse(board,chess.engine.Limit(nodes=NODES),game=object())
            if not best.get("pv"):raise ValueError("Missing reference PV")
            candidates.add(best["pv"][0].uci())
            values={}
            for action in sorted(candidates):
                move=chess.Move.from_uci(action)
                if move not in board.legal_moves:raise ValueError("Illegal selected move")
                info=engine.analyse(board,chess.engine.Limit(nodes=NODES),root_moves=[move],game=object())
                if "score" not in info:raise ValueError("Missing reference score")
                values[action]=info["score"].pov(board.turn).wdl(model="sf",ply=board.ply()).expectation()
            ceiling=max(values.values())
            for kind in KINDS:
                ss=outputs[kind]["snapshots"]
                initial=values[ss[0]["selected_action"]]
                for s in ss:
                    quality=values[s["selected_action"]]
                    s["candidate_set_regret"]=ceiling-quality
                    s["utility"]=quality-initial
            results.append({"sample_id":e.sample_id,"game_id":e.game_id,"candidate_values":values,"models":outputs})
            print("search",len(results),"/",len(rows),flush=True)
    summary={}
    for kind in KINDS:
        summary[kind]=[]
        for i,b in enumerate(BUDGETS):
            ss=[r["models"][kind]["snapshots"][i] for r in results]
            summary[kind].append({"budget":b,"mean_utility":mean(s["utility"] for s in ss),
                                  "mean_candidate_set_regret":mean(s["candidate_set_regret"] for s in ss),
                                  "improved":sum(s["utility"]>0 for s in ss),
                                  "worsened":sum(s["utility"]<0 for s in ss)})
    paired=[{"budget":b,"ply_minus_base_utility":mean(
        r["models"]["PlyAttention"]["snapshots"][i]["utility"]-r["models"]["Chessformer"]["snapshots"][i]["utility"]
        for r in results)} for i,b in enumerate(BUDGETS)]
    report={"protocol":"PlySearch-development-search-v1","rows":len(results),"engine":identity,
            "data_sha256":DATA_HASHES["val"],"training_reports":reports,"summary":summary,
            "paired":paired,"positions":results,
            "note":"Exploratory development probe, one seed. Regret relative to evaluated candidate set, not all legal moves. No claim of equal compute."}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"summary":summary,"paired":paired},indent=2),flush=True)

if __name__=="__main__":
    main()
