"""Validate pairing; measure search utility with native and common frozen readouts."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
import chess
import chess.engine
import torch
from car_v2.adapters import CARAdapter
from car_v2.contracts import SearchConfig
from car_v2.model import KINDS
from car_v2.search import search
from .data_pipeline import digest,engine_identity
from .data_loader import load_split
from .representation_pilot import DATA_HASHES,CFG,CTX,make,subset

BUDGETS=(0,25,50,100)
NODES=32000

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--engine",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(a.data/"val.jsonl")!=DATA_HASHES["val"]:raise ValueError("Data mismatch")
    reports={}
    adapters={}
    for kind in KINDS:
        folder=a.models/f"representation-{kind}"
        r=json.loads((folder/"report.json").read_text())
        if r["kind"]!=kind or r["data_hashes"]!=DATA_HASHES:raise ValueError("Report mismatch")
        reports[kind]=r
        for mode in ("native","frozen"):
            if mode=="native":
                m=make(kind,r["seed"])
                item=r["checkpoints"][-1]
                path=folder/item["file"]
                expected=item["sha256"]
            else:
                m=make("Local",r["seed"]+10000,CFG.blocks)
                path=folder/"frozen-final.pt"
                expected=r["probes"][-1]["checkpoint_sha256"]
            if digest(path)!=expected:raise ValueError("Checkpoint mismatch")
            m.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"],strict=True)
            m.eval()
            adapters[f"{kind}/{mode}"]=CARAdapter(m,f"{kind}/{mode}")
    def equal(key):
        return len({json.dumps(r[key],sort_keys=True) for r in reports.values()})==1
    assert all(equal(k) for k in ("initial_backbone_sha256","initial_shared_sha256",
        "sample_order_sha256","data_hashes","seed","config","training","code_commit"))
    assert reports["CAR"]["parameters"]==reports["Global"]["parameters"]
    for depth in range(CFG.blocks+1):
        for key in ("initial_readout_sha256","sample_order_sha256"):
            assert len({r["probes"][depth][key] for r in reports.values()})==1
    rows=subset(load_split(a.data,"val"),16,"representation-search-v1")
    out=[]
    identity=engine_identity(a.engine,NODES)
    with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as engine:
        engine.configure({"Threads":1,"Hash":32})
        for e in rows:
            board=e.position.board()
            models={}
            actions=set()
            for k,adapter in adapters.items():
                t=perf_counter()
                result=search(e.position,adapter,CTX,SearchConfig(BUDGETS[-1]),BUDGETS)
                snaps=[asdict(s) for s in result.snapshots]
                models[k]={"seconds":perf_counter()-t,"snapshots":snaps}
                actions.update(s["selected_action"] for s in snaps)
            best=engine.analyse(board,chess.engine.Limit(nodes=NODES),game=object())
            actions.add(best["pv"][0].uci())
            quality={}
            for action in sorted(actions):
                info=engine.analyse(board,chess.engine.Limit(nodes=NODES),
                    root_moves=[chess.Move.from_uci(action)],game=object())
                quality[action]=info["score"].pov(board.turn).wdl(model="sf",ply=board.ply()).expectation()
            best_score=max(quality.values())
            for model in models.values():
                ss=model["snapshots"]
                initial=quality[ss[0]["selected_action"]]
                for s in ss:
                    score=quality[s["selected_action"]]
                    s.update(utility=score-initial,candidate_regret=best_score-score)
            out.append({"sample_id":e.sample_id,"game_id":e.game_id,"quality":quality,"models":models})
            print("search",len(out),"/",len(rows),flush=True)
    summary={}
    for k in adapters:
        summary[k]=[]
        for i,b in enumerate(BUDGETS):
            ss=[r["models"][k]["snapshots"][i] for r in out]
            summary[k].append({"budget":b,"utility":mean(s["utility"] for s in ss),
                "candidate_regret":mean(s["candidate_regret"] for s in ss),
                "improved":sum(s["utility"]>0 for s in ss),
                "worsened":sum(s["utility"]<0 for s in ss)})
    report={"protocol":"CNN-representation-search-v1","paired":True,"reports":reports,"engine":identity,
            "summary":summary,"positions":out,
            "note":"Development-only pilot, one seed, 16 positions, regret relative to common evaluated candidates."}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
