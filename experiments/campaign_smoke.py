"""Integration smoke: same production code, tiny verified pilot; no research claims."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import chess.engine
import torch
from .campaign_analysis import read_model,analyze
from .campaign_learning import run_learning
from .campaign_search import score_position,load_adapters
from .data_loader import load_split
from .data_pipeline import digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--engine",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    reports={}
    for kind in ("Local","Global","CAR","CAR-Stop"):
        folder=a.out/f"study-{kind}-42"
        cmd=[sys.executable,"-m","experiments.representation_study","--smoke","--kind",
             "CAR" if kind=="CAR-Stop" else kind,"--seed","42","--data",str(a.data),"--out",str(folder)]
        if kind=="CAR-Stop":cmd.append("--stop-attention-gradient")
        subprocess.run(cmd,check=True)
        reports[kind]=json.loads((folder/"report.json").read_text())
    for k in ("initial_backbone_sha256","initial_shared_sha256","sample_order_sha256"):
        assert len({r[k] for r in reports.values()})==1,k
    assert reports["CAR"]["parameters"]==reports["Global"]["parameters"]==reports["CAR-Stop"]["parameters"]
    tr,va=load_split(a.data,"train"),load_split(a.data,"val")
    m={k:read_model(a.out/f"study-{k}-42",4)[0] for k in reports}
    analysis=analyze(m,tr[:16],va)
    (a.out/"analysis.json").write_text(json.dumps(analysis,allow_nan=False))
    run_learning({k:v for k,v in m.items() if k!="CAR-Stop"},tr,va,42,
                 a.out/"learning-42",rounds=1,n=4,budget=2,steps=2,probe_steps=2)
    hashes={s:digest(a.data/f"{s}.jsonl") for s in ("train","val")}
    models=load_adapters(a.out,42,a.out,step=4,data_hashes=hashes)
    assert len(models)==26
    with chess.engine.SimpleEngine.popen_uci(str(a.engine)) as engine:
        engine.configure({"Threads":1,"Hash":32})
        result=score_position(va[0],models,engine,(0,2),nodes=256)
    (a.out/"search.json").write_text(json.dumps(result,allow_nan=False))
    print("SMOKE PASSED: paired training, layer probes, gradient intervention, search targets, frozen transfer, search and independent engine scoring",flush=True)

if __name__=="__main__":main()
