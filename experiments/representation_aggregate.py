"""Check pairing and report seed-level contrasts; no confirmatory inference."""
import argparse
import json
from pathlib import Path
from statistics import mean,stdev
from car_v2.model import KINDS
from .representation_study import SEEDS,PROBE_STEPS,CFG
from .representation_pilot import DATA_HASHES
ALL_KINDS=(*KINDS,"CAR-Stop")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(f.read_text()) for f in a.root.rglob("report.json")]
    index={(r["seed"],r["kind"]):r for r in rows}
    assert len(rows)==len(index)==len(SEEDS)*len(ALL_KINDS)
    assert set(index)=={(s,k) for s in SEEDS for k in ALL_KINDS}
    for s in SEEDS:
        trio=[index[s,k] for k in ALL_KINDS]
        for field in ("initial_backbone_sha256","initial_shared_sha256","sample_order_sha256",
                      "data_hashes","training","config","code_commit"):
            assert len({json.dumps(r[field],sort_keys=True) for r in trio})==1,field
        assert index[s,"Global"]["parameters"]==index[s,"CAR"]["parameters"]==index[s,"CAR-Stop"]["parameters"]
        assert all(r["data_hashes"]==DATA_HASHES and r["training"]["steps"]==8000 and r.get("profile")=="full" for r in trio)
        for r in trio:
            expected={(t,d) for t in PROBE_STEPS for d in range(CFG.blocks+1)}
            if r["kind"]=="Local":expected|={(0,d) for d in range(CFG.blocks+1)}
            assert {(q["step"],q["depth"]) for q in r["probes"]}==expected
        for t in PROBE_STEPS:
            for d in range(CFG.blocks+1):
                probes=[next(q for q in r["probes"] if q["step"]==t and q["depth"]==d) for r in trio]
                for field in ("initial_readout_sha256","sample_order_sha256"):
                    assert len({q[field] for q in probes})==1
                untrained=next(q for q in trio[0]["probes"] if q["step"]==0 and q["depth"]==d)
                assert untrained["backbone_sha256"]==trio[0]["initial_backbone_sha256"]
                assert all(q["initial_readout_sha256"]==untrained["initial_readout_sha256"] and
                           q["sample_order_sha256"]==untrained["sample_order_sha256"] for q in probes)
    def frozen(s,k,t,d):
        return next(q["full_validation"] for q in index[s,k]["probes"] if q["step"]==t and q["depth"]==d)
    def stats(x):return {"per_seed":x,"mean":mean(x),"sd":stdev(x)}
    contrasts=[]
    for t in PROBE_STEPS:
        for d in range(CFG.blocks+1):
            row={"step":t,"depth":d}
            for metric in ("policy_nll","accuracy","value_mse","brier"):
                row[metric]={k:stats([frozen(s,k,t,d)[metric] for s in SEEDS]) for k in ALL_KINDS}
                row[metric]["CAR_minus_Global"]=stats([frozen(s,"CAR",t,d)[metric]-frozen(s,"Global",t,d)[metric] for s in SEEDS])
                row[metric]["CAR_minus_Local"]=stats([frozen(s,"CAR",t,d)[metric]-frozen(s,"Local",t,d)[metric] for s in SEEDS])
                row[metric]["CAR_minus_Stop"]=stats([frozen(s,"CAR",t,d)[metric]-frozen(s,"CAR-Stop",t,d)[metric] for s in SEEDS])
                row[metric]["untrained"]=stats([frozen(s,"Local",0,d)[metric] for s in SEEDS])
            contrasts.append(row)
    result={"protocol":"CNN-readout-study-v1","paired":True,"seeds":SEEDS,
            "primary_development_contrast":"CAR minus Global frozen policy NLL at step 8000, block 4",
            "contrasts":contrasts,"reports":rows,
            "note":"Same development data across seeds. SD is descriptive across three seeds; not independent test confirmation."}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("paired",True,"runs",len(rows),flush=True)
    print("primary",json.dumps(contrasts[-1]),flush=True)

if __name__=="__main__":
    main()
