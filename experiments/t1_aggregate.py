"""Validate pairing and collect development pilot metrics."""
import argparse
import json
from pathlib import Path

KINDS={"CAR","CAR-Global","CAR-StateValue","CAR-Global-StateValue","SquarePair","Chessformer"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=[json.loads(x.read_text()) for x in a.root.rglob("report.json")]
    complete=len(rows)==6 and {r["kind"] for r in rows}==KINDS
    paired=complete and all(len({json.dumps(r[k],sort_keys=True) for r in rows})==1 for k in
        ("sample_order_sha256","data_hashes","capacity_sha256","training","context","code_commit"))
    passed=paired and all(all(r["gates"].values()) for r in rows)
    result={"protocol":"T1-paired-development-v1","complete":complete,"paired":paired,
            "passed":passed,"models":[{k:r[k] for k in ("kind","parameters","model_config","records",
            "final_validation","mean_step_seconds","wall_seconds","gates")} for r in rows]}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
    if not passed:
        raise SystemExit("T1 incomplete or unpaired")

if __name__=="__main__":
    main()
