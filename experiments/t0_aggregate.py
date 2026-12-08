"""Check completeness and paired sample-order integrity of generated T0 reports."""
import argparse
import json
from pathlib import Path

KINDS = {"CAR","CAR-Global","CAR-StateValue","CAR-Global-StateValue","SquarePair","Chessformer"}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    reports=[json.loads(x.read_text()) for x in a.root.rglob("report.json")]
    kinds=[r["kind"] for r in reports]
    complete=set(kinds)==KINDS and len(kinds)==len(KINDS)
    paired=complete and len({r["sample_order_sha256"] for r in reports})==1
    passed=paired and all(all(r["gates"].values()) for r in reports)
    summary={"protocol":"T0-real-data-v1","complete":complete,"paired_order":paired,"passed":passed,
             "missing":sorted(KINDS-set(kinds)),"models":[{k:r[k] for k in ("kind","parameters","records","first_step_gradients","gates","wall_seconds","sample_order_sha256")} for r in reports]}
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary,indent=2))
    if not passed:
        raise SystemExit("T0 did not pass")


if __name__=="__main__":
    main()
