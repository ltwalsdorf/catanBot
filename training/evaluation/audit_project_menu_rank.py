"""Check frozen model, goal coverage, and paired terminal labels."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_expert_disagreement import audit
from train_planning_v2 import save
from train_project_menu_rank import GOALS,summarize
from train_expert_disagreement import passes


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    report=json.loads(a.report.read_text())
    m=a.report.with_suffix(".model.json").read_bytes()
    z=a.report.with_suffix(".rollouts.json.gz").read_bytes()
    if sha256(m).hexdigest()!=report["model_sha256"] or sha256(z).hexdigest()!=report["raw_sha256"]:
        raise ValueError("Artifact checksum mismatch")
    model,data=json.loads(m),json.loads(gzip.decompress(z))
    trimmed={}
    for fold,rows in data.items():
        balance=Counter((r["seat"],r["order"],r["strict"],r["goal"]) for r in rows)
        if len(balance)!=4*6*2*3 or len(set(balance.values()))!=1:
            raise ValueError("Unbalanced goal assignment")
        for r in rows:
            if p0:=r["position"]:
                if p0["actions"][0][0]==p0["actions"][1][0] or p0["project_uplift"]<.10:
                    raise ValueError("A proposal reused its anchor family or lacked project uplift")
        if summarize(rows,model)!=report[fold]:
            raise ValueError("Goal support summary did not reproduce")
        trimmed[fold]={k:{f:v for f,v in g.items() if f not in ("goal_support","selected_goal_support")}
                       for k,g in report[fold].items()}
    result=audit(trimmed,model,data)
    result["has_goal_support"]=bool(
        all(min(g["goal_support"].get(k,0) for k in GOALS)>=5 for g in report["fit"].values()) and
        all(min(g["goal_support"].get(k,0) for k in GOALS)>=2 and g["positions"]>=12 for g in report["hold"].values()))
    result["pass_diagnostic"]=result["has_goal_support"] and passes(report["hold"])
    if any(result[k]!=report[k] for k in ("has_goal_support","pass_diagnostic")):
        raise ValueError("Gate failure did not reproduce")
    save(a.out,result)


if __name__=="__main__":
    main()
