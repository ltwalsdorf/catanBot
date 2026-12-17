"""Replay the direct-construction summaries and frozen policy comparisons."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_expert_disagreement import audit
from train_connected_settlement_rank import GOALS,SLOTS,TAPES,summarize,support,passes
from train_planning_v2 import save


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    m=a.report.with_suffix(".model.json").read_bytes()
    z=a.report.with_suffix(".rollouts.json.gz").read_bytes()
    if sha256(m).hexdigest()!=r["model_sha256"] or sha256(z).hexdigest()!=r["raw_sha256"]:
        raise ValueError("Configured hashes differ")
    model,data=json.loads(m),json.loads(gzip.decompress(z))
    trim={}
    for fold,rows in data.items():
        balanced=Counter((w["seat"],w["strict"],w["order"],w["goal"],w["slot"]) for w in rows)
        if len(balanced)!=4*2*6*len(GOALS)*len(SLOTS) or len(set(balanced.values()))!=1:
            raise ValueError("Assigned choice stratum is unbalanced")
        for w in rows:
            if t:=w["position"]:
                kinds=[a[0] for a in t["actions"]]
                if kinds!=["settlement","settlement"] or t["actions"][0]==t["actions"][1] or t["proposal_gain"]<(.013,1,.035)[GOALS.index(w["goal"])]:
                    raise ValueError("Required legal build is not present/exposed")
                if any(len(t[k])!=TAPES or any(len(p)!=2 or min(p)<0 for p in t[k])
                       for k in ("early_cards","maritime_trades","discount_savings")):
                    raise ValueError("Missing early construction tally")
        observed=summarize(rows,model)
        if observed!=r[fold]:
            raise ValueError("Held metric did not reproduce")
        trim[fold]={}
        for k,g in observed.items():
            z={f:v for f,v in g.items() if f not in ("goal_support","scheduled_goals","slot_support","nonpreserving_seen")}
            z["halves"]=[{f:v for f,v in h.items() if f not in (
                "early_cards","maritime_trades","discount_savings")} for h in z["halves"]]
            trim[fold][k]=z
    result=audit(trim,model,data)
    outcome=support(r["fit"],r["hold"])
    result["has_goal_support"]=outcome
    result["diagnostic_pass"]=outcome and passes(r["hold"])
    if result["diagnostic_pass"]!=r["pass_diagnostic"] or outcome!=r["has_goal_support"]:
        raise ValueError("Diagnostic disposition did not reproduce")
    save(a.out,result)


if __name__=="__main__":
    main()
