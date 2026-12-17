"""Audit rollout-teacher choices on unused dice, before fitting a student."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from train_planning_v2 import save

AUDIT=((8,12),(12,16))
CHOOSERS={"shallow":(None,2),"deep":(None,8),
          "budget_depth":(2,4),"budget_breadth":(4,2)}


def choose(rows, width, tapes):
    # Equal estimated returns keep the anchor, then the prior order.
    return max(range(min(len(rows), width or len(rows))),
               key=lambda i: sum(x[0] for x in rows[i]["tapes"][:tapes]))


def diff(rows,i,j,lo,hi):
    return sum(a[0]-b[0] for a,b in zip(rows[i]["tapes"][lo:hi],
                                      rows[j]["tapes"][lo:hi], strict=True))


def audit(rows, mode):
    groups={}
    for strict in (False,True):
        for fold in ("fit","hold"):
            board_totals={}
            halves=[0,0]
            vs_shallow=[0,0]
            cuts=Counter()
            switches=comparable=0
            for source in rows:
                if source["strict"]!=strict or source["fold"]!=fold or not source["position"]:
                    continue
                p=source["position"]
                if mode.startswith("budget_") and len(p["actions"])<4:
                    continue
                if len(p["tapes"])!=16 or len(set(p["tapes"]))!=16:
                    raise ValueError("Disjoint proposal/audit tapes required")
                actions=p["actions"]
                idx=choose(actions,*CHOOSERS[mode])
                shallow=choose(actions,*CHOOSERS["shallow"])
                d=[diff(actions,idx,0,lo,hi) for lo,hi in AUDIT]
                q=[diff(actions,idx,shallow,lo,hi) for lo,hi in AUDIT]
                for i in range(2):
                    halves[i]+=d[i]
                    vs_shallow[i]+=q[i]
                comparable+=1
                if idx:
                    switches+=1
                    cuts[f'{actions[0]["action"][0]}→{actions[idx]["action"][0]}']+=1
                seed=source["seed"]
                wins,n=board_totals.get(seed,(0,0))
                board_totals[seed]=wins+sum(d),n+8
            rng=Random(294)
            board_rows=list(board_totals.values())
            samples=[]
            if board_rows:
                for _ in range(2000):
                    s=rng.choices(board_rows,k=len(board_rows))
                    samples.append(100*sum(x[0] for x in s)/sum(x[1] for x in s))
                samples.sort()
            groups[("strict" if strict else "ordinary")+"/"+fold]=dict(
                contexts=comparable, boards=len(board_rows), edits=switches,
                compared_rollouts=8*comparable, net_wins_by_half=halves,
                net_vs_shallow_by_half=vs_shallow,
                lift_pp=100*sum(halves)/(8*comparable) if comparable else None,
                paired_board_bootstrap_95=[samples[50],samples[1949]] if samples else None,
                switched_families=dict(cuts))
    return groups


def compare_budget(rows):
    results={}
    for strict in (False,True):
        for fold in ("fit","hold"):
            ns=Counter()
            for s in rows:
                p=s["position"]
                if strict!=s["strict"] or fold!=s["fold"] or not p or len(p["actions"])<4:
                    continue
                a=p["actions"]
                d=choose(a,*CHOOSERS["budget_depth"])
                b=choose(a,*CHOOSERS["budget_breadth"])
                ns["contexts"]+=1
                ns["disagreements"]+=int(d!=b)
                for i,(lo,hi) in enumerate(AUDIT):
                    ns[f"net_depth_minus_breadth_half_{i+1}"]+=diff(a,d,b,lo,hi)
            results[("strict" if strict else "ordinary")+"/"+fold]=dict(ns)
    return results


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    with gzip.open(a.labels,"rt") as f:
        rows=json.load(f)
    audit_rows={mode:audit(rows, mode) for mode in CHOOSERS}
    # This is a research gate, not a release gate. A teaching signal must
    # survive both trading regimes and both independent audit tape halves.
    held=[audit_rows["deep"][regime+"/hold"] for regime in ("ordinary","strict")]
    teacher_gate=all(x["edits"]>=8 and all(y>0 for y in x["net_wins_by_half"])
                     and all(y>=0 for y in x["net_vs_shallow_by_half"]) for x in held)
    data=dict(labels_sha256=sha256(a.labels.read_bytes()).hexdigest(), choosers=CHOOSERS,
              audit_tape_intervals=AUDIT, audit=audit_rows,
              equal_budget_eight_branch_comparison=compare_budget(rows),
              teacher_gate=teacher_gate, gate="8 edits per held regime; positive both independent halves vs incumbent; nonnegative both vs shallow")
    save(a.output,data)
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()
