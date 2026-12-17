"""Audit fixed versus varying future worlds at the same proposal budget."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random

from audit_search_teacher import diff
from collect_future_world_teacher import worlds
from train_planning_v2 import save

PROPOSALS=((0,8),(8,16))
AUDIT=((16,20),(20,24))


def proposal(actions, lo, hi):
    return max(range(len(actions)), key=lambda i: sum(x[0] for x in actions[i]["tapes"][lo:hi]))


def verify(rows, meta):
    n=meta["boards_per_regime"]
    schedule=Counter((s["strict"],s["seat"],s["order"]) for s in rows)
    if len(rows)!=8*n or len(schedule)!=48 or set(schedule.values())!={n//6}:
        raise ValueError("Unbalanced source schedule")
    if len({(s["seed"],s["seat"]) for s in rows})!=len(rows):
        raise ValueError("Duplicate source game")
    boards=[{s["seed"] for s in rows if s["fold"]==fold} for fold in ("fit","hold")]
    if boards[0]&boards[1]:
        raise ValueError("Source board leakage")
    for r in rows:
        if (p:=r["position"]) is None:
            continue
        expected=worlds(r["seed"],r["seat"],p["turn"])
        if p["tapes"]!=[list(x) for x in expected] or not 2<=len(p["actions"])<=3:
            raise ValueError("World schedule or legal menu mismatch")
        for a in p["actions"]:
            if len(a["tapes"])!=24 or any(x[0] not in (0,1) or x[3]<p["turn"] for x in a["tapes"]):
                raise ValueError("Missing or invalid terminal outcome")


def bounds(totals):
    rng=Random(295)
    pop=list(totals.values())
    if not pop:
        return None
    samples=[]
    for _ in range(2000):
        res=rng.choices(pop,k=len(pop))
        samples.append(100*sum(x[0] for x in res)/sum(x[1] for x in res))
    samples.sort()
    return [samples[50],samples[1949]]


def summarize(rows):
    out=dict(contexts=len(rows),boards=len({r["seed"] for r in rows}),audit_rollouts=8*len(rows),
             moves_changed_fixed=0,moves_changed_varied=0,teacher_disagreements=0,
             varied_vs_anchor=[0,0],fixed_vs_anchor=[0,0],varied_vs_fixed=[0,0],
             pair_count=0)
    support=Counter()
    board_totals={}
    mse=[0.,0.,0.]
    for r in rows:
        a=r["position"]["actions"]
        fixed,varied=[proposal(a,*r) for r in PROPOSALS]
        out["moves_changed_fixed"]+=int(fixed!=0)
        out["moves_changed_varied"]+=int(varied!=0)
        out["teacher_disagreements"]+=int(varied!=fixed)
        if varied!=fixed:
            support[f'{a[fixed]["action"][0]}→{a[varied]["action"][0]}']+=1
        board=board_totals.setdefault(r["seed"],[0,0])
        board[1]+=8
        for k,(lo,hi) in enumerate(AUDIT):
            out["varied_vs_anchor"][k]+=diff(a,varied,0,lo,hi)
            out["fixed_vs_anchor"][k]+=diff(a,fixed,0,lo,hi)
            d=diff(a,varied,fixed,lo,hi)
            out["varied_vs_fixed"][k]+=d
            board[0]+=d
        pairs=list(combinations(range(len(a)),2))
        out["pair_count"]+=len(pairs)
        for i,j in pairs:
            target=diff(a,i,j,16,24)/8
            preds=[diff(a,i,j,*x)/8 for x in PROPOSALS]+[0.]
            for k,pred in enumerate(preds):
                mse[k]+=(pred-target)**2/len(pairs)
    out["varied_vs_fixed_board_ci_pp"]=bounds(board_totals)
    out["pair_mse_per_context"]={k:x/len(rows) if rows else None for k,x in zip(("fixed","varied","neutral"),mse)}
    out["disagreements_by_family"]=dict(support)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    manifest=json.loads(a.manifest.read_text())
    z=a.manifest.with_suffix(".labels.json.gz")
    digest=sha256(z.read_bytes()).hexdigest()
    if digest!=manifest["raw_sha256"]:
        raise ValueError("Invalid label archive")
    with gzip.open(z,"rt") as stream:
        rows=json.load(stream)
    verify(rows,manifest["meta"])
    groups={}
    for strict in (False,True):
        for fold in ("fit","hold"):
            groups[("strict" if strict else "ordinary")+"/"+fold]=summarize(
                [r for r in rows if r["strict"]==strict and r["fold"]==fold and r["position"]])
    teacher_gate=all(groups[k]["teacher_disagreements"]>=8 and
                     all(x>0 for x in groups[k]["varied_vs_anchor"]) and
                     all(x>0 for x in groups[k]["varied_vs_fixed"])
                     for k in ("ordinary/hold","strict/hold"))
    save(a.output,dict(labels_sha256=digest,groups=groups,teacher_gate=teacher_gate,
                       paired_fixed_and_varied_dice=True,audit_tape_intervals=AUDIT,
                       gate="at least eight teacher disagreements in each held regime; positive both audit halves versus anchor and fixed teacher"))
    print("Teacher gate:",teacher_gate)
    print(json.dumps({k:v for k,v in groups.items() if k.endswith("/hold")},indent=2))


if __name__=="__main__":
    main()
