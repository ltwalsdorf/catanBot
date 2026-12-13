"""Archive matched request-swap data, including exact site and available bank control."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip,json

NAMES=("reference","conversion","maritime")


def summarize(rows,held):
    c=Counter()
    tables=defaultdict(Counter)
    boards=defaultdict(lambda:[0,0])
    for seed,i,p,strict,r in rows:
        if (i%5==0)!=held:continue
        c["sources"]+=1
        if not r:continue
        c["contexts"]+=1
        _,goal,hand,scores,feats,arms=r
        assert goal[0] in ("city","settlement","buy")
        old,new,bank=arms
        assert len(old[-1])==len(new[-1])==2
        assert old[0]==new[0]=="offer"
        assert old[1][:2]==new[1][:2] and sum(old[1][2])==sum(new[1][2])
        assert sum(abs(x-y) for x,y in zip(old[1][2],new[1][2]))==2
        if bank:
            assert bank[0]=="bank" and len(bank[-1])==2
            c["maritime_contexts"]+=1
        games=[row[-1] if row else () for row in arms]
        flips=[int(y[0]==p)-int(x[0]==p) for x,y in zip(*games[:2])]
        c["both_gain"]+=flips==[1,1]
        c["both_loss"]+=flips==[-1,-1]
        c["opposed_tapes"]+=sum(flips)==0 and any(flips)
        boards[seed][0]+=sum(flips)
        boards[seed][1]+=2
        subset=["all","strict" if strict else "mixed",goal[0]]
        if bank:subset.append("bank_matched")
        for name,paired in zip(NAMES,games):
            for s in subset:
                a=tables[s]
                for j,x in enumerate(paired):
                    z=games[0][j]
                    a[name+"_games"]+=1
                    a[name+"_wins"]+=x[0]==p
                    a[name+"_confirmed"]+=x[4] is not None
                    a[name+"_net"]+=x[5]
                    a[name+"_exact_goal_legal"]+=x[8]
                    a[name+"_exact_goal_spent"]+=x[6]
                    a[name+"_countered"]+="counter" in x[7]
                    if x[0]!=z[0]:
                        if x[0]==p:a[name+"_focal_gain"]+=1
                        elif z[0]==p:a[name+"_focal_loss"]+=1
                        else:a[name+"_rival_swap"]+=1
    packed=tuple(boards.values())
    rng=Random(134517);dist=[]
    for _ in range(6000 if packed else 0):
        q=rng.choices(packed,k=len(packed))
        dist.append(sum(x[0] for x in q)/sum(x[1] for x in q))
    dist.sort()
    return {**c,"boards":len(packed),"cohorts":dict(tables),
        "descriptive_conversion_lower_upper":[dist[150],dist[5849]] if dist else None}


def main():
    p=ArgumentParser(description=__doc__)
    for n in ("input","audit","native","output"):
        p.add_argument("--"+n,type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.input.read_text())
    assert r.get("decision") and not r["smoke"]
    rows=r.pop("labels_raw")
    assert len(rows)==len({(x[0],x[2]) for x in rows})==r["fit_counts"]["sources"]
    panels={}
    for k in tuple(r):
        if k.endswith("_boards_raw"):
            panels[k[:-11]]=r.pop(k)
        if isinstance(r.get(k),dict) and "results" in r[k]:
            x=r[k].pop("results")
            assert panels.get(k,x)==x
            panels[k]=x
    r["descriptive"]={("held" if b else "fit"):summarize(rows,b) for b in (False,True)}
    raw=json.dumps({"labels":rows,"panels":panels},sort_keys=True,separators=(",",":")).encode()
    base=a.output/"challenger-134-goal-quote"
    dest=base.with_suffix(".paired.json.gz")
    dest.write_bytes(gzip.compress(raw,mtime=0))
    r["data"]={"path":str(dest),"sha256":sha256(dest.read_bytes()).hexdigest(),"raw_sha256":sha256(raw).hexdigest(),
        "source":["board_seed","offset","focal","strict","observation_or_null"],
        "observation":["turn","fixed_own_exact_action","hand","scores","features","arms"],
        "arm":["move_kind","args","two_matched_outcomes"],
        "branch":["winner","focal_final_points","max_rival_final_points","terminal_turn",
                  "actual_confirmed_partner_outgoing_incoming_or_null","actual_net_cards",
                  "exact_goal_spent_same_turn","negotiation_action_kinds","exact_goal_legal_same_turn"],
        "fit_dice":"Two seed-matched dice streams; other random events can diverge.",
        "interpretation":"One intervention at the existing invitation slot. Maritime condition uses the same slot and disallows a new own offer that turn. These are not full-policy win rates."}
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    base.with_suffix(".json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["data"],r["descriptive"])

if __name__=="__main__":
    main()
