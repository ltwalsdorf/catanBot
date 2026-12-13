"""Save raw matched quote rectangles and separately count focal and rival flips."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random
import gzip
import json

ARMS=("reference","recipient","price","joint")


def summarize(rows, held):
    c=Counter()
    sub=defaultdict(Counter)
    board=defaultdict(lambda:[0,0])
    for seed,i,p,strict,x in rows:
        if (i%5==0)!=held:
            continue
        c["sources"]+=1
        if x is None:
            continue
        c["contexts"]+=1
        _,goal,hand,scores,arms=x
        assert len(arms)==4 and all(len(a[-1])==2 for a in arms)
        for mode in ("mixed" if not strict else "strict", "all"):
            sub[mode]["contexts"]+=1
        rp,g,t=arms[0][0]
        np,g2,base2=arms[1][0]
        rp3,g3,up=arms[2][0]
        np4,g4,up2=arms[3][0]
        assert rp==rp3 and np==np4 and rp!=np and p not in (rp,np)
        assert g==g2==g3==g4 and sum(g)==1 and t==base2 and up==up2
        assert sum(up)==sum(t)+1 and all(a<=b for a,b in zip(t,up))
        z=[(a[2][0],a[2][1]) for a in arms]
        d=[int(y[0]==p)-int(x[0]==p) for x,y in zip(z[0],z[3])]
        sub["all"]["both_tapes_gain"]+=d==[1,1]
        sub["all"]["both_tapes_lose"]+=d==[-1,-1]
        sub["all"]["tapes_disagree"]+=sum(d)==0 and any(d)
        board[seed][0]+=sum(d);board[seed][1]+=2
        for tape in zip(*z):
            for name,x in zip(ARMS,tape):
                for group in ("mixed" if not strict else "strict","all"):
                    q=sub[group]
                    q[name+"_wins"]+=x[0]==p
                    q[name+"_confirmed"]+=x[4] is not None
                    q[name+"_net"]+=x[5]
                    q[name+"_funded_and_spent"]+=x[6]
                    q[name+"_countered"]+="counter" in x[7]
                    if x[0]!=tape[0][0]:
                        if x[0]==p:
                            q[name+"_focal_gain"]+=1
                        elif tape[0][0]==p:
                            q[name+"_focal_loss"]+=1
                        else:
                            q[name+"_rival_swap"]+=1
            interaction=sum(sign*(x[0]==p) for sign,x in zip((1,-1,-1,1),tape))
            sub["all"]["win_interaction_sum"]+=interaction
    unique=tuple(board.values())
    support=len(unique)
    rng=Random(133761)
    dist=[]
    if support:
        for _ in range(6000):
            sample=rng.choices(unique,k=support)
            dist.append(sum(x[0] for x in sample)/sum(x[1] for x in sample))
        dist.sort()
    return {**c,"boards":support,"cohorts":dict(sub),
            "joint_vs_reference_descriptive_cluster_range":[dist[150],dist[5849]] if dist else None}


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
            t=r[k].pop("results")
            assert panels.get(k,t)==t
            panels[k]=t
    r["descriptive"]={("held" if b else "fit"):summarize(rows,b) for b in (False,True)}
    raw=json.dumps({"labels":rows,"panels":panels},sort_keys=True,separators=(",",":")).encode()
    base=a.output/"challenger-133-joint-quote"
    dest=base.with_suffix(".paired.json.gz")
    dest.write_bytes(gzip.compress(raw,mtime=0))
    r["data"]={"path":str(dest),"sha256":sha256(dest.read_bytes()).hexdigest(),"raw_sha256":sha256(raw).hexdigest(),
        "source":["board_seed","offset","focal","strict","observation_or_null"],
        "observation":["turn","fixed_own_objective","hand","scores","all_four_arms"],
        "arm":["target_give_and_take","feature_delta_vs_reference","two_matched_branch_outcomes"],
        "branch":["winner","focal_final_points","max_rival_final_points","terminal_turn",
                  "actual_confirmed_partner_outgoing_incoming_or_null","actual_net_cards",
                  "goal_action_spent_after_confirmation_same_turn","negotiation_action_kinds"],
        "fit_dice":"Two matched random dice streams. Later choices, thefts and development draws can diverge.",
        "interpretation":"Single initial quote interventions, each with independent ordinary behavior thereafter; not whole-policy win rates."}
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    base.with_suffix(".json").write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print(r["data"],r["descriptive"])

if __name__=="__main__":main()
