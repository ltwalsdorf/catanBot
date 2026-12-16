"""Gate a fitted lap-backup head, then audit real trades and legal changes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from audit_port_bridge import summary
from planning_lap_backup import policy
from run import Simulation,simulate
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

PANELS=(("screen",17941000,108,"strong"),("conservative",17951000,108,"conservative"),
        ("mirror",17961000,256,"mirror"),("strong",17971000,756,"strong"))

def init(root,c,graph):
    core.policy=policy
    core.init(root,c,graph)

def audit_one(cfg,mc,c,job):
    mode,i,s,p=job
    strict=mode=="strict"
    lineup=standard.ORDERS[i%6] if mode!="mirror" else ("incumbent",)*3
    sim=Simulation(s,core.seats_for(cfg,s,p,lineup,strict),resource_observers=True)
    g=sim.game;counts=Counter();changes=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p:
            if b.last_certificate or b.last_winning_quote:
                assert b.backup_info is None
                counts["protected"]+=1
            if b.backup_info:
                anchor,selected,gain,n=b.backup_info
                assert a==selected and a in v.actions
                counts["menus"]+=1
                if a!=anchor:
                    g.validate(a)
                    counts["changes"]+=1
                    counts[anchor.kind+":"+a.kind]+=1
                    changes.append([v.turn,[anchor.kind,anchor.args],[a.kind,a.args],gain,n])
        sim.advance(a)
    assert g.winner is not None
    old,_=simulate(s,bots=core.seats_for(c,s,p,lineup,strict),resource_observers=True)
    control,_=simulate(s,bots=core.seats_for(mc,s,p,lineup,strict),resource_observers=True)
    assert old.winner is not None and control.winner is not None
    return dict(seed=s,seat=p,order=i%6,counts=dict(counts),changes=changes,
                games=[dict(won=int(x.winner==p),**summary(x,p)) for x in (old,g,control)])

def audit(pool,cfg,mc,c,mode,start):
    rows=list(pool.map(partial(audit_one,cfg,mc,c),[(mode,i,start+i,p) for i in range(18) for p in range(4)],chunksize=2))
    counts=Counter();g=[Counter(),Counter(),Counter()]
    cells=set()
    for r in rows:
        counts.update(r["counts"])
        if r["changes"]:cells.add((r["seat"],r["order"]))
        for t,k in zip(g,r["games"]):t.update(k)
    return dict(counts=dict(counts),coverage=len(cells),game_order=["incumbent","backup","monte_carlo"],games=list(map(dict,g)),rows=rows)

def main():
    p=ArgumentParser(description=__doc__)
    for a in ("pages","output","fit"):p.add_argument("--"+a,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args();f=json.loads(a.fit.read_text())
    c=f["incumbent_config"]
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    assert sha256(graph).hexdigest()==f["graph_sha256"]
    cfg=f["heads"]["backup"]["config"]
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(f,ruleset="classic-knight-preroll-v1",
        panels=PANELS,parameters=c["parameters"],strong_opponents=[f["incumbent"],"graph-imitation","planning"],
        diagnostic_candidate=cfg,candidate=cfg if f["held_pass"] else None)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if not f["held_pass"]:r["decision"]="reject: next-lap targets missed replicated causal prequalification"
        else:
            for k,seed,n,mode in PANELS:
                if k not in r:
                    rows=core.run(pool,[("candidate",cfg),("incumbent",c)],seed,n,mode,k+"_partial",a.output,r)
                    r[k]=core.describe(rows,seed,n)
                    save(a.output,r)
                d=r[k]["paired"];u=any(x["unfinished"] for x in r[k]["summary"].values())
                print(k,r[k]["summary"],d,flush=True)
                if k=="screen":r["screen_failed"]=u or d["gain"]<.015
                if k=="conservative" and r["screen_failed"]:
                    r["decision"]="reject: screen";break
                if k=="mirror" and (u or d["ci95"][0]<=-.03):
                    r["decision"]="reject: mirror";break
                if k=="strong":r["decision"]="promote" if not u and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: primary validation"
        if "audit" not in r:
            r["audit"]={m:audit(pool,cfg,f["heads"]["monte_carlo"]["config"],c,m,s) for m,s in (("mixed",17981000),("strict",17981500),("mirror",17982000))}
    save(a.output,r)
    print(r["decision"],flush=True)

if __name__=="__main__":main()
