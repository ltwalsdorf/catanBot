"""Fit Monopoly defense against matched concentration penalties."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_monopoly_guard import ARCH,policy
from run import Simulation,simulate
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

ARMS={"risk":True,"concentration":False}
PANELS=dict(fit_mixed=(18091000,36,"strong"),fit_strict=(18092000,30,"conservative"),
            screen=(18101000,108,"strong"),conservative=(18111000,108,"conservative"),
            mirror=(18121000,256,"mirror"),strong=(18131000,756,"strong"))

def init(root,c,g):
    core.policy=policy
    core.init(root,c,g)

def inspect(cfg,c,comparison,job):
    mode,i,s,p=job
    strict=mode=="strict"
    lineup=standard.ORDERS[i%6] if mode!="mirror" else ("incumbent",)*3
    sim=Simulation(s,core.seats_for(cfg,s,p,lineup,strict),resource_observers=True)
    game=sim.game;counts=Counter();changes=[]
    for _ in range(20000):
        if game.winner is not None:break
        b,v=sim.decision();a=b.choose(v)
        if v.seat==p:
            if b.last_certificate or b.last_winning_quote:
                assert b.guard_info is None
                counts["protected"]+=1
            if b.guard_info:
                anchor,actual,f,u,g1,g2,peers=b.guard_info
                assert actual==a and a in v.actions
                counts["menus"]+=1
                counts["rival_cards_present"]+=peers>0
                counts["rival_cards_absent"]+=peers==0
                counts["risk_differs"]+=f!=u
                if f!=u or actual!=anchor:
                    game.validate(a)
                    changes.append([v.turn,[anchor.kind,anchor.args],[a.kind,a.args],
                                    [f.kind,f.args],[u.kind,u.args],g1,g2,peers])
                if actual!=anchor:
                    counts["edits"]+=1
                    counts[anchor.kind+":"+a.kind]+=1
        if a.kind=="monopoly" and v.seat!=p:
            removed=game.players[p].cards[a.args[0]]
            counts["rival_monopolies"]+=1
            counts["cards_lost"]+=removed
        sim.advance(a)
    assert game.winner is not None
    outcomes=[dict(won=int(game.winner==p),cards_lost=counts["cards_lost"],rival_monopolies=counts["rival_monopolies"],**summary(game,p))]
    if comparison:
        for policy_cfg in (c,comparison):
            other=Simulation(s,core.seats_for(policy_cfg,s,p,lineup,strict),resource_observers=True)
            lost=plays=0
            for _ in range(20000):
                if other.game.winner is not None:break
                bot,w=other.decision()
                move=bot.choose(w)
                if move.kind=="monopoly" and w.seat!=p:
                    lost+=other.game.players[p].cards[move.args[0]]
                    plays+=1
                other.advance(move)
            g=other.game
            assert g.winner is not None
            outcomes.append(dict(won=int(g.winner==p),cards_lost=lost,rival_monopolies=plays,**summary(g,p)))
    return dict(seed=s,seat=p,order=i%6,counts=dict(counts),games=outcomes,changes=changes)

def audit(pool,cfg,c,comparison,start,n,mode):
    rows=list(pool.map(partial(inspect,cfg,c,comparison),[(mode,i,start+i,p) for i in range(n) for p in range(4)],chunksize=2))
    t=Counter();frames=[Counter() for g in rows[0]["games"]];cells=set();diffs=set()
    for row in rows:
        t.update(row["counts"])
        if row["counts"].get("edits"):cells.add((row["seat"],row["order"]))
        if row["counts"].get("risk_differs"):diffs.add((row["seat"],row["order"]))
        for f,g in zip(frames,row["games"]):f.update(g)
    return dict(counts=dict(t),edited_cells=len(cells),risk_differs_cells=len(diffs),
        game_order=["risk","incumbent","concentration"] if comparison else ["policy"],
        games=list(map(dict,frames)),rows=rows)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    models={k:{**c,"architecture":ARCH,"monopoly_guard":dict(conditioned=m,mix=3.7,floor=.075)} for k,m in ARMS.items()}
    meta=dict(experiment=161,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),graph_sha256=sha256(graph).hexdigest(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        fit_configs=models,panels=PANELS,parameters=c["parameters"])
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "pilot" not in r:
            r["pilot"]={k:audit(pool,m,c,None,18089000,12,"mixed") for k,m in models.items()}
            save(a.output,r)
        print("Pilot",{k:(x["counts"],x["risk_differs_cells"]) for k,x in r["pilot"].items()},flush=True)
        risk=r["pilot"]["risk"]
        enough=risk["counts"].get("edits",0)>=8 and risk["counts"].get("risk_differs",0)>=8 and risk["risk_differs_cells"]>=6
        def panel(k,configs):
            seed,n,mode=PANELS[k];raw=k+"_raw"
            if raw not in r:
                r[raw]=core.run(pool,[*configs.items(),("incumbent",c)],seed,n,mode,k+"_partial",a.output,r)
                r[k]={key:scores(rows) for key,rows in r[raw].items()}
                save(a.output,r)
                print(k,{key:x["wins"] for key,x in r[k].items()},flush=True)
            return r[raw]
        r.update(candidate=None,diagnostic_candidate=models["risk"])
        if not enough:r["decision"]="reject: too few decisions from the conditioned guard"
        else:
            m=panel("fit_mixed",models);s=panel("fit_strict",models)
            x=paired(m["risk"],m["incumbent"])["gain"];y=paired(s["risk"],s["incumbent"])["gain"]
            u=paired(m["risk"],m["concentration"])["gain"]
            r["fit_gains"]=dict(mixed=x,strict=y,risk_vs_concentration=u)
            if x<=0 or y<-.04 or .75*x+.25*y<=0 or u<=0:
                r["decision"]="reject: Monopoly defense missed ordinary fitting"
            else:
                r["candidate"]=models["risk"]
                for k in ("screen","conservative","mirror","strong"):
                    rows=panel(k,{"candidate":models["risk"]})
                    seed,n,_=PANELS[k]
                    r[k]=core.describe(rows,seed,n)
                    save(a.output,r)
                    d=r[k]["paired"];u=any(z["unfinished"] for z in r[k]["summary"].values())
                    if k=="screen":r["screen_failed"]=u or d["gain"]<.015
                    if k=="conservative" and r["screen_failed"]:
                        r["decision"]="reject: screen";break
                    if k=="mirror" and (u or d["ci95"][0]<=-.03):
                        r["decision"]="reject: mirror";break
                    if k=="strong":
                        r["decision"]="promote" if not u and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
        if "audit" not in r:
            r["audit"]={m:audit(pool,models["risk"],c,models["concentration"],start,12,m)
                        for m,start in (("mixed",18141000),("strict",18141500),("mirror",18142000))}
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
