"""Fit road ownership and whole-game heads on paired legal decisions."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess
from time import perf_counter

from planning_road_tempo import policy,options,FEATURES
from diagnose_dice_variance import dice
from random import Random
from simulator import Action,COSTS,covers
from run import simulate,Simulation
from train_planning_v2 import paired,scores,save
import validate_strong as standard

_INCUMBENT=None


def init(root, incumbent, graph):
    global _INCUMBENT
    _INCUMBENT=incumbent
    standard.initialize(incumbent["parameters"],incumbent["parameters"],root,graph)


class Conservative:
    """No acceptance, confirmation, or counter giving away a net card."""
    def __init__(self,bot):
        self.bot=bot

    def observe(self,view):
        if hasattr(self.bot,"observe"):
            self.bot.observe(view)

    def choose(self,view):
        a=self.bot.choose(view)
        o=view.offer
        if a.kind=="counter":
            return Action("reject") if sum(a.args[1])>sum(a.args[2]) else a
        if o is not None and a.kind in ("accept","confirm"):
            outgoing,incoming=(o.give,o.take) if o.maker==view.seat else (o.take,o.give)
            if sum(outgoing)>sum(incoming):
                return Action("reject" if a.kind=="accept" else "cancel")
        return a


def seats_for(config,seed,focal,lineup,conservative=False):
    others=iter(lineup)
    seats=[]
    for seat in range(4):
        if seat==focal:
            seats.append(policy(seed*4+seat,seat,config))
        else:
            k=next(others)
            rival=policy(seed*4+seat,seat,_INCUMBENT) if k=="incumbent" else standard.bot(k,seed,seat)
            seats.append(Conservative(rival) if conservative else rival)
    return seats


def play(job):
    name, config, seed, order, mode = job
    wins=inf=vp=0
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[order]
    for focal in range(4):
        seats=seats_for(config,seed,focal,lineup,mode=="conservative")
        g,_=simulate(seed,bots=seats,resource_observers=True)
        wins+=g.winner==focal
        inf+=g.winner is None
        vp+=g.score(focal,True)
    return name,[seed,wins,4,inf,vp]


def run(pool, configs, seed, boards, mode="strong", checkpoint=None, out=None, report=None):
    rows=report.pop(checkpoint,{name:[] for name,_ in configs}) if checkpoint else {name:[] for name,_ in configs}
    have={name:{r[0] for r in entries} for name,entries in rows.items()}
    jobs=((n,c,seed+i,i%6,mode) for i in range(boards) for n,c in configs if seed+i not in have[n])
    for j,(name,row) in enumerate(pool.map(play,jobs,chunksize=2),1):
        rows[name].append(row)
        if checkpoint and j%96==0:
            save(out,{**report,checkpoint:rows})
            print(mode,sum(map(len,rows.values())),"board rows of",boards*len(configs),flush=True)
    for x in rows.values():
        x.sort()
        if [r[0] for r in x]!=list(range(seed,seed+boards)): raise ValueError("Missing board rows")
    return rows


def fit_job(job):
    seed,i,focal,strict=job
    s=Simulation(seed,seats_for(_INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    rng=Random(seed*4+focal)
    lower=(18,24,30,36,44,52)[(i+focal)%6]
    for _ in range(1600):
        g=s.game
        if g.winner is not None or g.turn>=112:break
        b,v=s.decision()
        pending=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==focal and v.turn>=lower and v.phase=="main" and not pending:
            ranked=options(b,v,a,3.1)
            if ranked:
                alt,x,gap,dist=ranked[0] if i%3 else rng.choice(ranked[:4])
                memo={}
                for bot in s.bots:
                    model=getattr(getattr(bot,"bot",bot),"model",None)
                    if model is not None:memo[id(model)]=model
                start=g.turn
                tapes=[(seed*4+focal)^0x66E1B07,(seed*4+focal)^0x863F6C1]
                def branch(action,tape):
                    c=deepcopy(s,dict(memo));c.game.dice=dice(tape)
                    c.advance(action)
                    m=c.game
                    rank_at={}
                    gained=start if m.road_award==focal else None
                    lost=None
                    actions=[]
                    ready=None
                    owner=m.road_award
                    held_after=lambda turn:next((rank_at[k] for k in sorted(rank_at) if k>=turn),int(m.road_award==focal))
                    for _ in range(20000):
                        m=c.game
                        if m.turn<=start+12:
                            if m.turn!=start and (m.turn-start)%4==0 and m.turn not in rank_at:
                                rank_at[m.turn]=int(m.road_award==focal)
                            if owner!=m.road_award:
                                if m.road_award==focal and gained is None:gained=m.turn
                                if owner==focal and lost is None:lost=m.turn
                                owner=m.road_award
                            if m.active==focal and m.phase=="main" and m.offer is None and m.turn<start+12:
                                q={z.kind for z in m.legal_actions()}
                                if ready is None and q.intersection(("city","settlement")):
                                    ready=[m.turn-start,sorted(q.intersection(("city","settlement")))]
                        if m.winner is not None:
                            at_4=held_after(start+4);at_8=held_after(start+8)
                            value=.65*at_4+.74*at_8+.22*(gained is not None)-.36*(lost is not None)
                            value+=sum((.29 if k in ("city","settlement") else 0.) for _,k in actions)
                            return [int(m.winner==focal),m.score(focal,True)-max(m.score(p,True) for p in range(4) if p!=focal),
                                    [round(value,7),gained,lost,at_4,at_8,ready,actions]]
                        k,w=c.decision();y=k.choose(w)
                        if m.active==focal and w.seat==focal and m.turn<start+12 and y.kind in ("city","settlement","road","bank"):
                            actions.append([m.turn-start,y.kind])
                        c.advance(y)
                    raise RuntimeError("Unfinished paired road training game")
                data=[[t,branch(alt,t),branch(a,t)] for t in tapes]
                return [seed,i,focal,strict,[v.turn,list(x),gap,[a.kind,a.args],[alt.kind,alt.args],data,dist]]
        s.advance(a)
    return [seed,i,focal,strict,None]


def fit(pool,a,report):
    import numpy as np
    raw={(r[0],r[2]):r for r in report.get("fit_rows",[])}
    jobs=((seed+i,i,focal,strict) for seed,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.fit_boards) for focal in range(4) if (seed+i,focal) not in raw)
    for j,row in enumerate(pool.map(fit_job,jobs,chunksize=2),1):
        raw[row[0],row[2]]=row
        if j%96==0:
            report["fit_rows"]=list(raw.values());save(a.output,report)
            print("Road fit contexts",len(raw),"of",a.fit_boards*8,flush=True)
    record=[raw[k] for k in sorted(raw)]
    rows=[r for r in record if r[4]]
    tr=[r for r in rows if r[1]%5!=0];hold=[r for r in rows if r[1]%5==0]
    if len(tr)<(3 if a.smoke else 100) or len(hold)<(2 if a.smoke else 24):
        raise ValueError(f"Insufficient paired road decisions {len(tr)} fit, {len(hold)} board-held")
    def extract(r):
        p=r[4]
        count=len(p[5])
        yw=sum((u[0]-v[0])+.034*(u[1]-v[1]) for _,u,v in p[5])/count
        ye=sum((u[2][0]-v[2][0])*.24 for _,u,v in p[5])/count
        return p[1],yw,ye,.65 if r[3] else 1.
    x,y,e,w=map(np.asarray,zip(*(extract(r) for r in tr)))
    hx,hy,he,hw=map(np.asarray,zip(*(extract(r) for r in hold)))
    scale=np.maximum(.08,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    learn={}
    for l in (.015,.065,.22):
        lhs=z.T@(z*w[:,None])+l*w.sum()*np.eye(len(FEATURES))
        wy=np.linalg.solve(lhs,z.T@(w*y))/scale
        we=np.linalg.solve(lhs,z.T@(w*e))/scale
        learn[str(l)]={"win_weights":[round(float(i),8) for i in wy],"early_weights":[round(float(i),8) for i in we],
            "win_error":float(np.average((hx@wy-hy)**2,weights=hw)),
            "early_error":float(np.average((hx@we-he)**2,weights=hw))}
    wi=min(learn,key=lambda s:learn[s]["win_error"]);ei=min(learn,key=lambda s:learn[s]["early_error"])
    selected=(learn[ei]["early_weights"],learn[wi]["win_weights"])
    report["fit_rows"]=record
    report["fit"]={"features":list(FEATURES),"cases":len(rows),"train":len(tr),"heldback":len(hold),
        "anchor_actions":dict(Counter(r[4][3][0] for r in rows)),"alternative_actions":dict(Counter(r[4][4][0] for r in rows)),
        "paired_tapes":sum(len(r[4][5]) for r in rows),
        "wins_alt":sum(u[0] for r in rows for _,u,v in r[4][5]),
        "wins_anchor":sum(v[0] for r in rows for _,u,v in r[4][5]),
        "baseline_win_error":float(np.average(hy**2,weights=hw)),
        "baseline_early_error":float(np.average(he**2,weights=hw)),
        "win_ridge":wi,"early_ridge":ei,"heads":learn,"selected":selected}
    save(a.output,report)
    print("Paired road contexts",len(rows),"fit",len(tr),"held back",len(hold),flush=True)
    return selected


def make_candidates(incumbent,learned):
    parent={k:v for k,v in incumbent.items() if k not in ("architecture","experiment")}
    er,wr=learned
    return [(label,{**parent,"architecture":"planning-road-tempo-v1",
             "road_tempo":{"early_weights":er,"win_weights":wr,"mix":mix,"floor":floor,"close":limit,"stage":stage}})
            for label,mix,floor,limit,stage in (("road-blended",.45,.015,2.9,"all"),
                ("road-commit",.57,.01,2.9,"buy"),("road-hold",.48,.012,3.1,"hold"),
                ("whole-game-only",0.,.018,2.85,"all"),("road-axis",0.,.018,2.7,"simple"))]


def describe(data,seed,boards):
    return {"panel_start":seed,"boards":boards,"summary":{k:scores(x) for k,x in data.items()},
            "paired":paired(data["candidate"],data["incumbent"]),"results":data}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pages",type=Path,required=True)
    parser.add_argument("--incumbent",default="planning-winning-offer-55")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--screen-boards",type=int,default=108)
    parser.add_argument("--train-boards",type=int,default=18)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--fit-boards",type=int,default=144)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if (not a.smoke and a.seed!=8571000) or max(a.train_boards,a.fit_boards)>=900 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-winning-offer-v1":parser.error("Use full Winning Offer 55 as incumbent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"midgame race for Longest Road: actual early award retention and spending cost from paired continuations", "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed+1000,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "strict_train_seed":a.seed+4000,"strict_train_boards":a.train_boards,
                   "fitness_weights":{"strong":.7,"conservative":.3},"normal_dice_in_gates":True,"paired_tapes_only_in_fit":True,"fit_tapes_per_pair":2,"fit_seeds":[a.seed,a.seed+3000],"fit_boards_per_mode":a.fit_boards,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
                   "primary_lower_ci_minimum":0,"mirror_lower_ci_minimum":-.03,
                   "conservative_seed":a.seed+6000,"conservative_boards":8 if a.smoke else 108,
                   "conservative_veto":"reject or cancel net-card loss; same mixed rivals, not a promotion gate"},"smoke":a.smoke}
    if a.output.exists():
        report=json.loads(a.output.read_text())
        if any(report.get(k)!=v for k,v in meta.items()): raise SystemExit("Different experiment inputs")
        if report.get("decision"):
            print(report["decision"]); return
    else:
        report=dict(meta); save(a.output,report)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                            initargs=(str(a.pages/"runtime"),incumbent,graph)) as pool:
        learned=report.get("fit",{}).get("selected") or fit(pool,a,report)
        configs=make_candidates(incumbent,learned)
        if "initial" not in report:
            samples=run(pool,configs+[("incumbent",incumbent)],a.seed+1000,a.train_boards,
                        checkpoint="train_rows",out=a.output,report=report)
            report["initial"]={name:scores(x) for name,x in samples.items()}
            report["train_boards_raw"]=samples
            print("Initial completed",flush=True);save(a.output,report)
        if "strict_initial" not in report:
            samples=run(pool,configs+[("incumbent",incumbent)],a.seed+4000,a.train_boards,"conservative",
                        checkpoint="strict_train_rows",out=a.output,report=report)
            report["strict_initial"]={name:scores(x) for name,x in samples.items()}
            report["strict_train_boards_raw"]=samples
            print("Strict fitting completed",flush=True);save(a.output,report)
        def fitness(entry):
            n,_=entry
            mixed,strict=report["initial"][n],report["strict_initial"][n]
            return .7*mixed["rate"]+.3*strict["rate"], .7*mixed["mean_vp"]+.3*strict["mean_vp"]
        finalists=sorted(configs,key=fitness,reverse=True)[:1]
        if "screen" not in report:
            samples=run(pool,finalists+[("incumbent",incumbent)],a.seed+10000,a.screen_boards,
                         checkpoint="screen_rows",out=a.output,report=report)
            n,config=max(finalists,key=lambda x:(scores(samples[x[0]])["rate"],scores(samples[x[0]])["mean_vp"]))
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade_premium":config["trade_premium"],"commit_finish":config["commit_finish"],"winning_offer":config["winning_offer"],"road_tempo":config["road_tempo"],
                           "screen":{name:scores(x) for name,x in samples.items()},"screen_paired":paired(samples[n],samples["incumbent"])})
            report["screen_boards_raw"]=samples
            print("Screen",n,report["screen_paired"],flush=True);save(a.output,report)
        models=[("candidate",report["candidate"]),("incumbent",incumbent)]
        if "conservative" not in report:
            stress_boards=meta["rules"]["conservative_boards"]
            samples=run(pool,models,a.seed+6000,stress_boards,"conservative","conservative_rows",a.output,report)
            report["conservative"]=describe(samples,a.seed+6000,stress_boards);save(a.output,report)
            print("Conservative",report["conservative"]["paired"],flush=True)
        if not a.smoke and (report["screen_paired"]["gain"]<.015 or any(x["unfinished"] for x in report["screen"].values())):
            report["decision"]="reject: road tempo missed the champion-based screening threshold"
        else:
            if "mirror" not in report:
                samples=run(pool,models,a.seed+30000,a.mirror_boards,"mirror","mirror_rows",a.output,report)
                report["mirror"]=describe(samples,a.seed+30000,a.mirror_boards);save(a.output,report)
            guard=report["mirror"]["paired"]
            if not a.smoke and (guard["ci95"][0]<=-.03 or any(x["unfinished"] for x in report["mirror"]["summary"].values())):
                report["decision"]="reject: incumbent mirror guardrail"
            else:
                samples=run(pool,models,a.seed+20000,a.independent_boards,"strong","strong_rows",a.output,report)
                report["strong"]=describe(samples,a.seed+20000,a.independent_boards)
                gate=report["strong"]["paired"]
                report["decision"]="smoke only" if a.smoke else ("promote" if gate["gain"]>=.02 and gate["ci95"][0]>0 and not any(x["unfinished"] for x in report["strong"]["summary"].values()) else "reject: no verified win-rate improvement on strong validation")
    report["wall_seconds_last_invocation"]=round(perf_counter()-start,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":
    main()
