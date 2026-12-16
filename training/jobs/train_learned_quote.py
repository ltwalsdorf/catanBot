"""Tune bounded deterministic finishing search on fresh games."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess
from time import perf_counter

from planning_learned_quote import policy,menu,FEATURES
from simulator import Action
from random import Random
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


def probe(s,action):
    p=action.args[0]
    other=s.bots[p]
    effective=getattr(other,"bot",other)
    model=getattr(effective,"model",None)
    bot=deepcopy(other,{id(model):model} if model is not None else {})
    g=deepcopy(s.game)
    off=len(g.events)
    g.validate(action);g.step(action)
    if hasattr(bot,"observe"):
        bot.observe(next(g.resource_views(off,(p,))))
    v=g.view(s.offsets[p])
    answer=bot.choose(v)
    g.validate(answer)
    g.step(answer)
    return [int(answer.kind=="accept" and Action("confirm") in g.legal_actions()),
            answer.kind,int(Action("accept") in v.actions)]


def fit_job(job):
    seed,i,focal,strict=job
    s=Simulation(seed,seats_for(_INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    rng=Random(seed*4+focal); turn=None; sample=[]
    for _ in range(20000):
        if s.game.winner is not None:return [seed,i,focal,strict,sample]
        bot,v=s.decision()
        a=bot.choose(v)
        if (v.seat==focal and len(sample)<3 and v.turn!=turn and a.kind in ("offer","end") and
                v.phase=="main" and v.scores[focal]>=7 and a.kind not in ("accept","confirm")):
            turn=v.turn
            pool=menu(bot,v,3,7)
            buckets={-1:[],0:[],1:[]}
            for item in pool:
                give,take=item[0].args[1:]
                d=sum(give)-sum(take);buckets[int(d>0)-int(d<0)].append(item)
            selected={}
            for group in buckets.values():
                group.sort(key=lambda item:-item[2])
                if group:
                    for entry in (group[0],rng.choice(group[:16]),rng.choice(group[:70])):
                        selected[entry[0]]=entry
            if selected:
                sample.append([v.turn,v.scores[focal],[[list(x),prior,*probe(s,action),action.args]
                                  for action,_,prior,x,_ in selected.values()]])
        s.advance(a)
    raise RuntimeError("Unfinished fitting game")


def fit(pool,a,report):
    import numpy as np
    raw={(r[0],r[2]):r for r in report.get("fit_rows",[])}
    jobs=((seed+i,i,focal,strict) for seed,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.fit_boards) for focal in range(4) if (seed+i,focal) not in raw)
    for j,row in enumerate(pool.map(fit_job,jobs,chunksize=2),1):
        raw[row[0],row[2]]=row
        if j%96==0:
            report["fit_rows"]=list(raw.values());save(a.output,report)
            print("Fitting contexts",len(raw),"of",a.fit_boards*8,flush=True)
    rows=[raw[k] for k in sorted(raw)]
    learning,hold=[],[]
    for seed,i,focal,strict,series in rows:
        dest=hold if i%5==0 else learning
        for _,vp,samples in series:
            for x,prior,y,response,aff,action in samples:
                dest.append((x,prior,y,response,aff,strict,vp))
    if len(learning)<(12 if a.smoke else 250) or len(hold)<(5 if a.smoke else 45):
        raise ValueError(f"Not enough isolated actual probes: {len(learning)} train, {len(hold)} holdback")
    x=np.asarray([r[0] for r in learning]);y=np.asarray([r[2] for r in learning])
    w=np.asarray([(0.7 if z[5] else 1.)*(1 if z[6]>=8 else .6) for z in learning])
    hx=np.asarray([r[0] for r in hold]);hy=np.asarray([r[2] for r in hold]);prior=np.asarray([r[1] for r in hold])
    sig=lambda z:1/(1+np.exp(-np.clip(z,-24,24)))
    def metric(y,p):
        p=np.clip(p,1e-7,1-1e-7)
        return {"log_loss":float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p))),
                "brier":float(np.mean((y-p)**2)),"mean_prediction":float(np.mean(p))}
    report["fit_rows"]=rows
    report["fit"]={"features":list(FEATURES),"learning":len(learning),"calibration":len(hold),
        "learning_responses":dict(Counter(r[3] for r in learning)),"calibration_responses":dict(Counter(r[3] for r in hold)),
        "calibration_affordable":sum(r[4] for r in hold),"direct_accept_rate":float(hy.mean()),
        "late_calibration_count":sum(r[6]>=8 for r in hold),"prior":metric(hy,prior),"ridge":{}}
    for reg in (.004,.016,.064):
        weights=np.zeros(len(FEATURES));penalty=reg*w.sum()*np.eye(len(FEATURES));penalty[0,0]*=.04
        for _ in range(22):
            p=sig(x@weights)
            gradient=x.T@(w*(p-y))+penalty@weights
            hessian=x.T@(x*(w*p*(1-p))[:,None])+penalty
            update=np.linalg.solve(hessian,gradient)
            weights-=np.clip(update,-1.25,1.25)
            if max(abs(update))<1e-7:break
        report["fit"]["ridge"][str(reg)]=metric(hy,sig(hx@weights))|{"weights":[round(float(n),8) for n in weights]}
    learned=min(report["fit"]["ridge"].values(),key=lambda v:v["log_loss"])["weights"]
    report["fit"]["selected_weights"]=learned
    print("Legal response probes",len(learning),len(hold),report["fit"]["calibration_responses"],flush=True)
    save(a.output,report)
    return learned


def make_candidates(incumbent,learned):
    parent={k:v for k,v in incumbent.items() if k not in ("architecture","experiment")}
    return [(name,{**parent,"architecture":"planning-learned-quote-v1",
                  "learned_quote":{"weights":learned,"blend":b,"floor":f}})
            for name,b,f in (("learned-full",1.,.10),("learned-full-selective",1.,.20),
                             ("learned-hybrid",.50,.12),("learned-hybrid-wide",.50,.07))]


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
    parser.add_argument("--fit-boards",type=int,default=120)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if (not a.smoke and a.seed!=7671000) or max(a.train_boards,a.fit_boards)>=900 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-winning-offer-v1":parser.error("Use full Winning Offer 55 as incumbent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"fit direct acceptance of legal certified winning offers", "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed+1000,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "strict_train_seed":a.seed+4000,"strict_train_boards":a.train_boards,
                   "fit_seeds":[a.seed,a.seed+3000],"fit_boards_per_mode":a.fit_boards,"fit_holdback":"board index modulo five equals zero",
                   "fitness_weights":{"strong":.7,"conservative":.3},"normal_dice_in_all_stages":True,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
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
        learned=report.get("fit",{}).get("selected_weights") or fit(pool,a,report)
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
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade_premium":config["trade_premium"],"commit_finish":config["commit_finish"],"winning_offer":config["winning_offer"],"learned_quote":config["learned_quote"],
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
            report["decision"]="reject: learned quote missed the champion-based screening threshold"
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
