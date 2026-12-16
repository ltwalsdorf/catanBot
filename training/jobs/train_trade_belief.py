"""Fit discard likelihoods and validate exact public trade evidence in whole games."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess
from time import perf_counter

from planning_trade_belief import NAMES,policy,retained_features
from resource_tracker import discard_choices
from simulator import Action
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


def model(incumbent,weights,strength,evidence=True):
    parent={k:v for k,v in incumbent.items() if k not in ("architecture","experiment")}
    return {**parent,"architecture":"planning-trade-belief-v1",
            "trade_belief":{"evidence":evidence,"discard_weights":list(weights),"discard_strength":strength}}


def fit_job(job):
    seed,i,focal,strict=job
    s=Simulation(seed,seats_for(_INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    samples=[]
    for _ in range(20000):
        if s.game.winner is not None:
            return [seed,focal,strict,None,samples]
        actor=s.game.actor
        bot,view=s.decision()
        a=bot.choose(view)
        if a.kind=="discard":
            # Fit labels only: the chooser's own legal view and the card bundle it actually discards.
            samples.append([list(view.hand),list(a.args),i%6,actor,view.turn])
        s.advance(a)
    raise ValueError("Unfinished discard-label game")


def fit(pool,a,report):
    import numpy as np
    seed,boards=a.seed,a.rollout_boards
    jobs=((start+i,i,i%4,strict) for start,strict in ((seed,False),(seed+3000,True)) for i in range(boards))
    rows=list(pool.map(fit_job,jobs,chunksize=2))
    rows.sort()
    labels=[(weight,tuple(h),tuple(d)) for _,_,strict,_,ss in rows
            for h,d,_,_,_ in ss for weight in ((.65 if strict else 1.),)]
    if len(labels)<(5 if a.smoke else 50):
        raise ValueError("Not enough discard labels")
    matrix=[];choice=[];owner=[];weight=np.array([w for w,_,_ in labels])
    for i,(_,h,d) in enumerate(labels):
        opts=discard_choices(h,sum(d))
        choice.append(len(matrix)+opts.index(d))
        matrix.extend(retained_features(h,k) for k in opts)
        owner.extend([i]*len(opts))
    matrix=np.array(matrix)
    owner=np.array(owner)
    logits0=np.zeros(len(NAMES))
    target=matrix[choice].T@weight
    starts=np.concatenate(([0],np.flatnonzero(owner[1:]!=owner[:-1])+1))
    learned={}
    # Conditional logit: choice amongst legal bundles for each particular own hand.
    for reg in (.012,.06):
        q=logits0.copy()
        for _ in range(190):
            z=matrix@q
            peak=np.maximum.reduceat(z,starts)
            e=np.exp(z-peak[owner])
            e/=np.add.reduceat(e,starts)[owner]
            grad=(matrix.T@(e*weight[owner])-target)/weight.sum()+reg*q
            q-=.8*grad
        learned[str(reg)]=[round(float(x),8) for x in q]
    report["rollout_samples"]=rows
    report["learned_weights"]=learned
    report["rollout_pairs"]=len(labels)
    report["fit_legal_discard_options"]=len(owner)
    report["feature_names"]=list(NAMES)
    print("Fit",len(labels),"discard decisions over",len(owner),"legal bundles",flush=True)
    save(a.output,report)
    return learned


def make_candidates(incumbent,learned):
    return [("trade-evidence-exact",model(incumbent,[0.]*len(NAMES),0.))]+[
        (f"trade-evidence-discard-{reg}-{s}",model(incumbent,weights,s))
        for reg,weights in learned.items() for s in (.45,1.0)]


def describe(data,seed,boards):
    return {"panel_start":seed,"boards":boards,"summary":{k:scores(x) for k,x in data.items()},
            "paired":paired(data["candidate"],data["incumbent"]),"results":data}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pages",type=Path,required=True)
    parser.add_argument("--incumbent",default="planning-trade-defense-36")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--screen-boards",type=int,default=108)
    parser.add_argument("--train-boards",type=int,default=18)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--rollout-boards",type=int,default=108)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if (not a.smoke and a.seed!=6671000) or max(a.train_boards,a.rollout_boards)>=900 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-trade-defense-v1":parser.error("Use full Trade Defense 36 as incumbent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"public trade evidence and learned discard likelihoods", "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed+1000,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "strict_train_seed":a.seed+4000,"strict_train_boards":a.train_boards,
                   "fitness_weights":{"strong":.7,"conservative":.3},"rollout_boards_per_mode":a.rollout_boards,
                   "rollout_seeds":[a.seed,a.seed+3000],"normal_dice_everywhere":True,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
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
        learned=report.get("learned_weights") or fit(pool,a,report)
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
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade_premium":config["trade_premium"],"trade_belief":config["trade_belief"],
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
            report["decision"]="reject: trade-belief model missed the champion-based screening threshold"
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
