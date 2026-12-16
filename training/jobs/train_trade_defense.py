"""Fit defense against unnecessary net-card losses in player trades."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from hashlib import sha256
from pathlib import Path
from random import Random
import argparse
import json
import subprocess
from time import perf_counter

from planning_trade_defense import TradeDefense,policy
from simulator import Action
from run import simulate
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


def make_candidates(incumbent,seed,trials):
    starters=[
        ("refuse-unless-winning",TradeDefense(14,0,0,0,0)),
        ("liquidity-first",TradeDefense(.8,.9,.65,2.,.16)),
        ("trade-for-points",TradeDefense(1.45,1.6,.9,1.4,.16)),
        ("threat-aware",TradeDefense(.5,1.15,2.0,3.4,.09)),
        ("firm-buyer",TradeDefense(2.2,.75,1.35,2.6,.22)),
        ("retain-rare-cards",TradeDefense(.4,1.05,1.0,2.7,.6)),
    ]
    rng=Random(seed)
    for j in range(trials):
        base=starters[1+j%5][1]
        caps=(4,3,4,5,2)
        noise=(.42,.27,.36,.52,.17)
        record={f.name:round(max(0,min(caps[i],getattr(base,f.name)+rng.gauss(0,noise[i]))),5)
                for i,f in enumerate(fields(TradeDefense))}
        starters.append((f"defense-trial-{j+1:02d}",TradeDefense(**record)))
    parent={k:v for k,v in incumbent.items() if k not in ("architecture","experiment")}
    return [(n,{**parent,"architecture":"planning-trade-defense-v1","trade_defense":asdict(p)}) for n,p in starters]


def describe(data,seed,boards):
    return {"panel_start":seed,"boards":boards,"summary":{k:scores(x) for k,x in data.items()},
            "paired":paired(data["candidate"],data["incumbent"]),"results":data}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pages",type=Path,required=True)
    parser.add_argument("--incumbent",default="planning-trade-premium-31")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--screen-boards",type=int,default=72)
    parser.add_argument("--train-boards",type=int,default=18)
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if (not a.smoke and a.seed!=5571000) or a.train_boards>=6000 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-trade-premium-v1":parser.error("Use full Trade Premium 31 as incumbent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    configs=make_candidates(incumbent,a.seed,a.trials)
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"defend against paying unnecessary net-card premiums", "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "strict_train_seed":a.seed+3000,"strict_train_boards":a.train_boards,
                   "fitness_weights":{"strong":.7,"conservative":.3},"trials":a.trials,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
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
        if "initial" not in report:
            samples=run(pool,configs+[("incumbent",incumbent)],a.seed,a.train_boards,
                        checkpoint="train_rows",out=a.output,report=report)
            report["initial"]={name:scores(x) for name,x in samples.items()}
            report["train_boards_raw"]=samples
            print("Initial completed",flush=True);save(a.output,report)
        if "strict_initial" not in report:
            samples=run(pool,configs+[("incumbent",incumbent)],a.seed+3000,a.train_boards,"conservative",
                        checkpoint="strict_train_rows",out=a.output,report=report)
            report["strict_initial"]={name:scores(x) for name,x in samples.items()}
            report["strict_train_boards_raw"]=samples
            print("Strict fitting completed",flush=True);save(a.output,report)
        def fitness(entry):
            n,_=entry
            mixed,strict=report["initial"][n],report["strict_initial"][n]
            return .7*mixed["rate"]+.3*strict["rate"], .7*mixed["mean_vp"]+.3*strict["mean_vp"]
        finalists=sorted(configs,key=fitness,reverse=True)[:4]
        if "screen" not in report:
            samples=run(pool,finalists+[("incumbent",incumbent)],a.seed+10000,a.screen_boards,
                         checkpoint="screen_rows",out=a.output,report=report)
            n,config=max(finalists,key=lambda x:(scores(samples[x[0]])["rate"],scores(samples[x[0]])["mean_vp"]))
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade_premium":config["trade_premium"],"trade_defense":config["trade_defense"],
                           "screen":{name:scores(x) for name,x in samples.items()},"screen_paired":paired(samples[n],samples["incumbent"])})
            report["screen_boards_raw"]=samples
            print("Screen",n,report["screen_paired"],flush=True);save(a.output,report)
        models=[("candidate",report["candidate"]),("incumbent",incumbent)]
        if "conservative" not in report:
            stress_boards=meta["rules"]["conservative_boards"]
            samples=run(pool,models,a.seed+6000,stress_boards,"conservative","conservative_rows",a.output,report)
            report["conservative"]=describe(samples,a.seed+6000,stress_boards);save(a.output,report)
            print("Conservative",report["conservative"]["paired"],flush=True)
        if not a.smoke and report["screen_paired"]["gain"]<.015:
            report["decision"]="reject: premium-payment defense missed the champion-based screening threshold"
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
