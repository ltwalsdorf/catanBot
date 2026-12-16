"""Fit a public opening expert from paired whole games on paired legal decisions."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import subprocess
from time import perf_counter

from planning_opening_portfolio import policy,vector,FEATURES,ARMS,apply_expert
from planning_v2 import parameters
from simulator import Action,COSTS,covers
from run import simulate,Simulation
from train_planning_v2 import paired,scores,save
import validate_strong as standard

_INCUMBENT=None
_EXPERTS=None


def init(root, incumbent, graph, experts=None):
    global _INCUMBENT,_EXPERTS
    _EXPERTS=experts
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
    for _ in range(16):
        bot,v=s.decision()
        if v.seat==focal:break
        s.advance(bot.choose(v))
    assert v.phase=="setup_settlement" and not any(p and p[0]==focal for p in v.buildings)
    x=vector(v)
    memo={}
    for bot in s.bots:
        model=getattr(getattr(bot,"bot",bot),"model",None)
        if model is not None:memo[id(model)]=model
    outcomes={}
    for arm in ("base",*ARMS):
        c=deepcopy(s,dict(memo))
        if arm!="base":apply_expert(c.bots[focal],parameters(_EXPERTS[arm]))
        for _ in range(20000):
            b,w=c.decision();c.advance(b.choose(w))
            if c.game.winner is not None:break
        g=c.game
        assert g.winner is not None,"Unfinished paired fit game"
        own=g.score(focal,True)
        outcomes[arm]=[int(g.winner==focal),own-max(g.score(k,True) for k in range(4) if k!=focal),g.turn]
    return [seed,i,focal,strict,x,outcomes]


def fit(pool,a,report):
    import numpy as np
    rows={(r[0],r[2]):r for r in report.get("fit_rows",[])}
    jobs=((start+i,i,seat,strict) for start,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.fit_boards) for seat in range(4) if (start+i,seat) not in rows)
    for j,row in enumerate(pool.map(fit_job,jobs,chunksize=2),1):
        rows[row[0],row[2]]=row
        if j%96==0:
            report["fit_rows"]=list(rows.values());save(a.output,report)
            print("Opening portfolio fit contexts",len(rows),"of",8*a.fit_boards,flush=True)
    record=[rows[k] for k in sorted(rows)]
    train=[r for r in record if r[1]%5!=0];hold=[r for r in record if r[1]%5==0]
    assert len(train)>=2 and len(hold)>=2
    report["fit_rows"]=record
    def matrix(rows,arm,eta):
        x=np.asarray([r[4] for r in rows])
        w=np.asarray([.65 if r[3] else 1. for r in rows])
        y=np.asarray([(r[5][arm][0]-r[5]["base"][0])+eta*(r[5][arm][1]-r[5]["base"][1]) for r in rows])
        return x,y,w
    learners={}
    for arm in ARMS:
        learned={}
        for eta in (0.,.035):
            x,y,w=matrix(train,arm,eta)
            hx,hy,hw=matrix(hold,arm,eta)
            scale=np.maximum(.12,np.sqrt(np.average(x*x,axis=0,weights=w)))
            z=x/scale
            heads={}
            for l in (.025,.09,.24):
                lhs=z.T@(z*w[:,None])+l*w.sum()*np.eye(len(FEATURES))
                v=np.linalg.solve(lhs,z.T@(w*y))/scale
                heads[str(l)]={"weights":[round(float(t),8) for t in v],
                    "mse":float(np.average((hx@v-hy)**2,weights=hw))}
            best=min(heads,key=lambda k:heads[k]["mse"])
            learned[str(eta)]={"ridge":best,"heads":heads,"zero":float(np.average(hy**2,weights=hw))}
        learners[arm]=learned
    report["fit"]={"features":list(FEATURES),"contexts":len(record),"train":len(train),"heldback":len(hold),
                   "wins":{arm:sum(r[5][arm][0] for r in record) for arm in ("base",*ARMS)},"arms":learners}
    save(a.output,report)
    return learners


def make_candidates(incumbent,learned,experts):
    base={k:v for k,v in incumbent.items() if k not in ("experiment","architecture")}
    def weights(eta):
        return {arm:learned[arm][eta]["heads"][learned[arm][eta]["ridge"]]["weights"] for arm in ARMS}
    choices=(("board-margin", "0.035",.018,"learned"),("board-win","0.0",.018,"learned"),
             ("board-selective","0.035",.040,"learned"),("board-permissive","0.035",.006,"learned"),
             *((f"ablation-{arm}","0.0",0.,arm) for arm in ARMS))
    return [(name,{**base,"architecture":"planning-opening-portfolio-v1",
             "opening_portfolio":{"experts":experts,"weights":weights(eta),"floor":floor,"mode":mode}})
            for name,eta,floor,mode in choices]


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
    if (not a.smoke and a.seed!=8871000) or max(a.train_boards,a.fit_boards)>=900 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-winning-offer-v1":parser.error("Use full Winning Offer 55 as incumbent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    source=(Path(__file__).resolve().parents[2] / 'experiments')/"challengers/064/challenger-64-joint-evolution.json"
    observed=json.loads(source.read_text())
    experts={"growth":observed["candidate"]["parameters"],
             "commerce":observed["generation1_configs"]["axis-trading+"]["parameters"],
             "routes":observed["generation1_configs"]["axis-routes+"]["parameters"]}
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"paired static experts from the same opening position, routing once on public board information", "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"experts":experts,"expert_source_sha":sha256(source.read_bytes()).hexdigest(),"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed+1000,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "strict_train_seed":a.seed+4000,"strict_train_boards":a.train_boards,
                   "fitness_weights":{"strong":.7,"conservative":.3},"normal_dice_in_gates":True,"paired_normal_dice_in_fit":True,"paired_from_first_setup":True,"fit_seeds":[a.seed,a.seed+3000],"fit_boards_per_mode":a.fit_boards,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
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
                            initargs=(str(a.pages/"runtime"),incumbent,graph,experts)) as pool:
        learned=report.get("fit",{}).get("arms") or fit(pool,a,report)
        configs=make_candidates(incumbent,learned,experts)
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
        finalists=sorted((p for p in configs if not p[0].startswith("ablation-")),key=fitness,reverse=True)[:1]
        if "screen" not in report:
            samples=run(pool,finalists+[("incumbent",incumbent)],a.seed+10000,a.screen_boards,
                         checkpoint="screen_rows",out=a.output,report=report)
            n,config=max(finalists,key=lambda x:(scores(samples[x[0]])["rate"],scores(samples[x[0]])["mean_vp"]))
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade_premium":config["trade_premium"],"commit_finish":config["commit_finish"],"winning_offer":config["winning_offer"],"opening_portfolio":config["opening_portfolio"],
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
            report["decision"]="reject: opening portfolio missed the champion-based screening threshold"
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
