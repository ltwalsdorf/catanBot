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

from planning_rival_clock import policy,vector,assess,decision_features,FEATURES,PAIR
from diagnose_dice_variance import dice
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


def fit_job(job):
    seed,i,focal,strict=job
    s=Simulation(seed,seats_for(_INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    natural=[];pairs=[];active_seen=None;pair_seen=None
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            return [seed,i,focal,strict,[[t,r,x,int(g.winner==r and g.turn<cut)] for t,r,cut,x in natural],pairs]
        bot,v=s.decision()
        a=bot.choose(v)
        if g.phase=="main" and g.active!=focal and g.turn!=active_seen and g.offer is None:
            active_seen=g.turn
            focal_view=g.view(seat=focal)
            if focal_view.scores[g.active]>=7:
                natural.append([g.turn,g.active,g.turn+(focal-g.active)%4,vector(s.bots[focal],focal_view,g.active)])
        if v.seat==focal and a.kind=="end":
            for r in range(4):
                if r!=focal and v.scores[r]>=7:
                    natural.append([g.turn,r,g.turn+4,vector(bot,v,r)])
        if (v.seat==focal and a.kind in ("accept","confirm") and len(pairs)<3 and
            g.turn!=pair_seen and not bot.last_certificate):
            trial=assess(bot,v,a)
            if trial:
                pair_seen=g.turn
                decline,pre,post,z=trial
                tape=(seed*4+focal)^g.turn^0x59F1
                memo={}
                for b in s.bots:
                    model=getattr(getattr(b,"bot",b),"model",None)
                    if model is not None:memo[id(model)]=model
                cutoff=g.turn+((focal-g.active)%4 or 4)
                rival=v.offer.target if v.offer.maker==focal else v.offer.maker
                def result(action):
                    b=deepcopy(s,dict(memo));b.game.dice=dice(tape)
                    b.advance(action)
                    for _ in range(20000):
                        if b.game.winner is not None:
                            h=b.game
                            return [int(h.winner==focal),h.score(focal,True)-max(h.score(p,True) for p in range(4) if p!=focal),
                                    int(h.winner==rival and h.turn<cutoff)]
                        sb,sv=b.decision(); b.advance(sb.choose(sv))
                    raise RuntimeError("Unfinished paired branch")
                pairs.append([g.turn,pre,post,z,result(decline),result(a),a.kind])
        s.advance(a)
    raise RuntimeError("Unfinished fitting context")


def fit(pool,a,report):
    import numpy as np
    raw={(r[0],r[2]):r for r in report.get("fit_rows",[])}
    jobs=((seed+i,i,focal,strict) for seed,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.fit_boards) for focal in range(4) if (seed+i,focal) not in raw)
    for j,row in enumerate(pool.map(fit_job,jobs,chunksize=2),1):
        raw[row[0],row[2]]=row
        if j%96==0:
            report["fit_rows"]=list(raw.values());save(a.output,report)
            print("Clock fit contexts",len(raw),"of",a.fit_boards*8,flush=True)
    rows=[raw[k] for k in sorted(raw)]
    observed=[(z[2],z[3],i,s) for _,i,_,s,x,_ in rows for z in x]
    pairs=[(z,i,s) for _,i,_,s,_,x in rows for z in x]
    tr=[z for z in observed if z[2]%5!=0];hd=[z for z in observed if z[2]%5==0]
    if len(tr)<(15 if a.smoke else 250) or len(hd)<(5 if a.smoke else 60) or len(pairs)<(2 if a.smoke else 30):
        raise ValueError(f"Insufficient public examples {len(tr)} fit, {len(hd)} calibration, {len(pairs)} pairs")
    x=np.array([z[0] for z in tr]);y=np.array([z[1] for z in tr]);hw=np.array([.72 if z[3] else 1. for z in tr])
    hx=np.array([z[0] for z in hd]);hy=np.array([z[1] for z in hd])
    sig=lambda z: 1/(1+np.exp(-np.clip(z,-24,24)))
    def train(x,y,w,reg):
        coef=np.zeros(x.shape[1]);penalty=reg*w.sum()*np.eye(x.shape[1]);penalty[0,0]*=.05
        for _ in range(25):
            p=sig(x@coef)
            grad=x.T@(w*(p-y))+penalty@coef
            hessian=x.T@(x*(w*p*(1-p))[:,None])+penalty
            delta=np.linalg.solve(hessian,grad)
            coef-=np.clip(delta,-1.25,1.25)
            if max(abs(delta))<1e-7:break
        return coef
    def metric(y,p):
        p=np.clip(p,1e-7,1-1e-7)
        return {"log_loss":float(np.mean(-y*np.log(p)-(1-y)*np.log(1-p))),
                "brier":float(np.mean((y-p)**2)),"mean_prediction":float(np.mean(p))}
    subset=[0,1,2,3,4]
    rgs={}
    base=train(x[:,subset],y,hw,.006)
    for r in (.0015,.006,.024):
        beta=train(x,y,hw,r)
        rgs[str(r)]=metric(hy,sig(hx@beta))|{"weights":[round(float(n),8) for n in beta]}
    key=min(rgs,key=lambda k:rgs[k]["log_loss"])
    w=rgs[key]["weights"]
    pfit=[z for z in pairs if z[1]%5!=0];ph=[z for z in pairs if z[1]%5==0]
    if not pfit:pfit=pairs
    px=np.array([decision_features(w,*z[0][1:4]) for z in pfit])
    py=np.array([(z[0][4][0]-z[0][5][0])+.032*(z[0][4][1]-z[0][5][1]) for z in pfit])
    pw=np.array([.72 if z[2] else 1. for z in pfit])
    scale=np.maximum(.12,np.sqrt(np.average(px*px,axis=0,weights=pw)))
    pz=px/scale
    combined=np.linalg.solve(pz.T@(pz*pw[:,None])+.17*sum(pw)*np.eye(len(PAIR)),
                            pz.T@(py*pw))/scale
    pairw=[round(float(n),8) for n in combined]
    report["fit_rows"]=rows
    report["fit"]={"risk_features":list(FEATURES),"pair_features":list(PAIR),"natural_fit":len(tr),"natural_calibration":len(hd),
        "calibration_positive":int(hy.sum()),"base_calibration":metric(hy,sig(hx[:,subset]@base)),
        "risks":rgs,"selected_risk":key,"risk_weights":w,"choice_weights":pairw,
        "pairs":len(pairs),"pairs_heldback":len(ph),
        "decline_wins":sum(z[0][4][0] for z in pairs),"accept_wins":sum(z[0][5][0] for z in pairs),
        "decline_rival_before_turn":sum(z[0][4][2] for z in pairs),"accept_rival_before_turn":sum(z[0][5][2] for z in pairs)}
    save(a.output,report)
    print("Risk samples",len(tr),len(hd),"choice pairs",len(pairs),flush=True)
    return w,pairw


def make_candidates(incumbent,risk,choice):
    parent={k:v for k,v in incumbent.items() if k not in ("architecture","experiment")}
    intercept=[0.,1.,0.,-.12,-.03,0.,-.03,0.]
    return [(name,{**parent,"architecture":"planning-rival-clock-v1",
             "rival_clock":{"risk":risk,"choice":w,"floor":f,"min_risk":r}})
            for name,w,f,r in (("paired-conservative",choice,.018,.16),("paired-wide",choice,.005,.08),
                 ("direct-risk",intercept,.025,.13),("direct-risk-strict",intercept,.047,.20))]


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
    parser.add_argument("--fit-boards",type=int,default=132)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--independent-boards",type=int,default=756)
    parser.add_argument("--mirror-boards",type=int,default=256)
    parser.add_argument("--smoke",action="store_true")
    a=parser.parse_args()
    if not a.smoke and (a.independent_boards<756 or a.mirror_boards<256):parser.error("Insufficient confirmation boards")
    if (not a.smoke and a.seed!=7871000) or max(a.train_boards,a.fit_boards)>=900 or max(a.independent_boards,a.screen_boards,a.train_boards,a.mirror_boards)>=10000:
        parser.error("Use new disjoint blocks")
    start=perf_counter()
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    incumbent=json.loads((a.pages/roster[a.incumbent]["path"]).read_text())
    if incumbent.get("architecture")!="planning-winning-offer-v1":parser.error("Use full Winning Offer 55 as incumbent")
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rev=subprocess.check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip()
    meta={"experiment":"fit rival finish risk before our next turn and legal trade refusals", "ruleset":"classic-knight-preroll-v1",
          "simulator_sha256":sha256((Path(__file__).resolve().parents[2] / 'simulator.py').read_bytes()).hexdigest(),
          "incumbent":a.incumbent,"incumbent_architecture":incumbent["architecture"],
          "incumbent_config":incumbent,"graph_sha256":sha256(graph).hexdigest(),"pages_revision":rev,
          "strong_opponents":[a.incumbent,"graph-imitation","planning"],
          "rules":{"opponent_order":"board offset modulo 6", "focal_seats":4,"train_seed":a.seed+1000,"train_boards":a.train_boards,
                   "screen_seed":a.seed+10000,"screen_boards":a.screen_boards,"strong_seed":a.seed+20000,
                   "strong_boards":a.independent_boards,"mirror_seed":a.seed+30000,"mirror_boards":a.mirror_boards,
                   "strict_train_seed":a.seed+4000,"strict_train_boards":a.train_boards,
                   "fitness_weights":{"strong":.7,"conservative":.3},"normal_dice_in_gates":True,"paired_tapes_only_in_fit_trade_branches":True,"fit_seeds":[a.seed,a.seed+3000],"fit_boards_per_mode":a.fit_boards,"screen_minimum_gain":.015,"primary_minimum_gain":.02,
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
        known=report.get("fit",{})
        w,u=(known["risk_weights"],known["choice_weights"]) if known else fit(pool,a,report)
        configs=make_candidates(incumbent,w,u)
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
            report.update({"selected":n,"candidate":config,"parameters":config["parameters"],"cards":config["cards"],"trade_premium":config["trade_premium"],"commit_finish":config["commit_finish"],"winning_offer":config["winning_offer"],"rival_clock":config["rival_clock"],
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
            report["decision"]="reject: rival clock missed the champion-based screening threshold"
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
