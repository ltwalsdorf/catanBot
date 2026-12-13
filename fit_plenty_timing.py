"""Fit paired full continuations of three different Plenty choices."""
from copy import deepcopy
from random import Random

from diagnose_dice_variance import dice
from planning_plenty_timing import FEATURES, options, policy
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

core.policy=policy

def draw(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game
    for _ in range(20000):
        if g.winner is not None:return [seed,i,focal,strict,None]
        b,v=sim.decision()
        prior=getattr(b,"last_offer",None)
        lock=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==focal and not lock and not b.last_certificate and not b.last_winning_quote and v.turn>=i%4*7:
            all_opts=options(b,v,a,prior)
            if all_opts:
                rng=Random(seed*4+focal)
                plays=sorted((z for z in all_opts if z[0].kind=="plenty"),
                             key=lambda z:(2*z[1][9]+2*z[1][10]+z[1][11]+.5*z[1][12]+.8*z[1][13]+z[1][15]+.2*z[1][20]),reverse=True)
                chosen=[z for z in all_opts if z[0].kind!="plenty"]
                if plays:chosen.append(plays[0])
                if len(plays)>1:
                    exploratory=plays[1:10]
                    chosen.append(rng.choice(exploratory))
                if len(plays)>5 and len(chosen)<3:
                    exploratory=[z for z in plays[3:] if z[0] not in {x[0] for x in chosen}]
                    if exploratory:chosen.append(rng.choice(exploratory))
                memo={}
                for t in sim.bots:
                    x=getattr(t,"bot",t)
                    if hasattr(x,"model"):memo[id(x.model)]=x.model
                t=v.turn;init_points=g.score(focal,True)
                tapes=[(seed*4+focal)^salt^t for salt in (0x9a146655,0x0324c1be)]
                def forward(action,tape,alt=False,rng_state=None):
                    branch=deepcopy(sim,dict(memo));m=branch.game;m.dice=dice(tape)
                    bot=branch.bots[focal]
                    if alt:
                        bot.last_offer=prior
                        if rng_state is not None:bot.rng.setstate(rng_state)
                    branch.advance(action)
                    next_vp=0 if m.score(focal,True)>init_points else None
                    spent=0 if action.kind=="plenty" else None
                    for _ in range(20000):
                        if m.winner is not None:
                            own=m.score(focal,True)
                            margin=own-max(m.score(p,True) for p in range(4) if p!=focal)
                            return [int(m.winner==focal),margin,next_vp,spent]
                        q,w=branch.decision()
                        x=q.choose(w)
                        if spent is None and w.seat==focal and x.kind=="plenty":spent=w.turn-t
                        branch.advance(x)
                        if next_vp is None and m.score(focal,True)>init_points:next_vp=m.turn-t
                    raise RuntimeError("Unfinished Plenty branch")
                controls=[forward(a,k) for k in tapes]
                branches=[[[x.kind,x.args],[round(z,7) for z in f],[forward(x,k,True,q) for k in tapes]]
                          for x,f,q in chosen]
                return [seed,i,focal,strict,[t,v.scores[focal],[a.kind,a.args],controls,branches,len(all_opts)]]
        sim.advance(a)
    raise RuntimeError("Unfinished source game")

def fit(pool,a,report):
    import numpy as np
    rows={(r[0],r[2]):r for r in report.get("rollout_samples",[])}
    jobs=((s+i,i,f,strict) for s,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.rollout_boards) for f in range(4) if (s+i,f) not in rows)
    for k,r in enumerate(pool.map(draw,jobs,chunksize=2),1):
        rows[r[0],r[2]]=r
        if k%64==0:
            report["rollout_samples"]=list(rows.values());save(a.output,report)
            print("Plenty contexts",len(rows),"/",a.rollout_boards*8,flush=True)
    report["rollout_samples"]=[rows[k] for k in sorted(rows)]
    def data(held):
        x=[];y=[];w=[]
        for _,i,_,strict,p in rows.values():
            if p is None or (i%5==0)!=held:continue
            turn,vp,anchor,ref,choices,_=p
            for _,f,branch in choices:
                x.append(f);w.append(1/len(choices)*(.8 if strict else 1.))
                term=[];speed=[]
                for alt,base in zip(branch,ref):
                    term.append((alt[0]-base[0])+.025*(alt[1]-base[1]))
                    speed.append(1/(1+.28*(alt[2] if alt[2] is not None else 22.))-
                                 1/(1+.28*(base[2] if base[2] is not None else 22.)))
                y.append((float(np.mean(term)),float(np.mean(speed))))
        return list(map(np.asarray,(x,y,w)))
    x,y,w=data(False);hx,hy,hw=data(True)
    if len(x)<(10 if a.smoke else 55) or len(hx)<(3 if a.smoke else 16):raise ValueError("Not enough Plenty examples")
    rms=np.maximum(.15,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/rms
    results={};diagnostics={}
    for reg in (.12,.38):
        lhs=z.T@(z*w[:,None])+reg*w.sum()*np.eye(len(FEATURES))
        term=np.linalg.solve(lhs,z.T@(y[:,0]*w))/rms
        speed=np.linalg.solve(lhs,z.T@(y[:,1]*w))/rms
        for name,vec in ((f"terminal-{reg}",term),(f"tempo-{reg}",term+.10*speed)):
            results[name]=[round(float(x),8) for x in vec]
            diagnostics[name]=float(np.average((hx@vec-hy[:,0])**2,weights=hw))
    report["learned_weights"]=results
    counts={mode:{"source_games":sum(r[3]==strict for r in rows.values()),
                  "eligible_games":sum(r[3]==strict and r[4] is not None for r in rows.values())}
            for mode,strict in (("mixed",False),("conservative",True))}
    report["fit_diagnostics"]={"games":len(rows),"train":len(x),"held":len(hx),"features":list(FEATURES),
                           "exposure":counts,"null_error":float(np.average(hy[:,0]**2,weights=hw)),"held_terminal_mse":diagnostics}
    save(a.output,report);print("Plenty arms",len(x),len(hx),counts,diagnostics,flush=True)
    return results
