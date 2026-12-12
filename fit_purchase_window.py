"""Paired whole-game value of buy now versus actual alternative, with spend controls."""
from copy import deepcopy
from collections import Counter
from diagnose_dice_variance import dice
from planning_purchase_window import policy,eligible,encode,BUY,END,FEATURES,funded_after
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

core.policy=policy

def sample(job):
    seed,i,focal,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game
    launch=8+8*(i%4)
    for _ in range(18000):
        if g.winner is not None:return [seed,i,focal,strict,None]
        bot,v=sim.decision()
        queued=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        if v.seat==focal and v.turn>=launch and eligible(bot,v,a,queued):
            hand=sum(v.hand)
            # Oversample the 8–11 resource window without excluding other hands.
            if not (8<=hand<=11 or (i+focal)%4==0):
                sim.advance(a);continue
            options=[("buy",BUY),("anchor",a)]
            if a.kind!="end":options.append(("end_control",END))
            banks=[x for x in v.actions if x.kind=="bank" and sum(funded_after(v,x))==hand-3]
            if banks and a.kind!="bank":
                bank=max(banks,key=lambda x:bot.score(v,x))
                options.append(("spend_control",bank))
            memo={}
            for obj in sim.bots:
                b=getattr(obj,"bot",obj)
                if hasattr(b,"model"):memo[id(b.model)]=b.model
            turn=v.turn
            tapes=[(seed*4+focal)^code^turn for code in (0x14e205a9,0x45e10a1b)]
            def resolve(action,tape):
                branch=deepcopy(sim,dict(memo))
                m=branch.game
                m.dice=dice(tape)
                branch.advance(action)
                funding=None
                main_action=None
                discarded=purchases=0
                cursor=len(g.events)
                for _ in range(20000):
                    if m.turn<=turn+4:
                        for event in m.events[cursor:]:
                            if event.kind=="discard" and event.data[0]==focal:discarded+=event.data[1]
                            if event.kind=="buy" and event.data[0]==focal and m.turn==turn:purchases+=1
                    cursor=len(m.events)
                    if m.winner is not None:
                        vp=m.score(focal,True)-max(m.score(p,True) for p in range(4) if p!=focal)
                        return [int(m.winner==focal),vp,discarded,funding,main_action,purchases]
                    b,w=branch.decision()
                    chosen=b.choose(w)
                    if m.turn==turn+4 and m.active==m.actor==focal and m.phase=="main" and m.offer is None and funding is None:
                        funding=sorted({a.kind for a in w.actions}&{"buy","city","road","settlement"})
                        main_action=chosen.kind
                    branch.advance(chosen)
                raise RuntimeError("Unfinished purchase continuation")
            data=[{name:resolve(move,t) for name,move in options} for t in tapes]
            return [seed,i,focal,strict,[turn,hand,a.kind,[round(z,7) for z in encode(bot,v,a)],data]]
        sim.advance(a)
    raise RuntimeError("Unfinished warm-up game")

def fit(pool,a,report):
    import numpy as np
    raw={(r[0],r[2]):r for r in report.get("rollout_samples",[])}
    jobs=((s+i,i,f,strict) for s,strict in ((a.seed,False),(a.seed+3000,True))
          for i in range(a.rollout_boards) for f in range(4) if (s+i,f) not in raw)
    for n,r in enumerate(pool.map(sample,jobs,chunksize=2),1):
        raw[r[0],r[2]]=r
        if n%48==0:
            report["rollout_samples"]=list(raw.values());save(a.output,report)
            print("paired purchase contexts",len(raw),"/",a.rollout_boards*8,flush=True)
    rows=[raw[k] for k in sorted(raw)]
    report["rollout_samples"]=rows
    def collect(held):
        x=[];y=[];w=[]
        for _,i,_,strict,r in rows:
            if not r or (i%5==0)!=held:continue
            _,h,alt,z,tapes=r
            x.append(z)
            y.append(sum((p["buy"][0]-p["anchor"][0])+.030*(p["buy"][1]-p["anchor"][1])
                         for p in tapes)/len(tapes))
            w.append((.76 if strict else 1.)*(1.2 if 8<=h<=11 else 1.))
        return map(np.array,(x,y,w))
    x,y,w=collect(False); hx,hy,hw=collect(True)
    if len(x)<(6 if a.smoke else 80) or len(hx)<(2 if a.smoke else 18):
        raise ValueError(f"Insufficient independent rollout examples: {len(x)} train, {len(hx)} held")
    rms=np.maximum(.18,np.sqrt(np.average(x*x,axis=0,weights=w)))
    results={};diagnostics={}
    for name,cols in (("full",list(range(len(FEATURES)))),
                      ("no-discard",[i for i in range(len(FEATURES)) if i not in (9,10,11)])):
        z=x[:,cols]/rms[cols]
        for reg in (.12,.44):
            j=np.linalg.solve(z.T@(z*w[:,None])+reg*w.sum()*np.eye(len(cols)),z.T@(y*w))/rms[cols]
            weights=np.zeros(len(FEATURES));weights[np.array(cols)]=j
            key=f"{name}-{reg}"
            results[key]=np.round(weights,8).tolist()
            diagnostics[key]=float(np.average((hx@weights-hy)**2,weights=hw))
    cases=Counter((r[4][1],r[4][2]) for r in rows if r[4])
    report["fit_diagnostics"]={"games":len(rows),"train":len(x),"held":len(hx),"features":list(FEATURES),
        "held_mse":diagnostics,"held_zero":float(np.average(hy*hy,weights=hw)),
        "sample_counts":{f"{h}-{k}":n for (h,k),n in cases.items()}}
    report["learned_weights"]=results
    print("Buy fit",len(x),len(hx),diagnostics,flush=True);save(a.output,report)
    return results
