"""Compare forcing a legal point route with the champion's actual next actions."""
from collections import Counter
from copy import deepcopy
from random import Random
from diagnose_dice_variance import dice
from planning_route_delta import policy,delta_options,FEATURES,funded
from planning_certified_finish import initial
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
        lock=bool(getattr(b,"cert_queue",()))
        a=b.choose(v)
        if v.seat==focal and not lock and not b.last_certificate and not b.last_winning_quote and v.turn>=i%4*8:
            options,ref=delta_options(b,v,a)
            if options:
                # Two options with distinct prefix or target, not repeated routes to one state.
                ranked=sorted(options,key=lambda row:(row[1][6]-.42*row[1][4]+.19*row[1][11]+.26*row[1][20]+.18*row[1][21],-len(row[0])),reverse=True)
                best=ranked[0]; seen={(best[0][0],best[0][-1],best[2])}
                others=[p for p in ranked[1:] if (p[0][0],p[0][-1],p[2]) not in seen]
                chosen=[best]
                if others:chosen.append(Random(seed*4+focal).choice(others[:4]))
                memo={}
                for t in sim.bots:
                    x=getattr(t,"bot",t)
                    if hasattr(x,"model"):memo[id(x.model)]=x.model
                check=deepcopy(sim,dict(memo))
                cur=a
                for expected in ref.path:
                    assert cur==expected,(cur,expected)
                    check.advance(cur)
                    if check.game.winner is None:
                        x,obs=check.decision()
                        cur=x.choose(obs)
                if ref.stop=="win":
                    assert check.game.winner==focal
                else:
                    assert initial(check.game.view())==ref.state
                    assert ref.stop=="limit" or cur.kind==ref.stop,(cur,ref)
                def receipt(state):
                    return [state.hand,state.bank,state.points,state.road_holder,sorted(funded(v,state))]
                projection=[ref.stop,[[x.kind,x.args] for x in ref.path],receipt(ref.state)]
                t=v.turn;init_points=g.score(focal,True)
                tapes=[(seed*4+focal)^salt^t for salt in (0x38d1e3ab,0x0710a134)]
                def forward(starts,tape):
                    branch=deepcopy(sim,dict(memo))
                    m=branch.game;m.dice=dice(tape)
                    first=None
                    reached=None
                    def mark():
                        nonlocal reached
                        if reached is None and m.score(focal,True)>init_points:reached=m.turn-t
                    if starts:
                        for x in starts:
                            assert m.actor==m.active==focal and m.turn==t and m.phase=="main" and m.winner is None
                            branch.advance(x);mark()
                    else:
                        branch.advance(a);mark()
                    for _ in range(20000):
                        if m.winner is not None:
                            own=m.score(focal,True)
                            margin=own-max(m.score(p,True) for p in range(4) if p!=focal)
                            return [int(m.winner==focal),margin,reached,first]
                        q,w=branch.decision()
                        if m.turn==t+4 and m.actor==m.active==focal and m.phase=="main" and first is None:
                            first=sorted({x.kind for x in w.actions}&{"buy","road","city","settlement"})
                        branch.advance(q.choose(w));mark()
                    raise RuntimeError("Unfinished point-route continuation")
                no=[forward(None,x) for x in tapes]
                data=[[p,[round(z,7) for z in feats],[forward(p,x) for x in tapes],cls,receipt(pos)] for p,feats,cls,pos in chosen]
                # JSON receives only action kinds/arguments, not engine objects.
                encoded=[[[[x.kind,x.args] for x in route],f,out] +[cls,pos] for route,f,out,cls,pos in data]
                return [seed,i,focal,strict,[t,v.scores[focal],a.kind,no,encoded,projection]]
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
            print("Paired point route contexts",len(rows),"/",a.rollout_boards*8,flush=True)
    report["rollout_samples"]=[rows[k] for k in sorted(rows)]
    def data(held):
        x=[];y=[];w=[]
        for _,i,_,strict,p in rows.values():
            if p is None or (i%5==0)!=held:continue
            t,score,k,ref,choices,projection=p
            for _,f,branch,cls,pos in choices:
                x.append(f);w.append(1/len(choices)*(.8 if strict else 1.))
                d=[];q=[]
                for alt,base in zip(branch,ref):
                    d.append((alt[0]-base[0])+.027*(alt[1]-base[1]))
                    q.append((0 if cls in ("same","different") else 1)*(1/(1+.28*(alt[2] if alt[2] is not None else 22.))-
                             1/(1+.28*(base[2] if base[2] is not None else 22.))))
                y.append((float(np.mean(d)),float(np.mean(q))))
        return list(map(np.asarray,(x,y,w)))
    x,y,w=data(False);hx,hy,hw=data(True)
    if len(x)<(10 if a.smoke else 55) or len(hx)<(3 if a.smoke else 16):
        raise ValueError(f"Not enough point routes: {len(x)} fit, {len(hx)} board-held")
    rms=np.maximum(.15,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/rms
    results={};diagnostics={}
    for reg in (.095,.33):
        lhs=z.T@(z*w[:,None])+reg*w.sum()*np.eye(len(FEATURES))
        term=np.linalg.solve(lhs,z.T@(y[:,0]*w))/rms
        speed=np.linalg.solve(lhs,z.T@(y[:,1]*w))/rms
        for name,vec in ((f"terminal-{reg}",term),(f"milestone-{reg}",term+.095*speed)):
            results[name]=[round(float(x),8) for x in vec]
            diagnostics[name]=float(np.average((hx@vec-hy[:,0])**2,weights=hw))
    report["learned_weights"]=results
    report["fit_diagnostics"]={"games":len(rows),"train":len(x),"held":len(hx),"features":list(FEATURES),
                           "null_error":float(np.average(hy[:,0]**2,weights=hw)),"held_terminal_mse":diagnostics}
    save(a.output,report);print("Paired point routes",len(x),len(hx),diagnostics,flush=True)
    return results
