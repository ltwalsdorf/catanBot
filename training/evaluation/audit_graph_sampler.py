"""Check the browser graph sampler fix against exact replays and untouched boards."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from run import Simulation
from stage_graph_sampler import patched
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

BOARDS=72
START=22247000
REGRESSION=((22201100,0,True,0),(22201100,1,True,0))
LEGACY=FIX=TORCH=None


def init(runtime,cfg,graph):
    global LEGACY,FIX,TORCH
    core.init(runtime,cfg,graph)
    import browser_tensor
    import torch
    TORCH=torch
    LEGACY=torch.multinomial
    scope={}
    runtime_file=Path(runtime)/"browser_tensor.py"
    exec(compile(patched(runtime_file.read_bytes()),str(runtime_file),"exec"),scope)
    FIX=scope["multinomial"]


def game(cfg,job,corrected):
    seed,focal,strict,order=job
    s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[order],strict),resource_observers=True)
    g=s.game
    old=TORCH.multinomial
    prob_draws=0;invalid=[]
    def sample(probs,n,*,generator):
        nonlocal prob_draws
        ans=(FIX if corrected else LEGACY)(probs,n,generator=generator)
        prob_draws+=1
        if not float(probs[ans.item()])>0:
            invalid.append(ans.item())
            if corrected:raise AssertionError("Corrected sampler selected absent action")
        return ans
    TORCH.multinomial=sample
    try:
        for _ in range(20000):
            if g.winner is not None:break
            b,v=s.decision()
            try:a=b.choose(v)
            except KeyError as e:
                if corrected or not invalid or e.args!=(invalid[-1],):raise
                return dict(complete=False,phase=v.phase,turn=v.turn,actor=v.seat,invalid=invalid,
                            draws=prob_draws,steps=len(s.actions),moves=sha256(repr(s.actions).encode()).hexdigest())
            s.advance(a)
        if g.winner is None:raise RuntimeError("Unfinished gameplay")
        return dict(complete=True,winner=g.winner,invalid=invalid,turn=g.turn,draws=prob_draws,
                    steps=len(s.actions),moves=sha256(repr(s.actions).encode()).hexdigest())
    finally:
        TORCH.multinomial=old


def both(job):
    cfg,spec=job
    return [spec,game(cfg,spec,False),game(cfg,spec,True)]


def run(args):
    a=args
    src=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(src).hexdigest()==PIN
    cfg=json.loads(src)
    bots={b["id"]:b for b in json.loads((a.pages/"bots.json").read_bytes())}
    graph=(a.pages/bots["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(a.workers,initializer=init,
            initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        exact=list(pool.map(both,[(cfg,j) for j in REGRESSION]))
        for spec,old,new in exact:
            assert not old["complete"] and old["invalid"]==[19] and old["turn"]==66 and old["actor"]==2
            assert new["complete"] and not new["invalid"]
        games=[(cfg,(START+i,p,bool((p+i//6)%2),i%6)) for i in range(BOARDS) for p in range(4)]
        rows=list(pool.map(both,games,chunksize=2))
    counts=Counter()
    for spec,old,new in rows:
        assert new["complete"] and not new["invalid"]
        counts.update(games=1,legal_draws=new["draws"],legacy_draws=old["draws"],
                      old_finished=old["complete"],same_trace=old["moves"]==new["moves"],
                      same_winner=old.get("winner")==new["winner"],old_invalid=len(old["invalid"]),
                      strict=spec[2])
    save(a.output,dict(experiment=203,objective=__doc__,incumbent=CONTROL,incumbent_config_sha256=PIN,
        main=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        docs_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        graph_sha256=sha256(graph).hexdigest(),
        sampler_sha256=sha256((a.pages/"runtime/browser_tensor.py").read_bytes()).hexdigest(),
        staged_sha256=sha256(patched((a.pages/"runtime/browser_tensor.py").read_bytes())).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),ruleset="classic-knight-preroll-v1",
        opponents=[CONTROL,"graph-imitation","planning"], seed=START,boards=BOARDS,
        decision="offline sampler guardrail validated; no model release",counts=dict(counts),regressions=exact,rows=rows))
    print(dict(counts),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    run(p.parse_args())
