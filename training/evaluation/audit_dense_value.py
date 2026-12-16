"""Check exact anchored move differences and actual game and trade outcomes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import validate_strong as standard
from audit_port_bridge import summary
from planning_certified_finish import initial,advance
from planning_dense_value import candidates,state_vector,sigmoid
from run import Simulation,simulate
from train_dense_value import init
from train_discard_horizon import seats_for


def one(model,control,score,job):
    mode,i,seed,p=job
    strict=mode=="strict"
    lineup=standard.ORDERS[i%6] if mode!="mirror" else ("incumbent",)*3
    s=Simulation(seed,seats_for(model,seed,p,lineup,strict),resource_observers=True)
    g=s.game;c=Counter();changes=[]
    for _ in range(20000):
        if g.winner is not None:break
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and (b.last_certificate or b.last_winning_quote):
            assert b.dense_info is None
            c["cert_or_winning_quote_unchanged"]+=1
        if v.seat==p and b.dense_info:
            anchor,chosen,n,gain=b.dense_info
            c["eligible_state"]+=1
            root=initial(v)
            def value(k):
                y=state_vector(v,advance(root,v.seat,v.board,k))
                return sigmoid(sum(w*x for w,x in zip(score,y)))
            base=value(anchor)
            _,mix,floor=b.dense
            alternatives=candidates(b,v,anchor)
            assert len(alternatives)==n
            strength,candidate=max(((q+mix*(value(k)-base),k) for q,k in alternatives),key=lambda pair:pair[0])
            rival=candidate if strength>floor else anchor
            c["dense_score_choice_differences"]+=a!=rival
            if chosen!=anchor:
                assert a==chosen and a in v.actions and a.kind!="end"
                g.validate(a)
                c["edited"]+=1
                c[anchor.kind+"->"+a.kind]+=1
                changes.append(dict(turn=g.turn,anchor=[anchor.kind,anchor.args],selected=[a.kind,a.args],
                                    score_only=[rival.kind,rival.args],menu=n,gain=gain))
        s.advance(a)
    assert g.winner is not None
    old,_=simulate(seed,bots=seats_for(control,seed,p,lineup,strict),resource_observers=True)
    assert old.winner is not None
    return dict(seed=seed,focal=p,order=i%6,counts=dict(c),changes=changes,
                games=[dict(won=int(x.winner==p),**summary(x,p)) for x in (old,g)])


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    r=json.loads(a.report.read_text());cfg=r["candidate"] or r["diagnostic_candidate"];ctrl=r["incumbent_config"]
    score=r["calibration"]["heads"]["score"]["weights"]
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    out={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),ctrl,graph)) as pool:
        for mode,start in (("mixed",17461000),("strict",17461500),("mirror",17462000)):
            rows=list(pool.map(partial(one,cfg,ctrl,score),[(mode,i,start+i,p) for i in range(24) for p in range(4)],chunksize=2))
            cov=Counter();c=Counter();stats=[Counter(),Counter()]
            for row in rows:
                c.update(row["counts"])
                if row["changes"]:cov[f'{row["focal"]}:{row["order"]}']+=len(row["changes"])
                for t,k in zip(stats,row["games"]):t.update(k)
            out[mode]=dict(rows=rows,counts=dict(c),games=list(map(dict,stats)),coverage=dict(cov))
            print(mode,out[mode]["counts"],out[mode]["games"],flush=True)
    a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":
    main()
