"""Verify the graph's rare invalid padded sample on pinned diagnostic rows."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random

from fit_dense_value import CONTROL
from run import Simulation
import train_shared_reserve as reserve
import train_discard_horizon as core
import validate_strong as standard


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_bytes())
    cfg=json.loads((a.pages/"models"/(CONTROL+".json")).read_bytes())
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_bytes())}
    reserve.init(str(a.pages/"runtime"),cfg,(a.pages/cat["graph-imitation"]["path"]).read_bytes())
    import torch
    original=torch.multinomial
    errors=[]
    def sample(probs,n,*,generator):
        state=generator.random.getstate()
        ans=original(probs,n,generator=generator)
        q=ans.item()
        if float(probs[q])==0.:
            old=random.Random();old.setstate(state)
            numeric=[float(x) for x in probs]
            safe=old.choices(range(len(numeric)),weights=numeric,k=1)[0]
            old.setstate(state)
            errors.append(dict(chosen=q,positive=[i for i,w in enumerate(numeric) if w>0],
                               python_float_choice=safe,uniform=old.random()))
        return ans
    torch.multinomial=sample
    try:
        for seed,order,focal,mode,rows in r["audit"]["strict"]["rows"]:
            if not rows["incumbent"].get("unfinished"):
                continue
            s=Simulation(seed,core.seats_for(cfg,seed,focal,standard.ORDERS[order],True),
                         resource_observers=True)
            n=len(errors)
            for _ in range(20000):
                b,v=s.decision()
                try:a2=b.choose(v)
                except KeyError as exc:
                    assert reserve.is_padded_graph_sample(b,exc)
                    assert len(errors)==n+1 and errors[-1]["chosen"]==19
                    assert errors[-1]["python_float_choice"] in errors[-1]["positive"]
                    errors[-1].update(seed=seed,focal=focal,turn=v.turn,actor=v.seat)
                    break
                s.advance(a2)
                assert s.game.winner is None
            else:raise RuntimeError("Expected failure was not reproduced")
    finally:
        torch.multinomial=original
    assert len(errors)==2
    print(json.dumps(errors))
if __name__=="__main__":main()
