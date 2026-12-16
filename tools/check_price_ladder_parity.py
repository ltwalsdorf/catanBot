"""Verify exact incumbent trajectories while collecting unreweighted quote menus."""
from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
import training as _training
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fit_dense_value import CONTROL,PIN
from planning_price_ladder import WIDTH,make
from simulator import Action
from run import Simulation
import train_discard_horizon as core
import validate_strong as standard

def main():
    pages=Path("docs")
    raw=(pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw)
    path=next(b["path"] for b in json.loads((pages/"bots.json").read_text()) if b["id"]=="graph-imitation")
    core.init(str(pages/"runtime"),c,(pages/path).read_bytes())
    t=Counter()
    for i in range(16):
        seed=19406500+i;f=i%4;panel=standard.ORDERS[i%6];strict=i>=8
        base=Simulation(seed,core.seats_for(c,seed,f,panel,strict),resource_observers=True)
        bots=core.seats_for(c,seed,f,panel,strict)
        bots[f]=make(seed*4+f,f,{**c,"price_ladder":{"weights":[0.]*WIDTH,"margin":0,"skip":True}},True)
        probe=Simulation(seed,bots,resource_observers=True)
        for _ in range(20000):
            if base.game.winner is not None:break
            a,x=base.decision();b,y=probe.decision()
            first=a.choose(x);second=b.choose(y)
            assert first==second
            if x.seat==f and b.ladder_info:
                assert second.kind=="offer"
                assert b.ladder_info==(first,first)
                assert all(len(z[1])==WIDTH and isinstance(z[0],Action) for z in b.ladder_menu)
                assert not b.last_certificate and not b.last_winning_quote
                t["quote_menus"]+=1
            if x.seat==f and b.last_winning_quote:
                assert not b.ladder_info
                t["certified_winning_quotes"]+=1
            t["decisions"]+=1
            for s in (base,probe):s.advance(first)
        assert base.game.winner is not None and base.game.winner==probe.game.winner
        assert base.actions==probe.actions and base.game.events==probe.game.events
        t["games"]+=1
    assert t["quote_menus"]>0
    print(json.dumps(dict(t)))
if __name__=="__main__":main()
