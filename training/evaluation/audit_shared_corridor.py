"""Count matched policy edits on fresh exact-incumbent game prefixes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from run import Simulation
from train_shared_corridor import candidates,init
from train_discard_horizon import seats_for
import validate_strong as standard

BAND=25353400


def job(x):
    i,seat,cfg=x
    gseed=BAND+i
    s=Simulation(gseed,seats_for(cfg,gseed,seat,standard.ORDERS[i%6]),resource_observers=True)
    rows=[]; menus=0
    for _ in range(12000):
        if s.game.winner is not None:
            return [gseed,seat,s.game.winner,menus,rows]
        bot,v=s.decision()
        if (v.seat==seat and v.phase=="main" and v.offer is None and v.scores[seat]<=7
                and any(a.kind=="road" for a in v.actions)):
            shadow=deepcopy(bot)
        else:shadow=None
        try:
            a=bot.choose(v)
        except KeyError as e:
            if e.args==(19,) and type(bot).__name__=="PpoBot":
                return [gseed,seat,None,0,[]]
            raise
        if shadow is not None and a.kind in ("end","road"):
            menus+=1
            copy=deepcopy(shadow);copy.shared_corridor=(False,5.)
            f=copy.choose(v)
            shadow.shared_corridor=(True,5.)
            u=shadow.choose(v)
            if f!=a or u!=a or f!=u:
                assert f in v.actions and u in v.actions
                rows.append([v.turn,[a.kind,a.args],[f.kind,f.args],[u.kind,u.args]])
        s.advance(a)
    return [gseed,seat,None,0,[]]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    raw=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(raw).hexdigest()!=PIN:raise ValueError("Wrong champion")
    champ=json.loads(raw)
    config=candidates(champ)["weight-5-shared"]
    config["shared_corridor"]={"shared":False,"weight":0.}
    graph=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(7,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        rows=list(pool.map(job,((i,p,config) for i in range(30) for p in range(4)),chunksize=2))
    counts=Counter()
    for seed,seat,winner,menus,edits in rows:
        if winner is None:
            counts["censored"]+=1
            continue
        counts["complete"]+=1
        counts["menus"]+=menus
        for _,live,f,u in edits:
            counts["separate_vs_live"]+=f!=live
            counts["shared_vs_live"]+=u!=live
            counts["shared_vs_separate"]+=u!=f
    a.output.write_text(json.dumps({"seed":BAND,"boards":30,"weight":5,"counts":counts,"rows":rows},
                                  separators=(",",":"))+"\n")
    print(counts)


if __name__=="__main__":
    main()
