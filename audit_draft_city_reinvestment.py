"""Measure which second-draft choices change on fresh matched incumbent prefixes."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from run import Simulation
from train_draft_city_reinvestment import candidates,init
from train_discard_horizon import seats_for
import validate_strong as strong


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    raw=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(raw).hexdigest()!=PIN:
        raise ValueError("Wrong live champion")
    champ=json.loads(raw)
    init(str(docs/"runtime"),champ,(docs/index["graph-imitation"]["path"]).read_bytes())
    seed=25153520
    rows=[]
    for i in range(72):
        for seat in range(4):
            model=candidates(champ)["weight-8-upgrade"]
            bots=seats_for(model,seed+i,seat,strong.ORDERS[i%6])
            s=Simulation(seed+i,bots,resource_observers=True)
            for _ in range(16):
                bot,v=s.decision()
                if v.seat==seat and v.phase=="setup_settlement" and sum(b is not None and b[0]==seat for b in v.buildings)==1:
                    actions={}
                    for w in (0.,4.,8.):
                        for upgrade in (False,True) if w else (False,):
                            copy=deepcopy(bot)
                            copy.draft_city_reinvestment=(upgrade,w)
                            action=copy.choose(v)
                            assert action in v.actions and action.kind=="settlement"
                            actions[f"{w:g}-"+("upgrade" if upgrade else "frozen")]=action.args[0]
                    rows.append([seed+i,seat,i%6,actions])
                    break
                s.advance(bot.choose(v))
            else:
                raise RuntimeError("Missing second draft")
    counts=Counter()
    for _,_,_,actions in rows:
        for w in (4,8):
            u,f,b=(actions[f"{w}-upgrade"],actions[f"{w}-frozen"],actions["0-frozen"])
            for label,hit in (("upgrade_vs_frozen",u!=f),("upgrade_vs_live",u!=b),("frozen_vs_live",f!=b)):
                counts[f"{w}:{label}"]+=int(hit)
    a.output.write_text(json.dumps({"seed":seed,"boards":72,"exact_incumbent_prefix":True,
                              "counts":counts,"rows":rows},indent=2)+"\n")
    print(counts)


if __name__=="__main__":
    main()
