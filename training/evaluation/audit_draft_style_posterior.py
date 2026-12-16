"""Audit posterior next-pick predictions and policy edits on disjoint exact-champion drafts."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import exp,log
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from planning_draft_style_posterior import belief
from planning_snake import board_features,legal_mask,proxy_order
from run import Simulation
from train_draft_style_posterior import candidates, init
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
    seed=25253400
    rows=[]
    totals=Counter()
    for i in range(72):
        for seat in range(4):
            model=candidates(champ)["weight-5-posterior"]
            bots=seats_for(model,seed+i,seat,strong.ORDERS[i%6])
            s=Simulation(seed+i,bots,resource_observers=True)
            picks=[];edited=[];forecast=[]
            for _ in range(16):
                bot,v=s.decision()
                if v.phase=="setup_settlement" and v.seat==seat and 1<=len(picks)<=3:
                    options={}
                    for w in (0.,2.,5.):
                        for post in (False,True) if w else (False,):
                            copy=deepcopy(bot)
                            copy.draft_style_posterior=(post,w)
                            pick=copy.choose(v)
                            assert pick in v.actions
                            options[f"{w:g}"+("-posterior" if post else "-uniform")]=pick.args[0]
                    for w in (2,5):
                        u=options[f"{w}-uniform"];p=options[f"{w}-posterior"]
                        totals[f"{w}:posterior_vs_uniform"]+=int(p!=u)
                        totals[f"{w}:posterior_vs_live"]+=int(p!=options["0-uniform"])
                    edited.append(options)
                # Exact anchor for the future state. Never ask a model for a private opponent field.
                if v.seat==seat:
                    bot.draft_style_posterior=(False,0.)
                action=bot.choose(v)
                if action.kind=="settlement":
                    if len(picks)>=4 and v.seat!=seat:
                        prof=board_features(v.board)
                        mask=legal_mask(v.buildings)
                        owner=next(j for j,b in enumerate(v.buildings) if b and b[0]==v.seat)
                        actual=action.args[0]
                        ranked=[]
                        for style in range(3):
                            active=[j for j in proxy_order(prof,owner,style) if mask&(1<<j)]
                            weights=[exp(-k/3) for k in range(len(active))]
                            idx=active.index(actual)
                            ranked.append(.88*weights[idx]/sum(weights)+.12/len(active))
                        prior=sum(ranked)/3
                        posterior=sum(x*y for x,y in zip(ranked,belief(prof,picks,True)[v.seat]))
                        forecast.append([v.seat,actual,round(prior,10),round(posterior,10)])
                    picks.append((v.seat,action.args[0]))
                s.advance(action)
            rows.append([seed+i,seat,i%6,edited,forecast])
    pairs=[x for row in rows for x in row[4]]
    metrics={label:sum(-log(x[k]) for x in pairs)/len(pairs) for k,label in [(2,"uniform"),(3,"posterior")]}
    a.output.write_text(json.dumps({"seed":seed,"boards":72,"counts":totals,"second_pick_cases":len(pairs),
                                  "pick_logloss":metrics,"rows":rows},separators=(",",":"))+"\n")
    print(totals,metrics)


if __name__=="__main__":
    main()
