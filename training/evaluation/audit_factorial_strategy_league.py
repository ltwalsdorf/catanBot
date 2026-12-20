"""Audit exact configs, matched boards, fit selection and independent screens."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import train_factorial_strategy_league as lab


def audit(path):
    r=json.loads(path.read_bytes())
    d=Path("docs")
    cat={x["id"]:x for x in json.loads((d/"bots.json").read_bytes())}
    def raw(k):
        return (d/cat[k]["path"]).read_bytes()
    base,graph=raw(lab.INCUMBENT),raw("graph-imitation")
    rivals={k:raw(i) for k,i in lab.league.IDS.items()}
    for k,b in dict(champion=base,graph=graph,simulator=Path("simulator.py").read_bytes(),
                    job=Path(lab.__file__).read_bytes(),**rivals).items():
        assert sha256(b).hexdigest()==r["pins"][k],k
    profiles=lab.population(json.loads(base))
    assert profiles==r["profiles"]
    all_boards=set()
    out={}
    lab.initialize(str(d/"runtime"),profiles["incumbent"],graph,{k:json.loads(b) for k,b in rivals.items()})
    for name,(seed,boards,mode) in lab.PANELS.items():
        assert r["plan"][name]==[seed,boards,mode]
        expected=list(range(seed,seed+boards))
        assert all_boards.isdisjoint(expected)
        all_boards.update(expected)
        if name not in r:
            assert not name.startswith("fit_") and "selected" not in r
            continue
        dataset=r[name]["results"]
        cfgs=profiles if name.startswith("fit_") else {
            "candidate":profiles[r["selected"]],"incumbent":profiles["incumbent"]}
        assert set(cfgs)==set(dataset)
        for k,rows in dataset.items():
            assert [q[0] for q in rows]==expected
            assert all(n==4 and 0<=wins<=4-unfinished and 0<=vp<=88
                       for _,wins,n,unfinished,vp in rows)
            assert lab.scores(rows)==r[name]["summary"][k]
        options=["incumbent",next(k for k in cfgs if k!="incumbent")]
        for k in options:
            _,board=lab.replay((k,cfgs[k],seed,0,mode))
            assert board==dataset[k][0]
        if not name.startswith("fit_"):
            assert lab.runner.describe(dataset,seed,boards)==r[name]
        out[name]=dict(boards=boards,policies=len(dataset),games=4*boards*len(dataset),replays=len(options))
    fits={k:r[k]["summary"] for k in lab.PANELS if k.startswith("fit_")}
    ranks=lab.rank(fits)
    assert ranks==r["ranks"]
    eligible=[k for k,z in ranks.items() if z["eligible"]]
    if eligible:
        selected=max(eligible,key=lambda k:ranks[k]["key"])
        assert r["selected"]==selected
        assert json.loads(path.with_suffix(".model.json").read_bytes())==profiles[selected]
        assert (r["decision"].startswith("Qualified"))==lab.screen_pass(r["screen"],r["strict_screen"])
    else:
        assert not path.with_suffix(".model.json").exists()
        assert r["decision"]=="No profile qualified across all three fit lineups"
    return out


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
