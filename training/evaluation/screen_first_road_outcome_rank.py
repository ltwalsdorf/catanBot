"""Screen the frozen terminal-only first-road ranker in complete native games."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from fit_dense_value import CONTROL,PIN
from planning_winning_offer import policy as incumbent
from collect_search_teacher import init as init_core
from run import simulate
import train_discard_horizon as core
from train_planning_v2 import paired, save
from train_coverage_first_rank import write_raw
from train_first_road_outcome_rank import first_road,geometry,locked,selects
import validate_strong as standard

PIN_MODEL="1ccd760786ffc42d215b1a5ef4963924aa7a67bca5e91eec3f7067533bcd9065"
MODEL=None


class TerminalRoad:
    def __init__(self, bot):
        self.bot=bot
        self.edits=0

    def observe(self, v):
        self.bot.observe(v)

    def choose(self,v):
        before=locked(self.bot)
        anchor=self.bot.choose(v)
        if not first_road(v) or anchor.kind!="road" or before or locked(self.bot):
            return anchor
        actions=[anchor,*sorted((x for x in v.actions if x!=anchor),key=lambda x:x.args)]
        rows=[{"x":[self.bot.score(v,a),*geometry(v,a)[0]]} for a in actions]
        j=selects(rows,{"terminal":MODEL})["terminal"]
        self.edits+=bool(j)
        return actions[j]


def init(d,c,g,m):
    global MODEL
    init_core(d,c,g)
    MODEL=m


def play(job):
    seed,order,seat,strict,candidate=job
    seats=core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict)
    if candidate:
        seats[seat]=TerminalRoad(seats[seat])
    g,_=simulate(seed,bots=seats,resource_observers=True)
    return [seed,order,seat,strict,candidate,int(g.winner==seat),int(g.winner is None),
            g.score(seat,True),seats[seat].edits if candidate else 0]


def summarize(rows):
    by={}
    for seed,order,seat,strict,candidate,win,unfinished,vp,edits in rows:
        entry=by.setdefault((seed,candidate),[seed,0,0,0,0])
        entry[1]+=win
        entry[2]+=1
        entry[3]+=unfinished
        entry[4]+=vp
    a,b=([by[k] for k in sorted(by) if k[1]==j] for j in (True,False))
    if any(x[2]!=4 for x in (*a,*b)):
        raise ValueError("Unbalanced seat sample")
    return dict(comparison=paired(a,b),edits=sum(r[-1] for r in rows),unfinished=sum(x[3] for x in (*a,*b)))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    args=p.parse_args()
    model=args.model.read_bytes()
    if sha256(model).hexdigest()!=PIN_MODEL:
        raise ValueError("Model not frozen Ch330")
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_text())}
    champion=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    phases={"ordinary":(34951000,108,False),"conservative":(34953000,36,True)}
    raw={}
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champion),graph,
                             json.loads(model)["terminal"])) as pool:
        for name,(seed,boards,strict) in phases.items():
            jobs=[(seed+i,i%6,s,strict,c) for i in range(boards) for s in range(4) for c in (False,True)]
            raw[name]=[]
            for i,r in enumerate(pool.map(play,jobs,chunksize=2),1):
                raw[name].append(r)
                if i%96==0:
                    print(name,i,len(jobs),flush=True)
    groups={k:summarize(v) for k,v in raw.items()}
    advance=(groups["ordinary"]["comparison"]["gain"]>=.015
            and groups["conservative"]["comparison"]["gain"]>=0.
            and not any(g["unfinished"] for g in groups.values()))
    save(args.output,dict(model=PIN_MODEL,policy="terminal only",champion=PIN,phases=phases,groups=groups,
                          raw_sha256=write_raw(args.output.with_suffix(".raw.json.gz"),raw),
                          advance_to_mirror=advance))
    print(json.dumps(groups),flush=True)


if __name__=="__main__":
    main()
