"""Train late-game threat routing for robber and negotiation responses."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output


from board import TILES
from planning_v2 import production
from simulator import Action,COSTS,covers
from train_competing_project_rank import dice,prior,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_midgame_economy_router import fit,assign,shuffle_controls
from train_opening_economy_router import portfolio

SEED=42147000
ARMS=("anchor","locked_rival","live_rival")
KINDS=("robber","reject","cancel")


def rivals(v):
    return tuple((v.seat+i)%4 for i in (1,2,3))


def focus(v):
    prod=production(v.board,v.buildings,v.robber)
    def priority(p):
        return (v.scores[p]+.45*min(1,v.hand_sizes[p]/7)+.4*sum(prod[p])
                +.16*min(3,v.development_sizes[p])+.08*v.knights_played[p])
    return max(rivals(v),key=priority)


def denial(v,move,threat):
    tile,victim=move.args
    pip=(6-abs(7-v.board.numbers[tile])) if v.board.numbers[tile] else 0
    tally=[0]*4
    for j in TILES[tile]:
        building=v.buildings[j]
        if building:
            p,n=building
            tally[p]+=n
    own=tally[v.seat]*pip
    all_denied=(sum(tally)-tally[v.seat])*pip
    return all_denied-own*2+3*(victim is not None),tally[threat]*pip+4*(victim==threat)


def preserves_buy_or_score(hand,give,take):
    if not covers(hand,give):
        return False
    result=tuple(q-x+y for q,x,y in zip(hand,give,take,strict=True))
    return any(covers(result,COSTS[k]) for k in ("buy","city","settlement"))


def intervene(v,a,threat):
    if v.scores[threat]<7:
        return a
    if v.phase=="robber" and a.kind=="robber":
        base,target=denial(v,a,threat)
        candidates=[]
        for i,m in enumerate(v.actions):
            overall,pressure=denial(v,m,threat)
            if pressure>target and overall>=base-4:
                candidates.append((pressure,overall,-i,m))
        return max(candidates)[-1] if candidates else a
    if (v.offer is None or v.scores[v.seat]>=9 or v.scores[threat]<8):
        return a
    if a.kind in ("accept","counter") and v.offer.maker==threat:
        give,take=(v.offer.take,v.offer.give) if a.kind=="accept" else a.args[1:]
        if not preserves_buy_or_score(v.hand,give,take):
            return next((m for m in v.actions if m.kind=="reject"),a)
    if a.kind=="confirm" and v.offer.target==threat:
        if not preserves_buy_or_score(v.hand,v.offer.give,v.offer.take):
            return next((m for m in v.actions if m.kind=="cancel"),a)
    return a


def play(r,k):
    s=source(*(r[j] for j in ("seed","order","seat","strict")))
    g=s.game
    p=r["seat"]
    g.dice=dice((r["seed"]*8+p*2+r["strict"])^0xD7A2)
    trigger=x=None
    edits=Counter()
    for step in range(20000):
        if g.winner is not None:
            return dict(x=x,trigger=trigger,win=int(g.winner==p),edits=sum(edits.values()),
                        turn=g.turn,kinds=[edits[j] for j in KINDS])
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==p:
            if trigger is None and max(v.scores[j] for j in rivals(v))>=7:
                j=focus(v)
                others=sorted((q for q in rivals(v) if q!=j),key=lambda q:-v.scores[q])
                prod=production(v.board,v.buildings,v.robber)
                x=[*portfolio(v),v.turn/60,v.scores[p]/9]
                for q in [j,*others]:
                    x.extend([v.scores[q]/9,v.hand_sizes[q]/10,
                              v.development_sizes[q]/5,sum(prod[q])])
                trigger=[v.turn,step,j]
            if k and trigger is not None and v.turn<trigger[0]+20 and not was and not locked(bot):
                b=intervene(v,a,trigger[2] if k==1 else focus(v))
                if b!=a:
                    g.validate(b)
                    edits[b.kind]+=1
                    a=b
        s.advance(a)
    raise ValueError("Unfinished complete game")


def match(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    arms=[play(r,k) for k in range(len(ARMS))]
    if any((p["x"],p["trigger"])!=(arms[0]["x"],arms[0]["trigger"]) for p in arms):
        raise ValueError("Portfolio decisions preceded the shared threat trigger")
    return {**r,"x":arms[0]["x"],"trigger":arms[0]["trigger"],
            "outcomes":[[p["win"],p["edits"],p["turn"]] for p in arms],
            "kinds":[p["kinds"] for p in arms]}


def metrics(rows,model):
    out={}
    fitted=assign(rows,model)
    shuffled=list(shuffle_controls(rows,fitted))
    for strict in (False,True):
        c=Counter()
        for r,chosen in zip(rows,fitted,strict=True):
            if r["strict"]!=strict:
                continue
            picks=dict(anchor=0,locked_rival=1,live_rival=2,constant=model["constant"] if r["trigger"] is not None else 0,router=chosen)
            c["games"]+=1
            c["triggered"]+=r["trigger"] is not None
            c["router_assignments"]+=chosen!=0
            c["different"]+=chosen!=picks["constant"]
            for k,j in picks.items():
                w,e,t=r["outcomes"][j]
                c[k]+=w
                c[k+"_moves"]+=e
                c[k+"_edited_games"]+=bool(e)
                c[k+"_turns"]+=t
                for label,n in zip(KINDS,r["kinds"][j],strict=True):
                    c[k+"_"+label]+=n
        perm_wins=[sum(r["outcomes"][j][0] for r,j in zip(rows,p,strict=True)
                       if r["strict"]==strict) for p in shuffled]
        c["shuffled_mean"]=sum(perm_wins)/len(perm_wins)
        c["shuffled_95pct"]=sorted(perm_wins)[int(.95*len(perm_wins))]
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=48)
    p.add_argument("--hold-boards",type=int,default=72)
    a=p.parse_args()
    if any(not 0<n<=600 or n%6 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use disjoint whole order blocks")
    docs=Path("docs")
    catalog={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards={"fit":a.fit_boards,"hold":a.hold_boards},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split,off in (("fit",0),("hold",2000)):
            n=report["boards"][split]
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)]
            rows=list(pool.map(match,jobs,chunksize=3))
            report["hashes"][split]=write_raw(a.output.with_suffix(f".{split}.json.gz"),rows)
            if split=="fit":
                m=fit(rows)
                path=a.output.with_suffix(".model.json")
                save(path,m)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(rows,m)
            print(split,report[split],flush=True)
            if split=="hold":
                report["passed"]=all(d["router_edited_games"]>=12 and d["different"]>=12 and
                    d["router"]>=max(d[k] for k in ("anchor","constant","locked_rival","live_rival","shuffled_95pct"))+
                                  .015*d["games"] for d in report[split].values())
    save(a.output,report)


if __name__=="__main__":
    main()
