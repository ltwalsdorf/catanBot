"""Audit executed payments, legal margins, and confirmed domestic trade outcomes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path
import json

from audit_port_bridge import summary
from diagnose_dice_variance import dice
from planning_bank_payment import exchange, rate_table
from run import Simulation, simulate
from simulator import bundle
from train_bank_payment import init
from train_discard_horizon import seats_for
import validate_strong as standard


def event_check(events, seat, move, rate):
    give, take = move.args
    evidence = (seat, bundle([give] * rate), bundle([take]))
    assert [e.data for e in events if e.kind == "bank_trade"] == [evidence]


def sample_branch(s, seat, move, tape):
    refs={}
    for bot in s.bots:
        model=getattr(getattr(bot,"bot",bot),"model",None)
        if model is not None:
            refs[id(model)]=model
    branch=deepcopy(s,refs)
    game=branch.game
    # A single edit; all subsequent decisions use the incumbent's behavior.
    branch.bots[seat].payment=("balanced", float("inf"))
    game.dice=dice(tape)
    t0, start=game.turn, len(game.events)
    branch.advance(move)
    turn_actions=[]
    while game.winner is None and len(branch.actions)-len(s.actions)<20000:
        bot,v=branch.decision()
        a=bot.choose(v)
        if v.seat==seat and game.turn in (t0,t0+4) and a.kind in ("city","settlement","road","buy","bank"):
            turn_actions.append([game.turn-t0,a.kind,a.args])
        branch.advance(a)
    assert game.winner is not None
    domestic=Counter()
    for e in game.events[start:]:
        if e.kind=="trade" and seat in (e.data[0].maker,e.data[0].target):
            o=e.data[0]
            net=sum(o.take)-sum(o.give)
            if o.maker!=seat:net=-net
            domestic.update(confirmed=1,positive=net>0,net_cards=net)
    return dict(won=int(game.winner==seat),points=game.score(seat,True),next_local_actions=turn_actions,
                confirmed=dict(domestic))


def run_pair(cfg,control,job):
    strict,i,seed,seat=job
    lineup=standard.ORDERS[i%6]
    s=Simulation(seed,seats_for(cfg,seed,seat,lineup,strict),resource_observers=True)
    g=s.game
    c=Counter()
    changes=[]
    for _ in range(20000):
        if g.winner is not None:
            break
        bot,v=s.decision()
        lock=None
        if v.seat==seat and bot.cert_queue and bot.cert_turn==v.turn and bot.cert_queue[0] in v.actions:
            lock=bot.cert_queue[0]
        a=bot.choose(v)
        if lock is not None:
            assert a==lock
            c["certificate_suffixes_untouched"]+=1
        if v.seat==seat and a.kind=="bank":
            c["actual_bank_moves"]+=1
            d=bot.payment_audit
            if d is None:
                c["protected_bank_moves"]+=1
            else:
                anchor,selected,options=d
                assert a==selected and a in v.actions and anchor in v.actions and anchor.args[1]==a.args[1]
                if options is not None:
                    instant,fallback,raw,rows=options
                    c.update(with_same_target_sibling=1,legal_siblings=raw,feasible_siblings=len(rows),
                             with_feasible_sibling=bool(rows))
                    if a!=anchor:
                        rates=rate_table(v)
                        h,b=exchange(v.hand,v.bank,*a.args,rates)
                        gain,_,ia,fa=next(row for row in rows if row[1]==a)
                        assert set(instant)<=set(ia) and set(fallback)<=set(fa)
                        c.update(payment_changes=1,cards_saved=rates[anchor.args[0]]-rates[a.args[0]])
                        case=dict(turn=g.turn,hand=v.hand,new_hand=h,bank=v.bank,new_bank=b,
                                  baseline=anchor.args,selected=a.args,base_rate=rates[anchor.args[0]],
                                  new_rate=rates[a.args[0]],gain=gain,instant_before=instant,instant_after=ia,
                                  next_bank_before=fallback,next_bank_after=fa)
                        if not changes:
                            seed_tape=(seed*4+seat)^0x579A60
                            case["matched_single_switch"]=[sample_branch(s,seat,m,seed_tape) for m in (anchor,a)]
                        changes.append(case)
            before=len(g.events)
            s.advance(a)
            event_check(g.events[before:],seat,a,rate_table(v)[a.args[0]])
            if d is not None and a!=d[0]:
                h,b=exchange(v.hand,v.bank,*a.args,rate_table(v))
                assert h==tuple(g.players[seat].cards) and b==tuple(g.bank)
            continue
        s.advance(a)
    assert g.winner is not None
    baseline,_=simulate(seed,bots=seats_for(control,seed,seat,lineup,strict),resource_observers=True)
    assert baseline.winner is not None
    rec={"seed":seed,"seat":seat,"order":i%6,"strict":strict,"counts":dict(c),
         "games":[dict(won=int(k.winner==seat),vp=k.score(seat,True),**summary(k,seat)) for k in (baseline,g)],
         "changes":changes}
    return rec


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    args=p.parse_args()
    report=json.loads(args.report.read_text())
    c=report["incumbent_config"]
    model=report["candidate"] or report["diagnostic_candidate"]
    roster={b["id"]:b for b in json.loads((args.pages/"bots.json").read_text())}
    graph=(args.pages/roster["graph-imitation"]["path"]).read_bytes()
    out={"diagnostic_only":report["decision"]!="promote","model":model["bank_payment"],"boards_per_regime":24}
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,
                             initargs=(str(args.pages/"runtime"),c,graph)) as pool:
        for name,strict in (("mixed",False),("strict",True)):
            jobs=[(strict,i,16961000+500*strict+i,seat) for i in range(24) for seat in range(4)]
            rows=list(pool.map(partial(run_pair,model,c),jobs,chunksize=2))
            sums,paired,tally=[Counter(),Counter()],[Counter(),Counter()],Counter()
            coverage=Counter()
            for r in rows:
                tally.update(r["counts"])
                for x,g in zip(sums,r["games"]):x.update(g)
                for change in r["changes"]:
                    coverage[f'{r["seat"]}:{r["order"]}']+=1
                    for x,g in zip(paired,change.get("matched_single_switch",())):
                        x["forks"]+=1
                        x["wins"]+=g["won"]
                        x["points"]+=g["points"]
                        x["next_points_built"]+=sum(a[1] in ("city","settlement") for a in g["next_local_actions"])
            out[name]=dict(counts=dict(tally),games=list(map(dict,sums)),paired=list(map(dict,paired)),
                           achieved_switch_seat_order=dict(coverage),rows=rows)
            print(name,out[name]["counts"],out[name]["paired"],flush=True)
    args.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
