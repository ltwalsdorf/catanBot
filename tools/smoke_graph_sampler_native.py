"""Exercise the patched tensor code through staged native Play requests."""
from pathlib import Path as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
import training as _training
import argparse
from importlib import import_module
import json
from pathlib import Path
from shutil import copytree
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from stage_graph_sampler import patched


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_bytes())}
    graph="graph-imitation"; champion="planning-robust-evolution-70"
    runtime=a.stage/"runtime"
    copytree(a.pages/"runtime",runtime)
    module=runtime/"browser_tensor.py"
    module.write_bytes(patched(module.read_bytes()))
    sys.path.insert(0,str(runtime))
    bg=import_module("browser_game")
    assert Path(bg.__file__).parent==runtime
    def send(**x):
        return json.loads(bg.run_request(json.dumps(x)))
    Bot=import_module("weighted_bot").WeightedBot
    results=[]
    for i in range(16):
        human=i%4;seed=22306000+i
        seats=[p for p in range(4) if p!=human]
        graph_seat=seats[i%len(seats)]
        others=["planning",champion];others.insert(seats.index(graph_seat),graph)
        st=send(op="start",seed=seed,humanSeat=human,opponents=others,names=[cat[x]["name"] for x in others],
                modelPaths={x:str((a.pages/cat[x]["path"]).resolve()) for x in (graph,champion)})
        sim=bg._current.sim
        assert bg._current.bot_ids.index(graph)==graph_seat
        h=Bot(seed*4+human,human,use_tracker=False)
        graphs=0
        for _ in range(12000):
            for p in st["players"]:
                if p["id"]!=human:
                    assert p["resources"] is None and "devHand" not in p
            if st["winner"] is not None:
                results.append(dict(seed=seed,human=human,graph=graph_seat,winner=st["winner"],graph_steps=graphs))
                break
            if st["actor"]==human:
                v=sim.game.view();h.observe(v)
                move=h.choose(v)
                dynamic=move.kind in ("discard","offer","counter")
                key=type(move)(move.kind) if dynamic else move
                st=send(op="act",id=st["actions"][v.actions.index(key)]["id"],args=move.args if dynamic else None)
            else:
                graphs+=st["actor"]==graph_seat
                st=send(op="advance")
    assert len(results)==16 and all(x["graph_steps"]>0 for x in results)
    a.output.write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
