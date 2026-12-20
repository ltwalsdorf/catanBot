"""Independently check the archived tape-consensus fit and replay held branches."""
import argparse
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_tape_consensus_rank as experiment
from train_tape_consensus_rank import core, reference


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    with gzopen(path) as f:
        return json.load(f)


def audit(path):
    report = json.loads(path.read_bytes())
    paths = {k:path.with_suffix(v) for k,v in {"model":".model.json","census":".census.json.gz",
                                             "labels":".labels.json.gz"}.items()}
    require(all(experiment.digest(paths[k]) == h for k,h in report["files"].items()),"Archive hash mismatch")
    provenance, train, historical_hold = experiment.load_fit()
    model = json.loads(paths["model"].read_bytes())
    require(provenance == report["provenance"],"Archive provenance mismatch")
    require(experiment.committee(train) == model,"Cannot reconstruct fit-only committee")
    census = read(paths["census"])
    require([tuple(r[k] for k in reference.KEYS) for r in census] == experiment.jobs(),"Census schedule mismatch")
    require(not ({r["seed"] for r in census} & ({r["seed"] for r in train} | historical_hold)),"Reused boards")
    require(reference.coverage(census) == report["coverage"],"Coverage mismatch")
    picked = reference.select(census,"hold")
    audited = 0
    if picked:
        rows = read(paths["labels"])
        require(len(rows) == len(picked),"Wrong label count")
        fit_tapes = {t for r in train for t in r["position"]["tapes"]}
        held_tapes = []
        for wanted,actual in zip(picked,rows,strict=True):
            p = actual["position"]
            require({**actual,"position":{k:v for k,v in p.items() if k not in ("rollouts","tapes")}} == wanted,
                    "Label linked to the wrong menu")
            require(len(p["tapes"]) == len(p["rollouts"]) == experiment.TAPES,"Short tape block")
            require(all(len(x)==2 and all(isinstance(a[0],int) and a[0] in (0,1) for a in x)
                        for x in p["rollouts"]),"Invalid terminal outcomes")
            held_tapes.extend(p["tapes"])
        require(not (set(held_tapes) & fit_tapes) and len(set(held_tapes)) == len(held_tapes),"Tape overlap")
        result = experiment.evaluate(rows,model)
        require(result == report["results"],"Held results mismatch")
        require(experiment.clears_gate(result) == report["gate"],"Gate mismatch")
        require(all(r["matched_edits"]==r["consensus_edits"] for r in result.values()),"Unmatched edit budget")
        root = Path("docs")
        cat = {x["id"]:x for x in json.loads((root/"bots.json").read_bytes())}
        champ,graph = [(root/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
        require(sha256(champ).hexdigest() == report["pins"]["champion"] == core.PIN,"Incumbent mismatch")
        require(sha256(graph).hexdigest() == report["pins"]["graph"],"Graph mismatch")
        require(experiment.digest(Path("simulator.py")) == report["pins"]["simulator"],"Simulator mismatch")
        require(experiment.digest(Path(experiment.__file__)) == report["pins"]["job"],"Job mismatch")
        core.core.init(str(root/"runtime"),json.loads(champ),graph)
        seen = set()
        for selected,labeled in zip(picked,rows,strict=True):
            cell = (selected["strict"],selected["bucket"])
            if cell not in seen:
                require(reference.label((selected,experiment.TAPES)) == labeled,"Exact held replay failed")
                seen.add(cell)
        audited = len(seen)
    else:
        require(not report["gate"] and "labels" not in report["files"],"Unexpected holdout results")
    return dict(report_sha256=experiment.digest(path), fit_menus=len(train), held_menus=len(picked),
                fresh_boards=experiment.BOARDS, exact_menu_replays=audited, passed=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    result = audit(a.input)
    save(a.output,result)
    print(result)
