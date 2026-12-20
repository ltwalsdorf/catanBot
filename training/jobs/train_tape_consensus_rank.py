"""Test whether two independently labelled heads select better legal move edits."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from gzip import open as gzopen
from hashlib import sha256
import json
from os import getenv
from pathlib import Path
from subprocess import check_output

from train_expert_disagreement import fit, predict
import train_joint_project_gap_rank as reference
from train_planning_v2 import save

BASE = 45147000
BOARDS = 72
TAPES = 12
ARCHIVES = (414, 429)
MARGIN = .04
core = reference.core


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_fit():
    provenance, rows, prior_held = {}, [], set()
    for run in ARCHIVES:
        prefix = Path(f"experiments/challengers/{run}")
        path = prefix / "paired.fit-labels.json.gz"
        with gzopen(path) as f:
            batch = json.load(f)
        with gzopen(prefix / "paired.hold-census.json.gz") as f:
            prior_held.update(r["seed"] for r in json.load(f))
        provenance[str(run)] = {"archive": str(path), "sha256": digest(path), "menus": len(batch)}
        rows.extend(batch)
    if not rows or {r["seed"] for r in rows} & prior_held:
        raise ValueError("Ineligible fitting archives")
    if len({z for r in rows for z in r["position"]["tapes"]}) != sum(len(r["position"]["tapes"]) for r in rows):
        raise ValueError("Duplicate chance tape")
    if any(len(r["position"]["x"]) != 23 for r in rows):
        raise ValueError("Mismatched feature vocabulary")
    return provenance, rows, prior_held


def committee(rows):
    def subfit(half):
        packed = []
        for r in rows:
            p = r["position"]
            labels = p["rollouts"]
            mid = len(labels)//2
            if mid < 2 or len(labels) % 2:
                raise ValueError("Require equal tape halves")
            take = labels if half is None else labels[half*mid:(half+1)*mid]
            packed.append({"position": {**p, "rollouts": take}})
        return fit(packed)
    return {name: subfit(half) for name, half in (("pooled",None), ("first",0), ("second",1))}


def rowkey(r):
    return r["seed"], r["seat"], r["bucket"]


def evaluate(rows, model):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["strict"],r["bucket"])].append(r)
    counts = {str(s):dict(menus=0,pairs=0,consensus_edits=0,pooled_edits=0,matched_edits=0,exclusive=0,
                         wins={h:[0,0] for h in ("anchor","always","pooled","matched","consensus")}, cells={})
              for s in (0,1)}
    for (strict,bucket),rs in sorted(groups.items()):
        out = counts[str(int(strict))]
        scores = {rowkey(r): {h:predict(m,r["position"]["x"]) for h,m in model.items()} for r in rs}
        edit = {rowkey(r) for r in rs if min(scores[rowkey(r)].values()) >= MARGIN}
        order = sorted(scores,key=lambda k:(-scores[k]["pooled"],k))
        same_budget = set(order[:len(edit)])
        pooled = {k for k in scores if scores[k]["pooled"] >= MARGIN}
        out["cells"][bucket] = dict(consensus=len(edit),matched=len(same_budget),pooled=len(pooled))
        out["menus"] += len(rs)
        out["consensus_edits"] += len(edit)
        out["matched_edits"] += len(same_budget)
        out["pooled_edits"] += len(pooled)
        out["exclusive"] += len(edit-same_budget)
        for r in rs:
            k = rowkey(r)
            labels = r["position"]["rollouts"]
            out["pairs"] += len(labels)
            for i,ab in enumerate(labels):
                for head,use in dict(anchor=False,always=True,pooled=k in pooled,
                                     matched=k in same_budget,consensus=k in edit).items():
                    out["wins"][head][int(i >= len(labels)//2)] += ab[use][0]
    return counts


def clears_gate(result):
    for r in result.values():
        w = r["wins"]
        if r["exclusive"] < 4 or sum(w["consensus"]) < max(map(sum,(w[k] for k in w if k!="consensus")))+2:
            return False
        if any(c < max(a,m) for c,a,m in zip(w["consensus"],w["anchor"],w["matched"],strict=True)):
            return False
    return True


def jobs():
    return [(BASE+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=int(getenv("CATAN_WORKERS","7")))
    a = p.parse_args()
    path = a.output
    path.parent.mkdir(parents=True,exist_ok=True)
    prov,tr,old_hold = load_fit()
    if set(range(BASE,BASE+BOARDS)) & (old_hold | {r["seed"] for r in tr}):
        raise ValueError("Fresh holdout overlaps an archive")
    model = committee(tr)
    d = Path("docs")
    catalog = {r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph = [(d/catalog[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest() != core.PIN:
        raise ValueError("Wrong incumbent")
    model_path = path.with_suffix(".model.json")
    save(model_path,model)
    report = dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=BASE,boards=BOARDS,
                  tapes=TAPES,margin=MARGIN,provenance=prov,sources=len(jobs()),
                  pins=dict(job=digest(Path(__file__)),champion=core.PIN,simulator=digest(Path("simulator.py")),
                            graph=sha256(graph).hexdigest()),files={"model":digest(model_path)},gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(champ),graph)) as pool:
        census = list(pool.map(reference.census,jobs(),chunksize=2))
        report["files"]["census"] = core.write_raw(path.with_suffix(".census.json.gz"),census)
        chosen = reference.select(census,"hold")
        report["coverage"] = reference.coverage(census)
        print("Coverage",report["coverage"],"menus",len(chosen),flush=True)
        if chosen:
            held = list(pool.map(reference.label,((r,TAPES) for r in chosen),chunksize=1))
            report["files"]["labels"] = core.write_raw(path.with_suffix(".labels.json.gz"),held)
            report["results"] = evaluate(held,model)
            report["gate"] = clears_gate(report["results"])
            report["decision"] = "Queue 1008-game performance evaluation" if report["gate"] else "Tape consensus did not clear diagnostic gate"
        else:
            report["decision"] = "Insufficient holdout coverage"
    save(path,report)
    print(report["decision"], report.get("results"),flush=True)


if __name__ == "__main__":
    main()
