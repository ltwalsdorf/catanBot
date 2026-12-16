"""Factorial crossover of published strategy blocks, scored on actual game wins."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_v2 import parameters
from planning_winning_offer import policy
import train_discard_horizon as core
from train_planning_v2 import paired, save, scores

PARENT = "planning-winning-offer-55"
CHAMP = "planning-robust-evolution-70"
PIN = "be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
BLOCKS = (
    ("map", ("production", "diversity", "city_resources", "road_value", "road_reserve", "road_award")),
    ("deck", ("buy_value", "army", "robber")),
    ("market", ("trade", "trade_rival")),
)
KEYS = tuple(k for _, fields in BLOCKS for k in fields)


def configuration(champion, donor, bits):
    if (len(bits) != len(BLOCKS) or any(b not in "01" for b in bits)
            or len(KEYS) != len(set(KEYS))
            or set(KEYS) != set(champion["parameters"]) or set(KEYS) != set(donor["parameters"])):
        raise ValueError("Invalid factorial block partition")
    weights = dict(champion["parameters"])
    for bit, (_, fields) in zip(bits, BLOCKS):
        if bit == "1":
            weights.update({k: donor["parameters"][k] for k in fields})
    parameters(weights)
    return {**champion, "parameters": weights}


def pop(champion, donor):
    return {"".join(bits): configuration(champion, donor, "".join(bits))
            for bits in product("01", repeat=3)}


def effects(rows):
    """Across-board orthogonal treatment contrasts; not an independent test."""
    control = rows["000"]
    if set(rows) != {"".join(b) for b in product("01", repeat=3)}:
        raise ValueError("Incomplete factorial")
    if not control or any([v[0] for v in xs] != [v[0] for v in control]
                          or any(v[2] != 4 for v in xs) for xs in rows.values()):
        raise ValueError("Inconsistent factorial board panels")
    if any(v[3] for xs in rows.values() for v in xs):
        return None
    return {"+".join(BLOCKS[j][0] for j in cols):
            round(sum(((-1)**sum(bits[j]=="0" for j in cols))*scores(xs)["rate"]
                      for bits,xs in rows.items())/4, 8)
            for n in (1, 2, 3) for cols in combinations(range(3), n)}


def compare(labels, ordinary, strict, ref="000"):
    out = {}
    for label in labels:
        a = paired(ordinary[label], ordinary[ref])
        b = paired(strict[label], strict[ref])
        out[label] = {"ordinary": a, "strict": b,
                      "fitness": .78*a["gain"] + .22*b["gain"] + .20*min(0., b["gain"]),
                      "eligible": a["gain"] > 0 and b["gain"] >= -.055 and
                      not any(scores(panel[k])["unfinished"] for panel in (ordinary, strict) for k in (label,ref))}
    return out


def init(root, champ, graph):
    core.policy = policy
    core.init(root, champ, graph)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pages", type=Path, default=Path("docs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    catalog = {x["id"]: x for x in json.loads((a.pages/"bots.json").read_text())}
    model_bytes = {k: (a.pages/catalog[k]["path"]).read_bytes() for k in (CHAMP,PARENT,"graph-imitation")}
    digests = {k: sha256(v).hexdigest() for k,v in model_bytes.items()}
    if digests[CHAMP] != PIN:
        raise ValueError("Different released champion")
    champion, donor = (json.loads(model_bytes[k]) for k in (CHAMP,PARENT))
    configs = pop(champion, donor)
    if configs["111"]["parameters"] != donor["parameters"] or champion["architecture"] != donor["architecture"]:
        raise ValueError("Invalid donor")
    schedule = {"fit":(24847000,42,"strong"), "fit_strict":(24848000,24,"conservative"),
                "select":(24849000,72,"strong"), "select_strict":(24850000,36,"conservative"),
                "screen":(24851000,108,"strong"), "mirror":(24852000,256,"mirror"),
                "strong":(24853000,756,"strong")}
    meta = json.loads(json.dumps(dict(
        experiment="Historical champion modular factorial crossover with independent selection",
        ruleset="classic-knight-preroll-v1", incumbent=CHAMP, donor=PARENT, model_sha256=digests,
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        rules=dict(panels=schedule, blocks=BLOCKS, fit_finalists=2, focal_seats=4, six_opponent_orders=True,
                   normal_dice=True, prior_cross_match_controls=["000","011","100","111"], strong_opponents=[CHAMP,"graph-imitation","planning"],
                   strict="reject giving away net cards",screen_gain=.015,
                   mirror_lower_min=-.03,strong_gain=.02,strong_lower_min=0),
        configurations=configs)))
    report = json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(report.get(k) != v for k,v in meta.items()):
        raise ValueError("Incompatible checkpoint")
    if report.get("decision"):
        return
    raw = report.setdefault("raw", {})
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init,
          initargs=(str(a.pages/"runtime"),champion,model_bytes["graph-imitation"])) as pool:
        def sample(name, labels):
            if name not in raw:
                seed,n,mode = schedule[name]
                raw[name] = core.run(pool,[(k,configs[k]) for k in labels],
                                    seed,n,mode,name+"_partial",a.output,report)
                report[name] = {k:scores(xs) for k,xs in raw[name].items()}
                save(a.output,report)
                print(name, {k:v["wins"] for k,v in report[name].items()}, flush=True)
            return raw[name]
        fit, strict = sample("fit", configs), sample("fit_strict", configs)
        report["factorial_contrasts"] = {"ordinary":effects(fit),"strict":effects(strict)}
        report["fit_scores"] = ranking = compare([k for k in configs if k!="000"],fit,strict)
        roster = [k for k in sorted(ranking,key=lambda k:(-ranking[k]["fitness"],k))
                  if k in ("001","010","101","110") and ranking[k]["eligible"]][:2]
        report["finalists"]=roster
        if not roster:
            report["decision"]="reject: no novel crossover cleared the fit floor"
        else:
            finalists=["000","111",*roster]
            selected=compare(roster,sample("select",finalists),sample("select_strict",finalists))
            report["select_scores"]=selected
            survivors=[k for k in sorted(selected,key=lambda k:(-selected[k]["fitness"],k))
                       if selected[k]["eligible"] and selected[k]["ordinary"]["gain"]>=.012]
            if not survivors:
                report["decision"]="reject: crossover fit did not replicate"
            else:
                chosen=survivors[0]
                report.update(selected=chosen,candidate=configs[chosen],parameters=configs[chosen]["parameters"])
                def gate(name):
                    rows=sample(name,["000",chosen])
                    row=paired(rows[chosen],rows["000"])
                    report[name+"_paired"]=row
                    save(a.output,report)
                    clean=all(not scores(xs)["unfinished"] for xs in rows.values())
                    return row,clean
                s,clean=gate("screen")
                if not clean or s["gain"]<.015:
                    report["decision"]="reject: exploratory screen"
                else:
                    m,clean=gate("mirror")
                    if not clean or m["ci95"][0]<=-.03:
                        report["decision"]="reject: mirror guardrail"
                    else:
                        h,clean=gate("strong")
                        report["decision"]=("promote" if clean and h["gain"]>=.02 and h["ci95"][0]>0
                                            else "reject: independent strong panel")
    archive=a.output.with_suffix(".boards.json.gz")
    with archive.open("wb") as stream, gzip.GzipFile(fileobj=stream,mode="wb",filename="",mtime=0) as z:
        z.write(json.dumps(raw,sort_keys=True,separators=(",",":")).encode())
    report["raw_sha256"]=sha256(archive.read_bytes()).hexdigest()
    del report["raw"]
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    main()
