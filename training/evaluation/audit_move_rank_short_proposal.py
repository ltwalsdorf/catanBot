"""Audit frozen heads on fully independent replicated source positions."""
from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from fit_dense_value import CONTROL, PIN
from planning_move_rank_short_proposal import ARCH, NAMES, SHORT_GAIN, TERMINAL_FLOOR, select, settings
from train_planning_v2 import save


def effect(rows, key, half=None):
    out = []
    for r in rows:
        if not r["edits"]:
            continue
        vals = r[key]
        if half is not None:
            n = len(vals) // 2
            vals = vals[n * half:n * (half + 1)]
        out.append(mean(vals))
    return mean(out) if out else 0.


def summarize(rows):
    return dict(contexts=len(rows), edits=sum(r["edits"] for r in rows),
                edited_boards=len({r["seed"] for r in rows if r["edits"]}),
                edit_actions=dict(Counter(r["change"] for r in rows if r["edits"])),
                terminal_delta=effect(rows,"terminal"), near_delta=effect(rows,"near"),
                terminal_halves=[effect(rows,"terminal",h) for h in (0,1)],
                near_halves=[effect(rows,"near",h) for h in (0,1)])


def main():
    p = ArgumentParser(description=__doc__)
    for k in ("fit", "source-summary", "data", "output", "model"):
        p.add_argument("--"+k, required=True, type=Path)
    a = p.parse_args()
    d = json.loads(a.source_summary.read_bytes())
    raw = a.data.read_bytes()
    if sha256(raw).hexdigest()!=d["raw_sha256"] or d["meta"]["seed"]!=30447000:
        raise ValueError("Expected sealed independent source cohort")
    fit_bytes = a.fit.read_bytes()
    if sha256(fit_bytes).hexdigest() != "b9a84495d38482f6939546c0fbabc5cceff694900fcbaaccd139617c756fc696":
        raise ValueError("Expected frozen Challenger 284 heads")
    fit = json.loads(fit_bytes)
    if tuple(fit["features"])!=NAMES or tuple(d["meta"]["features"])!=NAMES:
        raise ValueError("Feature mismatch")
    heads = settings(fit)
    docs=Path("docs")
    catalog={r["id"]:r for r in json.loads((docs/"bots.json").read_bytes())}
    champ=(docs/catalog[CONTROL]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Unexpected champion")
    candidate=dict(json.loads(champ),architecture=ARCH,
                   move_rank={k:fit[k] for k in ("short_coefficients","terminal_coefficients")})
    source=json.loads(gzip.decompress(raw))
    report=dict(candidate=candidate,fit_sha256=sha256(fit_bytes).hexdigest(),
                dataset_sha256=d["raw_sha256"],seed=d["meta"]["seed"],
                frozen_gates=dict(short_gain=SHORT_GAIN,terminal_floor=TERMINAL_FLOOR,
                    support="12 edited boards per regime; both tape halves positive near-term and nonnegative terminal per regime"),
                panels={})
    saved={}
    for method,guard in (("guarded",True),("short_only",False)):
        rows=[]
        for r in source:
            if r["target"]!="economic" or not (p:=r["position"]):
                continue
            options=p["actions"]
            selection=select([act["features"] for act in options],heads,guard)
            first,chosen=options[0],options[selection]
            if len(chosen["tapes"])!=len(first["tapes"]) or len(first["tapes"])!=16:
                raise ValueError("Incomplete paired label")
            delta=list(zip(chosen["tapes"],first["tapes"]))
            rows.append(dict(seed=r["seed"],seat=r["seat"],strict=r["strict"],order=r["order"],
                stratum=r["stratum"],index=selection,edits=bool(selection),change=f'{first["action"][0]} -> {chosen["action"][0]}',
                terminal=[x[0]-y[0] for x,y in delta],near=[x[2]-y[2] for x,y in delta]))
        report["panels"][method] = {name:summarize([r for r in rows if r["strict"]==strict])
                                    for name,strict in (("ordinary",False),("strict",True))}
        saved[method]=rows
    report["guard_differences"]=sum(x["index"]!=y["index"]
                                       for x,y in zip(saved["guarded"],saved["short_only"]))
    report["choices"]=saved
    report["eligible_for_screen"]=all(p["edited_boards"]>=12 and min(p["near_halves"])>0 and
                                      min(p["terminal_halves"])>=0
                                      for p in report["panels"]["guarded"].values())
    save(a.output,report)
    a.model.write_text(json.dumps(candidate,sort_keys=True,separators=(",",":"))+"\n")
    print(json.dumps({k:report[k] for k in ("panels","guard_differences","eligible_for_screen")},indent=2))


if __name__=="__main__":
    main()
