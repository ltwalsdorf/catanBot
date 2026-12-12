"""Compress exact paired rows; keep all candidate weights and metrics inspectable."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

def main():
    p=ArgumentParser(description=__doc__)
    for name in ("input","audit","native","output"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.input.read_text())
    assert report.get("decision") and not report["smoke"]
    rows={}
    original=json.loads(a.input.read_text())
    for k in tuple(report):
        if k.endswith("_boards_raw"):rows[k[:-11]]=report.pop(k)
        elif isinstance(report[k],dict) and "results" in report[k]:
            report[k].pop("results")
    assert {"train","strict_train","screen"} <= rows.keys()
    for mode in ("conservative","mirror","strong"):
        if mode in original:rows[mode]=original[mode]["results"]
    rollout=report.pop("rollout_samples")
    assert len(rollout)==report["fit_diagnostics"]["rows"]
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-83-neural-purchase"
    blob=gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    path=stem.with_suffix(".boards.json.gz")
    path.write_bytes(blob)
    report["raw_data"]={"path":str(path),"bytes":len(blob),"sha256":sha256(blob).hexdigest(),
                        "columns":["board_seed","wins","games","unfinished","focal_points_sum"]}
    fit_bytes=gzip.compress(json.dumps(rollout,separators=(",",":")).encode(),compresslevel=9,mtime=0)
    fit_path=stem.with_suffix(".rollouts.json.gz")
    fit_path.write_bytes(fit_bytes)
    report["rollout_data"]={"path":str(fit_path),"bytes":len(fit_bytes),"sha256":sha256(fit_bytes).hexdigest(),
          "columns":["board_seed","board_offset","focal_seat","strict","decision_or_null"],
          "decision":["anchor_kind","alternative_kind","turn","anchor_features","alternative_features","tapes"],
          "tape":["anchor_outcome","alternative_outcome"],
          "outcome":["win","ending_point_margin","points_through_two_following_own_turns"]}
    held=defaultdict(Counter)
    for _,offset,_,strict,e in rollout:
        if offset%5 or not e:continue
        group=f"{'conservative' if strict else 'mixed'}:{e[0]}->{e[1]}"
        held[group]["contexts"]+=1
        for anchor,alt in e[5]:
            held[group][{(0,0):"neither",(0,1):"alternative_only",(1,0):"anchor_only",(1,1):"both"}[anchor[0],alt[0]]]+=1
    report["board_held_outcome_agreement"]={
        k:{n:v[n] for n in ("contexts","neither","alternative_only","anchor_only","both")}
        for k,v in sorted(held.items())}
    report["fit_protocol"]={
        "held_out_board_offsets":"offset modulo 5 is zero; both regimes and all seats grouped by board",
        "auxiliary_weight":.44,"hidden_units":8,"activation":"tanh","optimizer":"full-batch gradient descent",
        "regularization":"linear ridge .17; hidden .036, bias .014, heads .07",
        "fit_only_dice_tapes_per_pair":2,"early_target":"point gain through the second following own turn or at an earlier game end",
        "selector":"mixed + conservative paired-playing fit win rate (70:30), then mean score; linear ablation cannot advance",
        "overrides":"same legal observation, compare best heuristic candidate per alternate action type",
        "protected":"certified lines, commitments, certified quotes, open player trades, preroll and setup",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
