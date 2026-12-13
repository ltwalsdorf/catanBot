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
    assert len(rollout)==report["fit_diagnostics"]["games"]
    a.output.mkdir(exist_ok=True)
    stem=a.output/"challenger-93-robber-market"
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
          "decision":["turn","own_points","anchor","anchor_outcomes","choices","legal_alternatives_count"],
          "choice":["action_kind_and_args","features","outcomes"],
          "outcome":["win","ending_point_margin","first_point_turn_offset_or_null","resource_cards_gained_by_seat_next_lap","trade_legs_by_seat_next_lap"]}
    held=defaultdict(Counter)
    for _,offset,p,strict,e in rollout:
        if offset%5 or not e:continue
        turn,points,anchor,ref,options,opportunities=e
        for action,f,br in options:
            group="same-tile" if anchor[1][0]==action[1][0] else "same-victim" if anchor[1][1]==action[1][1] else "different-victim-and-tile"
            row=held[("conservative" if strict else "mixed")+":"+group]
            for alt,b in zip(br,ref):
                row["tapes"]+=1
                row["alternative_wins"]+=alt[0];row["anchor_wins"]+=b[0]
                row["alternative_point_this_turn"]+=alt[2]==0;row["anchor_point_this_turn"]+=b[2]==0
                row["focal_cards_gained_delta_next_lap"]+=alt[3][p]-b[3][p]
                row["rival_cards_gained_delta_next_lap"]+=sum(alt[3])-sum(b[3])-(alt[3][p]-b[3][p])
                row["focal_trades_delta_next_lap"]+=alt[4][p]-b[4][p]
    report["held_diagnostics_by_change"]={k:dict(v) for k,v in sorted(held.items())}
    report["fit_protocol"]={
        "held_out_board_offsets":"offset modulo 5 is zero; all seats per board grouped",
        "fit_outcome":"win plus .025 points margin; one variant also predicts faster first point",
        "choices":"up to three distinct legal alternatives: market score, same victim, and an exploratory option from the top ten by champion heuristic",
        "deployment":"only at active-seat robber placement, never interrupt the exact winning planner",
        "normal_dice":"normal dice used in full-fit selection and all validation; same tapes only in continuation fitting",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
