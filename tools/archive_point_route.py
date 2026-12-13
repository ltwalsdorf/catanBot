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
    stem=a.output/"challenger-90-point-route"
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
          "decision":["turn","own_points","anchor_kind","anchor_outcomes","route_branches"],
          "route_branch":["complete_executed_route","features","outcomes"],
          "outcome":["win","ending_point_margin","first_point_turn_offset_or_null","next_main_options"]}
    held=defaultdict(Counter)
    for _,offset,_,strict,e in rollout:
        if offset%5 or not e:continue
        turn,points,anchor,ref,options=e
        group=f"{'conservative' if strict else 'mixed'}:{anchor}"
        for seq,z,br in options:
            row=held[group+"::"+"/".join(x[0] for x in seq)]
            for alt,b in zip(br,ref):
                row["tapes"]+=1
                row["route_wins"]+=alt[0];row["anchor_wins"]+=b[0]
                row["route_point_this_turn"]+=alt[2]==0;row["anchor_point_this_turn"]+=b[2]==0
                row["route_next_main_any_funding"]+=bool(alt[3]);row["anchor_next_main_any_funding"]+=bool(b[3])
    report["held_diagnostics_by_route_and_anchor"]={k:dict(v) for k,v in sorted(held.items())}
    report["fit_protocol"]={
        "held_out_board_offsets":"offset modulo 5 is zero; all seats per board grouped",
        "fit_outcome":"win plus .027 points margin; small secondary prediction of earlier first point",
        "route_definitions":"one/two bank trades or a new legal road, followed by a legal city or settlement",
        "deployment":"one point-route commitment per turn; stop if any action becomes illegal or exact win search overrides",
        "normal_dice":"normal dice used in full-fit selection and all validation; same tapes only in continuation fitting",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
