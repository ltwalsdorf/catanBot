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
    stem=a.output/"challenger-91-route-delta"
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
          "decision":["turn","own_points","anchor_kind","anchor_outcomes","route_branches","anchor_projection"],
          "route_branch":["complete_executed_route","features","outcomes","anchor_category","route_receipt"],
          "outcome":["win","ending_point_margin","first_point_turn_offset_or_null","next_main_options"]}
    report["rollout_data"].update(anchor_projection=["stop_reason","executed_prefix","receipt"],receipt=["own_resource_vector","bank_resource_vector","points_without_road","road_holder","funded_kinds"])
    held=defaultdict(Counter)
    for _,offset,_,strict,e in rollout:
        if offset%5 or not e:continue
        turn,points,anchor,ref,options,projected=e
        group=f"{'conservative' if strict else 'mixed'}:{anchor}"
        for seq,z,br,category,receipt in options:
            award="same-road-award" if receipt[3]==projected[2][3] else "different-road-award"
            row=held[group+"::"+category+"::"+award]
            row["routes"]+=1
            row["route_higher_funded"]+=len(receipt[4])>len(projected[2][4])
            row["anchor_higher_funded"]+=len(projected[2][4])>len(receipt[4])
            row["changed_funded_types"]+=set(receipt[4])!=set(projected[2][4])
            row["changed_bank_stock"]+=receipt[1]!=projected[2][1]
            for r,name in enumerate(("wood","brick","sheep","wheat","ore")):
                row["net_"+name]+=receipt[0][r]-projected[2][0][r]
            for alt,b in zip(br,ref):
                row["tapes"]+=1
                row["route_wins"]+=alt[0];row["anchor_wins"]+=b[0]
                row["route_point_this_turn"]+=alt[2]==0;row["anchor_point_this_turn"]+=b[2]==0
                row["route_next_main_any_funding"]+=bool(alt[3]);row["anchor_next_main_any_funding"]+=bool(b[3])
    report["held_diagnostics_by_route_and_anchor"]={k:dict(v) for k,v in sorted(held.items())}
    report["fit_protocol"]={
        "held_out_board_offsets":"offset modulo 5 is zero; all seats per board grouped",
        "fit_outcome":"win plus .027 points margin; small secondary prediction of earlier first point only when champion was not known to also score",
        "route_definitions":"one/two bank trades or a new legal road, followed by a legal city or settlement",
        "deployment":"one point-route commitment per turn; stop if any action becomes illegal or exact win search overrides",
        "exact_prefix_check":"All matched projected paths checked in the actual engine with exact copied policy. Random draws, dev, and opponent decisions are unknown.",
        "normal_dice":"normal dice used in full-fit selection and all validation; same tapes only in continuation fitting",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
