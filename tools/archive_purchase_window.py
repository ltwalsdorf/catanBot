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
    stem=a.output/"challenger-87-purchase-window"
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
          "decision":["turn","hand_size","anchor_kind","features","paired_tapes"],
          "outcome":["win","ending_point_margin","cards_discarded_through_next_own_turn","next_main_options",
                     "next_main_first_action","same_turn_buy_count"]}
    held=defaultdict(Counter)
    for _,offset,_,strict,e in rollout:
        if offset%5 or not e:continue
        turn,hand,anchor,features,tapes=e
        group=f"{'conservative' if strict else 'mixed'}:{hand}:{anchor}"
        for tape in tapes:
            buy=tape["buy"]
            for alt in ("anchor","end_control","spend_control"):
                if alt not in tape:continue
                row=held[group+"::"+alt]
                other=tape[alt]
                row["tapes"]+=1
                row["buy_wins"]+=buy[0]
                row["other_wins"]+=other[0]
                row["both_win"]+=buy[0]*other[0]
                row["buy_discarded"]+=buy[2]
                row["other_discarded"]+=other[2]
                row["buy_next_main_any_funding"]+=bool(buy[3])
                row["other_next_main_any_funding"]+=bool(other[3])
                row["other_also_bought_same_turn"]+=other[5]>0
    report["held_diagnostics_by_hand_and_control"]={k:dict(v) for k,v in sorted(held.items())}
    report["fit_protocol"]={
        "held_out_board_offsets":"offset modulo 5 is zero; all seats per board grouped",
        "fit_outcome":"terminal wins plus .03 times final point margin; discard and funding are diagnostics only",
        "same_spend_control":"exact legal 4:1 bank action, if available and not duplicate by chosen category",
        "first_seven_projection":"first three non-focal rolls, current production and bank snapshot, no modeled trades/steals",
        "deployment":"if buy is chosen over the existing action, no other such substitution for 12 turns",
        "normal_dice":"normal independent dice used in all validation; common tapes are fit-only",
    }
    report["native"]=json.loads(a.native.read_text())
    report["audit"]=json.loads(a.audit.read_text())
    stem.with_suffix(".json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(report["raw_data"])

if __name__=="__main__":main()
