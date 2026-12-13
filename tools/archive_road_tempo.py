"""Archive the exact fit decisions, independent game rows, and a concise report."""
import argparse,gzip,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.input.read_text())
    assert r.get("decision") and not r["smoke"]
    a.output.mkdir(exist_ok=True)
    stem="challenger-66-road-tempo"
    def write(s,data):
        f=a.output/(stem+s)
        raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
        if s.endswith(".gz"):raw=gzip.compress(raw,compresslevel=9,mtime=0)
        f.write_bytes(raw)
        return {"path":str(f),"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
    fit=r.pop("fit_rows")
    move_pairs=defaultdict(Counter)
    horizon=defaultdict(Counter)
    for _,_,_,_,decision in fit:
        if decision is None:continue
        tally=move_pairs[decision[3][0]+"_to_"+decision[4][0]]
        for _,alternative,anchor in decision[5]:
            tally["pairs"]+=1
            for label,outcome in (("alternative",alternative),("anchor",anchor)):
                tally[label+"_wins"]+=outcome[0]
                near=outcome[2]
                horizon[label]["held_turn_1"]+=near[3]
                horizon[label]["held_turn_2"]+=near[4]
                horizon[label]["gained_or_held"]+=near[1] is not None
                horizon[label]["lost"]+=near[2] is not None
                horizon[label]["followup_build_ready"]+=near[5] is not None
    r["fit"]["diagnostic_horizon_counts"]=horizon
    r["fit"]["diagnostic_action_pair_counts"]=move_pairs
    boards={k:r.pop(k) for k in ("train_boards_raw","strict_train_boards_raw","screen_boards_raw")}
    for group in ("conservative","strong","mirror"):
        if group in r:boards[group]=r[group].pop("results")
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    r["data_schema"]={
      "fit_row":["board_seed","board_index","focal_seat","conservative","decision_or_null"],
      "decision":["turn","feature_delta","score_gap","anchor","alternative","tapes","road_distance"],
      "tape":["dice_seed","legal_alternative_outcome","legal_anchor_outcome"],
      "outcome":["focal_win","final_points_margin","near_term_position"],
      "near_term_position":["target_value","first_absolute_turn_gain_or_held","first_absolute_turn_loss",
                            "held_at_next_own_turn","held_at_second_own_turn","first_legal_city_or_settlement","followup_actions"],
      "board_row":["board_seed","focal_wins","games","unfinished","sum_focal_final_points"],
      "note":"Near-term build labels count follow-up actions, not the choice that started the pair."}
    r["raw_data"]={"fit":write(".pairs.json.gz",fit),"tournaments":write(".boards.json.gz",boards)}
    f=a.output/(stem+".json")
    f.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print(f, json.dumps(r["raw_data"]))

if __name__=="__main__":main()
