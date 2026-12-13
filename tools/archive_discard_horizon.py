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
    stem="challenger-63-discard-horizon"
    def write(s,data):
        f=a.output/(stem+s)
        raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
        if s.endswith(".gz"):raw=gzip.compress(raw,compresslevel=9,mtime=0)
        f.write_bytes(raw)
        return {"path":str(f),"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
    fit=r.pop("fit_rows")
    by_delay=defaultdict(Counter)
    for _,_,_,_,decision in fit:
        if decision is None:continue
        tally=by_delay[str(decision[6])]
        for _,alternative,anchor in decision[5]:
            tally["pairs"]+=1
            for label,outcome in (("alternative",alternative),("anchor",anchor)):
                tally[label+"_wins"]+=outcome[0]
                value,available,steal,actions=outcome[2]
                tally[label+"_first_city_legal"]+=available is not None and "city" in available
                tally[label+"_first_settlement_legal"]+=available is not None and "settlement" in available
                tally[label+"_built_point"]+=any(a[1] in ("city","settlement") for a in actions)
                tally[label+"_immediate_theft_delta"]+=steal
    r["fit"]["diagnostic_by_delay"]=by_delay
    boards={k:r.pop(k) for k in ("train_boards_raw","strict_train_boards_raw","screen_boards_raw")}
    for group in ("conservative","strong","mirror"):
        if group in r:boards[group]=r[group].pop("results")
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    r["data_schema"]={
      "fit_row":["board_seed","board_index","focal_seat","conservative","decision_or_null"],
      "decision":["turn","feature_delta","preliminary_score_gap","anchor_discard","alternative_discard","tapes","rolls_until_next_main","private_focal_simulated_hand"],
      "tape":["dice_seed","legal_alternative_outcome","legal_anchor_outcome"],
      "outcome":["focal_win","final_points_margin","near_term_position"],
      "near_term_position":["value","legal_build_types_first_main","immediate_steal_net_cards","taken_builds"],
      "taken_builds_row":["turns_since_first_main","kind","args"],
      "board_row":["board_seed","focal_wins","games","unfinished","sum_focal_final_points"],
      "note":"Hands are synthetic self-play training data. The policy sees its own cards only."}
    r["raw_data"]={"fit":write(".pairs.json.gz",fit),"tournaments":write(".boards.json.gz",boards)}
    f=a.output/(stem+".json")
    f.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print(f, json.dumps(r["raw_data"]))

if __name__=="__main__":main()
