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
    stem="challenger-75-purchase-choice"
    def write(s,data):
        f=a.output/(stem+s)
        raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
        if s.endswith(".gz"):raw=gzip.compress(raw,compresslevel=9,mtime=0)
        f.write_bytes(raw)
        return {"path":str(f),"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
    fit=r.pop("fit_rows")
    boards={k:r.pop(k) for k in ("train_boards_raw","strict_train_boards_raw","screen_boards_raw")}
    for group in ("conservative","strong","mirror"):
        if group in r:boards[group]=r[group].pop("results")
    r["audit"]=json.loads(a.audit.read_text())
    r["native"]=json.loads(a.native.read_text())
    r["data_schema"]={
      "fit_row":["board_seed","board_index","focal_seat","conservative","matched_choice_or_null"],
      "matched_choice":["turn","public_feature_differences","prior_difference","anchor","alternative","paired_outcomes"],
      "paired_outcomes":["dice_tape_seed","alternative_outcome","anchor_outcome"],
      "outcome":["win","final_score_margin","two_turn_public_vp_gain_actions_and_finish_turn"],
      "board_row":["board_seed","wins","games","unfinished","sum_focal_points"],
      "note":"Paired choices begin at the same legal state; fixed tapes are fit-only. No private opponent observation enters the features."}
    r["raw_data"]={"fit":write(".pairs.json.gz",fit),"tournaments":write(".boards.json.gz",boards)}
    f=a.output/(stem+".json")
    f.write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
    print(f, json.dumps(r["raw_data"]))

if __name__=="__main__":main()
