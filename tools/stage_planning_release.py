"""Prepare Pages only after a completed, qualifying planning experiment."""
import argparse
import json
from pathlib import Path
from shutil import copy2


def load_js(path):
    source=path.read_text()
    a=source.index('export const BENCHMARKS = [')+len('export const BENCHMARKS = ')
    value,end=json.JSONDecoder().raw_decode(source[a:])
    return source[:a],value,source[a+end:]

def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")

def pp(x):
    return round(100*x,2)

def diff(x):
    return f"{x*100:+.2f}"

def stage(pages, engine_file, report_path, report_url, ident, label):
    report=json.loads(report_path.read_text())
    primary=report.get("mixed")
    guard=report.get("direct")
    if (report.get("decision")!="promote" or not primary or not guard or
        primary["boards"]<756 or not primary["paired"]["ci95"][0]>0 or
        primary["paired"]["gain"]<0.02 or not guard["paired"]["ci95"][0]>-0.03):
        raise ValueError("The candidate has not passed the release gates")
    if any(r["unfinished"] for panel in (primary,guard) for r in panel["summary"].values()):
        raise ValueError("Unfinished games")
    target=pages/"models"/(ident+".json")
    if target.exists(): raise ValueError("Model ID must be new")
    dump(target,{"architecture":"planning-v2","parameters":report["parameters"],
                 "experiment":report_url})
    catalog=pages/"bots.json"
    bots=json.loads(catalog.read_text())
    bots.append({"id":ident,"name":label,"group":"Trained models","kind":"planning-v2",
                 "path":"./models/"+ident+".json",
                 "description":"Learned build, development, trade and award priorities from complete simulated games."})
    dump(catalog,bots)
    copy2(engine_file,pages/"runtime"/"planning_v2.py")
    py=pages/"runtime"/"browser_game.py"
    source=py.read_text()
    snippet='''            else:
                from browser_tensor import install'''
    replacement='''            elif model_paths[bot_id].endswith(".json"):
                from planning_v2 import LearnedPlanningBot, parameters
                model_path = Path(model_paths[bot_id])
                if model_path.stat().st_size > 8192:
                    raise ValueError("Planning model metadata exceeds the size limit")
                payload = json.loads(model_path.read_text(encoding="utf-8"))
                if payload.get("architecture") != "planning-v2":
                    raise ValueError("Planning model architecture is not supported")
                bots.append(LearnedPlanningBot(bot_seed, seat, parameters(payload["parameters"])))
            else:
                from browser_tensor import install'''
    if 'model_paths[bot_id].endswith(".json")' not in source:
        if snippet not in source: raise ValueError("Unexpected Python worker contract")
        py.write_text(source.replace(snippet,replacement,1))
    js=pages/"game-worker.js"
    source=js.read_text()
    if "planning_v2.py" not in source:
        source=source.replace("'strategy_policy.py','browser_tensor.py'", "'strategy_policy.py','planning_v2.py','browser_tensor.py'")
        source=source.replace("encodeURIComponent(bot.id)+'.npz'","encodeURIComponent(bot.id)+(bot.kind==='planning-v2'?'.json':'.npz')")
        source=source.replace("    if (files.length && !numpy)","    const needsNumpy=files.some(bot=>bot.kind!=='planning-v2');\n    if (needsNumpy && !numpy)")
        source=source.replace("    if (files.length) await numpy;","    if (needsNumpy) await numpy;")
        if "planning_v2.py" not in source or "if (needsNumpy) await numpy;" not in source: raise ValueError("Unexpected game worker contract")
        js.write_text(source)
    assembly=pages/"tools"/"assemble.py"
    source=assembly.read_text()
    prior='if not entry.get("path")]'
    after='if not entry.get("path") or entry.get("kind") == "planning-v2"]'
    if prior in source:
        source=source.replace(prior,after,1)
        source=source.replace('        load_model(Path(path).read_bytes())',
                              '        if row.get("kind") != "planning-v2":' + chr(10)
                              + '            load_model(Path(path).read_bytes())',1)
        assembly.write_text(source)
    view=pages/"view-data.js"
    prefix,data,suffix=load_js(view)
    mixed=next(group for group in data if group["key"]=="mixed")
    ca,fp=(primary["summary"][k] for k in ("candidate","frozen"))
    dc=guard["summary"]["candidate"]
    pair=primary["paired"]
    mixed["points"].append({
        "label":label,"short":ident.replace("planning-outcome-","Outcome "),
        "note":f"Released after matched held-out evaluation: {diff(pair['gain'])} percentage points vs frozen planning (paired 95% CI {diff(pair['ci95'][0])} to {diff(pair['ci95'][1])}). Also won {dc['wins']:,}/{dc['games']:,} games in the separate test against three frozen planning bots.",
        "wins":ca["wins"],"games":ca["games"],"interval":list(map(pp,ca["ci95"])),
        "source":report_url,"boardStart":primary["panel_start"],"boards":primary["boards"],
        "control":{"label":"Frozen planning","wins":fp["wins"],"games":fp["games"],"interval":list(map(pp,fp["ci95"]))},
    })
    mixed["selected"]=len(mixed["points"])-1
    view.write_text(prefix+json.dumps(data,ensure_ascii=False,indent=2)+suffix)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for a in ("pages","engine","report"): p.add_argument("--"+a,type=Path,required=True)
    for a in ("report-url","id","label"): p.add_argument("--"+a,required=True)
    a=p.parse_args()
    stage(a.pages,a.engine,a.report,a.report_url,a.id,a.label)
