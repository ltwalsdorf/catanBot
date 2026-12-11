"""Stage backward-compatible browser support; do not publish unqualified models."""
import argparse
from pathlib import Path
from shutil import copy2


def edit(path, replacements):
    source=path.read_text()
    for before,after in replacements:
        if after in source:continue
        if source.count(before)!=1:raise ValueError(f"Unexpected contract: {path}")
        source=source.replace(before,after)
    path.write_text(source)


def install(pages,source):
    for name in ("planning_synergy","planning_cards","planning_trade"):
        copy2(source/(name+".py"),pages/"runtime"/(name+".py"))
    worker=pages/"game-worker.js"
    edit(worker,[
        ("'strategy_policy.py','planning_v2.py','browser_tensor.py'","'strategy_policy.py','planning_v2.py','planning_cards.py','planning_trade.py','planning_synergy.py','browser_tensor.py'"),
        ("(bot.kind==='planning-v2'?'.json':'.npz')","(bot.path.endsWith('.json')?'.json':'.npz')"),
        ("files.some(bot=>bot.kind!=='planning-v2')","files.some(bot=>!bot.path.endsWith('.json'))"),
    ])
    browser=pages/"runtime"/"browser_game.py"
    edit(browser,[
        ('                from planning_v2 import LearnedPlanningBot, parameters\n','                from planning_synergy import policy\n'),
        ('''                if payload.get("architecture") != "planning-v2":
                    raise ValueError("Planning model architecture is not supported")
                bots[seat] = LearnedPlanningBot(bot_seed, seat, parameters(payload["parameters"]))''',
         '                bots[seat] = policy(bot_seed, seat, payload)'),
    ])
    calibration=pages/"tools"/"calibrate_opponents.py"
    edit(calibration,[
        ('''        from planning_v2 import LearnedPlanningBot, parameters
        data = json.loads(filename.read_text())
        if data["architecture"] != "planning-v2":
            raise ValueError(f"Unknown checkpoint architecture: {filename}")
        return LearnedPlanningBot, parameters(data["parameters"])''',
         '''        from planning_synergy import policy
        return policy, json.loads(filename.read_text())'''),
    ])
    assembler=pages/"tools"/"assemble.py"
    edit(assembler,[
        ('if not entry.get("path") or entry.get("kind") == "planning-v2"]',
         'if not entry.get("path") or entry["path"].endswith(".json")]'),
        ('if row.get("kind") != "planning-v2":','if not row["path"].endswith(".json"):'),
    ])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
