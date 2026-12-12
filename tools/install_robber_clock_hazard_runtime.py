"""Install only the dependencies of the hazard-aware robber factory."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

MODULES=("planning_spend_frontier","planning_robber_clock","planning_robber_clock_hazard")

def install(pages,source):
    for name in MODULES:
        copy2(source/(name+".py"),pages/"runtime"/(name+".py"))
    sequence=",".join("'"+name+".py'" for name in MODULES)
    edit(pages/"game-worker.js",[("'planning_winning_offer.py','browser_tensor.py'",
         "'planning_winning_offer.py',"+sequence+",'browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_winning_offer import policy","from planning_robber_clock_hazard import policy")])

if __name__=="__main__":
    p=ArgumentParser();p.add_argument("--pages",type=Path,required=True);p.add_argument("--source",type=Path,required=True)
    a=p.parse_args();install(a.pages,a.source)
