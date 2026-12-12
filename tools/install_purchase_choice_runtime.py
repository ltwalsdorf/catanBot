"""Install the public spending-feature helpers and fitted action-value adapter."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

def install(pages,source):
    for name in ("planning_spend_frontier.py","planning_purchase_choice.py"):
        copy2(source/name,pages/"runtime"/name)
    edit(pages/"game-worker.js",[("'planning_winning_offer.py','browser_tensor.py'",
         "'planning_winning_offer.py','planning_spend_frontier.py','planning_purchase_choice.py','browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_winning_offer import policy","from planning_purchase_choice import policy")])

if __name__=="__main__":
    p=ArgumentParser();p.add_argument("--pages",type=Path,required=True);p.add_argument("--source",type=Path,required=True)
    a=p.parse_args();install(a.pages,a.source)
