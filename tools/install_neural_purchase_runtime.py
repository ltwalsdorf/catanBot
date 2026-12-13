"""Install the neural purchase policy above the exact winner search."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

def install(pages,source):
    copy2(source,pages/"runtime"/source.name)
    copy2(source.with_name("planning_action_value.py"),pages/"runtime"/"planning_action_value.py")
    edit(pages/"game-worker.js",[("'planning_winning_offer.py','browser_tensor.py'",
         "'planning_winning_offer.py','planning_neural_purchase.py','planning_action_value.py','browser_tensor.py'")])
    for p in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/p,[("from planning_winning_offer import policy","from planning_neural_purchase import policy")])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
