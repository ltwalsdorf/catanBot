"""Layer fitted trade acceptance over the deployed Winning Offer 55 runtime."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_snake_runtime import edit

def install(pages,source):
    copy2(source,pages/"runtime"/source.name)
    edit(pages/"game-worker.js", [("'planning_winning_offer.py','browser_tensor.py'",
                                   "'planning_winning_offer.py','planning_learned_quote.py','browser_tensor.py'")])
    for f in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/f,[("from planning_winning_offer import policy","from planning_learned_quote import policy")])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
