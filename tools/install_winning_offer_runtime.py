"""Install the committed proof chain and public-information winning quote policy."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from install_commit_finish_runtime import install as earlier,edit

def install(pages,source):
    earlier(pages,source.with_name("planning_commit_finish.py"))
    copy2(source,pages/"runtime"/source.name)
    edit(pages/"game-worker.js", [("'planning_commit_finish.py','browser_tensor.py'",
                                   "'planning_commit_finish.py','planning_winning_offer.py','browser_tensor.py'")])
    for f in ("runtime/browser_game.py","tools/calibrate_opponents.py"):
        edit(pages/f,[("from planning_commit_finish import policy","from planning_winning_offer import policy")])

if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    a=p.parse_args()
    install(a.pages,a.source)
