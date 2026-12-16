"""Use the frozen graph student only for selected legal placement phases."""
from planning_graph_student import ARCH as STUDENT, GraphStudentBot, policy as student

ARCH="planning-graph-phase-v1"
BUCKETS=("setup_settlement","setup_road","main_road","main_point")

def bucket(v,a):
    return v.phase if v.phase.startswith("setup") else ("main_road" if a.kind=="road" else "main_point")

class GraphPhaseBot(GraphStudentBot):
    def choose(self,v):
        a=super().choose(v)
        if self.student_info and bucket(v,a) not in self.phases:
            old,_,gain,n=self.student_info
            self.student_info=(old,old,gain,n)
            return old
        return a

def policy(seed,seat,cfg):
    if cfg.get("architecture")!=ARCH:return student(seed,seat,cfg)
    phases=cfg["graph_phases"]
    if not isinstance(phases,list) or not phases or any(x not in BUCKETS for x in phases) or len(set(phases))!=len(phases):
        raise ValueError("Invalid graph phase selector")
    bot=student(seed,seat,{**cfg,"architecture":STUDENT})
    bot.__class__=GraphPhaseBot
    bot.phases=tuple(phases)
    return bot
