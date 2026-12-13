"""The existing simulation engine, exposed to the browser's game worker."""
import json
from pathlib import Path
from math import sqrt
from types import SimpleNamespace

from board import CENTERS, EDGES, POINTS, RESOURCES, TILES
from run import Bot, Simulation, freeze
from simulator import Action, SEATS, longest_road
from weighted_bot import PLANNING_WEIGHTS, TUNED_WEIGHTS, WeightedBot, Weights

BASELINES = [
    ("scripted", "Scripted baseline", "Rules-based original opponent", None, False),
    ("weighted", "Original weighted", "Unmodified weighted policy", Weights(), True),
    ("tuned", "Tuned weighted", "Tuned placement, building, and trade weights", TUNED_WEIGHTS, True),
    ("planning", "Frozen planning", "Strategic reference used in benchmarks", PLANNING_WEIGHTS, True),
    ("planning-no-tracker", "Planning (no hand tracker)", "Frozen planning without opponent hand estimates", PLANNING_WEIGHTS, False),
    ("expansion", "Expansion-focused", "Fixed mixed-tournament opponent", Weights(expansion=1.6, development=2, trading=2), False),
    ("development", "Dev-card-focused", "Fixed mixed-tournament opponent", Weights(expansion=0.3, development=5, trading=0), False),
]
BASELINE_BY_ID = {row[0]: row for row in BASELINES}
LABELS = {"settlement":"Build settlement", "city":"Upgrade to city", "road":"Build road",
          "robber":"Move robber", "roll":"Roll dice", "end":"End turn", "buy":"Buy development card",
          "knight":"Play Knight", "plenty":"Year of Plenty", "roads":"Road Building",
          "monopoly":"Play Monopoly", "bank":"Trade with bank", "offer":"Offer trade",
          "counter":"Counteroffer", "accept":"Accept trade", "reject":"Reject trade",
          "confirm":"Confirm trade", "cancel":"Cancel trade", "discard":"Discard resources",
          "skip":"Skip free road"}
CARDS = {"knight":"Knight", "plenty":"Year of Plenty", "roads":"Road Building",
         "monopoly":"Monopoly", "point":"Victory point"}

MOVE_LABELS = {
    "settlement": "Built a settlement", "city": "Upgraded to a city", "road": "Built a road",
    "robber": "Moved the robber", "end": "Ended the turn", "buy": "Bought a development card",
    "knight": "Played a Knight", "plenty": "Played Year of Plenty", "roads": "Played Road Building",
    "monopoly": "Played Monopoly", "bank": "Traded with the bank", "offer": "Offered a trade",
    "counter": "Made a counteroffer", "accept": "Accepted a trade", "reject": "Rejected a trade",
    "confirm": "Completed a trade", "cancel": "Canceled a trade", "discard": "Discarded cards",
    "skip": "Skipped a free road",
}

FORM_ACTIONS = {"offer", "counter", "discard"}

def cards(values):
    return dict(zip(RESOURCES, values))

def bundle_text(values):
    return ", ".join(f"{n} {r}" for r,n in zip(RESOURCES, values) if n)

def coords(pair):
    x,y = pair
    return round(x*sqrt(3)*16, 3), y*16

class BrowserGame:
    def __init__(self, seed, opponents, names, model_paths, human_seat=0, *, qa=False):
        if type(human_seat) is not int or human_seat not in SEATS:
            raise ValueError("Human seat must be an integer from 0 through 3")
        if len(opponents) != len(SEATS) - 1 or len(names) != len(SEATS) - 1:
            raise ValueError("Choose a name and policy for each of the three bots")
        self.seed = seed
        self.human_seat = human_seat
        self.names = ["You"] * len(SEATS)
        self.bot_ids = ["human"] * len(SEATS)
        bots = [None] * len(SEATS)
        self.qa_tracker = None
        self.qa_policy = None
        self.qa_choice = None
        self.qa_trade_turns = {"offer": -1, "counter": -1}
        if qa:
            from resource_tracker import ResourceTracker
            self.qa_tracker = ResourceTracker(human_seat)
            bots[human_seat] = SimpleNamespace(observe=self.qa_tracker.update)
        models = {}
        other_seats = (seat for seat in SEATS if seat != human_seat)
        for seat, bot_id, name in zip(other_seats, opponents, names):
            self.names[seat] = name
            self.bot_ids[seat] = bot_id
            bot_seed = seed * len(SEATS) + seat
            if bot_id in BASELINE_BY_ID:
                _, _, _, weights, tracked = BASELINE_BY_ID[bot_id]
                bots[seat] = Bot(bot_seed) if weights is None else WeightedBot(bot_seed, seat, weights, use_tracker=tracked)
            elif model_paths[bot_id].endswith(".json"):
                from planning_winning_offer import policy
                model_path = Path(model_paths[bot_id])
                if model_path.stat().st_size > 8192:
                    raise ValueError("Planning model metadata exceeds the size limit")
                payload = json.loads(model_path.read_text(encoding="utf-8"))
                bots[seat] = policy(bot_seed, seat, payload)
            else:
                from browser_tensor import install
                if not models: install()
                from browser_checkpoint import load_model
                from ppo_policy import PpoBot
                from strategy_policy import StrategicBot
                if bot_id not in models: models[bot_id] = load_model(Path(model_paths[bot_id]).read_bytes())
                model = models[bot_id]
                cls = StrategicBot if hasattr(model, "action_reranker") else PpoBot
                bots[seat] = cls(model, bot_seed, seat)
        self.sim = Simulation(seed, bots, resource_observers=True)
        self.game = self.sim.game
        self.last_move = None

    def apply(self, action):
        """Apply an action once, then expose only its public-facing summary."""
        seat = self.game.actor
        turn = self.game.turn
        self.sim.advance(action)
        kind, args = action.kind, action.args
        if self.qa_tracker is not None and seat == self.human_seat and kind in self.qa_trade_turns:
            self.qa_trade_turns[kind] = turn
        move = {"seat": seat, "kind": kind, "sequence": len(self.sim.actions),
                "label": MOVE_LABELS.get(kind, LABELS.get(kind, kind))}
        if kind in ("settlement", "city", "road", "robber"):
            move["target"] = args[0]
        if kind == "robber" and args[1] is not None:
            move["victim"] = args[1]
        if kind == "roll":
            move["roll"] = self.game.previous_roll
            move["label"] = f"Rolled {move['roll']}"
        if kind == "discard":
            move["label"] = f"Discarded {sum(args)} cards"
        elif kind == "bank":
            give, take = args
            move["label"] = f"Traded {self.game.rate(seat, give)} {RESOURCES[give]} for 1 {RESOURCES[take]} at the bank"
        elif kind in ("offer", "counter"):
            target, give, take = args
            move["label"] = f"Offered {bundle_text(give)} for {bundle_text(take)}"
            if target is not None:
                move["targetSeat"] = target
        # Never serialize arbitrary action arguments, drawn cards, or stolen resources.
        self.last_move = move

    def advance_bots(self, *, skip=False):
        """Reveal one bot decision, or finish the current non-human stretch."""
        for _ in range(512 if skip else 1):
            if self.game.actor == self.human_seat or self.game.winner is not None:
                return
            bot, view = self.sim.decision()
            self.apply(bot.choose(view))
        if skip and self.game.actor != self.human_seat and self.game.winner is None:
            raise RuntimeError("Bots did not reach the next human decision")

    def act(self, action_id, args):
        if self.game.actor != self.human_seat or self.game.winner is not None:
            raise ValueError("You don't have an active decision")
        legal = self.game.legal_actions()
        if type(action_id) == str and action_id.startswith(f"{len(self.sim.actions)}:"):
            try: index = int(action_id.split(":", 1)[1])
            except ValueError: index = -1
        else:
            index = -1
        if not 0 <= index < len(legal): raise ValueError("That action is no longer available")
        action = legal[index]
        if action.kind in FORM_ACTIONS:
            if type(args) != list: raise ValueError("Select the cards for this action")
            action = Action(action.kind, freeze(args))
        elif args is not None:
            raise ValueError("Unexpected action parameters")
        # Validation first keeps stale or invalid human input from advancing action IDs.
        self.game.validate(action)
        self.apply(action)

    def qa_choose(self, revision, model_path):
        """Score a visible decision and return an action the normal client can submit."""
        if self.qa_tracker is None:
            raise ValueError("This match does not support QA autoplay")
        if (type(revision) is not int or revision != len(self.sim.actions)
                or self.game.actor != self.human_seat or self.game.winner is not None):
            raise ValueError("The QA decision is no longer available")
        if self.qa_choice is not None and self.qa_choice[0] == revision:
            return self.qa_choice[1]
        if self.qa_policy is None:
            from browser_tensor import install
            install()
            from browser_checkpoint import load_model
            from ppo_policy import PpoBot
            model = load_model(Path(model_path).read_bytes())
            self.qa_policy = PpoBot(model, self.seed * len(SEATS) + self.human_seat, self.human_seat)
            self.qa_policy.tracker = self.qa_tracker
        self.qa_policy.last_offer = self.qa_trade_turns["offer"]
        self.qa_policy.last_counter = self.qa_trade_turns["counter"]
        view = self.game.view(len(self.game.events), seat=self.human_seat)
        action = self.qa_policy.choose(view)
        self.game.validate(action)
        is_form = action.kind in FORM_ACTIONS
        index = view.actions.index(Action(action.kind) if is_form else action)
        choice = {"id": f"{revision}:{index}"}
        if is_form:
            choice["args"] = action.args
        self.qa_choice = revision, choice
        return choice

    def action_info(self, i, action):
        kind, args = action.kind, action.args
        info = {"id":f"{len(self.sim.actions)}:{i}", "kind":kind, "label":LABELS.get(kind, kind)}
        if kind in ("road", "settlement", "city", "robber"):
            info["target"] = args[0]
            if kind == "robber" and args[1] is not None:
                info["detail"] = f"Steal from {self.names[args[1]]}"
                info["victim"] = args[1]
            elif kind == "robber":
                info["detail"] = "No player to steal from"
        elif kind == "bank":
            give, take = args
            rate = self.game.rate(self.human_seat, give)
            info.update(give=RESOURCES[give], take=RESOURCES[take], rate=rate)
            info["detail"] = f"{rate} {RESOURCES[give]} → 1 {RESOURCES[take]}"
        elif kind == "monopoly":
            info["detail"] = RESOURCES[args[0]].title()
        elif kind == "plenty":
            info["detail"] = bundle_text(args)
        elif kind == "discard":
            info["detail"] = f"Choose {sum(self.game.players[self.human_seat].cards)//2} cards"
        return info

    def event_info(self, event):
        k,d = event.kind,event.data
        if k in ("trade","offer","counter"):
            o = d[0]
            target = self.names[o.target] if o.target is not None else "everyone"
            if k == "trade": verb = "traded"
            else: verb = "offered"
            return {"seat":o.maker,"text":f"{self.names[o.maker]} {verb} {bundle_text(o.give)} for {bundle_text(o.take)} with {target}."}
        if not d or type(d[0]) is not int or not 0 <= d[0] < 4: return None
        p = self.names[d[0]]
        message = {
            "turn":lambda:None,
            "roll":lambda:f"{p} rolled {d[1]}.",
            "build":lambda:f"{p} built a {d[1]}.",
            "robber":lambda:f"{p} moved the robber.",
            "steal":lambda:f"{p} stole a card from {self.names[d[1]]}.",
            "discard":lambda:f"{p} discarded {d[1]} cards.",
            "bank_trade":lambda:f"{p} traded {bundle_text(d[1])} for {bundle_text(d[2])} with the bank.",
            "buy":lambda:f"{p} bought a development card.",
            "development":lambda:f"{p} played {CARDS[d[1]]}.",
            "win":lambda:f"{p} won with {d[1]} points.",
            "cancel":lambda:f"{p} canceled a trade.",
        }.get(k, lambda:None)()
        return {"seat":d[0],"text":message} if message else None

    def snapshot(self):
        g = self.game
        human = self.human_seat
        v = g.view(seat=human)
        players = []
        for seat in SEATS:
            h = g.players[seat]
            entry = {"id":seat, "name":self.names[seat], "botId":self.bot_ids[seat], "vp":v.scores[seat],
                     "resources":cards(h.cards) if seat == human else None, "resourceCount":v.hand_sizes[seat],
                     "devCount":v.development_sizes[seat], "knights":h.knights,
                     "roads":longest_road(g.buildings,g.roads,seat),
                     "largestArmy":g.army_award==seat, "longestRoad":g.road_award==seat}
            if seat == human:
                entry["devCards"] = [CARDS[k] for k,_ in h.development]
                entry["devHand"] = [
                    {"key": kind, "label": CARDS[kind],
                     "locked": kind != "point" and (acquired_turn >= g.turn or g.played),
                     "passive": kind == "point"}
                    for kind, acquired_turn in h.development
                ]
            players.append(entry)
        tiles, vertices = [], []
        for i,c in enumerate(CENTERS):
            x,y=coords(c); res=g.board.resources[i]
            tiles.append({"id":i,"x":x,"y":y,"resource":"desert" if res is None else RESOURCES[res],
                          "number":g.board.numbers[i] or None,"robber":g.robber==i,"vertices":TILES[i]})
        for i,c in enumerate(POINTS):
            x,y=coords(c); owner,kind=g.buildings[i] or (None,0)
            vertices.append({"id":i,"x":x,"y":y,"owner":owner,"kind":{1:"settlement",2:"city"}.get(kind)})
        edges=[{"id":i,"a":a,"b":b,"owner":g.roads[i]} for i,(a,b) in enumerate(EDGES)]
        ports=[{"a":a,"b":b,"resource":RESOURCES[r] if r is not None else None,"ratio":2 if r is not None else 3}
               for a,b,r in g.board.ports]
        offer = None if g.offer is None else {"maker":g.offer.maker,"target":g.offer.target,
                  "give":cards(g.offer.give),"take":cards(g.offer.take),"accepted":g.accepted}
        history=[line for e in v.events[-180:] if (line:=self.event_info(e))]
        return {"seed":self.seed,"humanSeat":human,"phase":g.phase,"turn":g.turn,"activePlayer":g.active,
                "actor":g.actor if g.winner is None else None,"lastMove":self.last_move,
                "players":players,"board":{"tiles":tiles,"vertices":vertices,"edges":edges,"ports":ports},
                "actions":[self.action_info(i,a) for i,a in enumerate(v.actions)],
                "history":history[-45:],"winner":g.winner,"dice":g.previous_roll,"offer":offer,
                "bank":cards(g.bank),"developmentRemaining":len(g.deck)}

_current = None
def run_request(raw):
    global _current
    what = json.loads(raw)
    if what["op"] == "catalog":
        return json.dumps([{"id":key,"name":name,"description":description,"group":"Baseline bots"}
                           for key,name,description,*_ in BASELINES])
    if what["op"] == "verify":
        from browser_tensor import install
        install()
        from browser_checkpoint import load_model
        load_model(Path(what["path"]).read_bytes())
        return "true"
    if what["op"] == "start":
        _current = BrowserGame(what["seed"], what["opponents"], what["names"],
                               what["modelPaths"], human_seat=what.get("humanSeat", 0), qa=what.get("qa") is True)
    elif what["op"] == "qa-choose":
        if _current is None: raise ValueError("Start a new game first")
        return json.dumps(_current.qa_choose(what["revision"], what["modelPath"]))
    elif what["op"] == "act":
        if _current is None: raise ValueError("Start a new game first")
        _current.act(what["id"],what.get("args"))
    elif what["op"] == "advance":
        if _current is None: raise ValueError("Start a new game first")
        _current.advance_bots(skip=what.get("skip") is True)
    else:
        raise ValueError("Unknown game operation")
    return json.dumps(_current.snapshot())
