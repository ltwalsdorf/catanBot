"""Stage a validated planning checkpoint, matched View results and Play rank."""
import argparse
import json
from pathlib import Path

from stage_planning_release import diff, dump, load_js, pp


def stage(pages, report, report_url, ranking, ident, label):
    strong=report.get("strong")
    mirror=report.get("mirror")
    if report.get("decision")!="promote" or report.get("smoke") or not strong or not mirror:
        raise ValueError("Missing qualified strong validation")
    if (strong["boards"]<756 or mirror["boards"]<256 or strong["paired"]["gain"]<.02 or
        strong["paired"]["ci95"][0]<=0 or mirror["paired"]["ci95"][0]<=-.03 or
        any(x["unfinished"] for panel in (strong,mirror) for x in panel["summary"].values())):
        raise ValueError("Qualified outcome fails required checks")
    incumbent=report["incumbent"]
    if incumbent not in report["strong_opponents"]:
        raise ValueError("Incumbent did not actually play as an opponent")
    catalog_path=pages/"bots.json"
    bots=json.loads(catalog_path.read_text())
    by_id={b["id"]:b for b in bots}
    if ident in by_id or incumbent not in by_id:
        raise ValueError("Model ID already in use or incumbent missing")
    if not (pages/"runtime"/"planning_v2.py").exists():
        raise ValueError("Planning model runtime has not been deployed")
    rank_path=pages/"opponent-ranks.json"
    ranks=json.loads(rank_path.read_text())
    for key in ("seed","opponents","seatRotations","boards","ruleset"):
        if ranks["panel"].get(key)!=ranking["panel"].get(key):raise ValueError("Mismatched ranking panel "+key)
    if set(ranks["models"])!={b["id"] for b in bots if b.get("available") is not False}:
        raise ValueError("Refresh existing rankings first")
    row=ranking["models"][ident]
    if row["games"]!=ranks["panel"]["boards"]*ranks["panel"]["seatRotations"]:
        raise ValueError("New model did not finish all ranking games")
    incumbent_label=by_id[incumbent]["name"]
    names=[by_id[o]["name"] for o in report["strong_opponents"]]
    artifact=pages/"models"/(ident+".json")
    config=report.get("candidate",{"architecture":"planning-v2","parameters":report["parameters"]})
    kind=config["architecture"]
    if kind not in {"planning-v2","planning-opening-v1","planning-trade-v1","planning-cards-v1","planning-synergy-v1","planning-routes-v1","planning-discard-v1","planning-robber-v1","planning-main-v1","planning-snake-v1","planning-snake-cards-v1","planning-road-finish-v1","planning-conversion-v1","planning-launch-road-v1","planning-economy-v1","planning-deck-race-v1","planning-adaptive-draft-v1","planning-endgame-v1","planning-counteroffer-v1","planning-road-defense-v1","planning-monopoly-v1","planning-knight-window-v1","planning-opening-rollouts-v1","planning-seven-risk-v1","planning-hidden-points-v1","planning-buy-rollouts-v1","planning-build-pair-v1","planning-knight-rollouts-v1","planning-choice-mix-v1","planning-trade-premium-v1","planning-trade-adaptive-v1","planning-trade-fallback-v1","planning-trade-retry-v1","planning-trade-followthrough-v1","planning-trade-defense-v1","planning-trade-investment-v1","planning-bank-conversion-v1","planning-trade-leader-v1","planning-turn-routes-v1","planning-robber-pressure-v1","planning-settlement-race-v1","planning-action-value-v1","planning-offer-response-v1","planning-offer-value-v1","planning-trade-belief-v1","planning-opening-denial-v1","planning-opening-cashflow-v1","planning-early-plan-v1","planning-certified-finish-v1","planning-extended-finish-v1","planning-commit-finish-v1","planning-route-denial-v1","planning-winning-offer-v1","planning-free-finish-v1","planning-learned-quote-v1","planning-deck-finish-v1","planning-rival-clock-v1","planning-graph-residual-v1","planning-opening-tempo-v1","planning-expansion-reserve-v1","planning-discard-horizon-v1","planning-context-economy-v1","planning-road-tempo-v1","planning-trade-partner-v1","planning-counter-bundle-v1","planning-opening-portfolio-v1"}:
        raise ValueError("Unsupported release policy architecture")
    if kind=="planning-opening-v1" and not (pages/"runtime"/"planning_opening.py").exists():
        raise ValueError("Install the opening policy runtime before stage")
    if kind=="planning-trade-v1" and not (pages/"runtime"/"planning_trade.py").exists():
        raise ValueError("Install the trade policy runtime before stage")
    if kind=="planning-cards-v1" and not (pages/"runtime"/"planning_cards.py").exists():
        raise ValueError("Install the development-card runtime before stage")
    if kind=="planning-synergy-v1" and not all((pages/"runtime"/(name+".py")).exists() for name in ("planning_synergy","planning_trade","planning_cards")):
        raise ValueError("Install the full combined policy runtime before stage")
    if kind=="planning-routes-v1" and not (pages/"runtime"/"planning_routes.py").exists():
        raise ValueError("Install the victory-route runtime before stage")
    if kind=="planning-discard-v1" and not (pages/"runtime"/"planning_discard.py").exists():
        raise ValueError("Install the discard policy runtime before stage")
    if kind=="planning-robber-v1" and not (pages/"runtime"/"planning_robber.py").exists():
        raise ValueError("Install the robber policy runtime before stage")
    if kind=="planning-main-v1" and not (pages/"runtime"/"planning_main.py").exists():
        raise ValueError("Install the main-turn model runtime before stage")
    if kind=="planning-snake-v1" and not (pages/"runtime"/"planning_snake.py").exists():
        raise ValueError("Install the starting-draft runtime before stage")
    if kind=="planning-snake-cards-v1" and not all((pages/"runtime"/(name+".py")).exists() for name in ("planning_snake_cards","planning_cards","planning_snake")):
        raise ValueError("Install the combined snake and card runtime before stage")
    if kind=="planning-road-finish-v1" and not (pages/"runtime"/"planning_road_finish.py").exists():
        raise ValueError("Install the road-finish runtime before stage")
    if kind=="planning-conversion-v1" and not (pages/"runtime"/"planning_conversion.py").exists():
        raise ValueError("Install the conversion runtime before stage")
    if kind=="planning-launch-road-v1" and not (pages/"runtime"/"planning_launch_road.py").exists():
        raise ValueError("Install the starting-road runtime before stage")
    if kind=="planning-economy-v1" and not (pages/"runtime"/"planning_economy.py").exists():
        raise ValueError("Install the production-planning runtime before stage")
    if kind=="planning-deck-race-v1" and not (pages/"runtime"/"planning_deck_race.py").exists():
        raise ValueError("Install the development-card purchase runtime before stage")
    if kind=="planning-adaptive-draft-v1" and not (pages/"runtime"/"planning_adaptive_draft.py").exists():
        raise ValueError("Install the adaptive draft runtime before stage")
    if kind=="planning-endgame-v1" and not all((pages/"runtime"/(name+".py")).exists() for name in ("planning_endgame","planning_main")):
        raise ValueError("Install the endgame outcome runtime before stage")
    if kind=="planning-counteroffer-v1" and not (pages/"runtime"/"planning_counteroffer.py").exists():
        raise ValueError("Install the counteroffer runtime before stage")
    if kind=="planning-road-defense-v1" and not (pages/"runtime"/"planning_road_defense.py").exists():
        raise ValueError("Install the road-defense runtime before stage")
    if kind=="planning-monopoly-v1" and not (pages/"runtime"/"planning_monopoly.py").exists():
        raise ValueError("Install the Monopoly runtime before stage")
    if kind=="planning-seven-risk-v1" and not (pages/"runtime"/"planning_seven_risk.py").exists():
        raise ValueError("Seven-risk runtime is missing")
    if kind=="planning-hidden-points-v1" and not (pages/"runtime"/"planning_hidden_points.py").exists():
        raise ValueError("Hidden-points runtime is missing")
    if kind=="planning-buy-rollouts-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_buy_rollouts.py","planning_deck_race.py")):
        raise ValueError("Buy-rollouts runtime is missing")
    if kind=="planning-build-pair-v1" and not (pages/"runtime"/"planning_build_pair.py").exists():
        raise ValueError("Build-pair runtime is missing")
    if kind=="planning-knight-rollouts-v1" and not (pages/"runtime"/"planning_knight_rollouts.py").exists():
        raise ValueError("Knight rollout runtime is missing")
    if kind=="planning-choice-mix-v1" and not (pages/"runtime"/"planning_choice_mix.py").exists():
        raise ValueError("Shared choice runtime is missing")
    if kind=="planning-trade-premium-v1" and not (pages/"runtime"/"planning_trade_premium.py").exists():
        raise ValueError("Premium trade runtime is missing")
    if kind=="planning-trade-adaptive-v1" and not (pages/"runtime"/"planning_trade_adaptive.py").exists():
        raise ValueError("Adaptive trade runtime is missing")
    if kind=="planning-trade-fallback-v1" and not (pages/"runtime"/"planning_trade_fallback.py").exists():
        raise ValueError("Trade fallback runtime is missing")
    if kind=="planning-trade-retry-v1" and not (pages/"runtime"/"planning_trade_retry.py").exists():
        raise ValueError("Trade retry runtime is missing")
    if kind=="planning-trade-followthrough-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_trade_retry.py","planning_trade_followthrough.py")):
        raise ValueError("Followthrough runtime is missing")
    if kind=="planning-trade-defense-v1" and not (pages/"runtime"/"planning_trade_defense.py").exists():
        raise ValueError("Trade defense runtime is missing")
    if kind=="planning-trade-investment-v1" and not (pages/"runtime"/"planning_trade_investment.py").exists():
        raise ValueError("Trade investment runtime is missing")
    if kind=="planning-bank-conversion-v1" and not (pages/"runtime"/"planning_bank_conversion.py").exists():
        raise ValueError("Bank conversion runtime is missing")
    if kind=="planning-trade-leader-v1" and not (pages/"runtime"/"planning_trade_leader.py").exists():
        raise ValueError("Leader trade runtime is missing")
    if kind=="planning-turn-routes-v1" and not (pages/"runtime"/"planning_turn_routes.py").exists():
        raise ValueError("Turn routes runtime is missing")
    if kind=="planning-robber-pressure-v1" and not (pages/"runtime"/"planning_robber_pressure.py").exists():
        raise ValueError("Robber pressure runtime is missing")
    if kind=="planning-settlement-race-v1" and not (pages/"runtime"/"planning_settlement_race.py").exists():
        raise ValueError("Settlement race runtime is missing")
    if kind=="planning-action-value-v1" and not (pages/"runtime"/"planning_action_value.py").exists():
        raise ValueError("Action value runtime is missing")
    if kind=="planning-offer-response-v1" and not (pages/"runtime"/"planning_offer_response.py").exists():
        raise ValueError("Offer response runtime is missing")
    if kind=="planning-offer-value-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_offer_response.py","planning_offer_value.py")):
        raise ValueError("Offer-value runtime dependencies are missing")
    if kind=="planning-trade-belief-v1" and not (pages/"runtime"/"planning_trade_belief.py").exists():
        raise ValueError("Trade-belief runtime is missing")
    if kind=="planning-opening-denial-v1" and not (pages/"runtime"/"planning_opening_denial.py").exists():
        raise ValueError("Opening-denial runtime is missing")
    if kind=="planning-opening-cashflow-v1" and not (pages/"runtime"/"planning_opening_cashflow.py").exists():
        raise ValueError("Opening-cashflow runtime is missing")
    if kind=="planning-early-plan-v1" and not (pages/"runtime"/"planning_early_plan.py").exists():
        raise ValueError("Early-plan runtime is missing")
    if kind=="planning-certified-finish-v1" and not (pages/"runtime"/"planning_certified_finish.py").exists():
        raise ValueError("Certified-finish runtime is missing")
    if kind=="planning-extended-finish-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py")):
        raise ValueError("Extended-finish runtime dependencies are missing")
    if kind=="planning-commit-finish-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py")):
        raise ValueError("Committed-finish runtime dependencies are missing")
    if kind=="planning-free-finish-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_free_finish.py")):
        raise ValueError("Free-road finish runtime dependencies are missing")
    if kind=="planning-opening-tempo-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_opening_tempo.py")):
        raise ValueError("Opening-tempo runtime dependencies are missing")
    if kind=="planning-expansion-reserve-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_expansion_reserve.py")):
        raise ValueError("Expansion reserve runtime dependencies are missing")
    if kind=="planning-discard-horizon-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_discard_horizon.py")):
        raise ValueError("Discard horizon runtime dependencies are missing")
    if kind=="planning-context-economy-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_context_economy.py")):
        raise ValueError("Context economy runtime dependencies are missing")
    if kind=="planning-road-tempo-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_road_tempo.py")):
        raise ValueError("Road tempo runtime dependencies are missing")
    if kind=="planning-trade-partner-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_trade_partner.py")):
        raise ValueError("Trade partner runtime dependencies are missing")
    if kind=="planning-counter-bundle-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_counter_bundle.py")):
        raise ValueError("Counter bundle runtime dependencies are missing")
    if kind=="planning-opening-portfolio-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_opening_portfolio.py")):
        raise ValueError("Opening portfolio runtime dependencies are missing")
    if kind=="planning-graph-residual-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_graph_residual.py")):
        raise ValueError("Graph residual runtime dependencies are missing")
    if kind=="planning-rival-clock-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_rival_clock.py")):
        raise ValueError("Rival-clock runtime dependencies are missing")
    if kind=="planning-deck-finish-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_deck_race.py","planning_deck_finish.py")):
        raise ValueError("Deck-finish runtime dependencies are missing")
    if kind=="planning-learned-quote-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py","planning_learned_quote.py")):
        raise ValueError("Learned-quote runtime dependencies are missing")
    if kind=="planning-winning-offer-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_commit_finish.py","planning_winning_offer.py")):
        raise ValueError("Winning-offer runtime dependencies are missing")
    if kind=="planning-route-denial-v1" and not all((pages/"runtime"/f).exists() for f in ("planning_certified_finish.py","planning_extended_finish.py","planning_robber_pressure.py","planning_route_denial.py")):
        raise ValueError("Route-denial runtime dependencies are missing")
    if kind=="planning-knight-window-v1" and not (pages/"runtime"/"planning_knight_window.py").exists():
        raise ValueError("Install the Knight timing runtime before stage")
    if kind=="planning-opening-rollouts-v1" and not (pages/"runtime"/"planning_opening_rollouts.py").exists():
        raise ValueError("Install the learned opening runtime before stage")
    dump(artifact,{**config,"experiment":report_url})
    bots.append({"id":ident,"name":label,"group":"Trained models","kind":kind,
                 "path":"./models/"+ident+".json",
                 "description":"Planning policy tuned against the incumbent and validated on fresh stronger matchups."})
    dump(catalog_path,bots)
    ranks["models"][ident]=row
    sorted_rows=sorted(ranks["models"].items(),key=lambda v:(-v[1]["wins"],v[0]))
    for idx,(key,rec) in enumerate(sorted_rows):
        rec["order"]=idx+1
        rec["rank"]=1+sum(other["wins"]>rec["wins"] for _,other in sorted_rows)
    dump(rank_path,ranks)
    view=pages/"view-data.js"
    prefix,data,suffix=load_js(view)
    key="strong-"+incumbent
    group=next((g for g in data if g["key"]==key),None)
    if group is None:
        group={"key":key,"tab":"Strong mixed · "+incumbent_label,
               "title":"Strong mixed tournament","format":"1 vs. 3 · held-out promotion",
               "description":"Every candidate and its matched control each faced "+", ".join(names)+
                             " on the same boards with four focal seats and six balanced opponent orders.",
               "trend":True,"points":[]}
        if report.get("ruleset"):
            group["ruleset"]=report["ruleset"]
        data.insert(0,group)
    elif report.get("ruleset") and group.get("ruleset")!=report["ruleset"]:
        raise ValueError("Do not mix validation rulesets in a single series")
    score=strong["summary"]["candidate"];control=strong["summary"]["incumbent"]
    gap=strong["paired"];guard=mirror["summary"]["candidate"]
    group["points"].append({"label":label,"short":label,
        "note":f"{diff(gap['gain'])} percentage points against the matched incumbent control "
               f"(paired 95% CI {diff(gap['ci95'][0])} to {diff(gap['ci95'][1])}). "
               f"Separate mirror: {guard['wins']:,}/{guard['games']:,} wins against three copies of {incumbent_label}.",
        "wins":score["wins"],"games":score["games"],"interval":list(map(pp,score["ci95"])),
        "source":report_url,"boardStart":strong["panel_start"],"boards":strong["boards"],
        "control":{"label":incumbent_label,"wins":control["wins"],"games":control["games"],
                   "interval":list(map(pp,control["ci95"]))}})
    group["selected"]=len(group["points"])-1
    view.write_text(prefix+json.dumps(data,ensure_ascii=False,indent=2)+suffix)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for a in ("pages","report","ranking"):p.add_argument("--"+a,type=Path,required=True)
    for a in ("report-url","id","label"):p.add_argument("--"+a,required=True)
    a=p.parse_args()
    stage(a.pages,json.loads(a.report.read_text()),a.report_url,json.loads(a.ranking.read_text()),a.id,a.label)
