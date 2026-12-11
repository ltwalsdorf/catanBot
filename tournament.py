"""Tune the weighted baseline, then evaluate it with paired seeds and seats."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import combinations

from run import Bot, simulate
from simulator import SEATS
from weighted_bot import PLANNING_WEIGHTS, TUNED_WEIGHTS, WeightedBot, Weights

ORIGINAL = Weights()
CANDIDATES = (
    ORIGINAL,
    Weights(production=2, diversity=0.5, expansion=0.8, development=4, trading=1),
    Weights(production=2, diversity=0.7, expansion=1.6, development=2, trading=2),
    Weights(production=1.5, diversity=2, expansion=1.4, development=2, trading=3),
    Weights(production=2.5, diversity=0.3, expansion=0.5, development=5, trading=2),
    Weights(production=2, diversity=1, expansion=2, development=1, trading=1),
    Weights(production=1.5, diversity=1, expansion=0.4, development=5, trading=4),
    Weights(city_resources=1, city_focus=2, development=2, trading=3),
    Weights(city_resources=1.5, city_focus=3, development=1, expansion=0.9, trading=2),
    Weights(city_resources=2, city_focus=1, development=5, expansion=0.45, trading=3),
    Weights(production=1.3, diversity=1.2, city_resources=0.6, city_focus=2, trading=3),
    TUNED_WEIGHTS,
)
OPPONENTS = (
    None,
    Weights(expansion=1.6, development=2, trading=2),
    Weights(expansion=0.3, development=5, trading=0),
)


def tournament_bots(seed, candidate_seat, candidate):
    """Place the candidate and assign the fixed lineup to the remaining seats."""
    bots = []
    opponents = iter(OPPONENTS)
    for seat in SEATS:
        if seat == candidate_seat:
            bots.append(candidate)
            continue
        bot_seed = seed*len(SEATS) + seat
        style = next(opponents)
        bots.append(Bot(bot_seed) if style is None else
                    WeightedBot(bot_seed, seat, style, use_tracker=False))
    return bots


def tournament(weights, seeds, *, use_tracker=True):
    decisions = []
    for seed in seeds:
        wins = []
        for candidate_seat in SEATS:
            candidate = WeightedBot(seed*len(SEATS) + candidate_seat, candidate_seat, weights,
                                    use_tracker=use_tracker)
            bots = tournament_bots(seed, candidate_seat, candidate)
            game, _ = simulate(seed, bots=bots)
            if game.winner is None:
                raise RuntimeError(f"Unfinished game: seed {seed}, candidate seat {candidate_seat}")
            wins.append(game.winner == candidate_seat)
        decisions.append(tuple(wins))
    return decisions


def summarize(results):
    wins = sum(map(sum, results))
    games = len(results)*4
    by_seat = tuple(map(sum, zip(*results)))
    return f"{wins}/{games} ({wins/games:.1%}); wins by seat {by_seat}"


PLANNING_CANDIDATES = (
    replace(TUNED_WEIGHTS, plan_builds=True),
    replace(ORIGINAL, plan_builds=True, expansion=1.5, trading=2, development=1.5),
    PLANNING_WEIGHTS,
    replace(TUNED_WEIGHTS, plan_builds=True, expansion=0.8, trading=2, development=2),
)


def head_to_head(candidate, reference, seeds, *, reference_tracker=True):
    """Return candidate wins for each seed across all two-versus-two seat assignments."""
    results = []
    for seed in seeds:
        wins = 0
        for seats in combinations(range(4), 2):
            bots = [
                WeightedBot(seed*4+seat, seat, candidate if seat in seats else reference,
                            use_tracker=seat in seats or reference_tracker)
                for seat in range(4)
            ]
            game, _ = simulate(seed, bots=bots)
            if game.winner is None:
                raise RuntimeError(f"Unfinished head-to-head game: seed {seed}, seats {seats}")
            wins += game.winner in seats
        results.append(wins)
    return results


def compare_planning(tuning_count, evaluation_count):
    tuning = range(100, 100+tuning_count)
    evaluation = range(40000, 40000+evaluation_count)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(head_to_head, weights, ORIGINAL, tuning)
                for weights in PLANNING_CANDIDATES]
        wins = [sum(job.result()) for job in jobs]
        for weights, count in zip(PLANNING_CANDIDATES, wins):
            print(f"Tuning {weights}: {count}/{6*len(tuning)}", flush=True)
        selected = PLANNING_CANDIDATES[max(range(len(wins)), key=wins.__getitem__)]
        print(f"Selected {selected}", flush=True)
        baseline_job = pool.submit(head_to_head, selected, ORIGINAL, evaluation)
        tracker_job = pool.submit(head_to_head, selected, selected, evaluation,
                                  reference_tracker=False)
        denominator = 6*len(evaluation)
        baseline_wins = sum(baseline_job.result())
        tracker_wins = sum(tracker_job.result())
    print(f"Held out planning vs. original: {baseline_wins}/{denominator} "
          f"({baseline_wins/denominator:.1%})")
    print(f"Held out with vs. without estimates: {tracker_wins}/{denominator} "
          f"({tracker_wins/denominator:.1%})")
    return int(2*baseline_wins <= denominator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuning-seeds", type=int, default=24)
    parser.add_argument("--evaluation-seeds", type=int, default=40)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--planning", action="store_true", help="Run direct two-versus-two comparisons")
    mode.add_argument("--robber", action="store_true", help="Compare hand-aware robber decisions with the planning policy")
    args = parser.parse_args()
    if not 1 <= args.tuning_seeds <= 10000 or args.evaluation_seeds < 1:
        parser.error("Use 1 to 10000 tuning seeds and at least one evaluation seed")
    if args.robber:
        seeds = range(50000, 50000 + args.evaluation_seeds)
        candidate = replace(PLANNING_WEIGHTS, robber_hand=1)
        wins = sum(head_to_head(candidate, PLANNING_WEIGHTS, seeds))
        games = 6*len(seeds)
        print(f"Hand-aware robber: {wins}/{games} ({wins/games:.1%})")
        return 0
    if args.planning:
        return compare_planning(args.tuning_seeds, args.evaluation_seeds)
    tuning = range(args.tuning_seeds)
    evaluation = range(20000, 20000+args.evaluation_seeds)
    scores = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(tournament, weights, tuning) for weights in CANDIDATES]
        for weights, job in zip(CANDIDATES, jobs):
            results = job.result()
            print(f"Tuning {weights}: {summarize(results)}", flush=True)
            scores.append(sum(map(sum, results)))
    tuned = CANDIDATES[max(range(len(scores)), key=scores.__getitem__)]
    print(f"Selected {tuned}", flush=True)

    with ProcessPoolExecutor(max_workers=3) as pool:
        original_job = pool.submit(tournament, ORIGINAL, evaluation)
        tracked_job = pool.submit(tournament, tuned, evaluation)
        untracked_job = pool.submit(tournament, tuned, evaluation, use_tracker=False)
        original, tracked, untracked = (job.result() for job in
                                        (original_job, tracked_job, untracked_job))
    for label, results in (("Original", original), ("Tuned", tracked),
                           ("Tuned without estimates", untracked)):
        print(f"Held out {label}: {summarize(results)}")
    return int(sum(map(sum, tracked)) <= sum(map(sum, original)))


if __name__ == "__main__":
    raise SystemExit(main())
