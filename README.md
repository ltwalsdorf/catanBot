# catanBot

See [MISSION.md](MISSION.md) for the project milestones.

## Live site and training

The public [View, Play, and Model site](https://ltwalsdorf.github.io/catanBot/) is served by GitHub Pages from `main`, folder `/docs`. The site has its own [release and calibration notes](docs/PAGES.md). Changes to training code and reports belong on `main` outside `docs/`; store each candidate’s reports and checkpoints in its own folder under [`experiments/challengers/`](experiments/challengers/) and training code under [`training/`](training/). A training commit does not add a bot to the live catalog. Only validated releases change the site models, View history, or Play rankings.

The original dashboard files are kept in [`legacy-dashboard/`](legacy-dashboard/) for reference.

## Repository layout

- **[training/jobs](training/jobs)**: training entry points. Run from the repo root with `python -m training train_first_port_road --help`.
- **[training/policies](training/policies)**: candidate policies, separate from the shipped simulator and planner.
- **[training/evaluation](training/evaluation)** and **[training/tests](training/tests)**: audits, fitting helpers, and tests. `python -m unittest discover` still runs the suite.
- **[experiments/challengers](experiments/challengers)**: one folder per challenger containing its weights or fitted configuration, benchmark reports, and any archived logs or datasets. See [the archive guide](experiments/README.md).
- **[docs/models](docs/models)**: published checkpoints Play actually loads. Old release links stay valid through pinned commits.

## Four-player simulator

Run from the repository root with Python 3.12. The simulator uses the standard library.

```powershell
python -m unittest -v
python run.py --seed 42 --record game.json
python run.py --replay game.json
python run.py --games 100
python run.py --balanced --games 100
```

The runner uses four scripted bots and checks resource conservation, settlement distance, and piece limits after every action. Batch runs report wins by seat, completed player trades, and any seeds that reach the action limit. Recording a game saves its seed, dice mode, actions, and winner so that the same game can be replayed.

`Game.step(Action(...))` validates and applies a move. `Game.view()` returns the acting player's observation and available actions. Trade offers, counters, and discards use parameterized actions, with validation of the submitted resource quantities. To inspect another player's visible events, use `Game.view(seat=...)`. Tests can supply a board, dice totals, and development draws to exercise specific situations.

The simulator uses the [Colonist four-player base rules](https://colonist.io/catan-rules/) and published [bank-shortage behavior](https://blog.colonist.io/updated-timers/) as references. The default uses independent dice. Balanced mode models the published [dice deck and repeat weighting](https://blog.colonist.io/balanced-dice-designing/). Bank counts are visible, and discard types are public by default, as in the [Colonist log consumed by Explorer](https://github.com/glasperfan/explorer/blob/master/explorer.js#L328-L355). Tests can set `public_discards=False` to model hidden discards.

The rules tests use constructed scenarios. Live Colonist replay parity has not been verified. Board and port layouts use the simulator's seeded generator, and broadcast trade responses are processed in seat order. Exact Colonist map generation, trade response ordering, and balanced dice sampling remain unverified.

## Opponent resource tracker

Create a `ResourceTracker(seat)` for each player before setup. After each action, pass `game.view(offset, seat=seat)` to `tracker.update()`, where `offset` is the event count before that action. Query `hand_probabilities`, `expected_counts`, or `afford_probability` for a seat. The tracker uses the observer's own hand, visible events, hand sizes, and bank counts.

Hidden robber steals are weighted by the victim's card counts. Hidden discards use a uniform prior over feasible discard bundles before conditioning on visible evidence. The tracker enumerates distinct joint hands, so its cost grows with the number of plausible hands.

## Weighted baseline tournament

Run `python tournament.py` to tune the weighted bot and evaluate it against three fixed opponents. Each seed is played once per candidate seat. The default uses 24 seeds for tuning and 40 disjoint seeds for evaluation. The evaluation compares the original weights, the selected weights, and the selected weights with opponent-hand estimates disabled.

The policy scores legal moves using production, resource diversity, expansion opportunities, development cards, and trade value. It considers one-for-one offers of surplus resources, weighs the chance an opponent can fulfill the offer, and discounts trades that help a player who is close to winning.

The initial weight-only search selected `TUNED_WEIGHTS`. The selected configuration won 50 of 96 tuning games. On evaluation seeds 20000 through 20039, the tuned bot won 67/160 games (41.9%), the original won 65/160 (40.6%), and the tuned bot without hand estimates won 64/160 (40.0%). These margins are small and describe this evaluation panel.

A second held-out evaluation on seeds 30000 through 30079 reversed the tuning result. The original won 134/320 (41.9%), the tuned bot won 131/320 (40.9%), and the tuned bot without hand estimates won 123/320 (38.4%). Across both evaluations, the original won 199/480 games and the tuned bot won 198/480. The tuned configuration is a candidate benchmark. A win-rate improvement over the original remains unverified.

### Direct comparison

Run `python tournament.py --planning --tuning-seeds 8 --evaluation-seeds 24` to tune the road and trade planning policy against the original weighted bot. Each board seed is played with two copies of each policy and all six possible assignments of those policies to seats. A 50% win share is the equal-performance reference. The hand-estimate comparison uses the same selected weights on both sides and enables the tracker for only one side.

Road planning looks up to three additional roads past the proposed edge, discounts distant settlement sites, and excludes routes through occupied intersections. Trade planning values the change in resources needed for a specific build and checks whether the board has a legal settlement site or an upgradable settlement.

On the 24 held-out board seeds, the planning policy beat the original weighted policy 83 to 61 across 144 games. In the same-policy comparison, the tracker-enabled and tracker-disabled sides split the wins 72 to 72. Use `WeightedBot(seed, seat, PLANNING_WEIGHTS)` from `weighted_bot.py` to instantiate the selected planning policy.

The planning policy is the frozen Step 4 benchmark. Use `WeightedBot(seed, seat, PLANNING_WEIGHTS)` with the default tracker enabled and robber experiment disabled. In the confirmation run on seeds 60000 through 60239, it beat the original weighted policy 804 to 636 (55.8%) across 1,440 games. The 95% confidence interval was 53.4% to 58.3%, calculated across board seeds to account for the six seat assignments on each seed.

The benchmark implementation is pinned to commit [`7f7e65e`](https://github.com/ltwalsdorf/catanBot/commit/7f7e65e). To reproduce the confirmation run from that checkout with Python 3.12, run:

```powershell
python -c "from tournament import ORIGINAL, head_to_head; from weighted_bot import PLANNING_WEIGHTS; print(sum(head_to_head(PLANNING_WEIGHTS, ORIGINAL, range(60000, 60240))))"
```

The command prints the planning policy's win count. Both policies use the tracker and independent dice in this comparison.

### Hand-aware robber experiment

Run `python tournament.py --robber --evaluation-seeds 24` to compare the planning policy with and without hand-aware robber scoring. The experimental policy keeps the normal blocking and opponent-score terms and adds the expected improvement in build progress from the stolen card. The probability of drawing a resource is the estimated count of that resource divided by the victim's visible hand size. Set `robber_hand=1` on the planning weights to enable it.

The experimental policy won 81 of 144 games (56.3%) against the committed planning policy across 24 fresh seeds and all six seat assignments per seed. A larger follow-up on seeds 51000 through 51239 yielded 733/1440 wins (50.9%), with a board-seed 95% confidence interval of 48.6% to 53.2%. The default planning weights leave this experiment disabled.

### Award-race experiments

Set `road_race=1` or `army_race=1` on a copy of `PLANNING_WEIGHTS` to enable one experiment. Road scoring measures the change in the longest connected path after a legal placement. Army scoring uses public Knight plays, the current award holder, and the bot's own dev cards. The bonus for buying a dev card discounts the estimated chance of a Knight and the delay before it can be played.

Each variant faced the frozen planning policy in 720 two-versus-two games using seeds 61000 through 61119 and all six seat assignments. Road scoring won 397/720 (55.1%, board-seed 95% confidence interval 52.3% to 57.9%). Army scoring won 362/720 (50.3%, interval 48.1% to 52.4%). Both are opt-in so the frozen benchmark remains reproducible.

```powershell
python -c "from dataclasses import replace; from tournament import head_to_head; from weighted_bot import PLANNING_WEIGHTS as w; print(sum(head_to_head(replace(w, road_race=1), w, range(61000, 61120))))"
```

Use `army_race=1` in place of `road_race=1` to reproduce the army comparison.

## PPO training smoke test

The first Step 4 policy uses a small actor-critic network and [clipped PPO](https://arxiv.org/abs/1707.06347). It sees the player's view of the board, its own cards, public opponent statistics, and resource-tracker estimates. It chooses a masked action type and then a masked action detail. Player trade offers and counters are limited to one-for-one exchanges and one of each per player per turn. Offer choices use the learner's own cards and public hand sizes. Estimated affordability is a model feature.

Each training game places one learner at a rotating seat. The opponent pool includes the frozen planning policy, the road-aware variant, and frozen snapshots from previous updates. The learner receives a reward of one for a win and zero otherwise. The training command saves a policy checkpoint for evaluation.

Use Python 3.12 and the optional PyTorch CPU dependency. The simulator and its tests can still run without PyTorch.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"
.\.venv\Scripts\python.exe -m unittest
.\.venv\Scripts\python.exe -m training train_ppo train --updates 2 --batch-actions 1024 --checkpoint checkpoints/ppo-smoke.pt
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/ppo-smoke.pt --opponent planning --seeds 2
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/ppo-smoke.pt --opponent road --seeds 2
```

The smoke run with training seed 100000 collected 2,197 learner decisions across 28 completed games, with 173 completed trades involving the learner and zero learner wins. The saved checkpoint completed all 24 evaluation games on seeds 200000 and 200001, with 205 completed trades involving PPO and zero PPO wins. These runs verify the training, trade, checkpoint, and evaluation paths. Beating the frozen benchmark remains the Step 4 completion criterion.

## Imitation warm start

The imitation command collects legal moves from the road-aware weighted bot and teaches the masked policy to select the same action type and details. It also trains the value head on each demonstration game's discounted win outcome. The PPO fine-tune loads that checkpoint and gathers its own moves. One game in three uses frozen neural opponents so the learner has a chance to see winning trajectories. The remaining games mix a frozen neural opponent with weighted opponents.

```powershell
.\.venv\Scripts\python.exe -m training train_ppo imitate --games 160 --epochs 10 --checkpoint checkpoints/imitation.pt
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/imitation.pt --opponent planning --seed 400000 --seeds 12
.\.venv\Scripts\python.exe -m training train_ppo train --initialize-from checkpoints/imitation.pt --updates 4 --batch-actions 4096 --learning-rate 0.0001 --seed 500000 --checkpoint checkpoints/ppo-warm.pt
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/ppo-warm.pt --opponent planning --seed 400000 --seeds 12
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/ppo-warm.pt --reference-checkpoint checkpoints/imitation.pt --seed 410000 --seeds 12
```

Use `--opponent road` with the same seeds to compare against the road-aware weighted bot.

The imitation run used 32,075 decisions from 160 expert games and reduced its mean action loss from 1.2196 to 0.9183 over ten epochs. PPO fine-tuning collected 16,776 learner decisions and 14 wins in 144 training games against mixed opponents.

| Held-out opponent | Imitation wins | Fine-tuned PPO wins |
| --- | ---: | ---: |
| Frozen planning bot | 2/72 | 1/72 |
| Road-aware bot | 1/72 | 1/72 |

On a separate panel of 72 direct games, the fine-tuned checkpoint won 39 against the imitation checkpoint. Both evaluations used all six two-versus-two seat assignments per seed. The head-to-head result is preliminary, and fine-tuning did not improve win rates against the weighted benchmarks on this panel.

## Trade decision diagnosis

The audit uses a shadow road-aware bot to score the same positions visited by the neural policy. Both see the acting player's observations and share that seat's resource tracker. The warm PPO checkpoint made 451 of 737 offers with nonpositive value under the teacher's trade heuristic. It also spent 49 of 196 main-turn road placements on moves with nonpositive teacher scores. These counts measure disagreement with the heuristic.

The trade-feature model adds the exchange's effect on each build cost and the best estimated value and positive-value share of each available exchange type. The inputs use the actual bank or port rate and the tracker when estimating whether another player can fulfill an offer. The feature flag changes what the model sees while preserving the existing action masks. Earlier checkpoints still load with their original features.

```powershell
.\.venv\Scripts\python.exe -m training diagnose_ppo checkpoints/ppo-warm.pt
.\.venv\Scripts\python.exe -m training diagnose_ppo checkpoints/imitation.pt
.\.venv\Scripts\python.exe -m training train_ppo imitate --trade-features --games 160 --epochs 10 --checkpoint checkpoints/imitation-trade.pt
.\.venv\Scripts\python.exe -m training diagnose_ppo checkpoints/imitation-trade.pt
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/imitation-trade.pt --opponent planning --seed 400000 --seeds 12
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/imitation-trade.pt --reference-checkpoint checkpoints/imitation.pt --seed 430000 --seeds 12
```

Use `--opponent road` with the same benchmark seeds for the road-aware comparison. The feature experiment used the same 32,075 demonstrations and ten epochs as the initial imitation run.

On the 24-game audit panel, the original imitation policy made 393 of 706 offers with nonpositive teacher value (55.7%). The trade-feature policy made 57 of 645 (8.8%). The two policies visited different decisions within the same board and seat assignments.

| Benchmark on the same held-out seeds | Original imitation | Trade features |
| --- | ---: | ---: |
| Frozen planning bot | 2/72 | 6/72 |
| Road-aware bot | 1/72 | 11/72 |

On a separate 72-game panel, the trade-feature checkpoint beat the original imitation checkpoint 64 to 8. This experiment was run before PPO fine-tuning. The weighted benchmarks remain ahead.

### Full policy benchmark

Run the five-matchup benchmark with the local imitation and trade-feature checkpoints. Each matchup uses 504 fresh seeds and all six two-versus-two seat assignments, for 3,024 games per matchup. The report records checkpoint hashes, per-seed win counts, any unfinished games, and 95% intervals that account for games sharing a seed. The script saves completed blocks and resumes when the same output path, seeds, and checkpoints are supplied.

```powershell
.\.venv\Scripts\python.exe -m training benchmark_ppo --workers 7
```

The default report is `checkpoints/trade-benchmark.json`. Both policies are evaluated against the same weighted opponents on the same seed blocks.

The full benchmark completed all 15,120 games on seeds 700000 through 700503. Each matchup finished 3,024 games.

| Matchup | Win count | Win share | 95% board-seed interval |
| --- | ---: | ---: | ---: |
| Original imitation vs. frozen planning | 60/3,024 | 2.0% | 1.5% to 2.5% |
| Trade-feature imitation vs. frozen planning | 503/3,024 | 16.6% | 15.2% to 18.0% |
| Original imitation vs. road-aware | 49/3,024 | 1.6% | 1.2% to 2.1% |
| Trade-feature imitation vs. road-aware | 435/3,024 | 14.4% | 13.0% to 15.7% |
| Trade-feature imitation vs. original imitation | 2,593/3,024 | 85.7% | 84.4% to 87.0% |

## Road-planning features

The road-feature policy adds inputs for each legal road. They identify newly reachable settlement sites and the extra roads needed to reach them, estimate the best site's value, and show how the placement changes the longest connected route. Award and immediate-win indicators use the simulator's Longest Road rules. The action-type head also receives a summary of the best available road options.

```powershell
.\.venv\Scripts\python.exe -m training train_ppo imitate --trade-features --road-features --games 160 --epochs 10 --checkpoint checkpoints/imitation-trade-road.pt
.\.venv\Scripts\python.exe -m training diagnose_ppo checkpoints/imitation-trade-road.pt
.\.venv\Scripts\python.exe -m training benchmark_ppo --road-checkpoint checkpoints/imitation-trade-road.pt --workers 7
```

The imitation run reused the 32,075 expert decisions and ten epochs from the trade experiment. The benchmark uses fresh seeds 800000 through 800503, with all six seat assignments for each of three matchups. The road-and-trade checkpoint plays the frozen planning bot, the road-aware weighted bot, and the trade-only checkpoint. The resumable raw report is `checkpoints/road-benchmark.json`.

The road-and-trade checkpoint completed all 9,072 games.

| Opponent | Wins | Win share | 95% board-seed interval |
| --- | ---: | ---: | ---: |
| Frozen planning bot | 921/3,024 | 30.5% | 28.7% to 32.2% |
| Road-aware weighted bot | 808/3,024 | 26.7% | 25.0% to 28.4% |
| Trade-only imitation checkpoint | 2,047/3,024 | 67.7% | 66.0% to 69.4% |

Against the weighted bots, the previous trade-only benchmark on independent seeds measured 16.6% and 14.4%. The road inputs increased those rates by 13.8 and 12.3 percentage points. In the 24-game decision audit, roads with nonpositive teacher scores fell from 48/261 (18.4%) to 10/240 (4.2%). The weighted benchmarks still lead.

## Opening settlement features

For each legal opening settlement, the policy sees production by resource for the site and for its combined openings, resources the site adds to its existing production, and the cards granted by a second placement. It also sees how many nearby settlement sites a starting road could open and the best discounted production along those routes. The existing action mask enforces placement rules.

```powershell
.\.venv\Scripts\python.exe -m training train_ppo imitate --trade-features --road-features --opening-features --games 160 --epochs 10 --checkpoint checkpoints/imitation-trade-road-opening.pt
.\.venv\Scripts\python.exe -m training diagnose_ppo checkpoints/imitation-trade-road-opening.pt
.\.venv\Scripts\python.exe -m training benchmark_ppo --opening-checkpoint checkpoints/imitation-trade-road-opening.pt --workers 7
```

The run used the same 32,075 expert decisions and ten epochs as the road-feature experiment. Each matchup uses seeds 900000 through 900503 and all six seat assignments. The raw report is `checkpoints/opening-benchmark.json`.

The opening-feature checkpoint completed all 9,072 games.

| Opponent | Wins | Win share | 95% board-seed interval |
| --- | ---: | ---: | ---: |
| Frozen planning bot | 1,375/3,024 | 45.5% | 43.6% to 47.3% |
| Road-aware weighted bot | 1,171/3,024 | 38.7% | 37.1% to 40.4% |
| Road-and-trade imitation checkpoint | 1,942/3,024 | 64.2% | 62.4% to 66.0% |

The prior checkpoint won 30.5% against frozen planning and 26.7% against the road-aware weighted bot on independent seeds. The respective gains were 15.0 and 12.0 percentage points. In the small decision audit, the mean teacher opening-site score advantage dropped from 1.129 to 0.022 over 96 opening decisions per checkpoint. Both weighted benchmarks still lead.

## Batched benchmark inference

Use `--batch-size 12` to keep up to 12 games active per worker and score neural turns together. Each game keeps independent bot random generators and the simulator still validates every move. Batch size 1 uses serial inference. Batched runs use a separate report filename by default and record their batch size in the report.

```powershell
.\.venv\Scripts\python.exe -m training benchmark_ppo --opening-checkpoint checkpoints/imitation-trade-road-opening.pt --workers 7 --batch-size 12
```

In a local timing comparison using seven configured workers and seeds 900000 through 900023, both modes completed the same 432 games across the three opening matchups. Serial inference took 97.3 seconds and batches of 12 took 76.7 seconds, a 21.2% reduction in wall time. The modes matched on each seed's win, completion, and trade counts, including the results in the original opening benchmark report. A regression test also compares individual actions and emitted events on seeded games.

## Opponent hand probabilities

The policy already receives expected resource counts. The belief feature experiment also gives it the chance that each rival can afford a settlement, city, or development card. For each eligible robber target, it sees the probability of drawing each resource and the expected improvement to its own build plan. All of these inputs come from that player's resource tracker and visible board.

```powershell
.\.venv\Scripts\python.exe -m training train_ppo imitate --trade-features --road-features --opening-features --belief-features --games 160 --epochs 10 --checkpoint checkpoints/imitation-opponent-beliefs.pt
.\.venv\Scripts\python.exe -m training benchmark_ppo --belief-checkpoint checkpoints/imitation-opponent-beliefs.pt --workers 7 --batch-size 12
```

The training setup uses the same road-aware teacher and training seeds as the opening experiment. The benchmark uses 504 fresh seeds from 1000000 through 1000503 and all six seat assignments for each matchup. The report is `checkpoints/opponent-belief-benchmark-batch12.json`.

The batched two-versus-two run completed all 9,072 games.

| Opponent | Wins | Win share | 95% board-seed interval |
| --- | ---: | ---: | ---: |
| Frozen planning bot | 1,312/3,024 | 43.4% | 41.6% to 45.1% |
| Road-aware weighted bot | 1,227/3,024 | 40.6% | 38.9% to 42.3% |
| Opening imitation checkpoint | 1,539/3,024 | 50.9% | 49.2% to 52.6% |

The direct comparison did not establish a win-rate gain. On independent seeds against the weighted policies, the opening checkpoint previously won 45.5% against frozen planning and 38.7% against the road-aware bot.

For future policy comparisons, use `--candidate-seats 1` to evaluate one copy of the candidate against three copies of the reference. The runner rotates the candidate through four seats on each of 756 seeds by default, giving 3,024 games per matchup. The equal-strength reference is 25% in this format. The default one-versus-three seed range is separate from the earlier two-versus-two range.

## Screening and promotion

Use a decision audit to check the behavior being changed. For the hand-probability experiment, the robber audit compared both checkpoints on the same positions, conditioning on tiles with multiple eligible victims. Across 600 such tiles in 134 positions, estimated build progress from the candidate's victim choice averaged 0.3639 versus 0.3406 for the opening checkpoint.

```powershell
.\.venv\Scripts\python.exe -m training diagnose_ppo checkpoints/imitation-opponent-beliefs.pt --robber-reference checkpoints/imitation-trade-road-opening.pt --candidate-seats 1 --seed 1110000 --seeds 6
.\.venv\Scripts\python.exe -m training benchmark_ppo --stage screen --candidate-checkpoint checkpoints/imitation-opponent-beliefs.pt --control-checkpoint checkpoints/imitation-trade-road-opening.pt --workers 7 --batch-size 12
```

The screen plays 400 games per checkpoint against frozen planning, with one candidate or control bot and three weighted bots. Both checkpoints play each of the 100 seeds in all four seats. The report pairs wins by board seed and gives an interval for the win-share difference. A screen with a positive lower 95% bound warrants the larger promotion test. Close results remain inconclusive.

Use `--stage promotion` with the same checkpoints for 3,024 games per checkpoint on a separate seed range. Use `--weighted-opponent road` for another comparison against the road-aware weighted bot after a clear planning gain.

The hand-probability checkpoint won 80/400 games (20.0%) in the screen. The opening checkpoint won 84/400 (21.0%) against the same opponent on the same seeds. The paired difference was -1.0 percentage point, with a 95% interval of -5.5 to +3.5 points. The screen gave no clear gain, so the opening checkpoint remains the reference and the promotion run was skipped.

## PPO fine-tuning against frozen planning

Use `--training-opponent planning` to fine-tune with one learner against three frozen planning bots. The learner rotates seats and receives a reward of one for a win and zero otherwise. Four updates at a learning rate of `0.0001` collected 16,605 learner decisions and 45 wins across 167 training games.

```powershell
.\.venv\Scripts\python.exe -m training train_ppo train --initialize-from checkpoints/imitation-trade-road-opening.pt --training-opponent planning --updates 4 --batch-actions 4096 --learning-rate 0.0001 --seed 1400000 --checkpoint checkpoints/ppo-opening-vs-planning.pt
.\.venv\Scripts\python.exe -m training benchmark_ppo --stage screen --candidate-checkpoint checkpoints/ppo-opening-vs-planning.pt --control-checkpoint checkpoints/imitation-trade-road-opening.pt --seed 1401000 --workers 7 --batch-size 12
```

On the 100 held-out seeds with four seat rotations each, the fine-tuned checkpoint won 92/400 games (23.00%) and the starting checkpoint won 93/400 (23.25%). The paired difference was -0.25 percentage points, with a 95% interval of -4.0 to +3.5 points. The opening imitation checkpoint remains the reference. The candidate skipped the promotion benchmark because the interval included zero.

## Neuroevolution

Generate six independent copies of the opening imitation checkpoint. Each mutation adds Gaussian noise to the parameters that control action selection, with a standard deviation of 2.5%, 5%, or 10% of each tensor's root mean square weight. There are two draws at each scale. The value head is preserved. The first mutation uses seed 1499000, and the other five use the next five seeds.

```powershell
.\.venv\Scripts\python.exe -m training mutate_ppo checkpoints/imitation-trade-road-opening.pt checkpoints/neuroevolution-01 --seed 1499000
$mutationArguments = foreach ($index in 1..6) { '--candidate-checkpoint'; "checkpoints/neuroevolution-01/mutation-$index.pt" }
.\.venv\Scripts\python.exe -m training benchmark_ppo --stage screen @mutationArguments --control-checkpoint checkpoints/imitation-trade-road-opening.pt --seed 1500000 --workers 7 --batch-size 12 --output checkpoints/neuroevolution-01/screen.json
.\.venv\Scripts\python.exe -m training benchmark_ppo --stage promotion --candidate-checkpoint checkpoints/neuroevolution-01/mutation-1.pt --control-checkpoint checkpoints/imitation-trade-road-opening.pt --seed 1510000 --workers 9 --batch-size 12 --output checkpoints/neuroevolution-01/confirmation.json
```

The screen evaluated the parent and all six variants against three frozen planning bots on the same 100 boards from all four seats. The top-scoring candidate advanced to a 3,024-game comparison on fresh boards.

| Checkpoint | Noise scale | Screen wins | Change vs. parent |
|---|---:|---:|---:|
| Parent | | 90/400 (22.50%) | |
| Mutation 1 | 2.5% | 96/400 (24.00%) | +1.50 pp |
| Mutation 2 | 2.5% | 90/400 (22.50%) | 0.00 pp |
| Mutation 3 | 5% | 90/400 (22.50%) | 0.00 pp |
| Mutation 4 | 5% | 92/400 (23.00%) | +0.50 pp |
| Mutation 5 | 10% | 89/400 (22.25%) | -0.25 pp |
| Mutation 6 | 10% | 73/400 (18.25%) | -4.25 pp |

Mutation 1 won 629/3,024 games (20.80%) in confirmation. The parent won 628/3,024 (20.77%). The paired change was +0.03 percentage points, with a 95% interval of -0.83 to +0.90 points. The opening imitation checkpoint remains the reference.

## Evolution strategies

Each update starts from the previous checkpoint and tests 12 pairs of opposite Gaussian perturbations. Noise uses 5% of the root mean square weight of each policy tensor. Each pair plays both variants against three frozen planning bots on the same 32 boards from all four seats. The update weights each direction by the difference in its two win rates, using a learning rate of `0.10`. Each round uses new board and mutation seeds and completes 3,072 training games. The value head is preserved.

```powershell
.\.venv\Scripts\python.exe -m training evolve_ppo checkpoints/imitation-trade-road-opening.pt checkpoints/evolution-strategies-01 --rounds 3 --pairs 12 --seeds 32 --workers 9 --batch-size 12
$candidates = foreach ($round in 1..3) { '--candidate-checkpoint'; "checkpoints/evolution-strategies-01/round-$round.pt" }
.\.venv\Scripts\python.exe -m training benchmark_ppo --stage screen @candidates --control-checkpoint checkpoints/imitation-trade-road-opening.pt --seed 1610000 --workers 9 --batch-size 12 --output checkpoints/evolution-strategies-01/screen.json
.\.venv\Scripts\python.exe -m training benchmark_ppo --stage promotion --candidate-checkpoint checkpoints/evolution-strategies-01/round-1.pt --control-checkpoint checkpoints/imitation-trade-road-opening.pt --seed 1620000 --workers 9 --batch-size 12 --output checkpoints/evolution-strategies-01/confirmation.json
```

The training reports record all four seat rotations and checkpoint hashes. Re-running with the same arguments resumes from the last saved block. The screen plays 400 games per checkpoint on a separate set of shared board seeds. The strongest evolved checkpoint advances to a fresh 3,024-game comparison against the original checkpoint.

| Checkpoint | Screen wins | Change vs. original |
|---|---:|---:|
| Original | 79/400 (19.75%) | |
| Round 1 | 81/400 (20.25%) | +0.50 pp |
| Round 2 | 81/400 (20.25%) | +0.50 pp |
| Round 3 | 79/400 (19.75%) | 0.00 pp |

Rounds 1 and 2 tied in the screen. Round 1 advanced as the earlier checkpoint.

Round 1 won 614/3,024 games (20.30%) in confirmation. The original won 617/3,024 (20.40%). The paired difference was -0.10 percentage points, with a 95% interval of -0.60 to +0.40 points. The opening imitation checkpoint remains the reference. The road-aware benchmark was skipped because the planning comparison did not show a clear gain.

## Four-player mutation tournaments

Each generation creates three challengers from the current checkpoint. Each challenger changes exactly three randomly selected policy weights. A probe of the most-changed action probabilities on two separate boards chooses a mutation scale of 1, 4, 16, or 64 times the initial perturbations. The parent and all three challengers play 1,000 games on 250 seeded boards, taking each seat once per board. Starting lineups vary across boards. The highest win count selects the next parent. The incumbent takes ties involving it, and the lowest challenger number breaks ties among challengers.

The opening checkpoint first plays 1,000 games against three frozen planning bots. After ten generations, both the final checkpoint and the opening checkpoint play 1,000 games each against the same frozen opponents on a fresh matched board panel. A 95% interval for their win-rate difference is calculated across board seeds.

```powershell
.\.venv\Scripts\python.exe -m training tournament_evolution checkpoints/imitation-trade-road-opening.pt checkpoints/tournament-evolution-01 --generations 10 --seeds 250 --workers 9 --batch-size 24
```

The output directory saves every generation's winner alongside its mutation settings and per-board results. The same command resumes saved panels.

| Generation | Parent wins | Challenger 1 | Challenger 2 | Challenger 3 | Selected |
|---:|---:|---:|---:|---:|---|
| 1 | 239 | 265 | 247 | 249 | Challenger 1 |
| 2 | 247 | 251 | 248 | 254 | Challenger 3 |
| 3 | 244 | 250 | 250 | 256 | Challenger 3 |
| 4 | 249 | 265 | 248 | 238 | Challenger 1 |
| 5 | 262 | 235 | 243 | 260 | Parent |
| 6 | 249 | 254 | 243 | 254 | Challenger 1 |
| 7 | 242 | 251 | 248 | 259 | Challenger 3 |
| 8 | 257 | 234 | 248 | 261 | Challenger 3 |
| 9 | 263 | 237 | 256 | 244 | Parent |
| 10 | 257 | 250 | 242 | 251 | Parent |

The opening checkpoint won 213/1,000 games (21.3%) on the initial baseline panel starting at seed 1700000. On the fresh matched panel starting at seed 1720000, the opening checkpoint won 222/1,000 (22.2%) and the final checkpoint won 198/1,000 (19.8%). The paired difference was -2.40 percentage points, with a 95% interval of -4.40 to -0.40 points.

## Graph policy smoke test

The graph encoder passes messages between resource tiles, intersections, and road segments. The policy uses the corresponding node embedding to score settlement, city, road, and robber locations. It uses the existing legal action masks, trade features, and opponent-hand tracker.

Save a randomly initialized graph checkpoint and play a seeded panel against the planning bot. This exercises inference, checkpoint loading, and trading with untrained weights.

```powershell
.\.venv\Scripts\python.exe -m training train_ppo init-graph --seed 0 --checkpoint checkpoints/graph-untrained.pt
.\.venv\Scripts\python.exe -m training train_ppo evaluate --checkpoint checkpoints/graph-untrained.pt --opponent planning --seeds 1
```

## Main-turn strategy reranker

The reranker compares legal builds, development-card purchases, trades, and waiting using a frozen graph encoder and a learned win-probability score. Its inputs include production and port rates for each seat, progress toward both awards, expansion sites, and the hand available after a completed trade. The simulator plays out trade responses.

The collector samples one decision per board from games driven by graph imitation or frozen planning. It tests each nominated move under matched future seeds, follows its goal briefly, and then lets the frozen policies finish the game. The trainer holds out whole boards and uses scoring builds and award ownership as auxiliary prediction targets.

```powershell
.\.venv\Scripts\python.exe -m training strategy_training collect --workers 8
.\.venv\Scripts\python.exe -m training strategy_training train
.\.venv\Scripts\python.exe -m training benchmark_ppo --stage promotion --weighted-opponent tournament --candidate-checkpoint checkpoints/graph-strategy.pt --candidate-checkpoint checkpoints/graph-imitation.pt --seed 1850000 --workers 8 --batch-size 12 --timing-seeds 12 --output checkpoints/graph-strategy-tournament.json
```

The first run used 23,160 continuations from 500 positions. On 756 fresh tournament boards, the reranker won 253/3,024 games (8.37%), the graph imitation checkpoint won 1,346/3,024 (44.51%), and frozen planning won 1,528/3,024 (50.53%). The reranker trailed the graph by 36.14 percentage points, with a paired 95% interval of 34.17 to 38.12 points behind. In a separate 96-game decision sample, the reranker ended the turn at 280 of 681 decisions with a city available and at 273 of 1,185 decisions with a development-card purchase available.
