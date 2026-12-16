# Challenger 271: Can an unfunded maritime trade wait?

**Decision:** reject: no next-lap maritime profile cleared both fit controls. Exact incumbent: Robust Evolution 70, `classic-knight-preroll-v1`.

A port trade that does not enable an immediate build can spend cards that would have been useful by the next turn. The challenger compares the best project-readiness score after a lap under the current hand versus the resource payment. It computes payoff distributions from the same four natural rolls across every resource, versus the matched fractional mean-income control. Their production claims use the current robber and post-action bank for each possible roll; stock remains frozen for repeated rolls and a seven yields no production. The distribution uses caps set by the largest single project requirements. The mean control applies those caps to projected expected receipts, not to each outcome. Both variants apply the same simple excess-hand exposure penalty, not an explicit simulation of theft, seven or future spending.

The decision can only replace an inherited bank action with End when neither the hand nor the exchange immediately funds a legal paid project. There must be some readiness gain from the proposed exchange before forecasting. The model does not delay a legal development-card play, change trade terms, or interfere with late/terminal decision logic. Both cutoffs were set before simulation.

## Fitting and qualification
| Panel | Games per arm | Wins |
| --- | ---: | --- |
| fit | 216 | incumbent: 92, weight-0.12-mean: 92, weight-0.12-joint: 92, weight-0.28-mean: 92, weight-0.28-joint: 92 |
| fit_strict | 120 | incumbent: 38, weight-0.12-mean: 38, weight-0.12-joint: 38, weight-0.28-mean: 38, weight-0.28-joint: 38 |

1,680 completed games with four matched focal seats and six rival rotations. The mixed lineup contains the exact incumbent, Graph Imitation and Frozen Planning. Strict rivals refuse net-paying accept, counter and confirm acts. The joint model needs +0.5 percentage points relative to the paired mean-income control and +1.0 point over the incumbent, plus the strict floor before the formal screen.

## Independent audit and runtime
- Ordinary, 72 complete paired trajectories, 0 censored:
  - incumbent: 31 wins, 0 supported deferral decisions, 0 deferrals; 362 maritime trades, 107 cities, 316 settlements including setup.
  - weight-0.12-joint: 31 wins, 22 supported deferral decisions, 1 deferrals; 362 maritime trades, 108 cities, 315 settlements including setup.
  - weight-0.12-mean: 31 wins, 22 supported deferral decisions, 0 deferrals; 362 maritime trades, 107 cities, 316 settlements including setup.
- Strict, 72 complete paired trajectories, 0 censored:
  - incumbent: 23 wins, 0 supported deferral decisions, 0 deferrals; 328 maritime trades, 108 cities, 256 settlements including setup.
  - weight-0.12-joint: 23 wins, 24 supported deferral decisions, 0 deferrals; 328 maritime trades, 108 cities, 256 settlements including setup.
  - weight-0.12-mean: 23 wins, 24 supported deferral decisions, 0 deferrals; 328 maritime trades, 108 cities, 256 settlements including setup.

Counts compare independently evolving trajectories; they do not isolate the causal effect of each individual deferral. Native staged Play ran 16 completed legal games with 6 supported deferral decisions; rival hands remained hidden. Full test suite: 1,008 tests, one skip. No production publish.

- Matched board log SHA-256: `df0525f5976ba967f3cf985c1f13178ba8873280e3752996d060aee1d285ea62`
- Trajectory audit SHA-256: `fac3945edad51be6d5e5b648dff09ad84f6a8d8ba295ce6eee007869bd2e0478`
- Native Play SHA-256: `fa4ecd746aaa119674068a41a9c809fdaa3abee2a57e908093815308b24b4ec6`
