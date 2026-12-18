# Challenger 348: Monopoly denial with identical card intake

Question: when the live bot already chooses to play a mature Monopoly, can we improve its resource choice by removing a leading rival's likely funded direct point without taking fewer cards or changing which immediate own point/development-card recipes are funded?

Start from full incumbent trajectories on independent sets of 144 fit boards and 144 held boards. Rotate every focal seat, every opponent order, and use both ordinary and conservative versions of the same opponents. A menu exists only on a legal post-roll Monopoly by the incumbent with no offer, no locked winning sequence, and no player showing nine points or more. The target rival has the most visible points among rivals (next turn resolves ties) and at least five. Rival hand probabilities come from the acting user's public-event resource tracker, not actual rival cards.

Three controls are evaluated on exactly the same sampled card, theft and dice futures:

1. Incumbent resource.
2. A distinct resource with identical total cards taken and identical immediately funded own city, settlement and development-card recipe types. The posterior chance of wiping out every funded direct-point recipe for the designated rival must improve by at least 2.5 percentage points. Choose the highest denial probability among eligible resources.
3. Most cards taken, breaking ties by incumbent score. This is a diagnostic, not an admissible learned edit unless it is the matched resource.

Freeze the board and position manifest before sampling any outcomes. Stable within-game selection keeps one position per source trajectory and balances position picks across boards and seats. Stop without exposing outcomes if any fit or held regime has fewer than eight menus. Where the same literal action fills two control slots, execute it once per future. The only learned alternative is the matched resource; use a fixed nine-feature difference vector, intercept, ridge penalty of 0.35 and predicted gain threshold of 3.5 percentage points. Freeze the fit-only model before running held continuations.

Measure terminal win, actual intake, the designated rival's contribution to it, direct point builds on the focal turn, and direct point builds on the rival's next turn. Unreached rival turns are counted separately; actual rival cards and branch events are outcomes, never features. The experiment holds intake, play timing and immediate recipe set constant, not subsequent resource usefulness.

To earn full-game evaluation the learned head must edit at least four held menus in each regime, strictly beat all three controls on held wins in both regimes, and at least tie the incumbent on each of two separate future-tape blocks. This is an intervention diagnostic, not a release result. The full-game validation gates and deployed site are unchanged.
