# catanBot Mission

Build a bot that learns to play Settlers of Catan as well as possible, with the goal of maximizing its chances of winning.

## Step 1 — Build a four-player Catan simulator

Build a simulator whose four-player base-game mechanics behave the same as [Colonist.io](https://colonist.io/). Use Colonist.io as the reference for setup, turn order, dice and resource production, building, trading, development cards, the robber, scoring, and victory conditions. Match how the reference game handles legal actions and rule interactions, including edge cases.

The simulator must run complete games with four bots playing against each other without human input. Each bot should make decisions using only the information available to its player. Bots must be able to propose trades to each other and decide whether to accept, reject, or counter an offer. The simulator must also support bank and port trades and apply the same trade rules and resource transfers as Colonist.io. Repeated self-play should give the bots enough experience to learn how to weight their decisions based on game situations and outcomes.

## Step 2 — Calculate opponents' possible resource hands

Give each bot a resource tracker that updates from its own view of the game. Track starting resources, dice payouts, completed trades, and spending on builds and development cards as exact changes whenever the resource types are visible.

Keep a weighted set of possible hands for all four players. When an opponent steals a hidden card from another opponent, branch each possible set of hands by the resources the victim could have held. In each branch, subtract one card from the victim and add that same card to the thief. Multiply the branch's prior weight by the fraction of the victim's hand made up of the stolen resource. For example, a hand with two wheat and one ore branches into a wheat steal with probability two-thirds and an ore steal with probability one-third.

Use later evidence, such as confirmed spending, completed trades, or visible hand totals, to eliminate impossible hands. Merge identical sets of hands by adding their weights, then normalize the remaining weights. If discard contents are hidden, track feasible discards and account for the fact that the player chooses which cards to discard.

Expose each opponent's possible resource counts, expected counts, and the probability that they can afford a build or fulfill a trade. Validate the tracker against the simulator's actual hands while giving each bot only the events and cards it can observe during play.

## Step 3 — Build and tune a weighted baseline bot

Build a bot that scores legal actions using weighted features. For settlement placement, consider expected resource production, resource diversity, and room to expand. For trades, consider whether the exchange brings the bot closer to a build, how likely the other player is to have the requested cards, and whether the exchange helps that player threaten a win. Start with a small set of candidate offers, such as trading a surplus resource for one needed to build.

Start with hand-picked weights, then tune them through four-player tournaments against fixed bots with different strategies. Compare the tuned bot with its original version against the same opponents on fresh games with rotated seats. Measure whether the hand estimates from Step 2 improve win rates by evaluating the same bot with and without those estimates.

Step 3 is complete when the tuned bot wins more often than its original version in that evaluation and the effect of the hand estimates has been measured. Use the tuned bot as a benchmark for future learning approaches.

## Step 4 — Train a bot that beats the tuned baseline

Start with a small graph neural network. Represent resource tiles, intersections, and road segments as connected parts of the board. Pass information between them so the policy can learn which tiles supply a settlement and which roads open new building sites. Use the representation of each relevant tile, intersection, or road segment to score candidate moves there.

Give the policy the acting player's hand, public game state, any current trade offer, and opponent-hand estimates from Step 2. Reuse the simulator's legal action masks and the current trade action space. Verify that the graph policy can finish full four-player games with player-to-player trading enabled.

Warm-start the graph policy on the road-aware bot's demonstrations, then fine-tune it with action-masked Proximal Policy Optimization (PPO) using wins in complete games as the reward. Train against a mix of fixed weighted bots and frozen snapshots of the learned policy. Keep the opening-feature imitation checkpoint as the existing neural reference. Step 4 is complete when a learned policy achieves a reliably higher win rate than the frozen planning bot in the evaluation in Step 5.

## Step 5 — Compare the learned policies and select a bot

Train a fully connected control using the same player-visible information, opponent-hand tracker, action space, expert demonstrations, opponent pool, PPO setup, and training budget as the graph policy. Use the existing opening-feature imitation checkpoint to measure progress from the best previously tested neural policy.

Evaluate each learned policy and the frozen planning bot separately against the same three fixed opponents, including strategies absent from training. Use held-out four-player games with trading enabled and rotate each candidate through all four seats on each board seed. Report paired win-rate differences with confidence intervals across board seeds, along with training cost and decision time.

Use this comparison to decide whether the graph encoder improves play enough to justify its cost. Advance the best-performing learned policy that clears the frozen planning benchmark to Step 6.

## Step 6 — Enable the bot to play on Colonist.io

Identify a way for the trained bot to participate in Colonist.io games with the platform's permission. Build an integration that translates the game events and private information visible to the bot's seat into the same observations used in the simulator, then submits the bot's chosen actions through the permitted interface.

Verify the integration in an authorized test game. The bot should complete a full four-player game, including player-to-player trading, and keep its game state and opponent-hand estimates synchronized with the events it observes.
