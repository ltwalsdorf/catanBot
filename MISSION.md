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

Train a small neural network with action-masked Proximal Policy Optimization (PPO) in complete four-player games with trading enabled. Give the bot the board, its own hand, the current trade offer when relevant, and the opponent-hand estimates from Step 2. Use the simulator to limit the bot to legal actions based on what it can observe, and use game outcomes to teach it which decisions improve its chances of winning.

Train against a mix of the tuned baseline and earlier versions of the learning bot so it encounters different playing and trading styles. Evaluate the learned bot and the tuned baseline separately against the same three fixed opponents in held-out games, rotating each candidate through all four seats.

Step 4 is complete when the learned bot achieves a reliably higher win rate than the tuned baseline under the same evaluation conditions. Use the resulting policy as a benchmark for a future graph neural network experiment.

## Step 5 — Test whether a graph neural network improves play

Train a graph neural network that represents the board as connected tiles, intersections, and road segments. Use those connections to learn relationships such as which tiles supply a settlement and which roads open new building sites.

Compare the graph model with the Step 4 bot using the same game information, opponent-hand tracker, PPO setup, and training budget. Evaluate both bots in held-out four-player games with trading enabled. Rotate seats and include opponents with strategies neither model encountered during training.

Step 5 is complete when the comparison shows whether any win-rate improvement justifies the graph model's training and decision-time costs. Keep the model that best meets the project's performance goals.

## Step 6 — Enable the bot to play on Colonist.io

Identify a way for the trained bot to participate in Colonist.io games with the platform's permission. Build an integration that translates the game events and private information visible to the bot's seat into the same observations used in the simulator, then submits the bot's chosen actions through the permitted interface.

Verify the integration in an authorized test game. The bot should complete a full four-player game, including player-to-player trading, and keep its game state and opponent-hand estimates synchronized with the events it observes.
