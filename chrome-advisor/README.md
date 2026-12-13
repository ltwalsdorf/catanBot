# catanBot QA Player

## Read a Colonist Bots match

1. On Colonist.io, start a **4 Player** match under **Play → Bots**.
2. Click the **catanBot QA Player** icon in Chrome's toolbar, then click **Read match** on the floating card.
3. Expand **Observed state** to see the active prompt, seats, terrain, token numbers, piece and port candidates, and the latest game-log entries.

Chrome captures the active tab only after you open the reader and start scanning. The capture is cropped to the visible game canvas and analyzed locally. Observed state stays in the tab's extension memory and is cleared when the game changes or the page reloads. **Stop** leaves the last observation in memory. Other scripts in the extension can read a copy with `catanBotColonistReader.snapshot()`.

## Test a Colonist action

Expand **Test an action** in the floating card to exercise a single control in the current four-player Bots match. The test panel supports dice rolls, trade composer opening, incoming trade responses, player offers, bank and port exchanges, and road, settlement, and city placement. Each command checks the current match and visible prompt. If the expected game feedback is missing, the card reports it without retrying the action.

Enter trade bundles using the simulator resource names, such as `ore:1` or `wood:1, brick:2`. Player and bank offers share the visible give and receive controls, with different submit buttons. For placement tests, use the simulator's edge ID for a road or vertex ID for a settlement or city. These commands are QA controls and require browser verification across the different game states. Model-controlled play on Colonist still needs the full visible state and policy integration.

## Play in the local training lab

The extension plays the human seat in a private lab match using the existing Graph imitation model and the simulator's normal action path.

1. From the repo root, run `python -m http.server 8765 --bind 127.0.0.1 --directory docs`.
2. Open `chrome://extensions`, enable Developer mode, and load this `chrome-advisor` directory as an unpacked extension.
3. Open `http://127.0.0.1:8765/#/play` and start a match. Press **Play** on the floating card. Drag the header to move it and press **Stop** to take back control. A move already submitted can finish after Stop.

The build is scoped to the local QA origin. It receives a match ID, board revision, and current decision status from the game client. The client calls the model with the human seat's observation and submits each selected action through the same validation as a manual move. The QA client accelerates simulated opponent turns so a full match can be checked quickly.

## First-party QA client integration

The [page bridge](../docs/qa-bridge.js) wraps three client methods in a versioned message protocol. A QA build registers it on its approved origin. The extension's manifest and origin check must target that same origin.

| Method | Input | Result |
| --- | --- | --- |
| `inspect` | None | `{status, matchId, revision}` for the current private QA match. Use `none` with no match ID outside an eligible match. The other statuses are `waiting`, `ready`, `finished`, and `error`. Add `error` text for the last status. |
| `choose` | `{matchId, revision}` | `{id, args?}` for a legal action at that revision. Call the policy with the acting seat's `Observation` and feed it ordered seat-visible events. Treat action IDs as scoped to the match and revision. |
| `submit` | `{matchId, revision, action}` | Updated `inspect` state after the normal client action handler acknowledges the move. Recheck the match, revision, and action ID at submission. |

The policy adapter needs the board geometry and ports, visible pieces and scores, the test seat's hand and development cards, the current phase and trade offer, and the legal actions for that seat. The [simulator](../simulator.py) defines `Observation`, `Action`, and `ResourceObservation`. For a mid-game start, feed the tracker the seat-visible event history in order before the first decision.

The bridge uses `window.postMessage` on the exact QA origin. Requests contain `channel: 'catanbot.qa.v1.request'`, an `id`, the `operation`, and its `payload`. Responses contain `channel: 'catanbot.qa.v1.reply'`, the matching `id`, and either `result` or an `error` message. The browser lab implements the same contract in [play.js](../docs/play.js) and is the working reference for the extension's controls and move loop.
