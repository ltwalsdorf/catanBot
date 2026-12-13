# Chrome extension handoff

## Current checkpoint

- Chrome has the unpacked extension installed. Its **Test an action** panel runs one action at a time in a four-player Colonist Bots match.
- The screen reader matched all 19 terrain tiles and 18 dice tokens in a live match. It identified the four seats and saw the action log and phase update after a settlement. Port and piece recognition still produce incomplete or extra candidates.
- The extension placed and confirmed a setup settlement in Chrome. A manual walkthrough verified the dice roll, setup road placement, and player trade flow through final confirmation. The browser connection dropped during the extension-driven road test.
- The control fixtures cover dice, incoming responses, player offers, bank trades, paid builds, and a wrong-phase guard. The local training lab has already completed model-driven matches in Chrome.

## Next steps

1. **Resume live control QA.** Reload the unpacked extension to pick up the latest guards. Start a four-player **Bots** match on Colonist and use **Test an action** to verify a setup road and a dice roll. Check that each action advances the prompt or adds the expected log entry exactly once.
2. **Finish the trade checks.** Accept one incoming offer and decline another. Send an outgoing offer through the panel and verify the responder confirmation step. Run a bank exchange and a port exchange through the same composer. Check the selected quantities and resulting hand against the visible UI, including when the game disables an exchange.
3. **Verify paid builds.** With the required cards in hand, test a road, a settlement, and a city upgrade during **Your Turn**. Check that the extension selects the intended edge or vertex, locates the confirmation, and sees the matching action in the log.
4. **Complete the model input.** Reconcile pieces and ports with the visible board. Decode the test seat’s hand, development cards, current robber location, active offer, and legal targets. Convert the verified state and ordered events into the simulator’s `Observation` and `Action` formats. Pause when a required field is missing or stale.
5. **Connect the policy and verify a full match.** Select one model action at a time, recheck the match and decision before submitting it, and wait for acknowledgment before choosing again. Verify Play, Stop, and recovery after a disconnect. Finish a full Bots match and check that the decision trace matches the accepted moves. Use the approved detector test setup to check telemetry and detection outcomes.

Run these from the repo root before resuming browser QA.

```powershell
node tools/play-ui-tests/colonist-controls.cjs
python -m unittest test_simulator test_resource_tracker
```

See [README.md](README.md) for how to open the card and enter a test action.
