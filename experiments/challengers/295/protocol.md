# Challenger 295: match dice, resample future cards and theft

Challenger 294 found no repeatable advantage from more dice tapes when each
decision held the simulator's original future development deck and theft RNG
fixed. This diagnostic isolates whether a teacher with the same simulation
budget makes better choices when those unrealized events vary.

## Design

- Starting trajectories: exact Robust Evolution 70, with one copy of the
  incumbent, Graph Imitation and Frozen Planning as the three rivals.
  Each opponent group is run in ordinary and conservative-trader mode.
  Source seed 31447000, 24 boards per regime times four focal seats.
  Every six-board block per regime uses all six opponent orders. The fourth
  block is disjoint held data; the first three are development data.
- One legal decision per eligible source game, stratified by city, settlement
  and other post-roll economics as in Challenger 294. Take the incumbent
  action and at most two additional choices from the same cross-family menu,
  ordered by incumbent prior. Do not substitute for same-turn winning plans
  or act near the nine-point guard. Trade offers are outside this experiment.
- Two matched proposal arms, eight terminal branches per move each:
  1. Fixed latent future: vary only the dice tape while leaving the exact
     remaining deck order and theft RNG as captured in the snapshot.
  2. Varied latent future: use the exact same dice tapes in the same order,
     but independently reshuffle the still-unseen deck and reset the future
     theft RNG for each tape, identically before branching each legal action.
     The remaining composition, existing opponent hands, already drawn dev
     cards, prior observations and bank are unchanged. World selection is
     offline; no hidden information is added to a student feature vector.
- Each arm takes its highest terminal-win count, ties retaining the earliest
  move (incumbent first). Audit both choices and the incumbent on eight
  additional varied worlds, two disjoint halves of four. There is no look at
  audit outcomes when choosing moves or setting the research gate. Count
  net continuation winners and per-position equally weighted pairwise win
  gap MSE; bootstrapping by board is descriptive only.
- Distill only if the two teachers choose differently at least eight times
  in each held regime, and the varied-world teacher beats both fixed teacher
  and exact incumbent in both audit halves of each held regime. This is a
  one-move intervention conditional on the source model, not prospective
  match performance and not a release gate. No model is shipped based on it.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
A=experiments/challengers/295/challenger-295-future-worlds
python -m training collect_future_world_teacher --boards 24 --workers 7 --seed 31447000 --output "$A.json"
python -m training audit_future_world_teacher "$A.json" "$A.audit.json"
```

## Outcome

All 192 source games completed, yielding 161 eligible positions and 10,560
terminal continuations. Held coverage was 19 menus across six boards in each
trading regime. On the two ordinary audit halves the varied-world teacher
lost four and tied relative to the incumbent; it tied and gained three
relative to the fixed teacher. On strict audits it gained three then lost
four against the incumbent, and gained one then lost seven against the
fixed teacher. The two teachers disagreed nine times in ordinary and six
times in strict; the varied-world teacher failed the research gate.

The per-position win-gap MSE on the independent ordinary worlds improved
over the fixed teacher (0.04359 vs 0.06771) but was worse than predicting
no move difference (0.03317). On strict worlds it was worse than both
(0.07182 vs 0.05154 fixed and 0.04167 neutral). No student was fit and
nothing entered the release screen. These are single-intervention audit
outcomes, not full-game policy win rates.

Label SHA-256: `72f9b4eb9facfcd5b6b8b82b209301318cbf2f51b79bb06964ce0a196d9c2b87`.
Verified board splits, exact paired world seeds and all label sizes.
Full suite: 1,065 tests, one skipped.
