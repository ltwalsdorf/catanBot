# 476: Trade history from the maker's two previous turns

Ch475 found no earlier same-turn negotiation steps in thousands of legal
incoming decisions in the exact simulated lineups. This study tests a
different source of information: similar requested resources in the
maker's previous two completed turns, with the older turn downweighted.
The current turn's quote is never included as history. A recorded trade,
bank exchange, or paid construction can invalidate the relevant resource.
Conservatively invalidate all tracked resources after discard, involved
theft or monopoly. Refusal, cancel and acceptance without confirmation
do not establish a transfer or a rival's holdings.

Compare the incumbent response with the literal opposite accept/reject
choice (counter is preserved as the natural arm when chosen). The
trained rankers use only the actual menu and actor-visible events.
A base head omits history. A control head gets identically shaped
features using a fixed rotation of the current quote's resource
identities against the same observed history. Compare both controls at
the same edit count as the history head. That controls for indiscriminate
extra edits and generic trade activity. Only board-disjoint held
continuations inform the diagnostic gate, with no use of external chat
transcripts or observed human game results.

```sh
python -m training train_prior_turn_trade_history --output experiments/challengers/476/paired.json
python -m training audit_prior_turn_trade_history --input experiments/challengers/476/paired.json --output experiments/challengers/476/audit.json
```

## Results

The first qualifying opportunity appeared on 72 ordinary and 70 strict
fitting boards; 71 ordinary and 70 strict held boards out of 72 per
market/fold. This used 32 fit and 28 held menus at eight matched tapes
each, for 960 terminal branches.

| Market | Natural | Always switch | Base | Equal-edit base | Equal-edit resource rotation | History |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 40 | 35 | 39 | 40 | 40 | 39 |
| Strict | 30 | 33 | 29 | 29 | 29 | 29 |

Each count is out of 112 paired conditional tapes. The history head
changed two ordinary menus and one strict menu. It differed on two
ordinary menus from each equal-budget control and none in strict.
Trade closure was 32/32 ordinary and 16/24 strict (natural/history).
History was available but did not improve this decision ranker. No
prospective win-rate comparison or release. Four exact held/fit menu
replays, verified refit, and 1,550 tests run with one skip.
