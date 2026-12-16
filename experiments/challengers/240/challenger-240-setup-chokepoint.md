# Challenger 240: avoiding contested opening-road edges

**Rejected at fit; no release.** The experiment changes only free setup road direction. For each legal first edge it measures distinct settlement destinations reached directly or through an additional road that becomes legal after that edge. It weights the best destination and 30% of the next, discounting destinations requiring another road. The robust arm blends the nominal portfolio (35%) with the worst portfolio after one currently available rival road takes a potential follow-on edge (65%). If there are two paths to a site, the loss of one need not remove that site. Rival placements are structural opportunities, not predictions of hidden cards or future draft choices. Settlement placements, paid road decisions, and proven win paths are unchanged.

| Arm | Ordinary wins / 216 | Strict wins / 120 |
| --- | ---: | ---: |
| Exact Robust Evolution 70 | 82 | 47 |
| Weight 2, nominal | 83 | 46 |
| Weight 2, robust | 84 | 46 |
| Weight 5, nominal | 83 | 48 |
| Weight 5, robust | 81 | 46 |

The best robust arm gained 0.93 percentage points over incumbent (board-paired 95% interval −1.65 to +3.50) and 0.46 over nominal, just below predeclared fit floors of 1.0 and 0.5 points. No formal release holdouts were triggered. All 1,680 games finished. Four focal seats and six rival orders using natural dice, exact Robust Evolution 70, Graph Imitation and Frozen Planning.

Independent diagnostic, 96 exact anchor source games at seed 25953500. Of 192 setup-road menus, 46 had a candidate whose next edge could be taken by a currently legal rival road; 20 had this exposure on the incumbent direction. Weight 5 nominal and robust made 10 and 24 edits, with 14 differing decisions. A single changed position per eligible game was reservoir-sampled (21 completed branches per arm). By turn 12, live/nominal/robust retained 9/13/13 open connected sites, and built 3/3/4 paid settlements, 18/19/19 paid roads and 4/4/4 cities in total. The subset is not a representative win-rate estimate. The stronger robust setting changed choices but did not improve ordinary wins.

Staged native Play completed 16 actual request-interface games with legal actions and private opponent hands concealed. Weight 2 robust changed 3 of 32 setup-road decisions versus nominal, with all four human positions covered and a 1,154-byte diagnostic model. 905 Python tests, one skip.
