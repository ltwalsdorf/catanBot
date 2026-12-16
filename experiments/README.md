# Training artifacts

Open [challengers/](challengers/) and select the three-digit run number. Each folder
keeps the fitted configuration and validation report together with any raw game
results, audits, notes and native runtime checks for that run.

For future runs, use `experiments/challengers/NNN/challenger-NNN-description.json`
as the training output. The training scripts write companion archives next to it.
Candidate policy code, training entry points, and tests are in [training/](../training/).

Only published checkpoints go in [docs/models/](../docs/models/). The View
dashboard links historical releases to pinned commits, so the file names used in
those original releases are still available there.
