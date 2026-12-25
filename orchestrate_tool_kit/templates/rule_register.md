# Rule register

One line per rule the system applies. Every rule names its evidence, so you know
which rules the answer key backs and which rest on the spec's wording alone.
Pairs with the `reconciling-spec-and-sample-labels` skill.

| Source | Meaning | How to treat it |
|---|---|---|
| SPEC | A sentence in the problem statement (quote it) | Default for every case |
| SAMPLE | Labels contradict or refine the spec on ≥2 samples (list them) | Keep, scoped to the field and cases those labels show |
| CONVENTION | A choice neither decides, or backed by 1 sample | Compare alternatives before/after; keep the evidence |
| UNTESTED | Scenario with 0 labelled rows | Decide from the spec; list in README limitations |

| id | rule | field(s) | source | evidence | scope |
|---|---|---|---|---|---|
| R1 | Blank amounts are read from the linked image, never treated as 0 | amount | SPEC | "Do not treat a blank amount as zero" | all rows |
| R2 | | | SAMPLE | samples s03, s08, s12 | |
| R3 | | | CONVENTION | sweep in runs/sweep.md | |
| R4 | | | UNTESTED | 0 labelled / 41 scored rows | |

## Invariants derived from definitions

Each spec sentence that links two fields becomes a check in `check_invariants.py`:

| id | invariant | spec sentence |
|---|---|---|
| I1 | status A ⇔ field X == Y | "…" |
| I2 | status B ⇒ field Z empty | "…" |
