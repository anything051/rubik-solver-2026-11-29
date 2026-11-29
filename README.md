# Rubik's Cube solver — Kociemba two-phase with an exact phase-one table

An entry for make.fun's "Build the best Rubik's Cube solver, 29 November 2026" bounty.

`main.ts` reads each `cube.txt` (Kociemba facelet string, faces in U R F D L B order)
and writes a solution in the half-turn metric to `solution.txt`.

## How it works

* **Cubie model** — 8 corners and 12 edges as permutations plus orientations.
* **Coordinates** — twist (2187), flip (2048), slice (495), corner permutation (40320),
  UD-edge permutation (40320), slice permutation (24), edge combination (70).
* **Exact phase-one table** — twist, flip and slice folded into one distance table under
  the cube's eight symmetries, packed four bits an entry, exact to depth 9. It is built
  once at start-up and kept to about 82 MB: the eighth BFS layer is never materialised as
  a queue, and candidate positions are unfolded on demand instead of being stored.
* **Phase-two pruning** — corner permutation × slice permutation, edge permutation ×
  slice permutation, corner permutation × edge combination.
* **Search** — six views (three axes × both directions); at each view a depth-first
  phase-one search hands every hit to a phase-two search and the best combination wins.
  Ranked single and multi-move premoves widen the start set inside one fixed node budget,
  and a suffix-replacement pass shortens whatever survives.
* **Determinism** — every stage runs on a fixed node budget instead of a clock, so two runs
  on the same input produce byte-identical answers.

## Running it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22.18+ runs the TypeScript directly (types are erased).

## Result

On the kit's practice set: **16.4 moves on average**
(16, 17, 16, 15, 17, 16, 16, 17, 17, 17), graded by the official scorer at
**843,270** out of 1,000,000 — against the house baseline (two-phase 1.0.0) at 564,967.

Single run on the practice set: about 8 s, peak RSS about 260 MB. The search quotas are
sized for the grading container (1 CPU, 60 s, 512 MB): the first entry ran longer than
the wall on the server with the original quotas, so every stage now asks for about a
quarter of the nodes and the search ends well inside the budget.

## License

MIT — see `LICENSE`.
