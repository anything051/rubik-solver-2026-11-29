# Rubik's Cube solver — symmetry-folded Kociemba two-phase

Entry for make.fun's "Build the best Rubik's Cube solver, 29 November 2026" bounty.

`main.ts` reads each `cube.txt` (Kociemba facelet string) and writes a solution in the
half-turn metric to `solution.txt`.

The pruning data is carried inside this file, Brotli-packed, and unfolded at start-up;
the exact phase-one table is folded under the cube's sixteen symmetries, and the three
phase-one helper tables the exact table already covers are gone. Six views (three axes,
both directions), ranked premoves and a suffix-replacement pass search inside one fixed
node budget, so two runs on the same input give byte-identical answers.

Practice set: **16.4 moves** (16,17,16,15,17,16,16,17,17,17), official score
**843,270** of 1,000,000, about 1.3 s and 177 MB — well inside the 60 s / 512 MB wall.

MIT — see `LICENSE`.
