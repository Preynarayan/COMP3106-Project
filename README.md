# Planning as Search for Rush Hour

**Heuristics, state-space reductions, and instance difficulty.** COMP 3106 A (Fall 2026) project, Prayanshu Narayan.

Rush Hour is a 6×6 sliding-block puzzle. Cars (length 2) and trucks (length 3) slide along their own axis. The goal is to get the red car `A` out through the exit on the right of its row in as few moves as possible. A slide of any distance counts as one move. This repository contains:

* a verified solver framework: state representation, successor generator, goal test, parsers, instance generators and an independent plan verifier;
* five search algorithms: BFS, A\*, IDA\*, weighted A\* and greedy best-first search;
* five heuristics: blocker count, recursive blocking, a vehicle-subset abstraction (a pattern database with a tunable size *k*), their maximum, and a deliberately inadmissible summed variant;
* four switchable state-space reductions: duplicate detection, canonical-form symmetry keys, macro-moves and move-reversal pruning;
* the experiment pipeline that produced every table and figure in the report;
* a terminal demo: solve, compare, animate, play interactively with hints, and export GIFs.

## Quick start

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
python -m pytest -q                          # 22 unit tests
python -m rushhour show --card 40            # draw a puzzle and its optimal length
python -m rushhour solve --card 40 --algo astar --heuristic max4 --animate
python -m rushhour compare --card 13         # every algorithm on one puzzle
python -m rushhour play --card 5             # interactive; type 'hint' for a solver hint
python -m rushhour gif --card 40 --out results/card40.gif
python -m rushhour generate --vehicles 12 --seed 7
```

Puzzles can be given as `--card N` (original cards 1–40), `--instance NAME` (any instance in `data/instances.tsv`), `--board STRING` (36 characters, row by row: `o` empty, `x` wall, `A` red car, other letters vehicles) or `--file PATH`.

Useful `solve`/`compare` options:

| option | meaning |
|---|---|
| `--algo {bfs,astar,ida,wastar,gbfs}` | search algorithm |
| `--heuristic NAME` | `zero`, `blocking`, `recursive`, `sum`, `pdb<k>`, `max<k>` (e.g. `pdb4`, `max4`) |
| `--weight W` | weight for weighted A\* (f = g + W·h) |
| `--no-dup` | tree search (no duplicate detection) |
| `--canonical` | canonical-form state keys |
| `--unit` | unit slides instead of macro-moves |
| `--no-prune` | no move-reversal pruning |

## Reproducing the experiments

```bash
python experiments/build_dataset.py --per-bin 60 --fogleman 60   # data/instances.tsv (~20 min)
python experiments/run_experiments.py                            # results/*.csv (~1 h on 16 cores)
python experiments/analyze.py                                    # results/tables, results/figures, summary.json
```

All randomness is seeded (`--seed 3106`), so the dataset and results can be regenerated exactly. `run_experiments.py --limit-instances 20` gives a quick check.

## Repository layout

```
rushhour/
  board.py        Puzzle/Vehicle model, bitmask successor generator, goal test, board and card parsers
  search.py       BFS, best-first (A*, weighted A*, GBFS), IDA*, exhaustive component BFS, reductions
  heuristics.py   blocking, recursive blocking, sum (inadmissible), max; heuristic factory
  abstraction.py  vehicle-subset abstraction heuristic (per-instance pattern database)
  generator.py    random generator with exact depths + hill-climbing "hardening" generator
  verifier.py     independent plan checker (does not use the successor generator)
  features.py     instance features for the difficulty analysis
  cli.py          command-line demo
experiments/
  build_dataset.py    builds the fixed instance set
  run_experiments.py  E1 algorithms x heuristics, E2 ablations, E3 abstraction size, E4 h quality, E5 features
  analyze.py          statistics, tables and figures
data/
  raw/cards/          the 40 original cards (card format: <letter><col><row><H|V>; X = red car; O,P,Q,R = trucks)
  raw/fogleman_rush1000.txt   Fogleman's 1000 hardest puzzles (board string format)
  instances.tsv       the fixed experiment set: name, source, board, optimal depth, component size
results/              CSV outputs, tables, figures
tests/                pytest unit tests
```

## Design notes

* **State.** A state is a tuple with one integer per vehicle: its position along its lane. Vehicles never change lane, so lane, orientation and length are static and stored once per puzzle. Occupancy is a 36-bit integer built from precomputed per-vehicle masks, so a successor check is one AND per cell.
* **Optimality.** BFS gives ground truth. A\* re-opens states when it finds a cheaper path, so it stays optimal with admissible but inconsistent heuristics. The exhaustive BFS of each instance's component (`distances_to_goal`) gives h\* for every reachable state. This is used to check admissibility on every state, not only on the start state.
* **Verification.** Every plan returned in the experiments is replayed by `verifier.py`. The verifier works on a character grid and checks each cell a vehicle passes through.
* **Canonicalization.** Vehicles of the same length, orientation and lane are interchangeable in principle. But vehicles in the same lane can never pass each other, so the canonical key is a bijection on reachable states and the reduction saves nothing. This is tested in `test_canonical_key_is_injective_on_reachable_states` and analysed in the report.

## Data sources

* The 40 original card layouts (ThinkFun / Binary Arts *Rush Hour*) as transcribed in [MindMidas/rushhour](https://github.com/MindMidas/rushhour) (`src/data/boards`). They are converted here to the board format, and card 40 reproduces its known 51-move optimum.
* Michael Fogleman's database of the hardest Rush Hour configurations, file [rush1000.txt](https://www.michaelfogleman.com/rush/). The published optimal lengths are re-checked by our BFS when the dataset is built.
