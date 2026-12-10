"""Build the fixed instance set used by every experiment: data/instances.tsv.

Sources
  * the 40 original Rush Hour cards (data/raw/cards/1..40, card format);
  * generated instances, stratified by optimal depth (rushhour.generator):
    random placement for the 5-10, 11-20 and 21-30 bins, and hill-climbing
    "hardening" for the 31+ bin, which random placement almost never reaches;
  * a random sample of Fogleman's 1000 hardest puzzles (stress test,
    data/raw/fogleman_rush1000.txt).

Every instance's optimal depth is recomputed here by exhaustive BFS of its
component, and for Fogleman's puzzles checked against the published value.

Usage:  python experiments/build_dataset.py [--per-bin 75] [--fogleman 60] [--seed 3106]
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rushhour.board import parse_board, parse_card  # noqa: E402
from rushhour.generator import BINS, Instance, harden_instances, sample_instances, solve_depth  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")


def card_instances():
    out = []
    for i in range(1, 41):
        with open(os.path.join(RAW, "cards", str(i))) as f:
            p = parse_card(f.read().split(), f"card{i:02d}")
        depth, comp = solve_depth(p)
        out.append(Instance(p.name, "card", p.to_string(), depth, comp))
    return out


def fogleman_instances(k: int, seed: int):
    with open(os.path.join(RAW, "fogleman_rush1000.txt")) as f:
        rows = [line.split() for line in f if line.strip()]
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(rows)), k))
    out = []
    for j in picked:
        moves, board, _ = rows[j]
        p = parse_board(board, f"fog{j + 1:04d}")
        depth, comp = solve_depth(p)
        if depth != int(moves):
            raise SystemExit(f"depth mismatch on Fogleman puzzle {j + 1}: {depth} vs {moves}")
        out.append(Instance(p.name, "fogleman", p.to_string(), depth, comp))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-bin", type=int, default=75)
    ap.add_argument("--fogleman", type=int, default=60)
    ap.add_argument("--seed", type=int, default=3106)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "instances.tsv"))
    args = ap.parse_args()

    t0 = time.time()
    cards = card_instances()
    print(f"cards: {len(cards)} ({time.time() - t0:.1f}s)")
    fog = fogleman_instances(args.fogleman, args.seed)
    print(f"fogleman: {len(fog)} ({time.time() - t0:.1f}s)")
    gen = sample_instances(args.per_bin, seed=args.seed, bins=BINS[:3], verbose=True)
    print(f"generated (random): {len(gen)} ({time.time() - t0:.1f}s)")
    gen += harden_instances(args.per_bin, seed=args.seed, verbose=True)
    print(f"generated (total): {len(gen)} ({time.time() - t0:.1f}s)")
    with open(args.out, "w", newline="\n") as f:
        f.write("name\tsource\tboard\tdepth\tcomponent_size\n")
        for inst in cards + gen + fog:
            f.write(inst.to_line() + "\n")
    print(f"wrote {len(cards) + len(gen) + len(fog)} instances to {args.out}")


if __name__ == "__main__":
    main()
