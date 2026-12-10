"""Command-line interface and demo tool.

Examples
--------
    python -m rushhour show --card 1
    python -m rushhour solve --card 40 --algo astar --heuristic max4 --animate
    python -m rushhour solve --board AAoooo... --algo ida --heuristic recursive
    python -m rushhour compare --card 25
    python -m rushhour play --card 5            (interactive, with solver hints)
    python -m rushhour gif --card 40 --out results/card40.gif
    python -m rushhour generate --vehicles 11 --seed 7
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from typing import List, Optional

from .board import Puzzle, parse_board, parse_card
from .generator import Instance, random_board
from .heuristics import make_heuristic
from .search import (SearchConfig, SearchResult, best_first, bfs, compress_plan,
                     distances_to_goal, idastar)
from .verifier import plan_to_names, verify_plan

ROOT = os.path.join(os.path.dirname(__file__), "..")
CARDS = os.path.join(ROOT, "data", "raw", "cards")
INSTANCES = os.path.join(ROOT, "data", "instances.tsv")

# ----------------------------------------------------------------- rendering
_COLORS = [31, 32, 33, 34, 35, 36, 91, 92, 93, 94, 95, 96, 37, 90]


def _color(ch: str, use_color: bool) -> str:
    if not use_color or ch in ".x":
        return ch
    if ch == "A":
        return f"\x1b[1;41;97m{ch}\x1b[0m"
    code = _COLORS[(ord(ch) - ord("B")) % len(_COLORS)]
    return f"\x1b[1;{code}m{ch}\x1b[0m"


def draw(puzzle: Puzzle, state, use_color: bool = True, highlight: Optional[int] = None) -> str:
    g = puzzle.grid(state)
    lines = ["+" + "-" * 13 + "+"]
    for r, row in enumerate(g):
        cells = []
        for ch in row:
            s = _color(ch, use_color)
            if highlight is not None and ch == puzzle.vehicles[highlight].name and use_color:
                s = f"\x1b[4m{s}\x1b[0m"
            cells.append(s)
        end = "   ==> EXIT" if r == puzzle.exit_row else " |"
        lines.append("| " + " ".join(cells) + end)
    lines.append("+" + "-" * 13 + "+")
    return "\n".join(lines)


# -------------------------------------------------------------------- loading
def load_puzzle(args) -> Puzzle:
    if getattr(args, "card", None):
        with open(os.path.join(CARDS, str(args.card))) as f:
            return parse_card(f.read().split(), f"card{args.card:02d}")
    if getattr(args, "board", None):
        return parse_board(args.board, "custom")
    if getattr(args, "instance", None):
        with open(INSTANCES) as f:
            next(f)
            for line in f:
                inst = Instance.from_line(line)
                if inst.name == args.instance:
                    return inst.puzzle()
        raise SystemExit(f"instance {args.instance} not found in {INSTANCES}")
    if getattr(args, "file", None):
        with open(args.file) as f:
            return parse_board(f.read(), os.path.basename(args.file))
    raise SystemExit("give --card N, --board STRING, --instance NAME or --file PATH")


ALGOS = {"bfs": "BFS", "astar": "A*", "ida": "IDA*", "wastar": "WA*", "gbfs": "GBFS"}


def run_search(puzzle: Puzzle, algo: str, heuristic: str, weight: float,
               cfg: SearchConfig) -> SearchResult:
    if algo == "bfs":
        return bfs(puzzle, cfg)
    h, _ = make_heuristic(heuristic, puzzle)
    if algo == "astar":
        return best_first(puzzle, h, cfg)
    if algo == "wastar":
        return best_first(puzzle, h, cfg, weight=weight)
    if algo == "gbfs":
        return best_first(puzzle, h, cfg, greedy=True)
    if algo == "ida":
        return idastar(puzzle, h, cfg)
    raise SystemExit(f"unknown algorithm {algo}")


def config_from(args) -> SearchConfig:
    return SearchConfig(
        duplicate_detection="none" if args.no_dup else "closed",
        canonical=args.canonical,
        macro=not args.unit,
        prune_reversal=not args.no_prune,
        max_expansions=args.max_expansions,
        time_limit=args.time_limit,
    )


def describe(r: SearchResult) -> str:
    ebf = r.effective_branching_factor()
    parts = [f"{r.algorithm}: {r.status}"]
    if r.solved:
        parts.append(f"{r.moves} moves" + (f" ({r.cost} unit steps)" if r.cost != r.moves else ""))
    parts += [f"expanded={r.expanded}", f"generated={r.generated}", f"peak stored={r.peak_stored}",
              f"time={r.time:.3f}s"]
    if ebf:
        parts.append(f"b*={ebf:.3f}")
    return ", ".join(parts)


def animate(puzzle: Puzzle, plan, delay: float, use_color: bool) -> None:
    state = puzzle.initial
    clear = "\x1b[2J\x1b[H" if use_color else "\n"
    print(clear + f"{puzzle.name}: start\n" + draw(puzzle, state, use_color))
    time.sleep(delay * 2)
    for k, move in enumerate(plan, 1):
        state = puzzle.apply(state, move)
        print(clear + f"{puzzle.name}: move {k}/{len(plan)}  {puzzle.move_name(move)}\n"
              + draw(puzzle, state, use_color, highlight=move[0]))
        time.sleep(delay)
    print("Red car has left the parking lot!")


# ------------------------------------------------------------------- commands
def cmd_show(args) -> None:
    p = load_puzzle(args)
    print(draw(p, p.initial, not args.no_color))
    print(f"board string: {p.to_string()}")
    dist = distances_to_goal(p)
    print(f"vehicles: {p.n - 1} + red car, reachable states: {len(dist)}, "
          f"optimal solution: {dist.get(p.initial, 'unsolvable')} moves")


def cmd_solve(args) -> None:
    p = load_puzzle(args)
    use_color = not args.no_color
    print(draw(p, p.initial, use_color))
    r = run_search(p, args.algo, args.heuristic, args.weight, config_from(args))
    print(describe(r))
    if not r.solved:
        return
    plan = compress_plan(r.plan) if args.unit else r.plan
    ok, msg = verify_plan(p.to_string(), plan_to_names(p, plan))
    print(f"verifier: {'OK' if ok else 'FAILED'} - {msg}")
    print("plan: " + " ".join(p.move_name(m) for m in plan))
    if args.animate:
        input("press Enter to animate...")
        animate(p, plan, args.delay, use_color)


def cmd_compare(args) -> None:
    p = load_puzzle(args)
    print(draw(p, p.initial, not args.no_color))
    cfg = config_from(args)
    opt = bfs(p, cfg).cost
    print(f"optimal (BFS): {opt} moves\n")
    print(f"{'algorithm':<12}{'heuristic':<11}{'moves':>6}{'expanded':>10}{'generated':>11}"
          f"{'stored':>9}{'time(s)':>9}{'b*':>7}")
    configs = [("bfs", "-", 1), ("astar", "zero", 1), ("astar", "blocking", 1),
               ("astar", "recursive", 1), ("astar", "pdb4", 1), ("astar", "max4", 1),
               ("ida", "max4", 1), ("wastar", "max4", 2), ("wastar", "sum", 2),
               ("gbfs", "max4", 1), ("gbfs", "sum", 1)]
    ida_cfg = SearchConfig(**{**cfg.__dict__, "time_limit": min(cfg.time_limit, 10.0)})
    for algo, h, w in configs:
        t0 = time.perf_counter()
        # IDA* has no transposition table and can run for a very long time
        r = run_search(p, algo, h if h != "-" else "zero", w, ida_cfg if algo == "ida" else cfg)
        t = time.perf_counter() - t0
        name = ALGOS[algo] + (f"(w={w})" if algo == "wastar" else "")
        moves = r.moves if r.solved else r.status
        ebf = r.effective_branching_factor()
        print(f"{name:<12}{h:<11}{moves!s:>6}{r.expanded:>10}{r.generated:>11}"
              f"{r.peak_stored:>9}{t:>9.3f}{(f'{ebf:.2f}' if ebf else '-'):>7}")


def cmd_play(args) -> None:
    """Interactive mode: the user moves vehicles; the solver gives hints."""
    p = load_puzzle(args)
    use_color = not args.no_color
    dist = distances_to_goal(p)
    state = p.initial
    names = {v.name: i for i, v in enumerate(p.vehicles)}
    moves = 0
    print("Commands: <letter><U|D|L|R><n> (e.g. BU1, AR3), 'hint', 'solve', 'undo', 'quit'")
    history: List = []
    while True:
        print(draw(p, state, use_color))
        d = dist.get(state)
        print(f"moves so far: {moves}; optimal from here: {d}; optimal from start: {dist[p.initial]}")
        if p.is_goal(state):
            print(f"Solved in {moves} moves (optimal is {dist[p.initial]}).")
            return
        cmd = input("> ").strip().upper()
        if cmd in ("Q", "QUIT"):
            return
        if cmd == "UNDO":
            if history:
                state = history.pop()
                moves -= 1
            continue
        if cmd in ("HINT", "SOLVE"):
            h, _ = make_heuristic("max4", p.with_initial(state))
            r = best_first(p.with_initial(state), h)
            if cmd == "HINT":
                print(f"hint: {p.move_name(r.plan[0])} (A* expanded {r.expanded} nodes)")
            else:
                animate(p.with_initial(state), r.plan, args.delay, use_color)
                return
            continue
        try:
            v = names[cmd[0]]
            sign = {"U": -1, "L": -1, "D": 1, "R": 1}[cmd[1]]
            n = int(cmd[2:] or 1)
        except (KeyError, IndexError, ValueError):
            print("could not parse move")
            continue
        legal = {m: s for m, s in p.successors(state, True)}
        move = (v, sign * n)
        horiz = p.vehicles[v].horizontal
        if (cmd[1] in "LR") != horiz or move not in legal:
            print("illegal move")
            continue
        history.append(state)
        state = legal[move]
        moves += 1


def cmd_gif(args) -> None:
    """Render the optimal solution as an animated GIF (needs matplotlib)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import FancyBboxPatch, Rectangle

    p = load_puzzle(args)
    h, _ = make_heuristic("max4", p)
    r = best_first(p, h)
    states = [p.initial]
    for m in r.plan:
        states.append(p.apply(states[-1], m))
    # the red car is the only red piece; other vehicles use a red-free palette
    others = ["#257de0", "#00b894", "#f2a600", "#6a4ce2", "#008a17", "#ee7fac", "#5b6b7f", "#8c6d31"]
    fig, ax = plt.subplots(figsize=(4, 4.4))

    def frame(k):
        ax.clear()
        ax.set_xlim(0, 6.6)
        ax.set_ylim(6.05, -0.05)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0), 6, 6, color="#d9d9d9"))
        ax.add_patch(Rectangle((6, p.exit_row), 0.5, 1, color="#ffcccc"))
        for r0, c0 in p.walls:
            ax.add_patch(Rectangle((c0, r0), 1, 1, color="#444444"))
        for i, (v, pos) in enumerate(zip(p.vehicles, states[k])):
            r0, c0 = v.cells(pos)[0]
            w, hgt = (v.length, 1) if v.horizontal else (1, v.length)
            col = "#d62728" if i == 0 else others[(i - 1) % len(others)]
            ax.add_patch(FancyBboxPatch((c0 + 0.08, r0 + 0.08), w - 0.16, hgt - 0.16,
                                        boxstyle="round,pad=0.02", color=col, ec="black"))
            ax.text(c0 + w / 2, r0 + hgt / 2, v.name, ha="center", va="center",
                    fontsize=12, weight="bold", color="white")
        title = f"{p.name}: start" if k == 0 else f"{p.name}: move {k}/{len(r.plan)} ({p.move_name(r.plan[k - 1])})"
        ax.set_title(title, fontsize=10)

    if args.still:
        frame(0)
        ax.set_title(f"{p.name} ({len(r.plan)} moves optimal)", fontsize=10)
        fig.savefig(args.out, dpi=200, bbox_inches="tight")
        print(f"wrote {args.out}")
        return
    anim = FuncAnimation(fig, frame, frames=len(states), interval=600)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    anim.save(args.out, writer=PillowWriter(fps=2))
    print(f"wrote {args.out} ({len(r.plan)} moves)")


def cmd_generate(args) -> None:
    rng = random.Random(args.seed)
    while True:
        p = random_board(rng, args.vehicles)
        if p is None:
            continue
        dist = distances_to_goal(p)
        if dist:
            break
    hardest = max(dist.values())
    s = sorted(x for x, d in dist.items() if d == hardest)[0]
    q = p.with_initial(s, "generated")
    print(draw(q, q.initial, not args.no_color))
    print(f"board: {q.to_string()}  optimal: {hardest} moves  component: {len(dist)} states")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rushhour", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_source(sp):
        g = sp.add_argument_group("puzzle")
        g.add_argument("--card", type=int, help="original card number 1-40")
        g.add_argument("--board", help="36-character board string (o=empty, x=wall, A=red car)")
        g.add_argument("--instance", help="instance name from data/instances.tsv (e.g. gen0001)")
        g.add_argument("--file", help="text file with a 6x6 board")
        sp.add_argument("--no-color", action="store_true")
        sp.add_argument("--delay", type=float, default=0.6, help="animation delay (s)")

    def add_search(sp):
        sp.add_argument("--algo", choices=list(ALGOS), default="astar")
        sp.add_argument("--heuristic", default="max4",
                        help="zero, blocking, recursive, sum, pdb<k>, max<k>")
        sp.add_argument("--weight", type=float, default=2.0, help="weight for wastar")
        sp.add_argument("--no-dup", action="store_true", help="disable duplicate detection")
        sp.add_argument("--canonical", action="store_true", help="canonical-form keys")
        sp.add_argument("--unit", action="store_true", help="unit moves instead of macro-moves")
        sp.add_argument("--no-prune", action="store_true", help="disable move-reversal pruning")
        sp.add_argument("--max-expansions", type=int, default=1_000_000)
        sp.add_argument("--time-limit", type=float, default=120.0)

    sp = sub.add_parser("show", help="draw a puzzle and its optimal depth")
    add_source(sp)
    sp.set_defaults(func=cmd_show)
    sp = sub.add_parser("solve", help="solve a puzzle")
    add_source(sp)
    add_search(sp)
    sp.add_argument("--animate", action="store_true")
    sp.set_defaults(func=cmd_solve)
    sp = sub.add_parser("compare", help="run all algorithms on one puzzle")
    add_source(sp)
    add_search(sp)
    sp.set_defaults(func=cmd_compare)
    sp = sub.add_parser("play", help="play interactively with hints")
    add_source(sp)
    sp.set_defaults(func=cmd_play)
    sp = sub.add_parser("gif", help="save the optimal solution as a GIF")
    add_source(sp)
    sp.add_argument("--out", default="results/solution.gif")
    sp.add_argument("--still", action="store_true", help="save only the start board (PNG)")
    sp.set_defaults(func=cmd_gif)
    sp = sub.add_parser("generate", help="generate a random puzzle (hardest state of its component)")
    sp.add_argument("--vehicles", type=int, default=11)
    sp.add_argument("--seed", type=int, default=None)
    sp.add_argument("--no-color", action="store_true")
    sp.set_defaults(func=cmd_generate)

    args = ap.parse_args(argv)
    if os.name == "nt":
        os.system("")  # enable ANSI escape codes in the Windows console
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
