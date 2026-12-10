"""Random instance generator with exact optimal depths.

1. Place the red car on the exit row (not at the exit) and add ``n`` random
   vehicles (8-13 by default; cars and trucks in roughly the 12:4 ratio of the
   physical game) at random non-overlapping positions. No other horizontal
   vehicle is put in the exit row (in front of the red car it would make the
   puzzle unsolvable).
2. Enumerate the whole connected component of the random board and compute
   the exact distance-to-goal of every state in it by multi-source BFS from the
   goal states (all moves are reversible, so the graph is undirected).
3. Discard unsolvable boards. From a solvable component, pick one state whose
   distance falls in a requested difficulty bin (preferring the hardest state
   of the component). This turns plain random placement, which almost always
   gives trivial puzzles, into a sampler of instances with a known optimal
   depth in every bin.

Random placement almost never produces components deeper than 30 moves
(about 1 board in 3000), so the hardest bin is filled by :func:`harden`, a
hill-climbing search over boards that mutates a board (add, remove or move one
vehicle) and keeps the change when the depth of the hardest state of the
component does not decrease.

Instances are de-duplicated by board string.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .board import SIZE, Puzzle, Vehicle, parse_board
from .search import distances_to_goal

BINS: List[Tuple[int, int]] = [(5, 10), (11, 20), (21, 30), (31, 99)]


def bin_label(depth: int, bins: Sequence[Tuple[int, int]] = BINS) -> str:
    for lo, hi in bins:
        if lo <= depth <= hi:
            return f"{lo}-{hi}" if hi < 99 else f"{lo}+"
    return "<5" if depth < bins[0][0] else "other"


@dataclass
class Instance:
    name: str
    source: str
    board: str
    depth: int
    component_size: int

    def puzzle(self) -> Puzzle:
        return parse_board(self.board, self.name)

    def to_line(self) -> str:
        return f"{self.name}\t{self.source}\t{self.board}\t{self.depth}\t{self.component_size}"

    @staticmethod
    def from_line(line: str) -> "Instance":
        name, source, board, depth, comp = line.rstrip("\n").split("\t")
        return Instance(name, source, board, int(depth), int(comp))


def random_board(rng: random.Random, n_vehicles: int, max_tries: int = 2000) -> Optional[Puzzle]:
    exit_row = 2
    red_pos = rng.randint(0, SIZE - 2 - 1)  # 0..3: never already at the exit
    vehicles = [Vehicle("A", True, 2, exit_row)]
    positions = [red_pos]
    occ = {(exit_row, red_pos), (exit_row, red_pos + 1)}
    letters = iter("BCDEFGHIJKLMNOPQRSTUVWXYZ")
    tries = 0
    while len(vehicles) < n_vehicles + 1 and tries < max_tries:
        tries += 1
        length = 3 if rng.random() < 0.25 else 2
        horizontal = rng.random() < 0.5
        lane = rng.randrange(SIZE)
        if horizontal and lane == exit_row:
            continue
        pos = rng.randint(0, SIZE - length)
        v = Vehicle("?", horizontal, length, lane)
        cells = v.cells(pos)
        if any(c in occ for c in cells):
            continue
        occ.update(cells)
        vehicles.append(Vehicle(next(letters), horizontal, length, lane))
        positions.append(pos)
    if len(vehicles) < n_vehicles + 1:
        return None
    return Puzzle(vehicles, tuple(positions))


def _component_candidates(args):
    """Worker: build one random board and return one candidate per bin.

    Returns ``(n_vehicles, max_depth, {bin: (board, depth, component_size)})``
    or ``None`` if the board is unsolvable or too large.
    """
    seed, n_range, bins = args
    rng = random.Random(seed)
    p = random_board(rng, rng.randint(*n_range))
    if p is None:
        return None
    try:
        dist = distances_to_goal(p, max_states=300_000)
    except MemoryError:
        return None
    if not dist:
        return None
    max_d = max(dist.values())
    cands = {}
    for lo, hi in bins:
        depths = sorted({d for d in dist.values() if lo <= d <= hi})
        if not depths:
            continue
        # open-ended top bin: the hardest state; otherwise a random depth in
        # the bin, so that depths are spread over the whole bin
        target = depths[-1] if hi >= 99 else rng.choice(depths)
        state = rng.choice(sorted(s for s, d in dist.items() if d == target))
        cands[(lo, hi)] = (p.with_initial(state).to_string(), target, len(dist))
    return p.n - 1, max_d, cands


def sample_instances(per_bin: int, seed: int = 3106, n_range: Tuple[int, int] = (8, 13),
                     bins: Sequence[Tuple[int, int]] = BINS, max_boards: int = 2_000_000,
                     workers: int = 0, verbose: bool = False) -> List[Instance]:
    """Generate ``per_bin`` instances for each difficulty bin.

    Each random board (one per derived seed, so the output is reproducible for
    a given ``seed``) contributes at most one instance, to the hardest bin that
    is still open and that its component can reach. Boards are processed in
    seed order, so the result does not depend on the number of workers.
    """
    import multiprocessing as mp

    want = {b: per_bin for b in bins}
    out: List[Instance] = []
    seen = set()
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = ((seed * 1_000_003 + i, n_range, list(bins)) for i in range(max_boards))
    boards = 0
    with mp.Pool(workers) as pool:
        for res in pool.imap(_component_candidates, jobs, chunksize=64):
            boards += 1
            if not any(want.values()):
                break
            if res is None:
                continue
            n, max_d, cands = res
            open_bins = [b for b in bins if want[b] > 0 and b in cands]
            if not open_bins:
                continue
            b = max(open_bins)
            board, depth, comp = cands[b]
            if board in seen:
                continue
            seen.add(board)
            name = f"gen{len(out) + 1:04d}"
            out.append(Instance(name, "generated", board, depth, comp))
            want[b] -= 1
            if verbose:
                print(f"[{boards} boards] {name}: depth {depth}, {n} vehicles, component {comp}; "
                      f"still needed {[want[x] for x in bins]}", flush=True)
        pool.terminate()
    return out


def _mutate(rng: random.Random, p: Puzzle, n_range: Tuple[int, int]) -> Optional[Puzzle]:
    """Add, remove or relocate one non-red vehicle, keeping the board legal."""
    vehicles = list(p.vehicles)
    positions = list(p.initial)
    n = len(vehicles) - 1
    ops = ["move"]
    if n > n_range[0]:
        ops.append("remove")
    if n < n_range[1]:
        ops.append("add")
    op = rng.choice(ops)
    if op in ("remove", "move"):
        k = rng.randrange(1, len(vehicles))
        del vehicles[k], positions[k]
    if op in ("add", "move"):
        occ = set()
        for v, pos in zip(vehicles, positions):
            occ.update(v.cells(pos))
        for _ in range(200):
            length = 3 if rng.random() < 0.25 else 2
            horizontal = rng.random() < 0.5
            lane = rng.randrange(SIZE)
            if horizontal and lane == p.exit_row:
                continue
            pos = rng.randint(0, SIZE - length)
            v = Vehicle("?", horizontal, length, lane)
            if not any(c in occ for c in v.cells(pos)):
                vehicles.append(v)
                positions.append(pos)
                break
        else:
            return None
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    vehicles = [Vehicle(letters[i], v.horizontal, v.length, v.lane) for i, v in enumerate(vehicles)]
    return Puzzle(vehicles, tuple(positions), p.walls)


def harden(args) -> Optional[Tuple[str, int, int, int]]:
    """Hill-climb from a random board towards a component with a deep state.

    ``args = (seed, steps, n_range, min_depth)``. Returns
    ``(board, depth, component_size, n_vehicles)`` for the hardest state of
    the best component found if its depth is at least ``min_depth``.
    """
    seed, steps, n_range, min_depth = args
    rng = random.Random(seed)

    def score(p: Puzzle):
        # components above 50k states are rejected: they make a chain very
        # slow, and the hardest known puzzles live in much smaller components
        try:
            dist = distances_to_goal(p, max_states=50_000)
        except MemoryError:
            return -1, None
        if not dist:
            return -1, None
        return max(dist.values()), dist

    cur = None
    while cur is None:
        cur = random_board(rng, rng.randint(*n_range))
    cur_score, cur_dist = score(cur)
    for _ in range(steps):
        cand = _mutate(rng, cur, n_range)
        if cand is None:
            continue
        sc, dist = score(cand)
        if sc >= cur_score:
            cur, cur_score, cur_dist = cand, sc, dist
    if cur_dist is None or cur_score < min_depth:
        return None
    hardest = sorted(s for s, d in cur_dist.items() if d == cur_score)
    state = rng.choice(hardest)
    return cur.with_initial(state).to_string(), cur_score, len(cur_dist), cur.n - 1


def harden_instances(count: int, seed: int = 3106, steps: int = 200, min_depth: int = 31,
                     n_range: Tuple[int, int] = (8, 13), chains: int = 300, workers: int = 0,
                     verbose: bool = False) -> List[Instance]:
    """Run ``chains`` hill-climbing chains in parallel; keep the first ``count``
    distinct results (in chain order, so the output is reproducible)."""
    import multiprocessing as mp

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    jobs = [(seed * 7_919 + i, steps, n_range, min_depth) for i in range(chains)]
    done = 0
    results = [None] * chains
    with mp.Pool(workers) as pool:
        for i, res in pool.imap_unordered(_indexed_harden, list(enumerate(jobs))):
            results[i] = res
            done += 1
            if verbose and res is not None:
                print(f"[{done}/{chains} chains] chain {i}: depth {res[1]}, {res[3]} vehicles, "
                      f"component {res[2]}", flush=True)
    out: List[Instance] = []
    seen = set()
    for res in results:
        if res is None or res[0] in seen or len(out) >= count:
            continue
        board, depth, comp, _ = res
        seen.add(board)
        out.append(Instance(f"hc{len(out) + 1:04d}", "hillclimb", board, depth, comp))
    return out


def _indexed_harden(item):
    i, args = item
    return i, harden(args)


def solve_depth(p: Puzzle) -> Tuple[int, int]:
    """(optimal depth, component size) of a puzzle; depth -1 if unsolvable."""
    dist = distances_to_goal(p)
    return dist.get(p.initial, -1), len(dist)
