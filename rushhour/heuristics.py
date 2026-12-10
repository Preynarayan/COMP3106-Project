"""Heuristics for Rush Hour (all measured in the moves metric).

==============  ============  ===============================================
name            admissible    idea
==============  ============  ===============================================
``zero``        yes           h = 0 (A* becomes uniform-cost search)
``blocking``    yes           1 + number of vehicles in the red car's path
``recursive``   yes           also counts vehicles that *must* move so that a
                              blocker can leave the exit row (each vehicle is
                              counted once)
``pdb-k``       yes           vehicle-subset abstraction: exact distance in a
                              relaxed puzzle that keeps only the red car and
                              k chosen vehicles (see :mod:`abstraction`)
``max-k``       yes           max(blocking, recursive, pdb-k)
``sum``         no            sums, over blockers, 1 + the cheapest number of
                              vehicles blocking its way out (double counts)
==============  ============  ===============================================

Why ``recursive`` is admissible: every vehicle in the returned set S must move
at least once in any solution, and one move moves one vehicle, so
``|S| <= h*``. S contains the red car (it is not at the exit), every vehicle
occupying a cell of the exit row in front of it (each must leave that row),
and, for each such blocker b, the vehicles that lie in the cells b must sweep
through in *every* feasible direction it could use to leave the row (whatever
b does, those vehicles have to move out of its way).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Set, Tuple

from .board import SIZE, Puzzle, State

Heuristic = Callable[[State], float]
WALL = -2
EMPTY = -1


def cell_owner_grid(puzzle: Puzzle, state: State) -> List[List[int]]:
    """grid[r][c] = vehicle index, EMPTY or WALL."""
    g = [[EMPTY] * SIZE for _ in range(SIZE)]
    for r, c in puzzle.walls:
        g[r][c] = WALL
    for i, (v, p) in enumerate(zip(puzzle.vehicles, state)):
        if v.horizontal:
            row = g[v.lane]
            for k in range(v.length):
                row[p + k] = i
        else:
            for k in range(v.length):
                g[p + k][v.lane] = i
    return g


def direct_blockers(puzzle: Puzzle, state: State, grid=None) -> List[int]:
    """Vehicles occupying the exit row to the right of the red car (in order)."""
    grid = grid or cell_owner_grid(puzzle, state)
    row = puzzle.exit_row
    red_end = state[0] + puzzle.vehicles[0].length
    out: List[int] = []
    for c in range(red_end, SIZE):
        o = grid[row][c]
        if o >= 0 and (not out or out[-1] != o):
            out.append(o)
        elif o == WALL:
            out.append(WALL)
    return out


def clearing_options(puzzle: Puzzle, state: State, b: int, grid) -> List[Optional[Set[int]]]:
    """For blocker ``b``: one entry per direction (up, down).

    ``None`` if the direction is infeasible (board edge or wall in the way);
    otherwise the set of vehicles occupying the cells ``b`` has to sweep
    through to reach the nearest position that frees the exit row.
    """
    v = puzzle.vehicles[b]
    row = puzzle.exit_row
    if v.horizontal:
        # A horizontal vehicle in the exit row ahead of the red car can never
        # leave the row: the puzzle is unsolvable from here.
        return [None, None]
    top = state[b]
    bottom = top + v.length - 1
    col = v.lane
    options: List[Optional[Set[int]]] = []
    # up: final bottom = row - 1, final top = row - length
    new_top = row - v.length
    if new_top < 0:
        options.append(None)
    else:
        options.append(_sweep(grid, range(new_top, top), col))
    # down: final top = row + 1, final bottom = row + length
    new_bottom = row + v.length
    if new_bottom > SIZE - 1:
        options.append(None)
    else:
        options.append(_sweep(grid, range(bottom + 1, new_bottom + 1), col))
    return options


def _sweep(grid, rows, col) -> Optional[Set[int]]:
    s: Set[int] = set()
    for r in rows:
        o = grid[r][col]
        if o == WALL:
            return None
        if o >= 0:
            s.add(o)
    return s


# ------------------------------------------------------------------ heuristics
def h_zero(puzzle: Puzzle) -> Heuristic:
    return lambda s: 0


def h_blocking(puzzle: Puzzle) -> Heuristic:
    goal = puzzle.goal_pos
    vehicles = puzzle.vehicles
    occ_fn = puzzle.occupancy
    row = puzzle.exit_row
    red_len = vehicles[0].length
    # bit masks of exit-row cells, to find the blockers quickly
    row_bits = [1 << (row * SIZE + c) for c in range(SIZE)]
    masks = puzzle.masks

    def h(state: State) -> float:
        if state[0] == goal:
            return 0
        occ = occ_fn(state)
        start = state[0] + red_len
        path = 0
        for c in range(start, SIZE):
            path |= row_bits[c]
        if not occ & path:
            return 1
        n = 0
        for i in range(1, len(state)):
            if masks[i][state[i]] & path:
                n += 1
        return 1 + n

    return h


def recursive_set(puzzle: Puzzle, state: State) -> Tuple[Set[int], bool]:
    """Set of vehicles that must move (see module docstring).

    Returns ``(S, dead)`` where ``dead`` means the state is provably
    unsolvable (a horizontal vehicle or a wall in front of the red car, or a
    blocker with no feasible way out).
    """
    if state[0] == puzzle.goal_pos:
        return set(), False
    grid = cell_owner_grid(puzzle, state)
    blockers = direct_blockers(puzzle, state, grid)
    if WALL in blockers:
        return set(), True
    must: Set[int] = {0, *blockers}
    for b in blockers:
        opts = [o for o in clearing_options(puzzle, state, b, grid) if o is not None]
        if not opts:
            return must, True
        common = set.intersection(*opts)
        must |= common
    return must, False


def h_recursive(puzzle: Puzzle) -> Heuristic:
    def h(state: State) -> float:
        s, dead = recursive_set(puzzle, state)
        if dead:
            return math.inf
        return len(s)
    return h


def h_sum(puzzle: Puzzle) -> Heuristic:
    """Inadmissible: 1 + sum over blockers of (1 + min vehicles blocking it).

    A vehicle that blocks two blockers is counted twice, and the cheapest
    clearing direction of each blocker is counted even when another blocker's
    clearing already moves the same vehicle.
    """
    def h(state: State) -> float:
        if state[0] == puzzle.goal_pos:
            return 0
        grid = cell_owner_grid(puzzle, state)
        blockers = direct_blockers(puzzle, state, grid)
        if WALL in blockers:
            return math.inf
        total = 1
        for b in blockers:
            opts = [o for o in clearing_options(puzzle, state, b, grid) if o is not None]
            if not opts:
                return math.inf
            total += 1 + min(len(o) for o in opts)
        return total
    return h


def h_max(*hs: Heuristic) -> Heuristic:
    def h(state: State) -> float:
        return max(f(state) for f in hs)
    return h


# --------------------------------------------------------------------- factory
def make_heuristic(name: str, puzzle: Puzzle, pdb_cache: Optional[Dict] = None):
    """Build a heuristic by name. Returns ``(h, info)``.

    ``info`` holds preprocessing statistics (for PDBs: table size and build
    time). Names: zero, blocking, recursive, sum, pdb<k>, max<k>
    (e.g. ``pdb4`` or ``max4``); ``max`` alone is ``max4``.
    """
    from .abstraction import SubsetPDB  # local import to avoid a cycle

    info: Dict[str, float] = {"pdb_states": 0, "pdb_time": 0.0}
    if name == "zero":
        return h_zero(puzzle), info
    if name == "blocking":
        return h_blocking(puzzle), info
    if name == "recursive":
        return h_recursive(puzzle), info
    if name == "sum":
        return h_sum(puzzle), info
    if name.startswith("pdb") or name.startswith("max"):
        k_text = name[3:]
        k = int(k_text) if k_text else 4
        pdb = SubsetPDB(puzzle, k)
        info["pdb_states"] = pdb.size
        info["pdb_time"] = pdb.build_time
        info["pdb_k"] = len(pdb.subset) - 1
        if name.startswith("pdb"):
            return pdb.h, info
        return h_max(h_blocking(puzzle), h_recursive(puzzle), pdb.h), info
    raise ValueError(f"unknown heuristic {name!r}")


ADMISSIBLE = {"zero", "blocking", "recursive"}


def is_admissible_name(name: str) -> bool:
    return name in ADMISSIBLE or name.startswith("pdb") or name.startswith("max")
