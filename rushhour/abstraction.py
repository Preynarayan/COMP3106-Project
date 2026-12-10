"""Vehicle-subset abstraction heuristic (a pattern database for Rush Hour).

The abstraction deletes every vehicle outside a chosen subset (the red car plus
``k`` vehicles). Deleting vehicles only removes constraints, so any plan of the
real puzzle, with the moves of deleted vehicles dropped, is a plan of the
abstract puzzle that is no longer. The exact abstract distance is therefore an
admissible (and consistent) lower bound on the real distance.

The subset is chosen once per instance, from the initial state, and the whole
abstract state space reachable from the projected initial state is solved by
BFS from its goal states. Every real state reachable from the initial state
projects into that abstract component, so the table covers every state the
search can meet. ``k`` is the accuracy/cost knob: ``k = 0`` keeps only the
red car (h = 1 off-goal), ``k = n - 1`` keeps every vehicle and gives h*.
"""
from __future__ import annotations

import operator
import time
from typing import Dict, List

from .board import SIZE, Puzzle, State
from .heuristics import cell_owner_grid, clearing_options, direct_blockers, recursive_set
from .search import distances_to_goal


def relevance_order(puzzle: Puzzle, state: State) -> List[int]:
    """Vehicles ordered by how relevant they are to freeing the red car.

    1. direct blockers (nearest the red car first);
    2. vehicles that must move for a blocker to leave the exit row;
    3. other vehicles in some blocker's clearing path;
    4. the rest, by Manhattan distance to the red car's path.
    """
    grid = cell_owner_grid(puzzle, state)
    order: List[int] = []

    def add(i: int) -> None:
        if i > 0 and i not in order:
            order.append(i)

    blockers = [b for b in direct_blockers(puzzle, state, grid) if b >= 0]
    for b in blockers:
        add(b)
    must, _ = recursive_set(puzzle, state)
    for i in sorted(must):
        add(i)
    for b in blockers:
        for opt in clearing_options(puzzle, state, b, grid):
            for i in sorted(opt or ()):
                add(i)
    row = puzzle.exit_row
    red_start = state[0]
    path = [(row, c) for c in range(red_start, SIZE)]

    def dist(i: int) -> int:
        v = puzzle.vehicles[i]
        return min(abs(r - pr) + abs(c - pc) for r, c in v.cells(state[i]) for pr, pc in path)

    rest = sorted((i for i in range(1, puzzle.n) if i not in order), key=lambda i: (dist(i), i))
    order.extend(rest)
    return order


class SubsetPDB:
    """Exact distances in the puzzle restricted to a vehicle subset."""

    def __init__(self, puzzle: Puzzle, k: int):
        t0 = time.perf_counter()
        k = max(0, min(k, puzzle.n - 1))
        self.subset = [0] + relevance_order(puzzle, puzzle.initial)[:k]
        abstract = Puzzle(
            [puzzle.vehicles[i] for i in self.subset],
            tuple(puzzle.initial[i] for i in self.subset),
            puzzle.walls,
            f"{puzzle.name}-abs{k}",
        )
        self.abstract = abstract
        self.table: Dict[State, int] = distances_to_goal(abstract)
        self.size = len(self.table)
        self.build_time = time.perf_counter() - t0
        if len(self.subset) == 1:
            idx = self.subset[0]
            self._project = lambda s: (s[idx],)
        else:
            self._project = operator.itemgetter(*self.subset)

    def h(self, state: State) -> float:
        d = self.table.get(self._project(state))
        return float("inf") if d is None else d
