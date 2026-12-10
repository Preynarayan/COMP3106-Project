"""Independent plan verifier.

It deliberately does not use :mod:`rushhour.board`'s successor generator: it
replays a plan on a plain character grid built from the 36-character board
string, checking each slide cell by cell. A bug in the search code therefore
cannot hide itself by also being in the checker.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

N = 6


def _locate(grid: List[List[str]], name: str) -> List[Tuple[int, int]]:
    return [(r, c) for r in range(N) for c in range(N) if grid[r][c] == name]


def verify_plan(board: str, plan: Sequence[Tuple[str, int]], red: str = "A") -> Tuple[bool, str]:
    """Replay ``plan`` (a list of ``(vehicle_letter, displacement)``) on ``board``.

    Returns ``(ok, message)``. The plan is valid if every slide stays on the
    board, passes only through empty cells, moves the vehicle along its own
    axis, and the red car ends with its rightmost cell in the last column.
    """
    s = "".join(board.split())
    if len(s) != N * N:
        return False, "board must have 36 cells"
    grid = [[("." if ch in "o." else ch) for ch in s[r * N:(r + 1) * N]] for r in range(N)]
    for step, (name, delta) in enumerate(plan, 1):
        if name in (".", "x") or delta == 0:
            return False, f"step {step}: invalid move {name}{delta:+d}"
        cells = _locate(grid, name)
        if not cells:
            return False, f"step {step}: no vehicle {name}"
        rows = {r for r, _ in cells}
        horizontal = len(rows) == 1
        dr, dc = (0, 1) if horizontal else (1, 0)
        sign = 1 if delta > 0 else -1
        # the cell in front of the vehicle in the direction of travel
        lead = max(cells) if sign > 0 else min(cells)
        r, c = lead
        for _ in range(abs(delta)):
            r, c = r + sign * dr, c + sign * dc
            if not (0 <= r < N and 0 <= c < N):
                return False, f"step {step}: {name} leaves the board"
            if grid[r][c] != ".":
                return False, f"step {step}: {name} collides with {grid[r][c]!r} at {(r, c)}"
        for (r0, c0) in cells:
            grid[r0][c0] = "."
        for (r0, c0) in cells:
            grid[r0 + sign * abs(delta) * dr][c0 + sign * abs(delta) * dc] = name
    red_cells = _locate(grid, red)
    if not red_cells:
        return False, "no red car"
    if max(c for _, c in red_cells) != N - 1:
        return False, "red car is not at the exit"
    return True, f"valid plan of {len(plan)} moves"


def plan_to_names(puzzle, plan) -> List[Tuple[str, int]]:
    """Convert (vehicle index, delta) moves to (letter, delta)."""
    return [(puzzle.vehicles[i].name, d) for i, d in plan]
