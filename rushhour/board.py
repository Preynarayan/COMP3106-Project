"""Board representation, successor generation and goal test for Rush Hour.

Conventions
-----------
* The board is ``SIZE x SIZE`` (6 x 6). Cells are indexed ``r * SIZE + c``.
* A puzzle is split into a *static* part (:class:`Puzzle`: which vehicles exist,
  their orientation, length and the lane they live in, plus fixed walls) and a
  *dynamic* part (the state: a tuple with one integer per vehicle).
* A vehicle's state value is its position along its own axis: the column of its
  leftmost cell for a horizontal vehicle, the row of its top cell for a
  vertical one. Vehicles never leave their lane, so this one integer is enough.
* Vehicle 0 is always the red target car. It is horizontal, and the exit is on
  the right edge of its row. The goal is reached when its rightmost cell is in
  the last column.

The 36-character string format follows Fogleman's Rush Hour database:
``o`` (or ``.``) is an empty cell, ``x`` is a wall, ``A`` is the red car and
any other letter is a vehicle. Rows are listed top to bottom.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

SIZE = 6
EMPTY_CHARS = "o."
WALL_CHAR = "x"
RED_CHAR = "A"

State = Tuple[int, ...]
Move = Tuple[int, int]  # (vehicle index, signed displacement in cells)


@dataclass(frozen=True)
class Vehicle:
    """Static description of one vehicle."""

    name: str
    horizontal: bool
    length: int
    lane: int  # row for horizontal vehicles, column for vertical ones

    def cells(self, pos: int) -> List[Tuple[int, int]]:
        """(row, col) cells covered when the vehicle is at ``pos``."""
        if self.horizontal:
            return [(self.lane, pos + k) for k in range(self.length)]
        return [(pos + k, self.lane) for k in range(self.length)]

    @property
    def max_pos(self) -> int:
        return SIZE - self.length


@dataclass
class Puzzle:
    """Static part of a Rush Hour instance plus its initial state."""

    vehicles: List[Vehicle]
    initial: State
    walls: frozenset = field(default_factory=frozenset)  # set of (row, col)
    name: str = ""

    def __post_init__(self) -> None:
        if not self.vehicles or not self.vehicles[0].horizontal:
            raise ValueError("vehicle 0 must be the horizontal red car")
        n = len(self.vehicles)
        # masks[i][p]: bitmask of the cells covered by vehicle i at position p.
        self.masks: List[List[int]] = []
        # line_bit[i][j]: bit of the j-th cell along vehicle i's lane.
        self.line_bit: List[List[int]] = []
        for v in self.vehicles:
            row_masks = []
            for p in range(v.max_pos + 1):
                m = 0
                for r, c in v.cells(p):
                    m |= 1 << (r * SIZE + c)
                row_masks.append(m)
            self.masks.append(row_masks)
            if v.horizontal:
                self.line_bit.append([1 << (v.lane * SIZE + j) for j in range(SIZE)])
            else:
                self.line_bit.append([1 << (j * SIZE + v.lane) for j in range(SIZE)])
        self.wall_mask = 0
        for r, c in self.walls:
            self.wall_mask |= 1 << (r * SIZE + c)
        self.goal_pos = self.vehicles[0].max_pos
        self.exit_row = self.vehicles[0].lane
        self.n = n
        if not self.is_legal(self.initial):
            raise ValueError(f"initial state of puzzle {name!r} has overlapping vehicles")

    # ------------------------------------------------------------------ basics
    def occupancy(self, state: State) -> int:
        occ = self.wall_mask
        masks = self.masks
        for i, p in enumerate(state):
            occ |= masks[i][p]
        return occ

    def is_legal(self, state: State) -> bool:
        occ = self.wall_mask
        for i, p in enumerate(state):
            if not 0 <= p <= self.vehicles[i].max_pos:
                return False
            m = self.masks[i][p]
            if occ & m:
                return False
            occ |= m
        return True

    def is_goal(self, state: State) -> bool:
        return state[0] == self.goal_pos

    # ------------------------------------------------------------- successors
    def successors(self, state: State, macro: bool = True,
                   skip_vehicle: int = -1) -> Iterator[Tuple[Move, State]]:
        """Yield ``((vehicle, delta), next_state)`` pairs.

        ``macro=True``  : a slide of any distance is a single action (the
                          standard "moves" metric of the puzzle).
        ``macro=False`` : only unit slides (the "steps" metric).
        ``skip_vehicle``: vehicle index whose moves are not generated (used
                          for move-reversal pruning).
        """
        occ = self.occupancy(state)
        line_bit = self.line_bit
        vehicles = self.vehicles
        for i, p in enumerate(state):
            if i == skip_vehicle:
                continue
            bits = line_bit[i]
            length = vehicles[i].length
            # backwards (left / up)
            q = p - 1
            while q >= 0 and not occ & bits[q]:
                yield (i, q - p), state[:i] + (q,) + state[i + 1:]
                if not macro:
                    break
                q -= 1
            # forwards (right / down)
            q = p + 1
            limit = SIZE - length
            while q <= limit and not occ & bits[q + length - 1]:
                yield (i, q - p), state[:i] + (q,) + state[i + 1:]
                if not macro:
                    break
                q += 1

    def branching(self, state: State, macro: bool = True) -> int:
        return sum(1 for _ in self.successors(state, macro))

    def apply(self, state: State, move: Move) -> State:
        i, d = move
        return state[:i] + (state[i] + d,) + state[i + 1:]

    # ---------------------------------------------------------------- display
    def grid(self, state: State) -> List[List[str]]:
        g = [["." for _ in range(SIZE)] for _ in range(SIZE)]
        for r, c in self.walls:
            g[r][c] = WALL_CHAR
        for v, p in zip(self.vehicles, state):
            for r, c in v.cells(p):
                g[r][c] = v.name
        return g

    def to_string(self, state: Optional[State] = None) -> str:
        """36-character board string (Fogleman format, ``o`` = empty)."""
        state = self.initial if state is None else state
        return "".join("o" if ch == "." else ch for row in self.grid(state) for ch in row)

    def render(self, state: Optional[State] = None) -> str:
        state = self.initial if state is None else state
        lines = []
        for r, row in enumerate(self.grid(state)):
            line = " ".join(row)
            if r == self.exit_row:
                line += "  <- exit"
            lines.append(line)
        return "\n".join(lines)

    def with_initial(self, state: State, name: str = "") -> "Puzzle":
        return Puzzle(self.vehicles, tuple(state), self.walls, name or self.name)

    def move_name(self, move: Move) -> str:
        i, d = move
        v = self.vehicles[i]
        if v.horizontal:
            direction = "R" if d > 0 else "L"
        else:
            direction = "D" if d > 0 else "U"
        return f"{v.name}{direction}{abs(d)}"


# ---------------------------------------------------------------------- parsing
def parse_board(text: str, name: str = "") -> Puzzle:
    """Parse a 36-character board string (whitespace/newlines are ignored)."""
    s = "".join(text.split())
    if len(s) != SIZE * SIZE:
        raise ValueError(f"board must have {SIZE * SIZE} cells, got {len(s)}")
    cells: dict = {}
    walls = set()
    for idx, ch in enumerate(s):
        r, c = divmod(idx, SIZE)
        if ch in EMPTY_CHARS:
            continue
        if ch == WALL_CHAR:
            walls.add((r, c))
            continue
        cells.setdefault(ch, []).append((r, c))
    if RED_CHAR not in cells:
        raise ValueError("board has no red car 'A'")
    vehicles: List[Vehicle] = []
    positions: List[int] = []
    names = [RED_CHAR] + sorted(k for k in cells if k != RED_CHAR)
    for ch in names:
        pts = sorted(cells[ch])
        rows = {r for r, _ in pts}
        cols = {c for _, c in pts}
        if len(pts) not in (2, 3):
            raise ValueError(f"vehicle {ch} has length {len(pts)}")
        if len(rows) == 1:
            horizontal, lane, pos = True, pts[0][0], min(cols)
            ok = sorted(cols) == list(range(pos, pos + len(pts)))
        elif len(cols) == 1:
            horizontal, lane, pos = False, pts[0][1], min(rows)
            ok = sorted(rows) == list(range(pos, pos + len(pts)))
        else:
            ok = False
        if not ok:
            raise ValueError(f"vehicle {ch} is not a straight contiguous piece")
        vehicles.append(Vehicle(ch, horizontal, len(pts), lane))
        positions.append(pos)
    if not vehicles[0].horizontal:
        raise ValueError("red car must be horizontal")
    return Puzzle(vehicles, tuple(positions), frozenset(walls), name)


TRUCK_LETTERS = set("OPQR")  # trucks on the original cards


def parse_card(lines: Sequence[str], name: str = "") -> Puzzle:
    """Parse the card format: one vehicle per line, ``<letter><col><row><H|V>``.

    ``X`` is the red car; ``O``, ``P``, ``Q``, ``R`` are trucks (length 3) and
    every other letter is a car (length 2), as on the physical cards.
    """
    grid = [["o"] * SIZE for _ in range(SIZE)]
    letters = iter("BCDEFGHIJKLMNPQRSTUVWYZ")
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        letter, col, row, orient = raw[0], int(raw[1]), int(raw[2]), raw[3].upper()
        length = 3 if letter in TRUCK_LETTERS else 2
        out = RED_CHAR if letter == "X" else next(letters)
        for k in range(length):
            r, c = (row, col + k) if orient == "H" else (row + k, col)
            if not (0 <= r < SIZE and 0 <= c < SIZE) or grid[r][c] != "o":
                raise ValueError(f"card {name}: vehicle {raw} out of bounds or overlapping")
            grid[r][c] = out
    return parse_board("".join("".join(row) for row in grid), name)
