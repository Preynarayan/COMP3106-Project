"""Search algorithms: BFS, A*, weighted A*, greedy best-first and IDA*.

Every algorithm works on a :class:`~rushhour.board.Puzzle` and a
:class:`SearchConfig` that toggles the state-space reductions studied in the
project:

``duplicate_detection``
    ``"closed"``: graph search; a hash table of seen states (with their best
    g-value) prevents re-expanding a state. ``"none"``: tree search; states
    are re-generated every time a new path reaches them. (IDA* always keeps
    the states of the current path to avoid cycles, and uses no table.)
``canonical``
    states are stored under a canonical key in which interchangeable vehicles
    (same orientation, length and lane) are sorted. See :func:`canonical_key`.
``macro``
    ``True``: a slide of any distance is one action (moves metric).
    ``False``: only unit slides (steps metric; plans are longer in steps and
    are compressed back to moves for comparison).
``prune_reversal``
    do not move the vehicle that moved last. In the macro model two
    consecutive moves of one vehicle can always be merged into one move (or
    cancelled), so this pruning never loses optimality. In the unit model only
    the exact inverse step is pruned.

All searches return a :class:`SearchResult` with the plan and effort counters.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .board import Move, Puzzle, State

Heuristic = Callable[[State], float]


@dataclass
class SearchConfig:
    duplicate_detection: str = "closed"  # "closed" or "none"
    canonical: bool = False
    macro: bool = True
    prune_reversal: bool = True
    max_expansions: int = 300_000
    max_stored: int = 1_500_000
    time_limit: float = 60.0

    def label(self) -> str:
        parts = [
            "dup" if self.duplicate_detection == "closed" else "nodup",
            "canon" if self.canonical else "nocanon",
            "macro" if self.macro else "unit",
            "prune" if self.prune_reversal else "noprune",
        ]
        return "-".join(parts)


@dataclass
class SearchResult:
    algorithm: str
    solved: bool
    status: str  # "solved", "exhausted" (no solution), "node_limit", "time_limit", "memory_limit"
    plan: List[Move] = field(default_factory=list)
    cost: Optional[int] = None  # number of actions in the plan (in the model used)
    moves: Optional[int] = None  # plan length in the standard moves metric
    expanded: int = 0
    generated: int = 0
    peak_stored: int = 0
    time: float = 0.0
    iterations: int = 0  # IDA* thresholds tried

    def effective_branching_factor(self) -> Optional[float]:
        """b* such that N + 1 = 1 + b* + b*^2 + ... + b*^d (Russell & Norvig).

        N is the number of generated nodes and d the solution depth.
        """
        if not self.solved or not self.cost:
            return None
        return effective_branching_factor(self.generated, self.cost)


def effective_branching_factor(n_generated: int, depth: int) -> float:
    if depth <= 0:
        return float("nan")
    target = n_generated + 1

    def total(b: float) -> float:
        if abs(b - 1.0) < 1e-12:
            return depth + 1.0
        return (b ** (depth + 1) - 1) / (b - 1)

    # the sum is at least b^d, so b* <= (N + 1)^(1/d)
    lo, hi = 0.0, max(1.0, target ** (1.0 / depth)) + 1e-9
    for _ in range(100):
        mid = (lo + hi) / 2
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def compress_plan(plan: List[Move]) -> List[Move]:
    """Merge consecutive slides of the same vehicle (steps -> moves metric)."""
    out: List[Move] = []
    for v, d in plan:
        if out and out[-1][0] == v:
            nd = out[-1][1] + d
            out.pop()
            if nd != 0:
                out.append((v, nd))
        else:
            out.append((v, d))
    return out


# --------------------------------------------------------------- canonical form
def canonical_groups(puzzle: Puzzle) -> List[List[int]]:
    """Groups of interchangeable vehicles: same orientation, length and lane.

    The red car is never grouped (it is distinguished by the goal).
    """
    groups: Dict[Tuple[bool, int, int], List[int]] = {}
    for i, v in enumerate(puzzle.vehicles):
        if i == 0:
            continue
        groups.setdefault((v.horizontal, v.length, v.lane), []).append(i)
    return [g for g in groups.values() if len(g) > 1]


def make_key_fn(puzzle: Puzzle, canonical: bool) -> Callable[[State], State]:
    """Return the function mapping a state to its duplicate-detection key."""
    if not canonical:
        return lambda s: s
    groups = canonical_groups(puzzle)
    if not groups:
        return lambda s: s

    def key(state: State) -> State:
        lst = list(state)
        for g in groups:
            vals = sorted(lst[i] for i in g)
            for i, v in zip(g, vals):
                lst[i] = v
        return tuple(lst)

    return key


# ---------------------------------------------------------------- shared helpers
class _Limits:
    def __init__(self, cfg: SearchConfig):
        self.cfg = cfg
        self.start = time.perf_counter()

    def check(self, expanded: int, stored: int) -> Optional[str]:
        if expanded >= self.cfg.max_expansions:
            return "node_limit"
        if stored >= self.cfg.max_stored:
            return "memory_limit"
        if (expanded & 1023) == 0 and time.perf_counter() - self.start > self.cfg.time_limit:
            return "time_limit"
        return None

    def elapsed(self) -> float:
        return time.perf_counter() - self.start


def _skip_for(puzzle_macro: bool, prune: bool, last: Optional[Move]) -> int:
    if not prune or last is None or not puzzle_macro:
        return -1
    return last[0]


def _finish(res: SearchResult, plan: List[Move], macro: bool) -> SearchResult:
    res.plan = plan
    res.cost = len(plan)
    res.moves = len(plan) if macro else len(compress_plan(plan))
    res.solved = True
    res.status = "solved"
    return res


# Search nodes for tree search are tuples (state, g, parent_node, move).
def _path(node) -> List[Move]:
    moves: List[Move] = []
    while node is not None and node[3] is not None:
        moves.append(node[3])
        node = node[2]
    moves.reverse()
    return moves


# ------------------------------------------------------------------------- BFS
def bfs(puzzle: Puzzle, cfg: Optional[SearchConfig] = None) -> SearchResult:
    """Breadth-first search. Optimal for unit action costs.

    The goal test is applied when a node is generated.
    """
    cfg = cfg or SearchConfig()
    res = SearchResult("BFS", False, "exhausted")
    limits = _Limits(cfg)
    key = make_key_fn(puzzle, cfg.canonical)
    macro, prune = cfg.macro, cfg.prune_reversal
    start = puzzle.initial
    root = (start, 0, None, None)
    if puzzle.is_goal(start):
        res.time = limits.elapsed()
        return _finish(res, [], macro)
    use_closed = cfg.duplicate_detection == "closed"
    seen = {key(start)} if use_closed else None
    frontier = deque([root])
    res.generated = 1
    while frontier:
        stored = len(frontier) + (len(seen) if use_closed else 0)
        if stored > res.peak_stored:
            res.peak_stored = stored
        status = limits.check(res.expanded, stored)
        if status:
            res.status = status
            break
        node = frontier.popleft()
        state, g, _, last = node
        res.expanded += 1
        skip = _skip_for(macro, prune, last)
        for move, child in puzzle.successors(state, macro, skip):
            if prune and not macro and last is not None and move[0] == last[0] and move[1] == -last[1]:
                continue
            res.generated += 1
            if use_closed:
                k = key(child)
                if k in seen:
                    continue
                seen.add(k)
            cnode = (child, g + 1, node, move)
            if puzzle.is_goal(child):
                res.time = limits.elapsed()
                return _finish(res, _path(cnode), macro)
            frontier.append(cnode)
    res.time = limits.elapsed()
    return res


# ---------------------------------------------------------- best-first family
def best_first(puzzle: Puzzle, h: Heuristic, cfg: Optional[SearchConfig] = None,
               weight: float = 1.0, greedy: bool = False, name: str = "") -> SearchResult:
    """Generic best-first search.

    ``f = g + weight * h`` (A* when ``weight == 1``, weighted A* otherwise),
    or ``f = h`` when ``greedy`` is true. Ties are broken towards larger g.
    A* re-opens a state when a cheaper path to it is found (so it stays
    optimal with an admissible but inconsistent heuristic); weighted A* and
    greedy search never re-open, as is standard.
    """
    cfg = cfg or SearchConfig()
    if not name:
        name = "GBFS" if greedy else ("A*" if weight == 1.0 else f"WA*(w={weight:g})")
    res = SearchResult(name, False, "exhausted")
    limits = _Limits(cfg)
    key = make_key_fn(puzzle, cfg.canonical)
    macro, prune = cfg.macro, cfg.prune_reversal
    use_closed = cfg.duplicate_detection == "closed"
    reopen = (weight == 1.0) and not greedy
    counter = itertools.count()

    start = puzzle.initial
    h0 = h(start)
    root = (start, 0, None, None)
    f0 = h0 if greedy else weight * h0
    open_heap = [(f0, 0, next(counter), root)]
    best_g: Dict[State, int] = {key(start): 0} if use_closed else {}
    closed_count = 0
    res.generated = 1
    while open_heap:
        stored = len(open_heap) + (len(best_g) if use_closed else 0)
        if stored > res.peak_stored:
            res.peak_stored = stored
        status = limits.check(res.expanded, stored)
        if status:
            res.status = status
            break
        _, neg_g, _, node = heapq.heappop(open_heap)
        state, g, _, last = node
        if use_closed and best_g.get(key(state), math.inf) < g:
            continue  # stale entry
        if puzzle.is_goal(state):
            res.time = limits.elapsed()
            return _finish(res, _path(node), macro)
        res.expanded += 1
        closed_count += 1
        skip = _skip_for(macro, prune, last)
        g2 = g + 1
        for move, child in puzzle.successors(state, macro, skip):
            if prune and not macro and last is not None and move[0] == last[0] and move[1] == -last[1]:
                continue
            res.generated += 1
            if use_closed:
                k = key(child)
                old = best_g.get(k)
                if old is not None and (not reopen or old <= g2):
                    continue
                best_g[k] = g2
            hc = h(child)
            if hc == math.inf:
                continue
            f = hc if greedy else g2 + weight * hc
            heapq.heappush(open_heap, (f, -g2, next(counter), (child, g2, node, move)))
    res.time = limits.elapsed()
    return res


def astar(puzzle: Puzzle, h: Heuristic, cfg: Optional[SearchConfig] = None) -> SearchResult:
    return best_first(puzzle, h, cfg, weight=1.0)


def weighted_astar(puzzle: Puzzle, h: Heuristic, w: float,
                   cfg: Optional[SearchConfig] = None) -> SearchResult:
    return best_first(puzzle, h, cfg, weight=w)


def greedy_best_first(puzzle: Puzzle, h: Heuristic,
                      cfg: Optional[SearchConfig] = None) -> SearchResult:
    return best_first(puzzle, h, cfg, greedy=True)


# ------------------------------------------------------------------------ IDA*
def idastar(puzzle: Puzzle, h: Heuristic, cfg: Optional[SearchConfig] = None) -> SearchResult:
    """Iterative-deepening A* (Korf 1985).

    Memory is linear in the depth. Cycles are avoided by checking the states on
    the current path; there is no transposition table, so ``duplicate_detection``
    only switches this path check on (``"closed"``) or off (``"none"``).
    """
    cfg = cfg or SearchConfig()
    res = SearchResult("IDA*", False, "exhausted")
    limits = _Limits(cfg)
    key = make_key_fn(puzzle, cfg.canonical)
    macro, prune = cfg.macro, cfg.prune_reversal
    path_check = cfg.duplicate_detection == "closed"
    start = puzzle.initial
    threshold = h(start)
    path_moves: List[Move] = []
    on_path = {key(start)}
    res.generated = 1

    class _Stop(Exception):
        pass

    def dfs(state: State, g: int, bound: float, last: Optional[Move]) -> float:
        f = g + h(state)
        if f > bound:
            return f
        if puzzle.is_goal(state):
            return -1.0  # found
        status = limits.check(res.expanded, len(path_moves) + 1)
        if status:
            res.status = status
            raise _Stop
        res.expanded += 1
        minimum = math.inf
        skip = _skip_for(macro, prune, last)
        for move, child in puzzle.successors(state, macro, skip):
            if prune and not macro and last is not None and move[0] == last[0] and move[1] == -last[1]:
                continue
            res.generated += 1
            if path_check:
                k = key(child)
                if k in on_path:
                    continue
                on_path.add(k)
            path_moves.append(move)
            t = dfs(child, g + 1, bound, move)
            if t < 0:
                return t
            path_moves.pop()
            if path_check:
                on_path.discard(k)
            if t < minimum:
                minimum = t
        return minimum

    try:
        while True:
            res.iterations += 1
            res.peak_stored = max(res.peak_stored, 1)
            t = dfs(start, 0, threshold, None)
            if t < 0:
                res.peak_stored = max(res.peak_stored, len(path_moves) + 1)
                res.time = limits.elapsed()
                return _finish(res, list(path_moves), macro)
            if t == math.inf:
                res.status = "exhausted"
                break
            threshold = t
    except _Stop:
        pass
    except RecursionError:
        res.status = "memory_limit"
    res.time = limits.elapsed()
    return res


# ------------------------------------------------------------ ground truth BFS
def explore_component(puzzle: Puzzle, max_states: int = 2_000_000) -> Tuple[Dict[State, int], List[State]]:
    """Enumerate every state reachable from the initial state.

    Returns ``(index, states)`` where ``states[index[s]] == s``. Because every
    Rush Hour move is reversible, the reachable set is a connected component
    of an undirected graph.
    """
    start = puzzle.initial
    index = {start: 0}
    states = [start]
    i = 0
    while i < len(states):
        s = states[i]
        i += 1
        for _, c in puzzle.successors(s, True):
            if c not in index:
                index[c] = len(states)
                states.append(c)
                if len(states) > max_states:
                    raise MemoryError("component too large")
    return index, states


def distances_to_goal(puzzle: Puzzle, max_states: int = 2_000_000) -> Dict[State, int]:
    """Exact distance-to-goal (moves metric) for every state of the component.

    Multi-source BFS from all goal states of the component (valid because the
    move graph is undirected). Unsolvable states (no goal in the component)
    get no entry: the returned dict is empty if the puzzle is unsolvable.
    """
    _, states = explore_component(puzzle, max_states)
    dist: Dict[State, int] = {}
    q = deque()
    for s in states:
        if puzzle.is_goal(s):
            dist[s] = 0
            q.append(s)
    while q:
        s = q.popleft()
        d = dist[s] + 1
        for _, c in puzzle.successors(s, True):
            if c not in dist:
                dist[c] = d
                q.append(c)
    return dist
