"""Instance features used to explain solver effort (objective O4)."""
from __future__ import annotations

from typing import Dict

from .board import Puzzle
from .heuristics import cell_owner_grid, direct_blockers, recursive_set
from .search import distances_to_goal


def instance_features(puzzle: Puzzle, dist: Dict = None) -> Dict[str, float]:
    """Structural features of the initial state and its component.

    Features computed from the initial board alone (cheap):
      n_vehicles, n_cars, n_trucks, n_empty, red_distance (cells to the exit),
      n_blockers (vehicles in the red car's path), n_must_move (size of the
      recursive must-move set), branching (macro successors of the start),
      n_vertical.
    Features of the whole component (need an exhaustive BFS):
      component_size, n_goal_states, mean_branching, optimal_depth,
      max_depth (distance of the hardest state in the component).
    """
    s = puzzle.initial
    vs = puzzle.vehicles[1:]
    grid = cell_owner_grid(puzzle, s)
    must, _ = recursive_set(puzzle, s)
    f: Dict[str, float] = {
        "n_vehicles": len(vs),
        "n_cars": sum(v.length == 2 for v in vs),
        "n_trucks": sum(v.length == 3 for v in vs),
        "n_vertical": sum(not v.horizontal for v in vs),
        "n_empty": 36 - sum(v.length for v in puzzle.vehicles) - len(puzzle.walls),
        "n_walls": len(puzzle.walls),
        "red_distance": puzzle.goal_pos - s[0],
        "n_blockers": len([b for b in direct_blockers(puzzle, s, grid) if b >= 0]),
        "n_must_move": len(must),
        "branching": puzzle.branching(s),
    }
    if dist is None:
        dist = distances_to_goal(puzzle)
    f["component_size"] = len(dist)
    f["n_goal_states"] = sum(1 for d in dist.values() if d == 0)
    f["optimal_depth"] = dist.get(s, -1)
    f["max_depth"] = max(dist.values()) if dist else -1
    states = list(dist)
    step = max(1, len(states) // 5000)  # sample for speed on big components
    sample = states[::step]
    f["mean_branching"] = sum(puzzle.branching(x) for x in sample) / len(sample)
    return f
