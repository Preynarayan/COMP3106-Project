"""Unit tests. Run with:  python -m pytest -q"""
import math
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rushhour.abstraction import SubsetPDB  # noqa: E402
from rushhour.board import parse_board, parse_card  # noqa: E402
from rushhour.generator import random_board  # noqa: E402
from rushhour.heuristics import make_heuristic  # noqa: E402
from rushhour.search import (SearchConfig, astar, bfs, compress_plan, distances_to_goal,  # noqa: E402
                             effective_branching_factor, greedy_best_first, idastar,
                             make_key_fn, weighted_astar)
from rushhour.verifier import plan_to_names, verify_plan  # noqa: E402

CARDS = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "cards")

# A small hand-made puzzle: B blocks A; B must go up (C is below it).
EASY = (
    "oooooo"
    "ooooBo"
    "AAooBo"
    "ooooCo"
    "ooooCo"
    "oooooo"
)


def card(i):
    with open(os.path.join(CARDS, str(i))) as f:
        return parse_card(f.read().split(), f"card{i}")


def test_parse_and_render_roundtrip():
    p = parse_board(EASY)
    assert p.n == 3
    assert parse_board(p.to_string()).initial == p.initial
    assert "exit" in p.render()


def test_parse_rejects_bad_boards():
    with pytest.raises(ValueError):
        parse_board("o" * 35)
    with pytest.raises(ValueError):
        parse_board("o" * 36)  # no red car
    with pytest.raises(ValueError):
        parse_board("ABoooo" + "o" * 30)  # vehicles of length 1


def test_successors_macro_and_unit():
    p = parse_board(EASY)
    macro = {m for m, _ in p.successors(p.initial, macro=True)}
    unit = {m for m, _ in p.successors(p.initial, macro=False)}
    # red can go right 1 or 2 (B at column 4); B can go up 1; C can go down 1
    assert (0, 1) in macro and (0, 2) in macro and (0, -1) not in macro
    assert unit <= macro and all(abs(d) == 1 for _, d in unit)
    for _, s in p.successors(p.initial):
        assert p.is_legal(s)


def test_bfs_easy_and_verifier():
    p = parse_board(EASY)
    r = bfs(p)
    assert r.solved and r.cost == 2  # B up, A right 4
    ok, msg = verify_plan(p.to_string(), plan_to_names(p, r.plan))
    assert ok, msg


def test_verifier_rejects_bad_plans():
    p = parse_board(EASY)
    assert not verify_plan(p.to_string(), [("A", 4)])[0]  # collides with B
    assert not verify_plan(p.to_string(), [("B", -2)])[0]  # off the board
    assert not verify_plan(p.to_string(), [("B", -1)])[0]  # red not at exit


def test_card_depths_known():
    # card 1 needs 8 moves and card 40 is the famous 51-move puzzle
    assert bfs(card(1)).cost == 8
    assert bfs(card(40)).cost == 51


@pytest.mark.parametrize("hname", ["zero", "blocking", "recursive", "pdb3", "max4"])
def test_astar_optimal_on_cards(hname):
    for i in (1, 7, 13, 25, 40):
        p = card(i)
        h, _ = make_heuristic(hname, p)
        r = astar(p, h)
        assert r.solved and r.cost == bfs(p).cost
        assert verify_plan(p.to_string(), plan_to_names(p, r.plan))[0]


def test_idastar_optimal():
    # IDA* has no transposition table, so only shallow cards are quick
    for i in (1, 4, 20):
        p = card(i)
        h, _ = make_heuristic("max4", p)
        assert idastar(p, h).cost == bfs(p).cost


def test_suboptimal_searches_return_valid_plans():
    p = card(25)
    h, _ = make_heuristic("sum", p)
    for r in (weighted_astar(p, h, 2.0), greedy_best_first(p, h)):
        assert r.solved and r.cost >= bfs(p).cost
        assert verify_plan(p.to_string(), plan_to_names(p, r.plan))[0]


@pytest.mark.parametrize("i", [3, 12, 21, 30])
def test_heuristics_admissible_on_whole_component(i):
    p = card(i)
    dist = distances_to_goal(p)
    hs = {n: make_heuristic(n, p)[0] for n in ("blocking", "recursive", "pdb2", "pdb4", "max4")}
    for s, d in dist.items():
        for name, h in hs.items():
            assert h(s) <= d, (name, s, h(s), d)


def test_pdb_full_subset_is_exact():
    p = card(5)
    pdb = SubsetPDB(p, p.n - 1)
    dist = distances_to_goal(p)
    assert all(pdb.h(s) == d for s, d in dist.items())


def test_reductions_preserve_optimal_cost():
    p = card(9)
    opt = bfs(p).cost
    for cfg in (SearchConfig(canonical=True), SearchConfig(prune_reversal=False)):
        assert bfs(p, cfg).cost == opt
    easy = parse_board(EASY)  # tree search (no duplicate detection) explodes on real cards
    assert bfs(easy, SearchConfig(duplicate_detection="none")).cost == 2
    unit = bfs(p, SearchConfig(macro=False))
    assert unit.solved and unit.moves >= opt
    assert verify_plan(p.to_string(), plan_to_names(p, compress_plan(unit.plan)))[0]


def test_canonical_key_is_injective_on_reachable_states():
    # vehicles cannot pass each other in a lane, so canonicalisation is a
    # bijection on the reachable states (no reduction): see the report
    for i in (10, 25, 40):
        p = card(i)
        key = make_key_fn(p, True)
        states = list(distances_to_goal(p))
        assert len({key(s) for s in states}) == len(states)


def test_effective_branching_factor():
    # a full binary tree of depth 3 has 15 nodes: N + 1 = 15 -> b* = 2
    assert math.isclose(effective_branching_factor(14, 3), 2.0, rel_tol=1e-6)


def test_random_boards_are_legal():
    rng = random.Random(0)
    for _ in range(50):
        p = random_board(rng, rng.randint(8, 13))
        if p is not None:
            assert p.is_legal(p.initial)
            assert not any(v.horizontal and v.lane == 2 for v in p.vehicles[1:])
