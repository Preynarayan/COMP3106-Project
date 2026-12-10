"""Run every experiment of the study on the fixed instance set.

Experiments (all with identical limits per run, see LIMITS):
  E1  algorithm x heuristic  (BFS, A*, IDA*, weighted A*, greedy best-first)
  E2  ablation of each state-space reduction (with BFS and with A* + max4)
  E3  abstraction size k (A* with the vehicle-subset PDB, k = 0..8)
  E4  heuristic quality: h versus the true h* on every state of each component
  E5  instance features (for the difficulty analysis)

Every returned plan is replayed by the independent verifier and compared with
the BFS optimum. Output (results/):
  runs.csv       one row per (experiment, configuration, instance) search run
  hquality.csv   one row per (instance, heuristic)
  features.csv   one row per instance

Usage:  python experiments/run_experiments.py [--only E1,E2] [--limit-instances N] [--workers 15]
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rushhour.board import parse_board  # noqa: E402
from rushhour.features import instance_features  # noqa: E402
from rushhour.generator import Instance, bin_label  # noqa: E402
from rushhour.heuristics import make_heuristic  # noqa: E402
from rushhour.search import (SearchConfig, best_first, bfs, compress_plan,  # noqa: E402
                             distances_to_goal, idastar)
from rushhour.verifier import plan_to_names, verify_plan  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RESULTS = os.path.join(ROOT, "results")

LIMITS = dict(max_expansions=200_000, max_stored=1_500_000, time_limit=60.0)

# (experiment, algorithm, heuristic, weight, config overrides)
E1 = [("E1", "BFS", "-", 1.0, {})]
E1 += [("E1", "A*", h, 1.0, {}) for h in ("zero", "blocking", "recursive", "pdb4", "max4")]
E1 += [("E1", "IDA*", h, 1.0, {}) for h in ("blocking", "recursive", "max4")]
E1 += [("E1", "WA*", "max4", w, {}) for w in (1.5, 2.0, 5.0)]
E1 += [("E1", "WA*", "sum", 2.0, {})]
E1 += [("E1", "GBFS", h, 1.0, {}) for h in ("blocking", "max4", "sum")]

ABLATIONS = {
    "no-duplicate-detection": dict(duplicate_detection="none"),
    "canonicalization": dict(canonical=True),
    "unit-moves": dict(macro=False),
    "no-reversal-pruning": dict(prune_reversal=False),
}
E2 = []
for alg, h in (("BFS", "-"), ("A*", "max4")):
    for name, over in ABLATIONS.items():
        E2.append(("E2:" + name, alg, h, 1.0, over))

E3 = [("E3", "A*", f"pdb{k}", 1.0, {}) for k in (0, 1, 2, 3, 4, 5, 6, 8)]

HQ_HEURISTICS = ["blocking", "recursive", "pdb2", "pdb4", "pdb6", "max4", "sum"]


def load_instances(path: str) -> List[Instance]:
    with open(path) as f:
        next(f)
        return [Instance.from_line(line) for line in f if line.strip()]


def run_one(job) -> Dict:
    exp, alg, hname, weight, over, inst = job
    p = parse_board(inst.board, inst.name)
    cfg = SearchConfig(**{**LIMITS, **over})
    info = {"pdb_states": 0, "pdb_time": 0.0}
    t0 = time.perf_counter()
    if alg == "BFS":
        r = bfs(p, cfg)
    else:
        h, info = make_heuristic(hname, p)
        if alg == "IDA*":
            r = idastar(p, h, cfg)
        elif alg == "GBFS":
            r = best_first(p, h, cfg, greedy=True)
        else:
            r = best_first(p, h, cfg, weight=weight)
    total = time.perf_counter() - t0
    valid = ""
    if r.solved:
        ok, _ = verify_plan(inst.board, plan_to_names(p, r.plan))
        ok2, _ = verify_plan(inst.board, plan_to_names(p, compress_plan(r.plan)))
        valid = int(ok and ok2)
    ebf = r.effective_branching_factor()
    return {
        "experiment": exp, "instance": inst.name, "source": inst.source,
        "optimal": inst.depth, "bin": bin_label(inst.depth),
        "algorithm": alg if alg != "WA*" else f"WA*(w={weight:g})",
        "heuristic": hname, "config": cfg.label(),
        "solved": int(r.solved), "status": r.status, "cost": r.cost, "moves": r.moves,
        "expanded": r.expanded, "generated": r.generated, "peak_stored": r.peak_stored,
        "search_time": round(r.time, 5), "total_time": round(total, 5),
        "ebf": round(ebf, 4) if ebf else "", "iterations": r.iterations,
        "pdb_states": info.get("pdb_states", 0), "pdb_time": round(info.get("pdb_time", 0.0), 5),
        "valid": valid,
    }


def hquality_one(inst: Instance) -> List[Dict]:
    """Admissibility check and h/h* statistics over the whole component."""
    p = parse_board(inst.board, inst.name)
    dist = distances_to_goal(p)
    states = [s for s, d in dist.items() if d > 0]
    step = max(1, len(states) // 20000)
    sample = states[::step]
    rows = []
    for hname in HQ_HEURISTICS:
        h, _ = make_heuristic(hname, p)
        ratios, violations, over = [], 0, 0.0
        for s in sample:
            hv, d = h(s), dist[s]
            if hv > d:
                violations += 1
                over = max(over, hv - d)
            ratios.append(hv / d)
        rows.append({
            "instance": inst.name, "source": inst.source, "optimal": inst.depth,
            "bin": bin_label(inst.depth), "heuristic": hname,
            "states_checked": len(sample), "component_size": len(dist),
            "violations": violations, "max_overestimate": over,
            "mean_ratio": sum(ratios) / len(ratios),
            "h_initial": h(p.initial), "ratio_initial": h(p.initial) / inst.depth if inst.depth else "",
        })
    return rows


def features_one(inst: Instance) -> Dict:
    p = parse_board(inst.board, inst.name)
    f = instance_features(p)
    assert f["optimal_depth"] == inst.depth
    return {"instance": inst.name, "source": inst.source, "bin": bin_label(inst.depth), **f}


def write_csv(path: str, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", default=os.path.join(ROOT, "data", "instances.tsv"))
    ap.add_argument("--only", default="E1,E2,E3,E4,E5")
    ap.add_argument("--limit-instances", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    only = set(args.only.split(","))
    os.makedirs(RESULTS, exist_ok=True)
    insts = load_instances(args.instances)
    if args.limit_instances:
        insts = insts[:args.limit_instances]
    print(f"{len(insts)} instances, {args.workers} workers", flush=True)

    with mp.Pool(args.workers) as pool:
        if "E5" in only:
            t0 = time.time()
            rows = pool.map(features_one, insts, chunksize=4)
            write_csv(os.path.join(RESULTS, "features.csv"), rows)
            print(f"E5 features: {len(rows)} rows ({time.time() - t0:.0f}s)", flush=True)
        if "E4" in only:
            t0 = time.time()
            rows = [r for rs in pool.map(hquality_one, insts, chunksize=2) for r in rs]
            write_csv(os.path.join(RESULTS, "hquality.csv"), rows)
            bad = sum(r["violations"] for r in rows if r["heuristic"] != "sum")
            print(f"E4 h-quality: {len(rows)} rows, admissible-heuristic violations: {bad} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        specs = []
        for name, group in (("E1", E1), ("E2", E2), ("E3", E3)):
            if name in only:
                specs += group
        if specs:
            jobs = [(e, a, h, w, o, inst) for (e, a, h, w, o) in specs for inst in insts]
            # heavy jobs first for better load balancing
            jobs.sort(key=lambda j: -j[5].depth)
            t0 = time.time()
            rows = []
            for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
                rows.append(row)
                if i % 500 == 0:
                    print(f"  {i}/{len(jobs)} runs ({time.time() - t0:.0f}s)", flush=True)
            rows.sort(key=lambda r: (r["experiment"], r["algorithm"], r["heuristic"], r["instance"]))
            write_csv(os.path.join(RESULTS, "runs.csv"), rows)
            invalid = sum(1 for r in rows if r["valid"] == 0)
            print(f"E1-E3: {len(rows)} runs, {sum(r['solved'] for r in rows)} solved, "
                  f"{invalid} invalid plans ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
