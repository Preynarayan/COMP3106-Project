"""Analyse results/*.csv and write tables and figures.

Outputs
  results/tables/*.md    Markdown tables (copied into the report)
  results/figures/*.png  figures
  results/summary.json   headline numbers

Statistics
  * Effort is compared with geometric means of nodes expanded, over the
    instances that every configuration in the comparison solved.
  * Paired comparisons: per-instance log ratio of expansions; 95% bootstrap
    confidence interval of the geometric-mean ratio (10,000 resamples) and a
    Wilcoxon signed-rank test.
  * Difficulty: Spearman correlations of instance features with log effort,
    and ordinary least squares on standardised features (R^2 by feature set).

Usage:  python experiments/analyze.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
TAB = os.path.join(RES, "tables")
BIN_ORDER = ["5-10", "11-20", "21-30", "31+"]

# validated categorical palette (fixed order) and text inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def gmean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.mean(np.log(np.maximum(x, 1)))))


def boot_ci(logr: np.ndarray, n: int = 10_000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(logr), size=(n, len(logr)))
    means = logr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.exp(lo)), float(np.exp(hi))


def md_table(df: pd.DataFrame, path: str, floatfmt: str = "{:.6g}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    return text


def label(row) -> str:
    return row["algorithm"] if row["heuristic"] == "-" else f"{row['algorithm']} {row['heuristic']}"


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    runs = pd.read_csv(os.path.join(RES, "runs.csv"))
    runs["config_name"] = runs.apply(label, axis=1)
    feats = pd.read_csv(os.path.join(RES, "features.csv"))
    hq = pd.read_csv(os.path.join(RES, "hquality.csv"))
    summary: Dict = {}

    insts = feats[["instance", "source", "bin", "optimal_depth", "component_size", "n_vehicles"]]
    summary["instances"] = int(len(insts))
    summary["by_source"] = insts["source"].value_counts().to_dict()
    summary["by_bin"] = insts["bin"].value_counts().to_dict()
    summary["runs"] = int(len(runs))
    summary["solved_runs"] = int(runs["solved"].sum())
    summary["invalid_plans"] = int((runs["valid"] == 0).sum())
    summary["verified_plans"] = int((runs["valid"] == 1).sum())

    # ------------------------------------------------------------ dataset
    ds = insts.groupby(["source", "bin"]).agg(
        n=("instance", "count"), depth_min=("optimal_depth", "min"), depth_max=("optimal_depth", "max"),
        states_median=("component_size", "median"), vehicles_mean=("n_vehicles", "mean")).reset_index()
    md_table(ds, os.path.join(TAB, "dataset.md"))

    # ------------------------------------------------------------ E1
    e1 = runs[runs["experiment"] == "E1"].copy()
    e1["optimal_found"] = (e1["moves"] == e1["optimal"]).astype(int)
    e1["ratio"] = e1["moves"] / e1["optimal"]
    order = list(dict.fromkeys(e1.sort_values(["algorithm", "heuristic"])["config_name"]))
    preferred = ["BFS", "A* zero", "A* blocking", "A* recursive", "A* pdb4", "A* max4",
                 "IDA* blocking", "IDA* recursive", "IDA* max4",
                 "WA*(w=1.5) max4", "WA*(w=2) max4", "WA*(w=5) max4", "WA*(w=2) sum",
                 "GBFS blocking", "GBFS max4", "GBFS sum"]
    order = [c for c in preferred if c in order] + [c for c in order if c not in preferred]

    # solved by all optimal-search configs except IDA* (IDA* reported separately)
    full = e1.pivot_table(index="instance", columns="config_name", values="solved")
    common = full.index[(full.drop(columns=[c for c in full.columns if c.startswith("IDA")]) == 1).all(axis=1)]
    summary["e1_common_instances"] = int(len(common))

    rows = []
    for c in order:
        d = e1[e1["config_name"] == c]
        dc = d[d["instance"].isin(common)]
        solved = d[d["solved"] == 1]
        rows.append({
            "configuration": c,
            "solved %": 100 * d["solved"].mean(),
            "optimal %": 100 * d["optimal_found"].mean(),
            "len/opt (mean)": solved["ratio"].mean(),
            "len/opt (max)": solved["ratio"].max(),
            "expanded (gm)": gmean(dc["expanded"]) if not c.startswith("IDA") else np.nan,
            "generated (gm)": gmean(dc["generated"]) if not c.startswith("IDA") else np.nan,
            "peak stored (gm)": gmean(dc["peak_stored"]) if not c.startswith("IDA") else np.nan,
            "time ms (gm)": 1000 * gmean(1000 * dc["total_time"]) / 1000 if not c.startswith("IDA") else np.nan,
            "b* (median)": solved["ebf"].median(),
        })
    t1 = pd.DataFrame(rows)
    md_table(t1, os.path.join(TAB, "e1_overall.md"))
    summary["e1_overall"] = t1.to_dict(orient="records")

    # per-bin expansions for optimal configurations
    opt_cfgs = ["BFS", "A* zero", "A* blocking", "A* recursive", "A* pdb4", "A* max4"]
    per_bin = []
    for b in BIN_ORDER:
        ib = set(insts[insts["bin"] == b]["instance"]) & set(common)
        row = {"bin": b, "n": len(ib)}
        for c in opt_cfgs + ["WA*(w=2) max4", "GBFS max4", "GBFS sum"]:
            d = e1[(e1["config_name"] == c) & e1["instance"].isin(ib)]
            row[c] = gmean(d["expanded"]) if len(d) else np.nan
        per_bin.append(row)
    t1b = pd.DataFrame(per_bin)
    md_table(t1b, os.path.join(TAB, "e1_by_bin.md"))

    # IDA* success by bin
    ida_rows = []
    for c in ["IDA* blocking", "IDA* recursive", "IDA* max4", "A* max4"]:
        row = {"configuration": c}
        for b in BIN_ORDER:
            d = e1[(e1["config_name"] == c) & (e1["bin"] == b)]
            row[f"solved % {b}"] = 100 * d["solved"].mean()
        ida_rows.append(row)
    md_table(pd.DataFrame(ida_rows), os.path.join(TAB, "e1_ida.md"), "{:.1f}")

    # solved % by bin for all configurations
    sb = e1.pivot_table(index="config_name", columns="bin", values="solved", aggfunc="mean") * 100
    sb = sb.reindex(order)[[b for b in BIN_ORDER if b in sb.columns]].reset_index()
    md_table(sb, os.path.join(TAB, "e1_solved_by_bin.md"), "{:.1f}")

    # Figure 1: expansions by bin (optimal searches)
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    x = np.arange(len(BIN_ORDER))
    for k, c in enumerate(opt_cfgs):
        y = t1b[c].values
        ax.plot(x, y, marker="o", ms=4, lw=2, color=SERIES[k], label=c)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{b}\n(n={n})" for b, n in zip(t1b["bin"], t1b["n"])])
    ax.set_xlabel("optimal solution length (moves)")
    ax.set_ylabel("nodes expanded (geometric mean)")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Optimal search effort by difficulty bin", color=TEXT, fontsize=10)
    fig.savefig(os.path.join(FIG, "e1_expanded_by_bin.png"))
    plt.close(fig)

    # Figure 2: suboptimal searches: effort vs solution quality, as two aligned dot panels
    sub = ["A* max4", "WA*(w=1.5) max4", "WA*(w=2) max4", "WA*(w=5) max4", "WA*(w=2) sum",
           "GBFS blocking", "GBFS max4", "GBFS sum"]
    tsub = t1.set_index("configuration").loc[sub]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    y = np.arange(len(sub))[::-1]
    for ax, col, xl in zip(axes, ["expanded (gm)", "len/opt (mean)"],
                           ["nodes expanded (geometric mean)", "plan length / optimal (mean)"]):
        vals = tsub[col].values
        ax.hlines(y, 0, vals, color=GRID, lw=2)
        ax.scatter(vals, y, s=36, color=SERIES[0], zorder=3, edgecolor="white", linewidth=1.5)
        for yi, v in zip(y, vals):
            ax.text(v * 1.04 if col.startswith("len") else v + 15, yi, f"{v:.0f}" if col.startswith("exp") else f"{v:.2f}",
                    va="center", fontsize=7.5, color=TEXT)
        ax.set_xlabel(xl)
        ax.grid(axis="y", visible=False)
    axes[1].set_xscale("log")
    axes[0].set_xlim(0, tsub["expanded (gm)"].max() * 1.2)
    axes[1].set_xlim(0.9, tsub["len/opt (mean)"].max() * 1.6)
    axes[0].set_yticks(y, sub)
    fig.suptitle("Speed versus plan quality (334 instances)", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e1_quality_tradeoff.png"))
    plt.close(fig)

    # paired comparisons (on instances both solved)
    pairs = [("A* blocking", "BFS"), ("A* recursive", "A* blocking"), ("A* pdb4", "A* blocking"),
             ("A* max4", "A* recursive"), ("A* max4", "BFS"), ("A* zero", "BFS"),
             ("WA*(w=2) max4", "A* max4"), ("GBFS sum", "A* max4")]
    pv = e1.pivot_table(index="instance", columns="config_name", values="expanded")
    ps = e1.pivot_table(index="instance", columns="config_name", values="solved")
    pt = e1.pivot_table(index="instance", columns="config_name", values="total_time")
    prow = []
    for a, b in pairs:
        ok = (ps[a] == 1) & (ps[b] == 1)
        logr = np.log(pv.loc[ok, a].clip(lower=1) / pv.loc[ok, b].clip(lower=1)).values
        lo, hi = boot_ci(logr)
        w = stats.wilcoxon(logr) if np.any(logr != 0) else None
        logt = np.log(pt.loc[ok, a] / pt.loc[ok, b]).values
        prow.append({"A": a, "B": b, "n": int(ok.sum()),
                     "expanded A/B (gm)": float(np.exp(logr.mean())),
                     "95% CI": f"[{lo:.3f}, {hi:.3f}]",
                     "A fewer %": 100 * float((logr < 0).mean()),
                     "Wilcoxon p": float(w.pvalue) if w else 1.0,
                     "time A/B (gm)": float(np.exp(logt.mean()))})
    tp = pd.DataFrame(prow)
    md_table(tp, os.path.join(TAB, "paired.md"))
    summary["paired"] = tp.to_dict(orient="records")

    # ------------------------------------------------------------ E2 ablations
    e2 = runs[runs["experiment"].str.startswith("E2")].copy()
    base = e1[e1["config_name"].isin(["BFS", "A* max4"])]
    arow = []
    for (exp, cname), d in e2.groupby(["experiment", "config_name"]):
        b = base[base["config_name"] == cname].set_index("instance")
        d = d.set_index("instance")
        both = d.index[(d["solved"] == 1) & (b.loc[d.index, "solved"] == 1)]
        arow.append({
            "reduction removed / added": exp.split(":")[1], "search": cname,
            "solved %": 100 * d["solved"].mean(), "baseline solved %": 100 * b.loc[d.index, "solved"].mean(),
            "n both": len(both),
            "expanded x": gmean(d.loc[both, "expanded"]) / gmean(b.loc[both, "expanded"]) if len(both) else np.nan,
            "generated x": gmean(d.loc[both, "generated"]) / gmean(b.loc[both, "generated"]) if len(both) else np.nan,
            "stored x": gmean(d.loc[both, "peak_stored"]) / gmean(b.loc[both, "peak_stored"]) if len(both) else np.nan,
            "time x": gmean(1e6 * d.loc[both, "total_time"]) / gmean(1e6 * b.loc[both, "total_time"]) if len(both) else np.nan,
            "moves/opt": (d.loc[both, "moves"] / d.loc[both, "optimal"]).mean() if len(both) else np.nan,
        })
    ta = pd.DataFrame(arow)
    md_table(ta, os.path.join(TAB, "e2_ablation.md"))
    summary["ablation"] = ta.to_dict(orient="records")

    # Figure 3: ablation factors (generated nodes) as horizontal bars, by search
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    for ax, cname, color in zip(axes, ["BFS", "A* max4"], SERIES[:2]):
        d = ta[ta["search"] == cname]
        names = list(d["reduction removed / added"])
        vals = list(d["generated x"])
        y = np.arange(len(names))
        ax.barh(y, vals, height=0.55, color=color)
        for yi, v, sv, sb_ in zip(y, vals, d["solved %"], d["baseline solved %"]):
            txt = f"{v:.2f}x"
            if sv < sb_:
                txt += f"  (solved {sv:.0f}%)"
            ax.text(v + 0.2, yi, txt, va="center", fontsize=7, color=TEXT)
        ax.axvline(1, color=TEXT2, lw=0.8, ls="--")
        ax.set_xlim(0, 13)
        ax.set_yticks(y, names)
        ax.set_title(cname, fontsize=9, color=TEXT)
        ax.set_xlabel("nodes generated, relative to default")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Changing one reduction at a time (instances solved by both)", fontsize=10, color=TEXT, y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e2_ablation.png"))
    plt.close(fig)

    # ------------------------------------------------------------ E3 k sweep
    e3 = runs[runs["experiment"] == "E3"].copy()
    e3["k"] = e3["heuristic"].str[3:].astype(int)
    ok_all = e3.pivot_table(index="instance", columns="k", values="solved").eq(1).all(axis=1)
    ci = ok_all.index[ok_all]
    krow = []
    for k, d in e3.groupby("k"):
        dc = d[d["instance"].isin(ci)]
        krow.append({"k": k, "solved %": 100 * d["solved"].mean(),
                     "table states (gm)": gmean(dc["pdb_states"]),
                     "build ms (gm)": 1000 * gmean(1e6 * dc["pdb_time"]) / 1e6,
                     "expanded (gm)": gmean(dc["expanded"]),
                     "search ms (gm)": 1000 * gmean(1e6 * dc["search_time"]) / 1e6,
                     "total ms (gm)": 1000 * gmean(1e6 * dc["total_time"]) / 1e6})
    tk = pd.DataFrame(krow)
    hq_k = hq[hq["heuristic"].str.startswith("pdb")].groupby("heuristic")["mean_ratio"].mean()
    md_table(tk, os.path.join(TAB, "e3_k_sweep.md"))
    summary["k_sweep"] = tk.to_dict(orient="records")
    summary["pdb_mean_ratio"] = hq_k.to_dict()

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    axes[0].plot(tk["k"], tk["table states (gm)"], marker="o", ms=4, lw=2, color=SERIES[0])
    axes[0].set_yscale("log")
    axes[0].set_title("abstract table size (states)", fontsize=9, color=TEXT)
    axes[1].plot(tk["k"], tk["expanded (gm)"], marker="o", ms=4, lw=2, color=SERIES[0])
    axes[1].set_title("A* nodes expanded", fontsize=9, color=TEXT)
    axes[2].plot(tk["k"], tk["total ms (gm)"], marker="o", ms=4, lw=2, color=SERIES[0])
    axes[2].set_yscale("log")
    axes[2].set_title("total time incl. table (ms)", fontsize=9, color=TEXT)
    for ax in axes:
        ax.set_xlabel("k (vehicles kept besides red car)")
        ax.set_xticks(list(tk["k"]))
    fig.suptitle(f"Vehicle-subset abstraction: accuracy/cost knob (geometric means, n={len(ci)})",
                 fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e3_k_sweep.png"))
    plt.close(fig)

    # ------------------------------------------------------------ E4 heuristic quality
    hq_tab = hq.pivot_table(index="heuristic", columns="bin", values="mean_ratio", aggfunc="mean")
    hq_tab = hq_tab[[b for b in BIN_ORDER if b in hq_tab.columns]]
    hq_tab["all"] = hq.groupby("heuristic")["mean_ratio"].mean()
    viol = hq.groupby("heuristic")["violations"].sum()
    checked = hq.groupby("heuristic")["states_checked"].sum()
    hq_tab["states checked"] = checked
    hq_tab["violations"] = viol
    hq_tab = hq_tab.reindex(["blocking", "recursive", "pdb2", "pdb4", "pdb6", "max4", "sum"]).reset_index()
    md_table(hq_tab, os.path.join(TAB, "e4_hquality.md"))
    summary["hquality"] = hq_tab.to_dict(orient="records")

    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    hs = ["blocking", "recursive", "pdb4", "max4", "sum"]
    width = 0.15
    for k, h in enumerate(hs):
        vals = [hq_tab.set_index("heuristic").loc[h, b] for b in BIN_ORDER]
        ax.bar(np.arange(4) + (k - 2) * (width + 0.01), vals, width=width, color=SERIES[k], label=h)
    ax.axhline(1.0, color=TEXT2, lw=0.8, ls="--")
    ax.text(3.45, 1.01, "h = h*", fontsize=7, color=TEXT2, ha="right", va="bottom")
    ax.set_xticks(np.arange(4), BIN_ORDER)
    ax.set_xlabel("difficulty bin (optimal moves of the instance)")
    ax.set_ylabel("mean h / h* over component states")
    ax.legend(fontsize=7.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(FIG, "e4_hquality.png"))
    plt.close(fig)

    # ------------------------------------------------------------ E5 difficulty
    eff = e1[e1["config_name"].isin(["BFS", "A* max4", "GBFS sum"])].pivot_table(
        index="instance", columns="config_name", values="expanded")
    solved_all = e1[e1["config_name"].isin(["BFS", "A* max4"])].pivot_table(
        index="instance", columns="config_name", values="solved").eq(1).all(axis=1)
    f = feats.set_index("instance").join(eff)
    f = f[solved_all.reindex(f.index).fillna(False)]
    f["goal_fraction"] = f["n_goal_states"] / f["component_size"]
    f["log_states"] = np.log10(f["component_size"])
    fcols = ["n_vehicles", "n_cars", "n_trucks", "n_vertical", "n_empty", "red_distance", "n_blockers",
             "n_must_move", "branching", "mean_branching", "optimal_depth", "max_depth",
             "log_states", "goal_fraction"]
    crow = []
    for c in fcols:
        r1 = stats.spearmanr(f[c], np.log10(f["BFS"]))
        r2 = stats.spearmanr(f[c], np.log10(f["A* max4"]))
        r3 = stats.spearmanr(f[c], np.log10(f["A* max4"] / f["BFS"]))
        crow.append({"feature": c, "rho BFS": r1.statistic, "rho A* max4": r2.statistic,
                     "rho (A*/BFS)": r3.statistic, "p (A*)": r2.pvalue})
    tc = pd.DataFrame(crow)
    md_table(tc, os.path.join(TAB, "e5_correlations.md"))
    summary["correlations"] = tc.to_dict(orient="records")

    def ols_r2(cols: List[str], target: str) -> Tuple[float, Dict[str, float]]:
        X = f[cols].astype(float).values
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        X = np.column_stack([np.ones(len(X)), X])
        y = np.log10(f[target].values)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        pred = X @ beta
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        # 5-fold cross-validated R^2
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(y))
        folds = np.array_split(idx, 5)
        sse = 0.0
        for fo in folds:
            tr = np.setdiff1d(idx, fo)
            b, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            sse += ((y[fo] - X[fo] @ b) ** 2).sum()
        cv = 1 - sse / ((y - y.mean()) ** 2).sum()
        return float(r2), {"cv_r2": float(cv), **{c: float(v) for c, v in zip(["intercept"] + cols, beta)}}

    static = ["n_vehicles", "n_trucks", "n_vertical", "red_distance", "n_blockers", "n_must_move", "branching"]
    sets = {
        "board only (static features)": static,
        "optimal depth only": ["optimal_depth"],
        "state-space size only": ["log_states"],
        "depth + state-space size": ["optimal_depth", "log_states"],
        "all features": static + ["mean_branching", "optimal_depth", "max_depth", "log_states", "goal_fraction"],
    }
    rrow, coefs = [], {}
    for name, cols in sets.items():
        for target in ("BFS", "A* max4"):
            r2, info = ols_r2(cols, target)
            rrow.append({"features": name, "target": f"log10 expanded, {target}", "R2": r2, "CV R2": info["cv_r2"]})
            coefs[f"{name} | {target}"] = info
    tr_ = pd.DataFrame(rrow)
    md_table(tr_, os.path.join(TAB, "e5_regression.md"))
    summary["regression"] = tr_.to_dict(orient="records")
    summary["regression_coefs"] = coefs
    summary["e5_n"] = int(len(f))

    # Figure: effort vs depth and vs state-space size (two panels, one axis each)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    for ax, xcol, xl in zip(axes, ["optimal_depth", "component_size"],
                            ["optimal solution length (moves)", "reachable states in component"]):
        for k, (src, d) in enumerate(f.groupby("source")):
            ax.scatter(d[xcol], d["A* max4"], s=10, alpha=0.75, color=SERIES[k],
                       edgecolor="white", linewidth=0.4, label=src)
        ax.set_yscale("log")
        if xcol == "component_size":
            ax.set_xscale("log")
        ax.set_xlabel(xl)
    lim = [f["component_size"].min() * 0.8, f["component_size"].max() * 1.2]
    axes[1].plot(lim, lim, color=TEXT2, lw=0.8, ls="--")
    axes[1].text(1.5e3, 2.2e3, "expanded = all reachable states", fontsize=7, color=TEXT2, rotation=30)
    axes[0].set_ylabel("A* (max4) nodes expanded")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("What makes an instance hard for A*?", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e5_difficulty.png"))
    plt.close(fig)

    # Misleading instances: GBFS plan much longer than optimal, or A* max4 barely better than BFS
    gb = e1[e1["config_name"] == "GBFS sum"].set_index("instance")
    worst = gb[gb["solved"] == 1].sort_values("ratio", ascending=False).head(5)
    mis = []
    for name, r in worst.iterrows():
        mis.append({"instance": name, "optimal": int(r["optimal"]), "GBFS sum moves": int(r["moves"]),
                    "ratio": r["ratio"], "GBFS expanded": int(r["expanded"]),
                    "A* max4 expanded": int(eff.loc[name, "A* max4"])})
    md_table(pd.DataFrame(mis), os.path.join(TAB, "e5_misleading_gbfs.md"))
    gain = (f["BFS"] / f["A* max4"]).sort_values()
    low = gain.head(5)
    lrow = []
    for name, g in low.items():
        lrow.append({"instance": name, "optimal": int(f.loc[name, "optimal_depth"]),
                     "BFS expanded": int(f.loc[name, "BFS"]), "A* max4 expanded": int(f.loc[name, "A* max4"]),
                     "BFS/A*": g, "h(start)": float(hq[(hq.instance == name) & (hq.heuristic == "max4")]["h_initial"].iloc[0])})
    md_table(pd.DataFrame(lrow), os.path.join(TAB, "e5_low_gain.md"))
    summary["max4_gain_median"] = float(gain.median())
    summary["max4_gain_range"] = [float(gain.min()), float(gain.max())]

    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print("wrote tables to", TAB, "and figures to", FIG)


if __name__ == "__main__":
    main()
