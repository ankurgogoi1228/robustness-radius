#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Final Netflix-only robustness radius script.
Input:  D:\PYTHON\Project - Greedy\real\netflix\00004_netflix  (200 .soc files)
Output: D:\PYTHON\Project - Greedy\real\netflix\netflix_results.csv
"""

import os, math
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
DATASET_DIR = r"D:\PYTHON\Project - Greedy\real\netflix\00004_netflix"
OUTPUT_CSV  = os.path.join(os.path.dirname(DATASET_DIR), "netflix_results.csv")
RULES = ["plurality", "borda", "3-approval"]

# ----------------------------------------------------------------------
# Parser – infers candidate count from the first ranking line
# ----------------------------------------------------------------------
def parse_soc(path):
    """
    Parse a Netflix .soc file (strict orders, complete, no header).
    Returns (rankings_array, m) where rankings is (n_voters, m).
    """
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    # Locate the first line that contains a colon (a ranking line)
    first_rank_idx = next(i for i, line in enumerate(lines) if ':' in line)

    # Infer number of candidates from the first ranking line
    sample_order = [int(x.strip()) for x in lines[first_rank_idx].split(":", 1)[1].split(",")]
    m = len(sample_order)

    # Process all ranking lines
    rankings = []
    for i in range(first_rank_idx, len(lines)):
        count_str, order_str = lines[i].split(":", 1)
        count = int(count_str.strip())
        order = [int(x.strip()) - 1 for x in order_str.split(",")]
        for _ in range(count):
            rankings.append(order)

    return np.array(rankings, dtype=int), m

# ----------------------------------------------------------------------
# Scoring rules
# ----------------------------------------------------------------------
def scoring_vector(rule, m):
    if rule == "plurality":
        return np.array([1] + [0] * (m - 1), dtype=float)
    if rule == "borda":
        return np.arange(m - 1, -1, -1, dtype=float)
    if rule == "3-approval" and m >= 3:
        return np.array([1, 1, 1] + [0] * (m - 3), dtype=float)
    return None

# ----------------------------------------------------------------------
# Core election analysis
# ----------------------------------------------------------------------
def compute_scores(ranks, sv):
    return sv[np.argsort(ranks, axis=1)].sum(axis=0)

def winner_runnerup(scores):
    w = np.argmax(scores)
    if np.sum(scores == scores[w]) > 1:
        return None, None                     # tie for winner
    mask = np.ones(len(scores), dtype=bool)
    mask[w] = False
    sec = np.max(scores[mask])
    runners = [c for c in range(len(scores)) if c != w and scores[c] == sec]
    return w, runners

def reduction_potentials(ranks, w, r, sv):
    pos = np.argsort(ranks, axis=1)           # (n_voters, m)
    pw, pr = pos[:, w], pos[:, r]
    return (sv[pw] - sv[-1]) + (sv[0] - sv[pr])

def robustness(G, deltas):
    """Greedy algorithm using frequency counting. Returns (R, R_LP) or (None, None)."""
    if G <= 0:
        return 0, 0.0
    uniq, cnts = np.unique(deltas, return_counts=True)
    svals = uniq[np.argsort(uniq)[::-1]]
    scnts = cnts[np.argsort(uniq)[::-1]]
    cum = 0.0
    used = 0
    for v, c in zip(svals, scnts):
        if v <= 1e-12:
            continue
        if cum + c * v < G:
            cum += c * v
            used += c
        else:
            need = math.ceil((G - cum) / v)
            R = used + need
            R_LP = used + (G - cum) / v
            return R, R_LP
    return None, None

def global_lb(G, sv):
    return math.ceil(G / (2.0 * (sv[0] - sv[-1])))

def tight_check(glb, deltas, G):
    if glb > len(deltas):
        return False
    top = np.partition(deltas, -glb)[-glb:]
    return np.sum(top) >= G

# ----------------------------------------------------------------------
# Main processing
# ----------------------------------------------------------------------
records = []
soc_files = sorted([f for f in os.listdir(DATASET_DIR) if f.endswith(".soc")])
print(f"Processing {len(soc_files)} files...")

for fname in soc_files:
    try:
        ranks, m = parse_soc(os.path.join(DATASET_DIR, fname))
    except Exception as e:
        print(f"  Error {fname}: {e}")
        continue

    for rule in RULES:
        sv = scoring_vector(rule, m)
        if sv is None:
            continue

        scores = compute_scores(ranks, sv)
        w, runners = winner_runnerup(scores)
        if w is None:
            continue               # discard ties for winner

        # Find the runner-up that gives the smallest R
        best = (float('inf'), None)
        for r in runners:
            G = scores[w] - scores[r]
            deltas = reduction_potentials(ranks, w, r, sv)
            res = robustness(G, deltas)
            if res[0] is not None and res[0] < best[0]:
                best = (res[0], r, G, res[1], deltas)

        if best[1] is None:
            continue

        R, r, G, R_LP, deltas = best[0], best[1], best[2], best[3], best[4]
        glb = global_lb(G, sv)
        tight = tight_check(glb, deltas, G)

        records.append({
            "File": fname,
            "Rule": rule,
            "Candidates": m,
            "Voters": len(ranks),
            "Winner": w,
            "RunnerUpUsed": r,
            "ScoreGap": G,
            "RobustnessRadius": R,
            "LP_Fractional": round(R_LP, 6),
            "LP_Ceiling": math.ceil(R_LP),
            "GlobalLowerBound": glb,
            "TightBound": tight,
            "VarDelta": round(np.var(deltas), 6),
            "DeltaDistinctCount": len(np.unique(deltas)),
            "MeanDelta": round(np.mean(deltas), 6)
        })

# ----------------------------------------------------------------------
# Save and summarise
# ----------------------------------------------------------------------
df = pd.DataFrame(records)
df.to_csv(OUTPUT_CSV, index=False)
print(f"\nSaved {len(df)} records to {OUTPUT_CSV}")

if not df.empty:
    summary = []
    for rule in RULES:
        sub = df[df["Rule"] == rule]
        if len(sub) == 0:
            continue
        summary.append({
            "Rule": rule,
            "Non-tie elections": len(sub),
            "Mean G": sub["ScoreGap"].mean(),
            "Median G": sub["ScoreGap"].median(),
            "Mean R": sub["RobustnessRadius"].mean(),
            "Median R": sub["RobustnessRadius"].median(),
            "Tight bound (%)": sub["TightBound"].mean() * 100,
            "LP ceiling = R (%)": (sub["LP_Ceiling"] == sub["RobustnessRadius"]).mean() * 100
        })
    print("\nNetflix aggregate statistics:")
    print(pd.DataFrame(summary).round(2).to_string(index=False))