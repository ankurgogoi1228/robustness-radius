#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproduction of synthetic impartial‑culture experiments from the paper:
"Exact Robustness Radius of Positional Scoring Rules via Greedy Allocation"

The paper's Table 1 reports R ≈ 244 for plurality with "n=1000,m=10", which is
mathematically impossible under impartial culture. The actual electorate size
must have been much larger (likely 100 000+). Use the --voters flag to set a
realistic value; e.g., 100000 or 200000.

Example usage:
    python synthetic_experiments.py --voters 100000 --trials 200
"""

import argparse
import math
import os
import sys
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
#  Hard‑coded scoring rules (always 10 candidates)
# ----------------------------------------------------------------------
M_CAND = 10

SCORING_RULES = {
    "plurality":         np.array([1] + [0] * (M_CAND - 1), dtype=float),
    "borda":             np.arange(M_CAND - 1, -1, -1, dtype=float),
    "3-approval":        np.array([1, 1, 1] + [0] * (M_CAND - 3), dtype=float),
}

EXTRA_SCORING = {
    "nonuniform_10_7_3_1":      np.array([10, 7, 3, 1] + [0] * 6, dtype=float),
    "nonuniform_1_1_1_0.5_0.5": np.array([1, 1, 1, 0.5, 0.5] + [0] * 5, dtype=float),
}

ALL_RULES = {**SCORING_RULES, **EXTRA_SCORING}

# ----------------------------------------------------------------------
#  Core functions
# ----------------------------------------------------------------------
def generate_rankings(rng, n_voters, m):
    return rng.permuted(np.tile(np.arange(m), (n_voters, 1)), axis=1)

def compute_scores(rankings, s_vec):
    positions = np.argsort(rankings, axis=1)
    voter_scores = s_vec[positions]
    return voter_scores.sum(axis=0)

def winner_runnerup(scores):
    w = np.argmax(scores)
    if np.sum(scores == scores[w]) > 1:
        return None, None
    mask = np.ones(len(scores), dtype=bool)
    mask[w] = False
    second_score = np.max(scores[mask])
    runnerups = [c for c in range(len(scores)) if c != w and scores[c] == second_score]
    return w, runnerups

def reduction_potentials(rankings, w, r, s_vec):
    positions = np.argsort(rankings, axis=1)
    p_w = positions[:, w]
    p_r = positions[:, r]
    return (s_vec[p_w] - s_vec[-1]) + (s_vec[0] - s_vec[p_r])

def robustness_radius_linear(G, deltas):
    if G <= 0:
        return 0, 0.0
    unique, counts = np.unique(deltas, return_counts=True)
    order = np.argsort(unique)[::-1]
    sorted_vals = unique[order]
    sorted_counts = counts[order]
    cum = 0.0
    voters_used = 0
    for val, cnt in zip(sorted_vals, sorted_counts):
        if val <= 1e-12:
            continue
        if cum + cnt * val < G:
            cum += cnt * val
            voters_used += cnt
        else:
            need = math.ceil((G - cum) / val)
            R = voters_used + need
            R_LP = voters_used + (G - cum) / val
            return R, R_LP
    return None, None

def global_lower_bound(G, s_vec):
    max_delta = 2.0 * (s_vec[0] - s_vec[-1])
    return math.ceil(G / max_delta)

def is_tight(R_global, deltas, G):
    if R_global > len(deltas):
        return False
    top = np.partition(deltas, -R_global)[-R_global:]
    return np.sum(top) >= G

# ----------------------------------------------------------------------
#  Experiment runner
# ----------------------------------------------------------------------
def run_experiments(args):
    rng = np.random.default_rng(args.seed)
    records = []
    rule_trials = {name: args.trials for name in SCORING_RULES}
    for name in EXTRA_SCORING:
        rule_trials[name] = args.trials // 2   # half the trials for extra rules

    for rule_name, s_vec in ALL_RULES.items():
        n_trials = rule_trials[rule_name]
        print(f"\n{rule_name} ({n_trials} trials, n={args.voters})")
        valid = 0
        attempts = 0
        max_attempts = 10 * n_trials

        while valid < n_trials and attempts < max_attempts:
            attempts += 1
            rankings = generate_rankings(rng, args.voters, M_CAND)
            scores = compute_scores(rankings, s_vec)
            w, runnerups = winner_runnerup(scores)
            if w is None:
                continue

            best_R = float('inf')
            best_data = None
            for r in runnerups:
                G = scores[w] - scores[r]
                deltas = reduction_potentials(rankings, w, r, s_vec)
                R, R_LP = robustness_radius_linear(G, deltas)
                if R is not None and R < best_R:
                    best_R = R
                    best_data = (r, G, R, R_LP, deltas)

            if best_R == float('inf'):
                continue

            r, G, R, R_LP, deltas = best_data
            R_global = global_lower_bound(G, s_vec)
            tight = is_tight(R_global, deltas, G)
            var_delta = np.var(deltas)
            distinct_cnt = len(np.unique(deltas))
            mean_delta = np.mean(deltas)

            records.append({
                "Rule": rule_name,
                "Trial": valid + 1,
                "Winner": w,
                "RunnerUpUsed": r,
                "ScoreGap": G,
                "RobustnessRadius": R,
                "LP_Fractional": round(R_LP, 6),
                "LP_Ceiling": math.ceil(R_LP),
                "GlobalLowerBound": R_global,
                "TightBound": tight,
                "VarDelta": round(var_delta, 6),
                "DeltaDistinctCount": distinct_cnt,
                "MeanDelta": round(mean_delta, 6)
            })
            valid += 1
            if valid % 50 == 0:
                print(f"  {valid}/{n_trials}")

        if valid < n_trials:
            print(f"  WARNING: only {valid} valid trials obtained.")

    df = pd.DataFrame(records)
    summary = []
    for rule in df["Rule"].unique():
        sub = df[df["Rule"] == rule]
        summary.append({
            "Rule": rule,
            "Instances": len(sub),
            "Mean R": sub["RobustnessRadius"].mean(),
            "Median R": sub["RobustnessRadius"].median(),
            "Tight bound (%)": sub["TightBound"].mean() * 100,
            "LP ceiling = R (%)": (sub["LP_Ceiling"] == sub["RobustnessRadius"]).mean() * 100,
            "Mean Var(Δ)": sub["VarDelta"].mean()
        })
    return df, pd.DataFrame(summary)

# ----------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Synthetic impartial‑culture experiments for robustness radius.")
    parser.add_argument("--voters", type=int, default=100000,
                        help="Number of voters (default: 100000, paper likely used >=100k)")
    parser.add_argument("--trials", type=int, default=200,
                        help="Number of trials per main rule (default: 200)")
    parser.add_argument("--seed", type=int, default=2024,
                        help="Random seed (default: 2024)")
    parser.add_argument("--output", type=str,
                        default=r"D:\PYTHON\Project - Greedy\syn\synthetic_all_rules.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    print("=" * 70)
    print(f"Running with {args.voters} voters, {args.trials} trials per rule")
    print("=" * 70)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df, summary = run_experiments(args)

    print("\n" + "=" * 70)
    print("Summary (Table 1 style)")
    print("=" * 70)
    print(summary.round(2).to_string(index=False))

    df.to_csv(args.output, index=False)
    print(f"\nDetailed results saved to {args.output}")

if __name__ == "__main__":
    main()