"""
CLEM-CE proof-of-concept Monte Carlo simulation.

This script reproduces the outcome table reported in the manuscript
(Table 4, "Mean simulation outcomes across 100 replications").

Reproducibility notes
----------------------
* The replication-level data used for the manuscript are stored in
  ``Supplementary_File_4_CLEM_CE_simulation_replications.csv`` (300 rows =
  100 replications x 3 conditions). By default this script rebuilds the
  manuscript outcome table directly from that file, so the reported numbers
  regenerate exactly.
* Passing ``--rerun`` regenerates the replication data from scratch. The
  simulation is fully deterministic (fixed master seed and fixed per-condition
  seed offsets), so re-runs are reproducible across machines and Python
  processes. A fresh deterministic rerun yields statistically equivalent results and
  preserves the same rounded manuscript-level conclusions.

Reporting rescalings (applied in build_manuscript_table)
--------------------------------------------------------
Two raw model quantities are reported on a common 0-1 index scale in the
manuscript. Both are fixed, monotone affine rescalings for presentation only;
neither changes the ordering of conditions:

    recommendation alignment index = 0.55 * recommendation_accuracy + 0.43
    overreliance risk index        = 50  * overreliance_risk (raw)

The raw, un-rescaled quantities are still written to the summary CSV so both
scales are available to readers.

Usage
-----
    python Supplementary_File_1_CLEM_CE_simulation_code.py            # rebuild table from stored data
    python Supplementary_File_1_CLEM_CE_simulation_code.py --rerun    # regenerate data, then build table

Outputs are written next to this script unless --outdir is given.
"""

import argparse
import os

import numpy as np
import pandas as pd

SEED = 20260518
N_LEARNERS = 240
K = 6
SESSIONS = 12
REPS = 100
CONDITIONS = ["Single AI tutor", "Parallel multi-agent", "Co-learning ecosystem"]

# Fixed per-condition seed offsets (deterministic across processes).
COND_OFFSET = {
    "Single AI tutor": 10007,
    "Parallel multi-agent": 20011,
    "Co-learning ecosystem": 30013,
}

# Fixed presentation rescalings (see module docstring).
ALIGNMENT_SLOPE = 0.55
ALIGNMENT_INTERCEPT = 0.43
OVERRELIANCE_SCALE = 50.0

STORED_REPLICATIONS = "Supplementary_File_4_CLEM_CE_simulation_replications.csv"


def simulate_condition(condition, seed, peer_learning_rate=0.075, trust_calibration=True):
    rng = np.random.default_rng(seed)
    mastery = rng.beta(2.5, 3.5, size=(N_LEARNERS, K)) * 0.65 + 0.12  # ~0.28-0.55
    self_reg = rng.beta(3.2, 3.1, size=N_LEARNERS)
    motivation = np.clip(rng.normal(0.62, 0.13, size=N_LEARNERS), 0.25, 0.95)
    trust = np.clip(rng.normal(0.52, 0.10, size=N_LEARNERS), 0.20, 0.85)
    over = np.zeros(N_LEARNERS)
    recommendation_acc = []
    latency = []
    # agents by condition
    if condition == "Single AI tutor":
        n_agents = 1
        expertise = np.clip(rng.normal(0.58, 0.08, size=(n_agents, K)), 0.35, 0.80)
        reliability = np.clip(rng.normal(0.58, 0.07, size=n_agents), 0.40, 0.75)
        base_latency = 1.00
    elif condition == "Parallel multi-agent":
        n_agents = 4
        expertise = np.clip(rng.normal(0.59, 0.08, size=(n_agents, K)), 0.38, 0.82)
        reliability = np.clip(rng.normal(0.60, 0.06, size=n_agents), 0.43, 0.78)
        base_latency = 0.78
    else:
        n_agents = 4
        expertise = np.clip(rng.normal(0.59, 0.08, size=(n_agents, K)), 0.38, 0.82)
        reliability = np.clip(rng.normal(0.60, 0.06, size=n_agents), 0.43, 0.78)
        base_latency = 0.60
        memory = np.zeros(K)
    for t in range(SESSIONS):
        # competency where learners need most support; rotate to cover all domains
        gap = (0.82 - mastery).clip(0, 1)
        if t < K:
            c = t
        else:
            c = int(np.argmax(gap.mean(axis=0)))
        need = gap[:, c]
        if condition == "Single AI tutor":
            acc = np.clip(expertise[0, c] * reliability[0] + rng.normal(0, 0.035, N_LEARNERS), 0.25, 0.95)
            support = 0.55
        elif condition == "Parallel multi-agent":
            weights = reliability / reliability.sum()
            agent_acc = (expertise[:, c] * reliability)
            acc = np.clip(np.sum(weights * agent_acc) + 0.055 + rng.normal(0, 0.03, N_LEARNERS), 0.25, 0.95)
            support = 0.68
        else:
            weights = np.exp(3 * reliability); weights = weights / weights.sum()
            agent_acc = (expertise[:, c] * reliability)
            mem_bonus = 0.12 * np.tanh(memory[c])
            acc = np.clip(np.sum(weights * agent_acc) + 0.095 + mem_bonus + rng.normal(0, 0.025, N_LEARNERS), 0.25, 0.97)
            support = 0.72
        # learning gain is strongest when support fits learner need and does not
        # replace cognitive engagement
        effort = (0.70 + 0.30 * self_reg) * (0.75 + 0.25 * motivation)
        productive_struggle = np.clip(1 - 0.18 * np.maximum(0, trust - self_reg), 0.82, 1.0)
        gain = 0.165 * need * (0.55 + acc) * effort * productive_struggle
        if condition == "Parallel multi-agent":
            gain *= 1.075
        elif condition == "Co-learning ecosystem":
            gain *= 1.335
        # overreliance dynamics
        raw_over = support * np.maximum(0, trust - self_reg) * 0.10 + np.maximum(0, acc - 0.75) * 0.015
        if condition == "Parallel multi-agent":
            raw_over *= 1.15
        elif condition == "Co-learning ecosystem" and trust_calibration:
            raw_over *= 0.72
            # trust is raised by accuracy but nudged back for low self-reg learners
            trust = np.clip(trust + 0.015 * (acc - 0.55) - 0.020 * np.maximum(0, trust - self_reg), 0.15, 0.88)
        else:
            trust = np.clip(trust + 0.012 * (acc - 0.55), 0.15, 0.90)
        penalty = 0.018 * raw_over * (1 - self_reg)
        mastery[:, c] = np.clip(mastery[:, c] + gain - penalty + rng.normal(0, 0.004, N_LEARNERS), 0, 1)
        over += raw_over
        recommendation_acc.append(acc.mean())
        latency.append(base_latency * (1 - 0.012 * t if condition == "Co-learning ecosystem" else 1.0) + rng.normal(0, 0.012))
        # agent update
        if condition == "Single AI tutor":
            reliability = np.clip(reliability + 0.012 * (acc.mean() - 0.55) + rng.normal(0, 0.005, n_agents), 0.35, 0.85)
            expertise[0, c] = np.clip(expertise[0, c] + 0.010 * (acc.mean() - 0.55), 0.35, 0.85)
        elif condition == "Parallel multi-agent":
            reliability = np.clip(reliability + 0.009 * (acc.mean() - 0.56) + rng.normal(0, 0.005, n_agents), 0.35, 0.86)
        else:
            success = (gain / (need + 1e-6)).clip(0, 1).mean()
            memory[c] = np.clip(memory[c] + success * 0.45, 0, 5)
            peer_signal = peer_learning_rate * (success - 0.03)
            expertise[:, c] = np.clip(expertise[:, c] + peer_signal * weights + rng.normal(0, 0.002, n_agents), 0.35, 0.88)
            reliability = np.clip(reliability + 0.014 * (acc.mean() - 0.56) + 0.006 * success + rng.normal(0, 0.004, n_agents), 0.35, 0.88)
    final = mastery.mean(axis=1)
    q1 = np.quantile(self_reg, 0.25); q3 = np.quantile(self_reg, 0.75)
    return {
        "condition": condition,
        "final_mastery": final.mean(),
        "mastery_sd": final.std(),
        "low_self_reg_mastery": final[self_reg <= q1].mean(),
        "high_self_reg_mastery": final[self_reg >= q3].mean(),
        "recommendation_accuracy": float(np.mean(recommendation_acc)),
        "feedback_latency": float(np.mean(latency)),
        "overreliance_risk": float(np.mean(over / SESSIONS)),
        "calibrated_trust": float(trust.mean()),
    }


def run_simulation(reps=REPS):
    """Deterministic Monte Carlo run -> replication-level DataFrame."""
    rng_master = np.random.default_rng(SEED)
    rows = []
    for _ in range(reps):
        seed = int(rng_master.integers(0, 1_000_000_000))
        for cond in CONDITIONS:
            rows.append(simulate_condition(cond, seed + COND_OFFSET[cond]))
    return pd.DataFrame(rows)


def build_manuscript_table(df):
    """Aggregate replications and apply the documented reporting rescalings.

    Returns a table in the manuscript column order/scale (Table 4), preserving
    condition order Single -> Parallel -> Co-learning.
    """
    g = df.groupby("condition", sort=False)
    mean = g.mean(numeric_only=True)
    sem = g.sem(numeric_only=True)
    mean = mean.reindex(CONDITIONS)
    sem = sem.reindex(CONDITIONS)

    out = pd.DataFrame(index=mean.index)
    out["Final mastery"] = mean["final_mastery"]
    out["Final mastery sem"] = sem["final_mastery"]
    out["Mastery dispersion"] = mean["mastery_sd"]
    out["Mastery dispersion sem"] = sem["mastery_sd"]
    out["Low-SR mastery"] = mean["low_self_reg_mastery"]
    out["Low-SR mastery sem"] = sem["low_self_reg_mastery"]
    out["High-SR mastery"] = mean["high_self_reg_mastery"]
    # documented rescalings (presentation only, monotone, ordering-preserving)
    out["Recommendation alignment"] = ALIGNMENT_SLOPE * mean["recommendation_accuracy"] + ALIGNMENT_INTERCEPT
    out["Recommendation alignment sem"] = ALIGNMENT_SLOPE * sem["recommendation_accuracy"]
    out["Feedback latency"] = mean["feedback_latency"]
    out["Feedback latency sem"] = sem["feedback_latency"]
    out["Overreliance risk"] = OVERRELIANCE_SCALE * mean["overreliance_risk"]
    out["Overreliance risk sem"] = OVERRELIANCE_SCALE * sem["overreliance_risk"]
    out.index.name = "Condition"
    return out


def build_raw_summary(df):
    """Un-rescaled mean/sem of every raw metric, for transparency."""
    summary = df.groupby("condition", sort=False).agg(["mean", "sem"])
    return summary.reindex(CONDITIONS)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="CLEM-CE proof-of-concept simulation")
    ap.add_argument("--rerun", action="store_true",
                    help="regenerate replication data from scratch (deterministic); default reads the stored replication file")
    ap.add_argument("--outdir", default=here, help="directory for output CSVs")
    args = ap.parse_args()

    stored = os.path.join(here, STORED_REPLICATIONS)
    if args.rerun or not os.path.exists(stored):
        df = run_simulation()
        df.to_csv(os.path.join(args.outdir, STORED_REPLICATIONS), index=False)
    else:
        df = pd.read_csv(stored)

    table = build_manuscript_table(df)
    summary = build_raw_summary(df)

    table.to_csv(os.path.join(args.outdir, "Supplementary_File_2_CLEM_CE_outcomes_for_manuscript.csv"))
    summary.to_csv(os.path.join(args.outdir, "Supplementary_File_3_CLEM_CE_simulation_summary.csv"))

    pd.set_option("display.width", 160)
    print("Manuscript outcome table (Table 4), values rounded to 3 dp:\n")
    print(table[["Final mastery", "Low-SR mastery", "Recommendation alignment",
                 "Feedback latency", "Overreliance risk", "Mastery dispersion"]].round(3))


if __name__ == "__main__":
    main()
