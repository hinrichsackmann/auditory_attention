"""Phase 2: subject-specific backward-model baseline with leave-one-trial-out CV.

Usage:
    python scripts/run_baseline.py               # subject 1
    python scripts/run_baseline.py --subject 5
    python scripts/run_baseline.py --all
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import pandas as pd

from decoding import load_decoding_trials, prepare_trials, run_subject_baseline

RAW_DIR = PROJECT_ROOT / "data" / "raw"
STIMULI_DIR = RAW_DIR / "stimuli"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_CSV = PROJECT_ROOT / "results" / "baseline_accuracy.csv"
FIGURE_PATH = PROJECT_ROOT / "results" / "figures" / "baseline_accuracy.png"


def run_subject(subject: int) -> pd.DataFrame:
    t0 = time.time()
    print(f"\n=== Subject {subject} ===")
    trials = load_decoding_trials(subject, PROCESSED_DIR, RAW_DIR / f"S{subject}.mat", STIMULI_DIR)
    trials = prepare_trials(trials)
    rows = []
    for strict in (False, True):
        rows += run_subject_baseline(trials, subject, strict=strict)
    df = pd.DataFrame(rows)
    print(df.drop(columns="alphas").to_string(index=False))
    print(f"Subject {subject} done in {time.time() - t0:.1f}s")
    return df


def save_results(df_new: pd.DataFrame) -> pd.DataFrame:
    """Replace this run's subjects in the results CSV, keeping other subjects' rows."""
    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        df_new = pd.concat([old[~old["subject"].isin(df_new["subject"])], df_new])
    df_new = df_new.sort_values(["cv", "subject", "window_s"])
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_new.to_csv(RESULTS_CSV, index=False)
    print(f"wrote {RESULTS_CSV}")
    return df_new


def plot_results(df: pd.DataFrame) -> None:
    variants = [("loto", "Leave-one-trial-out"), ("strict", "LOTO, same story part excluded")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (cv, title) in zip(axes, variants):
        d = df[df["cv"] == cv]
        for _, s in d.groupby("subject"):
            ax.plot(s["window_s"], s["accuracy"], color="0.75", lw=0.8)
        stats = d.groupby("window_s")["accuracy"].agg(["mean", "sem"]).reset_index()
        ax.errorbar(stats["window_s"], stats["mean"], yerr=stats["sem"].fillna(0),
                    color="C0", lw=2, capsize=3, label=f"mean (n={d['subject'].nunique()})")
        chance = d.groupby("window_s")["chance95"].max()
        ax.fill_between(chance.index, 0.5, chance.values, color="C3", alpha=0.15,
                        label="95% chance (max over subjects)")
        ax.axhline(0.5, color="C3", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.set_xticks(sorted(d["window_s"].unique()), labels=sorted(d["window_s"].unique()))
        ax.set_xlabel("Decision window (s)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("Decoding accuracy")
    axes[0].set_ylim(0.3, 1.0)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    print(f"wrote {FIGURE_PATH}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--subject", type=int, default=1)
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()

    mne.set_log_level("WARNING")
    if args.all:
        subjects = sorted(int(f.stem.lstrip("S")) for f in RAW_DIR.glob("S*.mat"))
    else:
        subjects = [args.subject]

    for subject in subjects:
        df = save_results(run_subject(subject))  # saved per subject, so a crash keeps progress
    plot_results(df)


if __name__ == "__main__":
    main()
