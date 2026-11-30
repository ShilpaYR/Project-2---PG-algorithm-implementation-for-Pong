"""Learning curves + comparison table for the report.

    python compare.py \
        --run "REINFORCE=runs/rf_tuned" --run "A2C=runs/a2c_base" --run "DQN=dqn_episodes.csv" \
        --out results
A run is a run folder (episodes.csv, summary.json, eval_*.json are read) or an
episodes.csv file. The same command with tuning runs makes the tuning figures:
    python compare.py --run "lr 1e-4=runs/rf_base" --run "lr 5e-4=runs/rf_lr5e-4" ... --out results/rf_tuning
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ["#2a6fdb", "#e0602b", "#2f9e57", "#8a4fd8", "#c23b6b", "#b8860b", "#16a5a5", "#7a7a7a"]


def load(path):
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    csv = os.path.join(path, "episodes.csv") if os.path.isdir(path) else path
    df = pd.read_csv(csv).sort_values("steps").reset_index(drop=True)
    df["episode"] = np.arange(1, len(df) + 1)
    df["avg100"] = df["reward"].rolling(100, min_periods=1).mean()
    df["full100"] = df["reward"].rolling(100).mean()          # P1: needs 100 games
    meta = {}
    if os.path.isdir(path):
        sp = os.path.join(folder, "summary.json")
        if os.path.exists(sp):
            meta["summary"] = json.load(open(sp))
        evs = sorted(glob.glob(os.path.join(folder, "eval_*.json")))
        if evs:
            meta["eval"] = json.load(open(evs[0]))
    return df, meta


def first(df, thr, col):
    hit = df[df["full100"] >= thr]
    return hit[col].iloc[0] if len(hit) else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, help="LABEL=folder_or_csv")
    p.add_argument("--eval", action="append", default=[], help="LABEL=eval.json (extra)")
    p.add_argument("--thresholds", default="-10,0,19")
    p.add_argument("--out", default="results")
    p.add_argument("--title", default="Pong")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = {}
    for r in a.run:
        k, v = r.split("=", 1)
        df, meta = load(v)
        if len(df) == 0:
            print(f"WARNING: {k} ({v}) has no finished games yet - skipped")
            continue
        runs[k] = (df, meta)
    if not runs:
        raise SystemExit("no run has finished games yet")
    for e in a.eval:
        k, v = e.split("=", 1)
        if k in runs:
            runs[k][1]["eval"] = json.load(open(v))
    thr = [float(t) for t in a.thresholds.split(",")]

    for xcol, xlabel, scale, fname in [("steps", "Agent steps (millions)", 1e6, "reward_vs_steps.png"),
                                       ("time_s", "Wall-clock minutes", 60, "reward_vs_time.png"),
                                       ("episode", "Games played", 1, "reward_vs_games.png")]:
        fig, ax = plt.subplots(figsize=(8, 4.6))
        for (label, (df, _)), c in zip(runs.items(), COLORS):
            x = df[xcol] / scale
            ax.plot(x, df["reward"], color=c, alpha=0.12, lw=0.7)
            ax.plot(x, df["avg100"], color=c, lw=2, label=label)
        ax.axhline(19, color="#999", lw=0.8, ls="--")
        ax.text(ax.get_xlim()[1], 19.3, "19", color="#777", ha="right", va="bottom", fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Reward (bold: 100-game mean)")
        ax.set_ylim(-21.5, 21.5)
        ax.set_title(f"{a.title}: 100-game mean reward vs {xlabel.split(' (')[0].lower()}")
        ax.legend(frameon=False, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, fname), dpi=150)
        plt.close(fig)

    rows = []
    for label, (df, meta) in runs.items():
        last = df.iloc[-1]
        row = {"Algorithm": label,
               "Hardware": meta.get("summary", {}).get("hardware", "—"),
               "Agent steps trained": f"{int(last['steps']):,}",
               "Games played": len(df),
               "Wall-clock minutes": f"{last['time_s'] / 60:.1f}",
               "Steps per second": f"{last['steps'] / last['time_s']:.0f}" if last['time_s'] > 0 else "—",
               "Best 100-game mean": f"{df['full100'].max():.2f}" if df['full100'].notna().any() else "—",
               "Final 100-game mean": f"{df['avg100'].iloc[-1]:.2f}"}
        for t in thr:
            s, m = first(df, t, "steps"), first(df, t, "time_s")
            row[f"Steps to mean {t:g}"] = f"{int(s):,}" if s is not None else "not reached"
            row[f"Minutes to mean {t:g}"] = f"{m / 60:.1f}" if m is not None else "not reached"
        ev = meta.get("eval")
        if ev:
            row[f"Evaluation score ({ev.get('games', 20)} games)"] = f"{ev['mean']:.1f} ± {ev['std']:.1f}"
            if "bias" in ev:
                row["Value bias (estimate − actual return)"] = f"{ev['bias']:+.3f}"
        rows.append(row)
    tab = pd.DataFrame(rows).set_index("Algorithm").T.fillna("—")
    tab.to_csv(os.path.join(a.out, "summary.csv"))
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(tab.to_markdown())
    print(tab.to_string())
    print(f"\nfigures + summary.csv/summary.md written to {a.out}/")


if __name__ == "__main__":
    main()