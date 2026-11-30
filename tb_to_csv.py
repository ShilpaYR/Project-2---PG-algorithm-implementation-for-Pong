"""Convert the Project 1 DQN TensorBoard logs into the same episodes.csv format
the policy-gradient scripts write, so compare.py can put all three on one plot.

Lapan's Chapter 6 code logs, per finished game, at x = agent step:
    "reward"      the game's score
    "reward_100"  100-game mean
Wall-clock time is taken from TensorBoard's own timestamps.

    python tb_to_csv.py --logdir path/to/runs/<dqn_baseline_run> --out dqn_episodes.csv
    python tb_to_csv.py --logdir ... --list          # show the tags if yours differ
"""
import argparse
import glob
import os

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", required=True, help="folder with events.out.tfevents.* files")
    p.add_argument("--out", default="dqn_episodes.csv")
    p.add_argument("--reward-tag", default="reward")
    p.add_argument("--frame-skip", type=int, default=4)
    p.add_argument("--list", action="store_true")
    a = p.parse_args()

    files = sorted(glob.glob(os.path.join(a.logdir, "**", "events.out.tfevents.*"), recursive=True))
    if not files:
        raise SystemExit(f"no TensorBoard event files under {a.logdir}")
    rows = []
    for f in files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        tags = ea.Tags()["scalars"]
        if a.list:
            print(f, "->", tags)
            continue
        if a.reward_tag not in tags:
            print(f"skip {f}: no '{a.reward_tag}' tag (has {tags})")
            continue
        rows += [(e.step, e.value, e.wall_time) for e in ea.Scalars(a.reward_tag)]
    if a.list:
        return
    df = pd.DataFrame(rows, columns=["steps", "reward", "wall"]).sort_values("steps")
    df["time_s"] = (df["wall"] - df["wall"].iloc[0]).round(1)
    df["episode"] = range(1, len(df) + 1)
    df["frames"] = df["steps"] * a.frame_skip
    df["reward_100"] = df["reward"].rolling(100, min_periods=1).mean().round(3)
    df["steps_per_s"] = (df["steps"] / df["time_s"].clip(lower=1e-6)).round(1)
    df["length"] = df["steps"].diff().fillna(df["steps"].iloc[0]).astype(int)
    cols = ["episode", "steps", "frames", "reward", "length", "reward_100", "time_s", "steps_per_s"]
    df[cols].to_csv(a.out, index=False)
    print(f"{len(df)} games, {df['steps'].iloc[-1]:,} steps, "
          f"{df['time_s'].iloc[-1] / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()