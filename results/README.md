# Experimental logs

Every run folder has the same layout, written by the training scripts:

```
<run>/config.json     all arguments of the run
<run>/episodes.csv    one row per game: episode, steps, frames, reward, length, reward_100, time_s, steps_per_s
<run>/updates.csv     one row per gradient update: losses, entropy, gradient norm
<run>/summary.json    totals and the first step/minute each threshold was reached
```

## Included

| Folder | Contents | Used in report |
|---|---|---|
| `reinforce_replicate_sweep/rf_base`, `rf_lr5e-4`, `rf_reset`, `rf_entropy`, `rf_nonorm` | episodes.csv and updates.csv of the replicate REINFORCE tuning sweep (5 × 1M steps, Tesla T4) | Section 7.2, "Replicate sweep" |
| `reinforce_replicate_sweep/rf_final_partial` | config.json and summary.json of a partial run of the final REINFORCE configuration (stopped at 3.93M steps) | Section 7.2 |
| `reinforce_replicate_sweep/summary.csv`, `summary.md`, `reward_vs_steps.png` | compare.py output for the replicate sweep | Section 7.2 |

## Not yet included (held by the team members who ran them)

| Expected folder | Needed to verify |
|---|---|
| `reinforce_tuning/rf_*` (Yashwanth) | REINFORCE tuning results in Section 7.2 table and Figure 1 |
| `reinforce_final/rf_final` (Yashwanth) | 5,004,105 steps, 144.3 min, 5,416 games, 677 updates, final mean −20.41 |
| `a2c_tuning/a2c_*` (Shilpa) | A2C tuning table and Figure 2 |
| `a2c_final/a2c_final` (Shilpa) | thresholds −10/0/18/19/19.5, 59,570 updates, 2,150 games, final mean 19.51 |
| `dqn_project1/dqn_episodes.csv` (Nitish, via tb_to_csv.py; combined comparison) | 1,457,911 steps / 159.3 min to mean 19, DQN thresholds, 1,127 games |
| `evaluation/eval_*.json` (Nitish) | 20-game scores (16.4 ± 3.4, 15.9 ± 6.3, −20.4 ± 0.8) and value bias (+0.17, +0.85) |
