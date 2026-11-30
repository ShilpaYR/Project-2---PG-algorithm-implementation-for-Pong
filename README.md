# CMPE 260 Project 2 — Policy Gradients on Atari Pong

REINFORCE and A2C on Atari Pong, compared with our Project 1 DQN.
CMPE 260 Reinforcement Learning, San José State University (Instructor: Jahan Ghofraniha), Fall 2026.

Team: Shilpa Yelkur Ramakrishnaiah · Venkata Yashwanth Paladugu · Nitish Ratakonda

**Report:** [docs/CMPE260_Project2_Report_FINAL_SUBMISSION.pdf](docs/CMPE260_Project2_Report_FINAL_SUBMISSION.pdf)

## Results at a glance (Tesla T4, Google Colab, seed 0)

| Measure | REINFORCE | A2C | DQN (Project 1) |
|---|---|---|---|
| Agent steps to 100-game mean 19 | not reached in 5M | 4.31M | 1.46M |
| Minutes to 100-game mean 19 | not reached in 144.3 | 107.0 | 159.3 |
| Agent steps per second | 578 | 670 | 151 |
| Gradient updates | 677 | 59,570 | ≈ 1.99M |
| Evaluation, 20 games | −20.4 ± 0.8 | 16.4 ± 3.4 | 15.9 ± 6.3 |
| Value bias (estimate − actual return) | N/A | +0.17 | +0.85 |

See the report (Sections 7–8) for convergence at every threshold, tuning results and the discussion.

## Repository layout

```
common.py      Pong wrappers (Lapan 2018, Ch. 6, ported to Gymnasium/ale-py), logging, checkpoints
models.py      PolicyNet (REINFORCE) and ActorCritic (A2C) on the Nature-DQN CNN trunk
reinforce.py   REINFORCE: batches of 8 complete games, normalised returns, optional entropy / per-point reset
a2c.py         A2C: 16 envs x 5 steps, n-step advantage, value loss, entropy bonus, grad clip 0.5
tune.sh        The ten tuning runs (REINFORCE 1M, A2C 2M agent steps each)
evaluate.py    20-game evaluation with no-op starts; value-bias measurement for A2C and DQN
tb_to_csv.py   Converts the Project 1 DQN TensorBoard logs to the common per-game CSV format
compare.py     Learning-curve figures and comparison tables
tests/         Lightweight checks that run without a GPU or PyTorch
notebooks/     Colab notebook used for the replicate REINFORCE sweep (with its outputs)
results/       Experimental logs available in this repository (see "Data availability")
docs/          Final report (PDF) and experimental evidence audit
```

## Installation

Python 3.10+. Tested on Google Colab with a Tesla T4 GPU; a CPU runtime also works (the emulator, not the GPU, is the bottleneck).

```bash
pip install -r requirements.txt
```

On Colab, PyTorch is preinstalled; run `pip install "gymnasium[atari]>=1.1" "ale-py>=0.10" opencv-python-headless pandas matplotlib tabulate`.
The environment is `PongNoFrameskip-v4` (6 actions, 4-frame skip with max-pooling, FIRE on reset, 84×84 grayscale, 4-frame stack, no reward clipping, no sticky actions), identical to Project 1.

## Reproducing the experiments

All commands write to `runs/<name>/` (`config.json`, `episodes.csv`, `updates.csv`, `summary.json`, `checkpoint.pt`, `model.pt`). Seed 0 is used for training and seed 1000 for evaluation.

**Tuning (five runs per algorithm):**

```bash
bash tune.sh reinforce     # 5 x 1M agent steps, about 30 min each on a T4
bash tune.sh a2c           # 5 x 2M agent steps, about 50 min each
```

**Final runs (5M-step cap, stop when the 100-game mean exceeds 19.5):**

```bash
python reinforce.py --name rf_final --max-steps 5000000 --lr 5e-4 --reset-on-point 1 --entropy-coef 0.01
python a2c.py --name a2c_final --max-steps 5000000          # published defaults: 16 envs, n=5, RMSprop 7e-4
```

**Evaluation (Project 1 protocol: 20 games, random no-op starts as whole agent steps):**

```bash
python evaluate.py --algo reinforce --model runs/rf_final/model.pt --mode sample
python evaluate.py --algo a2c --model runs/a2c_final/model.pt --mode eps-greedy
python evaluate.py --algo dqn --model ../project1/best.dat --dqn-code ../project1 --dqn-class lib.models:DQN --mode eps-greedy
```

**Figures and tables:**

```bash
python tb_to_csv.py --logdir path/to/project1/runs/<dqn_baseline_run> --out dqn_episodes.csv
python compare.py --run "REINFORCE=runs/rf_final" --run "A2C=runs/a2c_final" --run "DQN=dqn_episodes.csv" \
    --thresholds=-10,0,18,19 --out results/final
python compare.py --title "REINFORCE tuning" --thresholds=-10,0 --out results/rf_tuning \
    --run "baseline=runs/rf_base" --run "lr 5e-4=runs/rf_lr5e-4" --run "reset on point=runs/rf_reset" \
    --run "entropy 0.01=runs/rf_entropy" --run "no baseline=runs/rf_nonorm"
```

**Checkpoint and resume.** Checkpoints are written atomically every 10 minutes. After a Colab disconnect, re-run the same command and it continues from the last checkpoint; `tune.sh` skips runs that already finished. Use `--no-resume` to start over.

**Two optional follow-up runs** (discussed in report Sections 7.2, 7.3 and 9; about 2–2.5 hours each on a T4). They test whether the plain REINFORCE baseline and 8-environment A2C do better over the full budget:

```bash
python reinforce.py --name rf_base_5M --max-steps 5000000
python a2c.py --name a2c_envs8_5M --n-envs 8 --max-steps 5000000
```

## Tests

```bash
python tests/test_math.py .    # return-to-go, per-point reset, A2C n-step advantage and terminal masking
python tests/test_env.py .     # Pong wrappers, vector env, and no-op evaluation keeps 4-frame timing
```

Neither test needs PyTorch or a GPU (`test_env.py` needs `gymnasium[atari]` and `ale-py`).

## Notes on the code

- **Evaluation no-ops.** The first version of `evaluate.py` inserted 1–30 single-frame no-ops inside the frame-skip wrapper. An odd count shifted the 4-frame timing the agents were trained on and collapsed scores (report Section 7.1). `common.py` now inserts no-ops as whole agent steps, outside the frame-skip wrapper; `tests/test_env.py` checks this. The notebook in `notebooks/` is a historical record of the replicate sweep: its saved outputs were produced before this fix (training is unaffected, since no-ops are only used in evaluation), and its embedded code cells have been updated to match the `.py` files here. Use the `.py` files as the reference implementation.
- **REINFORCE step counting.** Environments that finish their game early keep running until the slowest game in the batch ends; those extra steps are discarded and not counted as agent steps.
- **A2C learning-rate schedule.** The learning rate decays linearly to 0 at `--max-steps` (2M in tuning, 5M in the final run).

## Data availability

`results/reinforce_replicate_sweep/` holds the complete logs of a replicate REINFORCE tuning sweep (five 1M-step runs, identical code and settings) and the summary of a partial run of the final REINFORCE configuration (stopped at 3.93M steps). The report discusses them in Section 7.2. The run folders behind the reported REINFORCE, A2C and DQN results are kept by the team members who ran them and are not yet included here; `results/README.md` lists exactly which files are missing and where they belong. Model checkpoints are not committed because of their size.

## Use of AI tools

Claude (Anthropic) helped draft the code, the Colab notebooks, the report text and this README, audited the code and wrote the tests. All experiments were run and checked by the team; see report Section 10.
