# Experimental Evidence Audit — CMPE 260 Project 2

Audit date: November 29, 2026 (updated after the team's own Project 2 report, the Project 1 report and the 17-slide deck were supplied). Page numbers refer to `CMPE260_Project2_Report_FINAL_SUBMISSION.pdf` (25 pages, report rev 161).

## What evidence was available

| Source | What it contains | Status |
|---|---|---|
| `results/reinforce_replicate_sweep/rf_{base,lr5e-4,reset,entropy,nonorm}/episodes.csv, updates.csv` | Per-game and per-update logs of the replicate REINFORCE sweep | **Raw logs, verified directly** |
| `results/reinforce_replicate_sweep/rf_final_partial/summary.json, config.json` | Partial run of the final REINFORCE configuration | **Raw summary, verified directly** |
| Team's Project 2 report (`CMPE260_Project2_Report.docx`, uploaded Nov 29) | Full tuning tables (updates, games, minutes, steps/s, best/final mean, final entropy), exact step counts, all DQN threshold crossings, evaluation ranges, disconnect details | **Team's primary write-up of its own logs** (secondary to raw logs) |
| Project 1 report (`CMPE260_Project1_Report-1.docx`) | DQN baseline: 1,457,911 steps / 159.3 min to 19, 829 games, 18 after 134 min, best 19.37, 220 min, 151 steps/s, 15.9 ± 6.3 (−6 to +21), NoisyNet + PER 48.0 min / 308,309 steps | Independent earlier report, consistent |
| Deck (17 slides, speaker notes) | Same headline numbers | Consistent (its speaker notes name Shilpa on the REINFORCE slides; see roles below) |
| Source code (`*.py`, `tune.sh`), notebook | Implementation | Inspected; unit tests passed; short CPU runs of A2C, REINFORCE (with resume) and evaluate.py completed |

## Missing original files

Still not available anywhere supplied (raw per-run CSV/JSON). Their numbers are now cross-checked against the team's report, but not against raw logs.

| Missing file | Owner | Claims it would verify |
|---|---|---|
| `results/reinforce_tuning/rf_*/` | Yashwanth | Table in Section 7.2 (p. 11) |
| `results/reinforce_final/rf_final/` | Yashwanth | 5,004,105 steps, 144.3 min, 5,416 games, 677 updates, −20.41, entropy, gradient norm |
| `results/a2c_tuning/a2c_*/` | Shilpa | Table in Section 7.3 (p. 15) |
| `results/a2c_final/a2c_final/` | Shilpa | Thresholds, 4,765,568 steps, 59,570 updates, disconnect at 3,658,880 steps |
| `results/dqn_project1/` | Nitish | DQN threshold crossings and totals |
| `results/evaluation/eval_*.json`, team's evaluation scripts (`p1_eval_bias.py`, `eval_grid.py`) | Nitish | Evaluation scores, ranges, value biases, odd/even no-op results |

## Claim-by-claim checklist

Status key: **Verified** = raw log or recomputed; **Team report** = matches the team's own Project 2 report (and slides where they overlap); **P1** = also in the Project 1 report; **Derived** = arithmetic recomputed here.

| Claim | Page | Value in final report | Status |
|---|---|---|---|
| REINFORCE tuning table | 11 | updates 137/136/136/135/146; best and final means; final entropy 1.29/1.40/1.27/1.71/0.25 | Team report |
| REINFORCE final run | 13 | 5,004,105 steps / 144.3 min / 5,416 games; 677 updates; 578 steps/s; final −20.41, best −19.96; entropy 1.76–1.79 per 0.5M window, brief 0.57 dip | Team report; 5,004,105 / 8,658 s = 578 (Derived) |
| REINFORCE evaluation | 13, 18 | −20.4 ± 0.8, games −21 to −18; best *training* game −16 | Team report. **Earlier −16 vs −18 conflict resolved:** −16 is the best training game, −18 the best evaluation game |
| Gradient norms | 13–14 | median 0.85 (no baseline), 0.35 (baseline), 0.03 (final) | Team report |
| A2C tuning table | 15 | −11.70, −14.95, −18.24, −18.42, −21.00; 643–705 steps/s; final entropy 0.02 without bonus | Team report |
| A2C no-entropy critic | 15 | mean value −2.68; 2,093 games lost after 0.41M | Team report |
| A2C final run | 16 | 1.69M/42.2, 1.85M/46.1, 3.42M/84.3, 4.31M/107.0; stop 19.51 at 4,765,568 / 118.5; 59,570 updates; 2,150 games | Team report + slides; 59,570 × 80 = 4,765,600 ≈ 4,765,568 (Derived) |
| A2C disconnect | 10 | after 90.1 min, checkpoint 3,658,880 steps | Team report |
| DQN thresholds | 17 | 0.45M/48.9 (453,781), 0.53M/57.0 (529,098), 1.23M/134.3 (1,228,129), 1.46M/159.3 (1,457,911) | Team report; 19 and "18 after 134 min" also P1. **Previously "steps not available"; now filled** |
| DQN whole run | 18 | 1,998,891 steps / 220.0 min; 1,127 games (829 to 19); best 19.37, final 19.23 | Team report; P1 (220 min, 829, 19.37) |
| Evaluation | 2, 18 | A2C 16.4 ± 3.4 (+5 to +19); DQN 15.9 ± 6.3 (−6 to +21) | Team report; DQN also P1 |
| ε = 0.05 for both agents | 9 | ε = 0.05 | Team report ("Both agents played with 5% random actions"). **Now confirmed** |
| Value bias | 18, 20 | +0.17 (0.793 vs 0.627); +0.85 (1.625 vs 0.776) | Team report + slides; differences recomputed (Derived) |
| First evaluation script | 10 | 7 of 20 odd games; DQN −17.7 vs +16.2; A2C −3.3 vs +15.5; overall DQN 4.3 ± 17.1, A2C 8.9 ± 10.2 | Team report |
| Replicate sweep | 13 | final means −20.22 to −20.39; nonorm entropy 0.45 at 0.91M; 110 of 355 lost 0–21 | **Verified** against raw CSVs |
| Partial final run | 14 | 3.93M steps, −20.13 | **Verified** (summary.json) |
| NoisyNet + PER | 23 | 48.0 min, 0.31M steps | P1 (308,309 steps) |

## Ratios (recomputed)

| Statement | Computation | Result |
|---|---|---|
| A2C 3.0× DQN's steps to 19 | 4,310,944 / 1,457,911 | 2.96 |
| A2C 33% sooner | (159.3 − 107.0) / 159.3 | 32.8% |
| 4.4× throughput | 670 / 151 | 4.44 |
| DQN bias 5× A2C's | 0.849 / 0.166 | 5.11 |
| 88× fewer updates | 59,570 / 677 | 88.0 |
| 8 envs 7.9% slower | 1 − 643/698 | 7.9% |
| A2C ahead at every threshold (minutes) | 42.2<48.9, 46.1<57.0, 84.3<134.3, 107.0<159.3 | Yes |

## Remaining discrepancies (documented, not results)

- **Team roles (confirmed by Shilpa, Nov 29):** REINFORCE = Yashwanth, A2C = Shilpa, combined comparison and DQN = Nitish. The final report uses these roles. The team's Project 2 report draft and the 17-slide deck's speaker notes had REINFORCE and A2C swapped; the deck notes should be corrected if that deck is presented.
- **"Ran 9% faster"** (deck notes, 16 vs 8 environments): 698/643 = 1.086, so 8.6%; the report states "8 environments ran 7.9% slower", which is the same fact.
- Deck notes call the A2C settings "OpenAI Baselines and Stable-Baselines3" defaults; SB3's default entropy coefficient is 0, so the report cites OpenAI Baselines.

## Conclusion

No value was invented or extrapolated. Every number in the final report now appears in the team's own Project 2 report or the Project 1 report (or was verified against raw logs), and the gaps flagged earlier (DQN steps at −10/18, the −16/−18 conflict, ε = 0.05) are resolved from those sources. What remains unverified is only that the raw per-run logs behind the team's report are not in the repository.
