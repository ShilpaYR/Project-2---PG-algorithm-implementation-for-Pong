"""REINFORCE (Monte-Carlo policy gradient, Williams 1992) on Atari Pong.

One update = a batch of complete episodes played with the *current* policy
(strictly on-policy). Gradient estimate:

    grad J ~ 1/T * sum_t  grad log pi(a_t|s_t) * (G_t - b)

G_t = discounted return-to-go; b = baseline (batch mean, with std scaling,
when --normalize-returns 1).

Baseline settings deliberately mirror the Project 1 DQN where they overlap
(Adam, lr 1e-4, gamma 0.99, same network trunk, same 2M-step cap and stop rule).

    python reinforce.py --name rf_base
    python reinforce.py --name rf_tuned --lr 5e-4 --entropy-coef 0.01 --reset-on-point 1
Re-running the same command after a Colab disconnect resumes from the checkpoint.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from common import (CSVLogger, EpisodeLog, add_env_args, load_ckpt, make_vec_env,
                    obs_to_tensor, pick_device, run_dir, save_ckpt, set_seed,
                    write_summary)
from models import PolicyNet


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="reinforce")
    p.add_argument("--out", default="runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-steps", type=int, default=2_000_000, help="agent steps (P1 cap)")
    p.add_argument("--stop-reward", type=float, default=19.5, help="stop when 100-game mean > this")
    p.add_argument("--episodes-per-update", type=int, default=8,
                   help="batch size in episodes (= number of parallel envs)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.0, help="0 = no clipping")
    p.add_argument("--normalize-returns", type=int, default=1)
    p.add_argument("--reset-on-point", type=int, default=0,
                   help="1 = restart the return sum after each point (Pong-specific)")
    p.add_argument("--chunk", type=int, default=512, help="backward chunk size (memory)")
    p.add_argument("--ckpt-minutes", type=float, default=10.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--sync", action="store_true")
    add_env_args(p)
    return p.parse_args(argv)


def discounted_returns(rewards, gamma, reset_on_point):
    G, out = 0.0, np.zeros(len(rewards), dtype=np.float32)
    for t in reversed(range(len(rewards))):
        if reset_on_point and rewards[t] != 0:
            G = 0.0
        G = rewards[t] + gamma * G
        out[t] = G
    return out


def collect_batch(envs, policy, device, n):
    """Run n envs until each has finished exactly one episode under the current
    policy. Steps an env takes after its episode ended are discarded."""
    obs, _ = envs.reset()
    alive = np.ones(n, dtype=bool)
    O, A, R = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]
    scores = np.zeros(n)
    while alive.any():
        with torch.no_grad():
            a = policy.dist(obs_to_tensor(obs, device)).sample().cpu().numpy()
        nobs, r, term, trunc, _ = envs.step(a)
        for i in np.flatnonzero(alive):
            O[i].append(obs[i])
            A[i].append(a[i])
            R[i].append(r[i])
            if term[i] or trunc[i]:
                alive[i] = False
                scores[i] = sum(R[i])
        obs = nobs
    return O, A, R, scores


def main(argv=None):
    args = parse(argv)
    set_seed(args.seed)
    device = pick_device(args.device)
    out = run_dir(args.out, args.name)
    ck_path = os.path.join(out, "checkpoint.pt")
    resume = (not args.no_resume) and os.path.exists(ck_path)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=2)

    n = args.episodes_per_update
    envs = make_vec_env(args, n, args.seed, args.sync)
    envs.reset(seed=args.seed)
    policy = PolicyNet(envs.single_action_space.n, args.frame_stack).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)

    steps = update = 0
    if resume:
        ck = load_ckpt(ck_path, policy, opt, device)
        steps, update = ck["steps"], ck["update"]
        print(f"resumed from step {steps:,}")
    log = EpisodeLog(out, resume=resume)
    up_log = CSVLogger(os.path.join(out, "updates.csv") if not resume else
                       os.path.join(out, f"updates_from_{steps}.csv"),
                       ["update", "steps", "loss", "entropy", "grad_norm",
                        "mean_return", "batch_score", "time_s"])
    print(f"device={device}  run_dir={out}")
    last_ck = log.elapsed()

    while steps < args.max_steps and not (len(log.recent) == 100 and log.mean100 > args.stop_reward):
        O, A, R, scores = collect_batch(envs, policy, device, n)
        for r_ep in R:
            steps += len(r_ep)
            log.log(steps, float(sum(r_ep)), len(r_ep), args.frame_skip)

        G = np.concatenate([discounted_returns(r, args.gamma, args.reset_on_point) for r in R])
        mean_ret = float(G.mean())
        if args.normalize_returns:
            G = (G - G.mean()) / (G.std() + 1e-8)
        obs_all = np.concatenate([np.stack(o) for o in O])
        act_all = np.concatenate([np.array(a) for a in A])
        T = len(G)

        opt.zero_grad()
        tot_loss = tot_ent = 0.0
        for s in range(0, T, args.chunk):
            sl = slice(s, s + args.chunk)
            d = policy.dist(obs_to_tensor(obs_all[sl], device))
            logp = d.log_prob(torch.as_tensor(act_all[sl], device=device))
            ent = d.entropy()
            adv = torch.as_tensor(G[sl], device=device)
            loss = (-(logp * adv).sum() - args.entropy_coef * ent.sum()) / T
            loss.backward()
            tot_loss += loss.item()
            tot_ent += ent.sum().item()
        if args.max_grad_norm > 0:
            gn = nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm).item()
        else:
            gn = float(torch.norm(torch.stack([p.grad.norm() for p in policy.parameters()])))
        opt.step()
        update += 1
        del obs_all

        up_log.log(update=update, steps=steps, loss=round(tot_loss, 5),
                   entropy=round(tot_ent / T, 4), grad_norm=round(gn, 4),
                   mean_return=round(mean_ret, 4), batch_score=float(scores.mean()),
                   time_s=round(log.elapsed(), 1))
        print(f"upd {update:5d} | steps {steps:>9,} | batch {scores.mean():6.2f} "
              f"| mean100 {log.mean100:6.2f} | ent {tot_ent / T:.3f} "
              f"| {steps / log.elapsed():5.0f} st/s | {log.elapsed() / 60:6.1f} min", flush=True)

        if log.elapsed() - last_ck > args.ckpt_minutes * 60:
            save_ckpt(ck_path, policy, opt, {"steps": steps, "update": update})
            write_summary(out, "REINFORCE", args, log, steps, update, device, False)
            last_ck = log.elapsed()

    save_ckpt(ck_path, policy, opt, {"steps": steps, "update": update})
    torch.save(policy.state_dict(), os.path.join(out, "model.pt"))
    s = write_summary(out, "REINFORCE", args, log, steps, update, device, True)
    print(json.dumps(s, indent=2))
    envs.close()
    log.close()
    up_log.close()


if __name__ == "__main__":
    main()