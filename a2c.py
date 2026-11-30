"""Advantage Actor-Critic (A2C: synchronous version of A3C, Mnih et al. 2016).

N parallel envs each take n_steps with the current policy; the critic V(s)
bootstraps the n-step return and the advantage weights the policy gradient:

    A_t = sum_{k<n} g^k r_{t+k} + g^n V(s_{t+n}) - V(s_t)
    L   = -log pi(a_t|s_t) A_t  +  c_v (R_t - V(s_t))^2  -  c_e H(pi(.|s_t))

Defaults are the standard published A2C Atari settings (OpenAI Baselines;
Stable-Baselines3 uses the same values except ent_coef 0): 16 envs, 5 steps,
RMSprop lr 7e-4 (linear decay), c_v 0.5, c_e 0.01, grad-clip 0.5. Same env, trunk, gamma, step cap and stop
rule as the Project 1 DQN.

    python a2c.py --name a2c_base
Re-running the same command after a Colab disconnect resumes from the checkpoint.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

from common import (CSVLogger, EpisodeLog, add_env_args, finished_episodes, load_ckpt,
                    make_vec_env, obs_to_tensor, pick_device, run_dir, save_ckpt,
                    set_seed, write_summary)
from models import ActorCritic


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="a2c")
    p.add_argument("--out", default="runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-steps", type=int, default=2_000_000, help="agent steps (P1 cap)")
    p.add_argument("--stop-reward", type=float, default=19.5)
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--n-steps", type=int, default=5)
    p.add_argument("--lr", type=float, default=7e-4)
    p.add_argument("--optimizer", choices=["rmsprop", "adam"], default="rmsprop")
    p.add_argument("--lr-decay", type=int, default=1, help="1 = linear decay to 0 at max-steps")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=1.0,
                   help="1.0 = plain n-step return (classic A2C); <1 = GAE")
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=200, help="updates between prints")
    p.add_argument("--ckpt-minutes", type=float, default=10.0)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--sync", action="store_true")
    add_env_args(p)
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    set_seed(args.seed)
    device = pick_device(args.device)
    out = run_dir(args.out, args.name)
    ck_path = os.path.join(out, "checkpoint.pt")
    resume = (not args.no_resume) and os.path.exists(ck_path)
    json.dump(vars(args), open(os.path.join(out, "config.json"), "w"), indent=2)

    N, S = args.n_envs, args.n_steps
    envs = make_vec_env(args, N, args.seed, args.sync)
    net = ActorCritic(envs.single_action_space.n, args.frame_stack).to(device)
    if args.optimizer == "rmsprop":
        opt = torch.optim.RMSprop(net.parameters(), lr=args.lr, alpha=0.99, eps=1e-5)
    else:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    n_updates = args.max_steps // (N * S)

    steps = update = 0
    if resume:
        ck = load_ckpt(ck_path, net, opt, device)
        steps, update = ck["steps"], ck["update"]
        print(f"resumed from step {steps:,}")
    start = update        # constant offset (resume); the loop variable must not leak in
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: max(1.0 - (u + start) / n_updates, 0.0) if args.lr_decay else 1.0)
    log = EpisodeLog(out, resume=resume)
    up_log = CSVLogger(os.path.join(out, "updates.csv") if not resume else
                       os.path.join(out, f"updates_from_{steps}.csv"),
                       ["update", "steps", "policy_loss", "value_loss", "entropy",
                        "grad_norm", "mean_value", "mean_target", "lr", "time_s"])
    print(f"device={device}  run_dir={out}")

    obs_buf = np.zeros((S, N) + envs.single_observation_space.shape, dtype=np.uint8)
    act_buf = np.zeros((S, N), dtype=np.int64)
    rew_buf = np.zeros((S, N), dtype=np.float32)
    done_buf = np.zeros((S, N), dtype=np.float32)

    obs, _ = envs.reset(seed=args.seed + update)
    last_ck = log.elapsed()

    while update < n_updates and not (len(log.recent) == 100 and log.mean100 > args.stop_reward):
        # ---- rollout ---------------------------------------------------- #
        for t in range(S):
            with torch.no_grad():
                a = net.dist(obs_to_tensor(obs, device)).sample().cpu().numpy()
            nobs, r, term, trunc, info = envs.step(a)
            obs_buf[t], act_buf[t], rew_buf[t] = obs, a, r
            done_buf[t] = np.logical_or(term, trunc)
            for _, score, length in finished_episodes(info):
                log.log(steps + (t + 1) * N, score, length, args.frame_skip)
            obs = nobs
        steps += N * S

        # ---- n-step returns / advantages -------------------------------- #
        dist, values = net(obs_to_tensor(obs_buf.reshape((S * N,) + obs_buf.shape[2:]), device))
        with torch.no_grad():
            _, last_v = net(obs_to_tensor(obs, device))
            v = values.detach().view(S, N).cpu().numpy()
            nv = last_v.cpu().numpy()
            adv = np.zeros((S, N), dtype=np.float32)
            gae = np.zeros(N, dtype=np.float32)
            for t in reversed(range(S)):
                nxt = nv if t == S - 1 else v[t + 1]
                nonterm = 1.0 - done_buf[t]
                delta = rew_buf[t] + args.gamma * nxt * nonterm - v[t]
                gae = delta + args.gamma * args.gae_lambda * nonterm * gae
                adv[t] = gae
            targets = adv + v
        adv_t = torch.as_tensor(adv.reshape(-1), device=device)
        tgt_t = torch.as_tensor(targets.reshape(-1), device=device)
        acts = torch.as_tensor(act_buf.reshape(-1), device=device)

        pg_loss = -(dist.log_prob(acts) * adv_t).mean()
        v_loss = (tgt_t - values).pow(2).mean()
        ent = dist.entropy().mean()
        loss = pg_loss + args.value_coef * v_loss - args.entropy_coef * ent

        opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm).item()
        opt.step()
        sched.step()
        update += 1

        if update % args.log_every == 0:
            up_log.log(update=update, steps=steps, policy_loss=round(pg_loss.item(), 5),
                       value_loss=round(v_loss.item(), 5), entropy=round(ent.item(), 4),
                       grad_norm=round(gn, 4), mean_value=round(float(v.mean()), 4),
                       mean_target=round(float(targets.mean()), 4),
                       lr=opt.param_groups[0]["lr"], time_s=round(log.elapsed(), 1))
            print(f"upd {update:7d} | steps {steps:>9,} | mean100 {log.mean100:6.2f} "
                  f"| ent {ent.item():.3f} | {steps / log.elapsed():5.0f} st/s "
                  f"| {log.elapsed() / 60:6.1f} min", flush=True)
        if log.elapsed() - last_ck > args.ckpt_minutes * 60:
            save_ckpt(ck_path, net, opt, {"steps": steps, "update": update})
            write_summary(out, "A2C", args, log, steps, update, device, False)
            last_ck = log.elapsed()

    save_ckpt(ck_path, net, opt, {"steps": steps, "update": update})
    torch.save(net.state_dict(), os.path.join(out, "model.pt"))
    s = write_summary(out, "A2C", args, log, steps, update, device, True)
    print(json.dumps(s, indent=2))
    envs.close()
    log.close()
    up_log.close()


if __name__ == "__main__":
    main()