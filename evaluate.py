"""Evaluate a trained agent with the Project 1 protocol and measure value bias.

Protocol (same as Project 1): 20 games, up to 30 random no-op actions at the
start of each game, actions chosen by
    --mode sample      sample from the policy pi(a|s)      (natural for PG)
    --mode eps-greedy  argmax with 5% random actions       (what P1 used for DQN)

Bias / over-estimation: for every visited state we compare the network's own
estimate of its value with the discounted return actually obtained afterwards:
    A2C : V(s_t)              vs  G_t
    DQN : max_a Q(s_t, a)     vs  G_t
    bias = mean_t [ estimate - G_t ]   (> 0 = over-estimation)
REINFORCE has no value estimate (its Monte-Carlo target is unbiased).

    python evaluate.py --algo a2c --model runs/a2c_base/model.pt
    python evaluate.py --algo reinforce --model runs/rf_base/model.pt
    python evaluate.py --algo dqn --model ../project1/best.dat \
        --dqn-code ../project1 --dqn-class lib.models:DQN --mode eps-greedy
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np
import torch

from common import add_env_args, make_env, obs_to_tensor, pick_device
from models import ActorCritic, PolicyNet


def discounted(rewards, gamma):
    G, out = 0.0, np.zeros(len(rewards))
    for t in reversed(range(len(rewards))):
        G = rewards[t] + gamma * G
        out[t] = G
    return out


def load_dqn(args, n_actions, device):
    sys.path.insert(0, os.path.abspath(args.dqn_code))
    mod, cls = args.dqn_class.split(":")
    Net = getattr(importlib.import_module(mod), cls)
    net = Net((args.frame_stack, 84, 84), n_actions).to(device)
    sd = torch.load(args.model, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "net" in sd:
        sd = sd["net"]
    net.load_state_dict(sd)
    return net


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["reinforce", "a2c", "dqn"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--mode", choices=["sample", "eps-greedy"], default="sample")
    p.add_argument("--epsilon", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="auto")
    p.add_argument("--dqn-code", default=".", help="folder containing your P1 lib/")
    p.add_argument("--dqn-class", default="lib.models:DQN")
    p.add_argument("--dqn-uint8", action="store_true",
                   help="pass raw uint8 frames to the DQN (if it divides by 255 inside)")
    p.add_argument("--out", default="", help="json file for the results")
    add_env_args(p)
    args = p.parse_args()
    args.noop_max = 30                                   # evaluation protocol

    device = pick_device(args.device)
    rng = np.random.default_rng(args.seed)
    env = make_env(args, args.seed)()
    nA = env.action_space.n
    if args.algo == "dqn":
        net = load_dqn(args, nA, device)
    else:
        net = (ActorCritic if args.algo == "a2c" else PolicyNet)(nA, args.frame_stack).to(device)
        sd = torch.load(args.model, map_location=device, weights_only=False)
        net.load_state_dict(sd["net"] if "net" in sd else sd)
    net.eval()

    scores, est_all, ret_all = [], [], []
    for g in range(args.games):
        obs, _ = env.reset(seed=args.seed + g)
        done, R, E = False, [], []
        while not done:
            with torch.no_grad():
                if args.algo == "dqn":
                    x = torch.as_tensor(np.asarray(obs)[None], device=device)
                    q = net(x if args.dqn_uint8 else x.float() / 255.0)[0]
                    E.append(q.max().item())
                    logits = q
                else:
                    x = obs_to_tensor(obs[None], device)
                    if args.algo == "a2c":
                        d, v = net(x)
                        E.append(v.item())
                    else:
                        d = net.dist(x)
                    logits = d.logits[0]
            if args.mode == "eps-greedy" or args.algo == "dqn":
                a = rng.integers(nA) if rng.random() < args.epsilon else int(logits.argmax())
            else:
                a = int(torch.distributions.Categorical(logits=logits).sample())
            obs, r, term, trunc, _ = env.step(a)
            R.append(r)
            done = term or trunc
        scores.append(sum(R))
        if E:
            est_all.append(np.array(E))
            ret_all.append(discounted(R, args.gamma))
        print(f"game {g + 1:2d}: {sum(R):+.0f}", flush=True)

    mode = "eps-greedy" if args.algo == "dqn" else args.mode
    res = {"algo": args.algo, "model": args.model, "mode": mode, "games": args.games,
           "mean": round(float(np.mean(scores)), 2), "std": round(float(np.std(scores)), 2),
           "min": float(np.min(scores)), "max": float(np.max(scores))}
    if est_all:
        e, g = np.concatenate(est_all), np.concatenate(ret_all)
        res.update(mean_estimate=round(float(e.mean()), 4),
                   mean_actual_return=round(float(g.mean()), 4),
                   bias=round(float((e - g).mean()), 4),
                   abs_error=round(float(np.abs(e - g).mean()), 4))
    print(json.dumps(res, indent=2))
    out = args.out or os.path.join(os.path.dirname(args.model) or ".",
                                   f"eval_{args.algo}_{args.mode}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()