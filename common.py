"""Shared utilities: the Pong environment, device selection, seeding, logging.

The environment is the SAME as our Project 1 DQN: the Lapan (2018) Chapter 6
wrappers, ported to Gymnasium + ale-py:
    PongNoFrameskip-v4 -> MaxAndSkip(4, max of last 2 frames) -> FireReset
    -> ProcessFrame84 (grayscale, resize 84x110, crop to 84x84) -> stack 4 frames
6 actions, no reward clipping, no sticky actions.
One "agent step" = one action = 4 emulator frames (same unit as Project 1).
"""
import collections
import csv
import os
import random
import time

import ale_py
import cv2
import gymnasium as gym
import numpy as np
import torch

gym.register_envs(ale_py)


# --------------------------------------------------------------------------- #
# Wrappers (ported from Lapan 2018, Chapter 6, lib/wrappers.py)
# --------------------------------------------------------------------------- #
class MaxAndSkipEnv(gym.Wrapper):
    """Repeat each action `skip` times, sum rewards, return the pixel-wise max
    of the last two raw frames (removes Atari flicker)."""

    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        self._buf = collections.deque(maxlen=2)

    def step(self, action):
        total, term, trunc, info = 0.0, False, False, {}
        for _ in range(self._skip):
            obs, r, term, trunc, info = self.env.step(action)
            self._buf.append(obs)
            total += r
            if term or trunc:
                break
        return np.max(np.stack(self._buf), axis=0), total, term, trunc, info

    def reset(self, **kw):
        self._buf.clear()
        obs, info = self.env.reset(**kw)
        self._buf.append(obs)
        return obs, info


class NoopResetEnv(gym.Wrapper):
    """Up to `noop_max` random NOOPs after reset (used for evaluation, as in P1)."""

    def __init__(self, env, noop_max=30):
        super().__init__(env)
        self.noop_max = noop_max

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        for _ in range(self.np_random.integers(1, self.noop_max + 1)):
            obs, _, term, trunc, info = self.env.step(0)
            if term or trunc:
                obs, info = self.env.reset(**kw)
        return obs, info


class FireResetEnv(gym.Wrapper):
    """Press FIRE (1) then action 2 after reset, as in the book."""

    def reset(self, **kw):
        self.env.reset(**kw)
        obs, _, term, trunc, info = self.env.step(1)
        if term or trunc:
            self.env.reset(**kw)
        obs, _, term, trunc, info = self.env.step(2)
        if term or trunc:
            obs, info = self.env.reset(**kw)
        return obs, info


class ProcessFrame84(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(0, 255, (84, 84), dtype=np.uint8)

    def observation(self, frame):
        img = frame.astype(np.float32)
        img = img[:, :, 0] * 0.299 + img[:, :, 1] * 0.587 + img[:, :, 2] * 0.114
        img = cv2.resize(img, (84, 110), interpolation=cv2.INTER_AREA)
        return img[18:102, :].astype(np.uint8)


class EpisodeScore(gym.Wrapper):
    """Puts the raw game score and episode length (agent steps) into info
    when an episode ends."""

    def reset(self, **kw):
        self._r, self._l = 0.0, 0
        return self.env.reset(**kw)

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self._r += r
        self._l += 1
        if term or trunc:
            info = dict(info, ep_score=self._r, ep_len=self._l)
        return obs, r, term, trunc, info


def add_env_args(p):
    g = p.add_argument_group("environment (identical to Project 1 DQN)")
    g.add_argument("--env-id", default="PongNoFrameskip-v4")
    g.add_argument("--frame-skip", type=int, default=4)
    g.add_argument("--frame-stack", type=int, default=4)
    g.add_argument("--noop-max", type=int, default=0,
                   help="random no-op starts; 0 for training (as P1), 30 for evaluation")
    return p


def make_env(args, seed=0, idx=0):
    """Returns a thunk (needed for vector envs). Observation: uint8 (4, 84, 84)."""

    def thunk():
        env = gym.make(args.env_id)
        env = MaxAndSkipEnv(env, args.frame_skip)
        if args.noop_max > 0:
            # Evaluation only. No-ops are inserted as whole agent steps (4 frames each),
            # outside the frame-skip wrapper, so the 4-frame timing the agents were
            # trained on is preserved (report Section 7.1). The first version of this
            # script applied single-frame no-ops inside the skip wrapper; an odd count
            # shifted the frame phase and collapsed evaluation scores.
            env = NoopResetEnv(env, args.noop_max)
        env = FireResetEnv(env)
        env = ProcessFrame84(env)
        env = EpisodeScore(env)
        env = gym.wrappers.FrameStackObservation(env, args.frame_stack)
        env.action_space.seed(seed + idx)
        return env

    return thunk


def make_vec_env(args, n, seed, sync=False):
    fns = [make_env(args, seed, i) for i in range(n)]
    Vec = gym.vector.SyncVectorEnv if (sync or n == 1) else gym.vector.AsyncVectorEnv
    return Vec(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def finished_episodes(info):
    """Yield (env_index, score, length) for every env that ended this step."""
    fi = info.get("final_info", {})
    if not isinstance(fi, dict) or "ep_score" not in fi:
        return
    for i in np.flatnonzero(fi["_ep_score"]):
        yield int(i), float(fi["ep_score"][i]), int(fi["ep_len"][i])


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def hardware_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    return device.type


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def obs_to_tensor(obs, device):
    """uint8 (N,4,84,84) -> float tensor in [0,1] (division inside, as in P1)."""
    return torch.as_tensor(np.asarray(obs), device=device).float().div_(255.0)


class EpisodeLog:
    """episodes.csv with the same quantities Project 1 logged to TensorBoard:
    agent steps, reward, 100-game mean reward, wall-clock time. Also records
    the first step/time at which the 100-game mean crosses each threshold."""

    FIELDS = ["episode", "steps", "frames", "reward", "length", "reward_100",
              "time_s", "steps_per_s"]

    def __init__(self, out_dir, thresholds=(-10, 0, 18, 19, 19.5, 20), resume=False):
        path = os.path.join(out_dir, "episodes.csv")
        self.recent = collections.deque(maxlen=100)
        self.t0 = time.time()
        self.n = 0
        self.thr = {t: None for t in thresholds}
        old = []
        if resume and os.path.exists(path):
            with open(path) as f:
                old = list(csv.DictReader(f))
        self.f = open(path, "a" if old else "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
        if not old:
            self.w.writeheader()
        for row in old:                      # restore state after a disconnect
            self.n = int(row["episode"])
            self.recent.append(float(row["reward"]))
            if len(self.recent) == 100:
                m = float(np.mean(self.recent))
                for t, v in self.thr.items():
                    if v is None and m >= t:
                        self.thr[t] = {"steps": int(row["steps"]),
                                       "minutes": round(float(row["time_s"]) / 60, 1),
                                       "episode": self.n}
        if old:
            self.t0 = time.time() - float(old[-1]["time_s"])

    def log(self, steps, reward, length, frame_skip=4):
        self.n += 1
        self.recent.append(reward)
        m = float(np.mean(self.recent))
        el = time.time() - self.t0
        self.w.writerow(dict(episode=self.n, steps=steps, frames=steps * frame_skip,
                             reward=reward, length=length, reward_100=round(m, 3),
                             time_s=round(el, 1), steps_per_s=round(steps / max(el, 1e-6), 1)))
        self.f.flush()
        if len(self.recent) == 100:
            for t, v in self.thr.items():
                if v is None and m >= t:
                    self.thr[t] = {"steps": steps, "minutes": round(el / 60, 1),
                                   "episode": self.n}
        return m

    @property
    def mean100(self):
        return float(np.mean(self.recent)) if self.recent else float("nan")

    def elapsed(self):
        return time.time() - self.t0

    def close(self):
        self.f.close()


class CSVLogger:
    def __init__(self, path, fields):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields)
        self.w.writeheader()

    def log(self, **row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


def run_dir(base, name):
    d = os.path.join(base, name)
    os.makedirs(d, exist_ok=True)
    return d


def save_ckpt(path, net, opt, state):
    tmp = path + ".tmp"
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), **state}, tmp)
    os.replace(tmp, path)                     # atomic: a disconnect can't corrupt it


def load_ckpt(path, net, opt, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    net.load_state_dict(ck["net"])
    opt.load_state_dict(ck["opt"])
    return ck


def write_summary(out_dir, algo, args, log, steps, updates, device, finished):
    import json
    s = {"algorithm": algo, "hardware": hardware_name(device),
         "agent_steps": steps, "frames": steps * args.frame_skip,
         "updates": updates, "episodes": log.n,
         "minutes": round(log.elapsed() / 60, 1),
         "steps_per_s": round(steps / max(log.elapsed(), 1e-6), 1),
         "final_reward_100": round(log.mean100, 2),
         "first_reached": {str(k): v for k, v in log.thr.items()},
         "finished": finished}
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    return s