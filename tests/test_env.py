"""Smoke test of the Pong wrappers (no torch needed: torch is stubbed)."""
import sys, types, argparse, numpy as np
sys.modules.setdefault("torch", types.ModuleType("torch"))
sys.path.insert(0, sys.argv[1])
import common
args = argparse.Namespace(env_id="PongNoFrameskip-v4", frame_skip=4, frame_stack=4, noop_max=0)
env = common.make_env(args, 0)()
obs, _ = env.reset(seed=0)
assert np.asarray(obs).shape == (4, 84, 84) and np.asarray(obs).dtype == np.uint8
assert env.action_space.n == 6
steps, score, done = 0, 0.0, False
rng = np.random.default_rng(0)
while not done:
    obs, r, term, trunc, info = env.step(int(rng.integers(6)))
    steps += 1; score += r; done = term or trunc
assert info["ep_score"] == score and info["ep_len"] == steps
print(f"train env OK: one random game, score {score:+.0f}, {steps} agent steps")
# evaluation env: no-ops are whole agent steps -> raw frame count is a multiple of 4
args.noop_max = 30
eenv = common.make_env(args, 0)()
for s in range(5):
    eenv.reset(seed=s)
    fn = eenv.unwrapped.ale.getEpisodeFrameNumber()
    assert fn % 4 == 0, fn
print("eval env OK: frame number after no-op reset is always a multiple of 4")
# vector env with SAME_STEP autoreset (used by both trainers)
args.noop_max = 0
venv = common.make_vec_env(args, 2, 0, sync=True)
o, _ = venv.reset(seed=0)
assert o.shape == (2, 4, 84, 84)
venv.close()
print("vector env OK")
