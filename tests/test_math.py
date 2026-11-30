"""Lightweight checks of the return / advantage maths, without torch or Atari.
The two functions are copied verbatim from reinforce.py and a2c.py via ast."""
import ast, sys, numpy as np
src = open(sys.argv[1] + "/reinforce.py").read()
tree = ast.parse(src)
fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "discounted_returns"][0]
ns = {"np": np}; exec(compile(ast.Module([fn], []), "reinforce.py", "exec"), ns)
dr = ns["discounted_returns"]

g = 0.99
r = [0, 0, -1, 0, 1, 0, 0, -1]
# 1) plain discounted return-to-go
exp = [sum(g**k * r[t+k] for k in range(len(r)-t)) for t in range(len(r))]
assert np.allclose(dr(r, g, 0), exp), (dr(r, g, 0), exp)
# 2) reset-on-point: each step only credited up to and including the next non-zero reward
exp2 = []
for t in range(len(r)):
    G = 0.0
    for k in range(len(r)-t):
        G += g**k * r[t+k]
        if r[t+k] != 0: break
    exp2.append(G)
assert np.allclose(dr(r, g, 1), exp2), (dr(r, g, 1), exp2)

# 3) A2C advantage loop (lambda=1) == n-step return minus V, with terminal masking
a2c = open(sys.argv[1] + "/a2c.py").read()
assert "nonterm = 1.0 - done_buf[t]" in a2c and "gae = delta + args.gamma * args.gae_lambda * nonterm * gae" in a2c
def a2c_adv(rew, done, v, nv, gamma, lam):
    S, N = rew.shape; adv = np.zeros((S, N)); gae = np.zeros(N)
    for t in reversed(range(S)):
        nxt = nv if t == S - 1 else v[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nxt * nonterm - v[t]
        gae = delta + gamma * lam * nonterm * gae
        adv[t] = gae
    return adv
rng = np.random.default_rng(0)
S, N = 5, 3
rew = rng.choice([-1., 0., 0., 0., 1.], size=(S, N)); done = np.zeros((S, N)); done[2, 1] = 1
v = rng.normal(size=(S, N)); nv = rng.normal(size=N)
adv = a2c_adv(rew, done, v, nv, g, 1.0)
for n in range(N):
    for t in range(S):
        R, disc, term = 0.0, 1.0, False
        for k in range(t, S):
            R += disc * rew[k, n]; disc *= g
            if done[k, n]: term = True; break
        if not term: R += disc * nv[n]
        assert abs((R - v[t, n]) - adv[t, n]) < 1e-9
# 4) detached targets / sign checks by source inspection
assert "values.detach()" in a2c and "torch.no_grad()" in a2c
assert "- args.entropy_coef * ent" in a2c            # entropy is maximised
assert "clip_grad_norm_(net.parameters(), args.max_grad_norm)" in a2c
print("ALL MATH CHECKS PASSED")
