"""Ported from the frozen MVP (SONAPSE-SUPERMIX-PROMETHEAN v0.2, file src/promethean/oneiric.py); adapted for PROMETHEAN-full.
ONEIRICCORE: internal latent simulation for lightweight environments.

GridWorld: deterministic or slippery NxN grid with walls, a goal and per-step cost. Agents:
  QAgent        : model-free tabular Q-learning (no imagination)
  DynaAgent     : Q-learning + learned transition/reward model + n imagined (replayed) updates per
                  real step (Sutton 1990); model can be deliberately corrupted to test robustness.
  discrepancy() : prediction-vs-observation mismatch rate of the learned model.
Imagination here is planning over a learned model; it is not a claim about experience/consciousness.
"""
from __future__ import annotations
import numpy as np

MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])


class GridWorld:
    def __init__(self, n=8, wall_frac=0.2, slip=0.0, rng=None):
        rng = rng or np.random.default_rng(0)
        self.n, self.slip, self.rng = n, slip, rng
        while True:
            self.walls = rng.random((n, n)) < wall_frac
            self.goal = (n - 1, n - 1); self.walls[self.goal] = False; self.walls[0, 0] = False
            if self._reachable((0, 0)):
                break
        self.free = [(i, j) for i in range(n) for j in range(n) if not self.walls[i, j] and (i, j) != self.goal]

    def _reachable(self, s):
        seen, st = {s}, [s]
        while st:
            c = st.pop()
            for m in MOVES:
                q = (c[0] + m[0], c[1] + m[1])
                if 0 <= q[0] < self.n and 0 <= q[1] < self.n and not self.walls[q] and q not in seen:
                    seen.add(q); st.append(q)
        return self.goal in seen

    def idx(self, s):
        return s[0] * self.n + s[1]

    def step(self, s, a):
        if self.slip and self.rng.random() < self.slip:
            a = self.rng.integers(4)
        q = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
        if not (0 <= q[0] < self.n and 0 <= q[1] < self.n) or self.walls[q]:
            q = s
        done = q == self.goal
        return q, (1.0 if done else -0.01), done


class QAgent:
    def __init__(self, n_states, rng, alpha=0.5, gamma=0.95, eps=0.1):
        self.Q = np.zeros((n_states, 4)); self.rng = rng
        self.alpha, self.gamma, self.eps = alpha, gamma, eps

    def act(self, si, greedy=False):
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(4))
        q = self.Q[si]; return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def update(self, si, a, r, sj, done):
        tgt = r + (0 if done else self.gamma * self.Q[sj].max())
        self.Q[si, a] += self.alpha * (tgt - self.Q[si, a])

    def observe(self, si, a, r, sj, done):
        self.update(si, a, r, sj, done)


class DynaAgent(QAgent):
    def __init__(self, n_states, rng, n_imagine=10, corrupt=0.0, **kw):
        super().__init__(n_states, rng, **kw)
        self.model = {}; self.n_imagine, self.corrupt, self.n_states = n_imagine, corrupt, n_states
        self.imagined_updates = 0

    def observe(self, si, a, r, sj, done):
        self.update(si, a, r, sj, done)
        if self.rng.random() < self.corrupt:   # deliberately wrong model entry
            sj, r, done = int(self.rng.integers(self.n_states)), r, False
        self.model[(si, a)] = (r, sj, done)
        keys = list(self.model)
        for _ in range(self.n_imagine):
            k = keys[self.rng.integers(len(keys))]
            self.update(k[0], k[1], *self.model[k]); self.imagined_updates += 1

    def discrepancy(self, env):
        bad = 0
        for (si, a), (r, sj, d) in self.model.items():
            s = (si // env.n, si % env.n); q, _, _ = GridWorld.step(env, s, a)
            bad += env.idx(q) != sj
        return bad / max(1, len(self.model))


def run_agent(env, agent, env_steps, max_ep_len=100):
    s, t, real = (0, 0), 0, 0
    while real < env_steps:
        a = agent.act(env.idx(s)); q, r, d = env.step(s, a)
        agent.observe(env.idx(s), a, r, env.idx(q), d); real += 1; t += 1
        s = (0, 0) if d or t >= max_ep_len else q
        if d or t >= max_ep_len:
            t = 0
    return agent


def evaluate(env, agent, max_len=100):
    """Greedy rollouts from every free start cell: success rate and mean steps."""
    succ, lens = 0, []
    for s0 in env.free:
        s = s0
        for t in range(max_len):
            s, _, d = env.step(s, agent.act(env.idx(s), greedy=True))
            if d:
                succ += 1; lens.append(t + 1); break
    return succ / len(env.free), (float(np.mean(lens)) if lens else float(max_len))
