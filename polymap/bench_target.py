"""
Evaluations to reach a target: index of the first evaluated FEASIBLE point with
(f - f*) / (1 + |f*|) <= 1e-6.  Every call to f (or to (f, grad f) together) counts as one.
SLSQP: f and grad f are separate calls; both are counted (column 'calls'), and f-calls only ('f').
"""
import sys, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from polymap import normalize_rows
from problems import hock_schittkowski, random_problems
from bench import hit_and_run
from lazylift import PreLift, LazyLift
from lift_sqp import LiftSQP
NSTART = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
TARGET = 1e-6
rng = np.random.default_rng(1)
probs = [p for p in hock_schittkowski() + random_problems(np.random.default_rng(7)) if p["fstar"] is not None]


class Recorder:
    def __init__(self, P, A, b):
        self.fj = jax.jit(P["f"]); self.gj = jax.jit(jax.grad(P["f"])); self.A, self.b = A, b
        self.reset()
    def reset(self):
        self.calls, self.fcalls, self.hit_calls, self.hit_f = 0, 0, None, None
    def check(self, x, fx, fstar):
        if self.hit_calls is None and np.max(self.A @ x - self.b) <= 1e-8 and (fx - fstar) / (1 + abs(fstar)) <= TARGET:
            self.hit_calls, self.hit_f = self.calls, self.fcalls


print(f"{NSTART} starts, medians of evaluations until a feasible point within {TARGET:g} of f*  (inf = never)")
print(f"{'problem':10s} {'SLSQP calls':>12s} {'SLSQP f':>8s} {'LazyLift':>9s} {'PreLift':>8s} {'LiftSQP':>8s}")
for P in probs:
    A, b = normalize_rows(P["A"], P["b"]); fs = P["fstar"]
    R = Recorder(P, A, b)
    res = {"s_calls": [], "s_f": [], "lazy": [], "pre": [], "sqp": []}
    for x0 in hit_and_run(A, b, NSTART, rng):
        R.reset()
        def fun(x):
            R.calls += 1; R.fcalls += 1; fx = float(R.fj(jnp.asarray(x))); R.check(x, fx, fs); return fx
        def jac(x):
            R.calls += 1; return np.asarray(R.gj(jnp.asarray(x)))
        minimize(fun, x0, jac=jac, constraints=[dict(type="ineq", fun=lambda x: b - A @ x, jac=lambda x: -A)],
                 method="SLSQP", options=dict(ftol=1e-14, maxiter=3000))
        res["s_calls"].append(np.inf if R.hit_calls is None else R.hit_calls)
        res["s_f"].append(np.inf if R.hit_f is None else R.hit_f)
        for key, cls in [("lazy", LazyLift), ("pre", PreLift), ("sqp", LiftSQP)]:
            solver = cls(P["f"], A, b); R.reset()
            vg = solver.vg
            def vg_rec(x, vg=vg):
                R.calls += 1; fx, gx = vg(x); R.check(np.asarray(x), float(fx), fs); return fx, gx
            solver.vg = vg_rec
            solver.solve(x0)
            res[key].append(np.inf if R.hit_calls is None else R.hit_calls)
    med = {k: np.median(v) for k, v in res.items()}
    print(f"{P['name']:10s} {med['s_calls']:12.0f} {med['s_f']:8.0f} {med['lazy']:9.0f} {med['pre']:8.0f} {med['sqp']:8.0f}", flush=True)
