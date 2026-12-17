"""
Scaling with the dimension: random polytopes with n variables and m = 3n inequalities (+ box),
LP and convex QP (random SPD Hessian, condition ~100, minimiser outside P).
Evaluations to reach a feasible point within 1e-6 (relative) of the best value found, and wall time.
"""
import sys, time, numpy as np, jax, jax.numpy as jnp, nlopt
from scipy.optimize import minimize, linprog
from polymap import normalize_rows
from problems import random_polytope
from bench import hit_and_run
from bench_mma import mma_original
from lazylift import LazyLift
from lift_sqp import LiftSQP
from sparse_sqp import SparseSQP
TARGET = 1e-6
NS = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [10, 25, 50, 100]
NSTART = int(sys.argv[2]) if len(sys.argv) > 2 else 3
rng = np.random.default_rng(11)
METHODS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["SLSQP", "MMA", "Lazy", "LiftSQP", "Sparse"]


def make(n, kind):
    A, b = random_polytope(n, 3 * n, rng)
    if kind == "LP":
        c = jnp.asarray(rng.normal(size=n)); f = lambda x: c @ x
    else:
        Q, _ = np.linalg.qr(rng.normal(size=(n, n))); H = Q @ np.diag(np.logspace(0, 2, n)) @ Q.T
        xt = 2.0 * rng.normal(size=n)
        Hj, xtj = jnp.asarray(H), jnp.asarray(xt); f = lambda x: 0.5 * (x - xtj) @ Hj @ (x - xtj)
    return normalize_rows(A, b) + (f,)


def run(method, f, A, b, x0):
    vg = jax.jit(jax.value_and_grad(f)); log = []
    def rec(x, fx):
        log.append((float(fx), np.max(A @ x - b)))
    t0 = time.time()
    if method == "SLSQP":
        fj, gj = jax.jit(f), jax.jit(jax.grad(f))
        def fun(x):
            fx = float(fj(jnp.asarray(x))); rec(x, fx); return fx
        def jac(x):
            log.append(None); return np.asarray(gj(jnp.asarray(x)))
        minimize(fun, x0, jac=jac, constraints=[dict(type="ineq", fun=lambda x: b - A @ x, jac=lambda x: -A)],
                 method="SLSQP", options=dict(ftol=1e-14, maxiter=5000))
    elif method == "MMA":
        mma_original(vg, A, b, x0, rec, maxeval=5000)
    else:
        s = {"Lazy": lambda: LazyLift(f, A, b, inner="lbfgsb"), "LiftSQP": lambda: LiftSQP(f, A, b, sub_rtol=0.1),
             "Sparse": lambda: SparseSQP(f, A, b)}[method]()
        def vg_rec(x, vg=s.vg):
            fx, gx = vg(x); rec(np.asarray(x), fx); return fx, gx
        s.vg = vg_rec; s.solve(x0)
    return log, time.time() - t0


if __name__ == "__main__":
    print(f"{NSTART} starts per case; evaluations to reach 1e-6 of the best value [time in s]; SLSQP counts f + grad calls")
    print(f"{'case':10s} {'SLSQP':>16s} {'MMA (orig.)':>16s} {'LazyLift+LBFGSB':>18s} {'LiftSQP':>16s} {'SparseSQP':>16s}")
    for n in NS:
        for kind in ["LP", "QP"]:
            A, b, f = make(n, kind)
            logs = {m: [] for m in METHODS}
            for x0 in hit_and_run(A, b, NSTART, rng):
                for m in logs:
                    logs[m].append(run(m, f, A, b, x0))
            vals = [fx for m in logs for log, _ in logs[m] for e in log if e is not None for fx, v in [e] if v <= 1e-8]
            fb = min(vals)
            cells = []
            for m in ["SLSQP", "MMA", "Lazy", "LiftSQP", "Sparse"]:
                if m not in logs: cells.append("-"); continue
                hits, times = [], []
                for log, tt in logs[m]:
                    h = next((i + 1 for i, e in enumerate(log) if e is not None and e[1] <= 1e-8
                              and (e[0] - fb) / (1 + abs(fb)) <= TARGET), np.inf)
                    hits.append(h); times.append(tt)
                cells.append(f"{np.median(hits):6.0f} [{np.median(times):6.1f}]")
            print(f"{kind}-n{n:<7d} {cells[0]:>16s} {cells[1]:>16s} {cells[2]:>18s} {cells[3]:>16s} {cells[4]:>16s}", flush=True)
