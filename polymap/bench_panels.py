"""
Scaling on the panel-sizing family (panels.py): n = 4 N^2 variables, ~5.5 n sparse linear constraints.
Evaluations ((f, grad f) = 1 call for SparseSQP; f and grad counted separately for SLSQP) to reach a feasible point
within 1e-6 (relative) of the best value found, total time, and peak Python/numpy memory (tracemalloc).
"""
import sys, time, tracemalloc, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from panels import panel_problem
from sparse_sqp import SparseSQP

NS = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [5, 10, 20, 35, 50]
SLSQP_MAX_N = int(sys.argv[2]) if len(sys.argv) > 2 else 400


def run_sparse(A, b, f, x0):
    s = SparseSQP(f, A, b)
    s.solve(x0)                                            # JIT warm-up of f, not timed
    t = time.time(); r = s.solve(x0); el = time.time() - t    # timed run, no instrumentation
    log = []
    vg = s.vg
    def vg_rec(x):
        fx, gx = vg(x); log.append((float(fx), float(np.max(A @ np.asarray(x) - b)))); return fx, gx
    s.vg = vg_rec
    tracemalloc.start()
    s.solve(x0)                                            # same run again, for the evaluation log and the peak memory
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return log, el, peak, r


def run_slsqp(A, b, f, x0):
    Ad = A.toarray(); fj, gj = jax.jit(f), jax.jit(jax.grad(f)); fj(x0); gj(x0)
    log = []
    def fun(x):
        fx = float(fj(jnp.asarray(x))); log.append((fx, float(np.max(Ad @ x - b)))); return fx
    def jac(x):
        log.append(None); return np.asarray(gj(jnp.asarray(x)))
    t = time.time()
    minimize(fun, x0, jac=jac, method="SLSQP", constraints=[dict(type="ineq", fun=lambda x: b - Ad @ x, jac=lambda x: -Ad)],
             options=dict(ftol=1e-14, maxiter=2000))
    el = time.time() - t
    return log, el, Ad.nbytes                              # dense Jacobian alone (SLSQP's workspace is larger)


def hits(log, fb):
    return next((i + 1 for i, e in enumerate(log) if e is not None and e[1] <= 1e-9 and (e[0] - fb) / (1 + abs(fb)) <= 1e-6), np.inf)


if __name__ == "__main__":
    print(f"{'n':>6s} {'m':>6s} {'nnz':>7s} | {'SLSQP calls':>11s} {'time':>8s} {'mem MB':>7s} | {'SparseSQP evals':>15s} {'time':>7s} {'mem MB':>7s} {'dual its':>8s} {'viol':>8s}")
    for N in NS:
        A, b, f, x0 = panel_problem(N); n = len(x0)
        ls, ts, ms, r = run_sparse(A, b, f, x0)
        res_slsqp = run_slsqp(A, b, f, x0) if n <= SLSQP_MAX_N else None
        vals = [e[0] for e in ls if e[1] <= 1e-9] + ([e[0] for e in res_slsqp[0] if e is not None and e[1] <= 1e-9] if res_slsqp else [])
        fb = min(vals)
        cs = f"{hits(res_slsqp[0], fb):11.0f} {res_slsqp[1]:8.2f} {res_slsqp[2] / 1e6:7.1f}" if res_slsqp else f"{'-':>11s} {'-':>8s} {'-':>7s}"
        print(f"{n:6d} {A.shape[0]:6d} {A.nnz:7d} | {cs} | {hits(ls, fb):15.0f} {ts:7.2f} {ms / 1e6:7.1f} {r['ndual']:8d} {r['maxviol']:8.1e}", flush=True)
