"""
Benchmark: solve each problem with L-BFGS-B in the box variables t of each map, from the same
feasible starting points, and classify the end point in the ORIGINAL problem:
  - gap to the best known value,
  - whether it is a KKT point of the original problem (first order, NNLS on the active set).
Reference: SLSQP on the original constrained problem.
"""
import sys, time
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize, nnls
from polymap import SmoothRadial, GaugeRadial, Triangular, normalize_rows, analytic_center
from problems import hock_schittkowski, random_problems

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(1)
NSTART = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 20
ALPHAS = [0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]


def hit_and_run(A, b, k, rng, burn=200, thin=20):
    x = analytic_center(A, b); out = []
    for it in range(burn + k * thin):
        d = rng.normal(size=len(x)); d /= np.linalg.norm(d)
        Ad, s = A @ d, b - A @ x
        tmax = np.min(np.where(Ad > 1e-14, s / np.where(Ad > 1e-14, Ad, 1), np.inf))
        tmin = np.max(np.where(Ad < -1e-14, s / np.where(Ad < -1e-14, Ad, 1), -np.inf))
        x = x + rng.uniform(tmin, tmax) * d
        if it >= burn and (it - burn) % thin == 0:
            out.append(x.copy())
    return out


def kkt_residual(gradf, A, b, x, scale):
    s = b - A @ x
    act = s <= 1e-6 * scale
    g = np.asarray(gradf(jnp.asarray(x)))
    if act.sum() == 0:
        r = np.linalg.norm(g)
    else:
        _, r = nnls(A[act].T, -g)
    return r / (1 + np.linalg.norm(g))


def run_problem(P, starts):
    A, b = normalize_rows(P["A"], P["b"])
    f = jax.jit(P["f"]); gradf = jax.jit(jax.grad(P["f"]))
    scale = 1 + np.max(np.abs(b))
    results = {}
    # reference: SLSQP on the original problem
    res = []
    for x0 in starts:
        r = minimize(lambda x: float(f(jnp.asarray(x))), x0, jac=lambda x: np.asarray(gradf(jnp.asarray(x))),
                     constraints=[dict(type="ineq", fun=lambda x: b - A @ x, jac=lambda x: -A)],
                     method="SLSQP", options=dict(ftol=1e-14, maxiter=3000))
        res.append((r.x, r.nfev))
    results["SLSQP (orig.)"] = res
    lbfgsb = dict(maxiter=5000, maxfun=20000, ftol=1e-15, gtol=1e-10)
    # smooth radial with alpha-continuation, then an exact polish (alpha = 0)
    mp = SmoothRadial(A, b, alpha=ALPHAS[0])
    F = jax.jit(jax.value_and_grad(lambda t, a: P["f"](mp.forward(t, a))))
    fwd = jax.jit(mp.forward)
    res_s, res_p = [], []
    for x0 in starts:
        x, nfev = x0, 0
        for a in ALPHAS + [1e-300]:
            mp.set_alpha(a) if a <= 0.1 else None
            t0 = mp.inverse(x)
            r = minimize(lambda t: tuple(np.asarray(v) for v in F(jnp.asarray(t), a)), t0, jac=True,
                         method="L-BFGS-B", bounds=[(0, 1)] * len(t0), options=lbfgsb)
            x, nfev = np.asarray(fwd(jnp.asarray(r.x), a)), nfev + r.nfev
            if a == ALPHAS[-1]:
                res_s.append((x, nfev))
        res_p.append((x, nfev))
    results[f"smooth a->{ALPHAS[-1]:g}"] = res_s
    results["smooth + exact"] = res_p
    maps = [("gauge radial", GaugeRadial)] + ([("triangular", Triangular)] if A.shape[1] <= 6 else [])
    for name, cls in maps:
        mp2 = cls(A, b)
        F2 = jax.jit(jax.value_and_grad(lambda t: P["f"](mp2.forward(t))))
        fwd2 = jax.jit(mp2.forward)
        res = []
        for x0 in starts:
            t0 = mp2.inverse(x0)
            r = minimize(lambda t: tuple(np.asarray(v) for v in F2(jnp.asarray(t))), t0, jac=True,
                         method="L-BFGS-B", bounds=[(0, 1)] * len(t0), options=lbfgsb)
            res.append((np.asarray(fwd2(jnp.asarray(r.x))), r.nfev))
        results[name] = res
    # evaluation
    allx = [x for v in results.values() for x, _ in v]
    feasible = [x for x in allx if np.max(A @ x - b) <= 1e-6 * scale]
    fbest = P["fstar"] if P["fstar"] is not None else min(float(f(jnp.asarray(x))) for x in feasible)
    rows = []
    for name, res in results.items():
        gaps = np.array([float(f(jnp.asarray(x))) - fbest for x, _ in res]) / (1 + abs(fbest))
        feas = np.array([np.max(A @ x - b) for x, _ in res])
        kkt = np.array([kkt_residual(gradf, A, b, x, scale) for x, _ in res])
        nfev = np.array([n for _, n in res])
        ok = feas <= 1e-6 * scale                      # infeasible end points count as failures
        rows.append((name, np.mean((gaps < 1e-5) & ok), np.mean((kkt < 1e-4) & ok), np.median(gaps), np.max(feas), np.median(nfev)))
    return fbest, rows


if __name__ == "__main__":
    probs = hock_schittkowski() + random_problems(np.random.default_rng(7))
    print(f"{NSTART} feasible starts per problem (hit-and-run), L-BFGS-B on the box for each map\n")
    print(f"{'problem':10s} {'method':17s} {'global':>7s} {'KKT':>6s} {'med. rel gap':>13s} {'max viol':>9s} {'med nfev':>9s}")
    for P in probs:
        starts = hit_and_run(*normalize_rows(P["A"], P["b"]), NSTART, rng)
        t0 = time.time()
        fbest, rows = run_problem(P, starts)
        for i, (name, glob, kkt, gap, viol, nfev) in enumerate(rows):
            print(f"{P['name'] if i == 0 else '':10s} {name:17s} {glob:7.0%} {kkt:6.0%} {gap:13.1e} {viol:9.1e} {nfev:9.0f}")
        print(f"{'':10s} (f_best={fbest:.6g}, {time.time() - t0:.0f}s)")
        sys.stdout.flush()
