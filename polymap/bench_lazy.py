"""Function evaluations: lazy face-aligned lift (L-BFGS-B) vs SLSQP on the original problem."""
import sys, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from polymap import normalize_rows
from problems import hock_schittkowski, random_problems
from bench import hit_and_run, kkt_residual
from lazylift import LazyLift, AnchoredLift, PreLift
NSTART = int(sys.argv[1]) if len(sys.argv) > 1 else 20
rng = np.random.default_rng(1)
probs = hock_schittkowski() + random_problems(np.random.default_rng(7))
print(f"{NSTART} feasible starts per problem; medians; an evaluation = one (f, grad f) pair for the lift")
print(f"{'problem':10s} | {'SLSQP: nfev  njev  glob  KKT':30s} | {'lazy lift: nfev  LPs  glob  KKT':32s}")
tot = {"s": [], "l": []}
for P in probs:
    A, b = normalize_rows(P["A"], P["b"]); scale = 1 + np.max(np.abs(b))
    f = jax.jit(P["f"]); gradf = jax.jit(jax.grad(P["f"]))
    starts = hit_and_run(A, b, NSTART, rng)
    S, L = [], []
    for x0 in starts:
        r = minimize(lambda x: float(f(jnp.asarray(x))), x0, jac=lambda x: np.asarray(gradf(jnp.asarray(x))),
                     constraints=[dict(type="ineq", fun=lambda x: b - A @ x, jac=lambda x: -A)],
                     method="SLSQP", options=dict(ftol=1e-14, maxiter=3000))
        S.append((r.x, r.nfev, r.njev))
        out = PreLift(P["f"], A, b).solve(x0)
        L.append((out["x"], out["nfev"], out["nlp"]))
    feas = lambda x: np.max(A @ x - b) <= 1e-6 * scale
    fb = P["fstar"] if P["fstar"] is not None else min(float(f(jnp.asarray(x))) for x, *_ in S + L if feas(x))
    def stats(R):
        gl = np.mean([feas(x) and (float(f(jnp.asarray(x))) - fb) / (1 + abs(fb)) < 1e-6 for x, *_ in R])
        kk = np.mean([feas(x) and kkt_residual(gradf, A, b, x, scale) < 1e-4 for x, *_ in R])
        return gl, kk
    gs, ks = stats(S); gl, kl = stats(L)
    ns, nj = np.median([n for _, n, _ in S]), np.median([j for *_, j in S])
    nl, nlp = np.median([n for _, n, _ in L]), np.median([k for *_, k in L])
    tot["s"].append(ns); tot["l"].append(nl)
    print(f"{P['name']:10s} | {ns:5.0f} {nj:5.0f} {gs:5.0%} {ks:5.0%}          | {nl:5.0f} {nlp:5.0f} {gl:5.0%} {kl:5.0%}", flush=True)
print(f"{'total':10s} | {sum(tot['s']):5.0f}                          | {sum(tot['l']):5.0f}")
