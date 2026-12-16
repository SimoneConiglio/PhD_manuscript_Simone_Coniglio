"""How the final gap of the smooth radial map scales with the last continuation temperature alpha."""
import numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from polymap import SmoothRadial, normalize_rows
from problems import hock_schittkowski, random_problems
from bench import hit_and_run
probs = {p["name"]: p for p in hock_schittkowski() + random_problems(np.random.default_rng(7))}
rng = np.random.default_rng(3)
ALPHAS = [0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]
print("median relative gap after each continuation stage (10 starts)")
print("problem   " + " ".join(f"{a:8.0e}" for a in ALPHAS) + "   nfev total")
for name in ["HS36", "HS76", "HS44", "LP-n5", "QP-n5", "LP-n10", "QP-n10"]:
    P = probs[name]; A, b = normalize_rows(P["A"], P["b"])
    mp = SmoothRadial(A, b)
    F = jax.jit(jax.value_and_grad(lambda t, a: P["f"](mp.forward(t, a)))); fwd = jax.jit(mp.forward); f = jax.jit(P["f"])
    gaps = np.zeros((10, len(ALPHAS))); nf = []
    for s, x0 in enumerate(hit_and_run(A, b, 10, rng)):
        x, n = x0, 0
        for k, a in enumerate(ALPHAS):
            mp.set_alpha(a); t0 = mp.inverse(x)
            r = minimize(lambda t: tuple(np.asarray(v) for v in F(jnp.asarray(t), a)), t0, jac=True, method="L-BFGS-B",
                         bounds=[(0, 1)] * len(t0), options=dict(maxiter=5000, maxfun=20000, ftol=1e-15, gtol=1e-12))
            x = np.asarray(fwd(jnp.asarray(r.x), a)); n += r.nfev
            gaps[s, k] = (float(f(jnp.asarray(x))) - P["fstar"]) / (1 + abs(P["fstar"]))
        nf.append(n)
    print(f"{name:9s} " + " ".join(f"{g:8.1e}" for g in np.median(gaps, 0)) + f"   {np.median(nf):6.0f}")
