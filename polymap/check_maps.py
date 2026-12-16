"""Numerical checks of the map properties: feasibility, inverse, det J > 0, ray monotonicity."""
import numpy as np, jax, jax.numpy as jnp
from polymap import SmoothRadial, GaugeRadial, Triangular
rng = np.random.default_rng(0)

def random_polytope(n, m, rng):
    A = rng.normal(size=(m, n)); A /= np.linalg.norm(A, axis=1)[:, None]
    b = rng.uniform(0.3, 1.5, m) + A @ rng.normal(size=n) * 0.2
    A = np.vstack([A, np.eye(n), -np.eye(n)]); b = np.r_[b, 2 * np.ones(2 * n)]
    return A, b

for n, m in [(2, 5), (3, 10), (5, 20), (10, 40)]:
    A, b = random_polytope(n, m, rng)
    for name, cls in [("smooth", SmoothRadial), ("gauge", GaugeRadial)]:
        mp = cls(A, b)
        f = jax.jit(mp.forward); J = jax.jit(jax.jacfwd(mp.forward))
        T = rng.uniform(0, 1, (2000, n))
        T[:200] = np.round(T[:200])                     # corners
        T[200:400, 0] = 1.0                             # a face
        X = np.array([f(jnp.asarray(t)) for t in T])
        viol = np.max(X @ mp.A.T - mp.b)
        bd = np.any((T == 0) | (T == 1), axis=1)
        on_bd = np.max(np.abs(np.max(X[bd] @ mp.A.T - mp.b, axis=1)))   # boundary -> boundary
        inn = T[~bd][:300]
        dets = np.array([np.linalg.det(J(jnp.asarray(t))) for t in inn])
        inv_err = np.max([np.abs(mp.inverse(f(jnp.asarray(t))) - t).max() for t in inn[:100]])
        extra = f"D={mp.D:.2f} q={mp.q:.3f} alpha={mp.alpha}" if name == "smooth" else ""
        print(f"n={n:2d} m={m+2*n:3d} {name:6s} max viol={viol:.1e}  |bd->bd|={on_bd:.1e}  "
              f"min detJ={dets.min():.2e}  inverse err={inv_err:.1e} {extra}")
        if name == "smooth":   # ray monotonicity of r -> ||w(r u)||_inf
            worst = np.inf
            for _ in range(200):
                u = rng.normal(size=n); u /= np.abs(u).max()
                r = np.linspace(1e-4, 1, 400)
                g = np.array([np.abs(np.asarray(mp.w_of_y(jnp.asarray(ri * u)))).max() for ri in r])
                worst = min(worst, np.min(np.diff(g)))
            print(f"            ray monotonicity: min increment {worst:.2e} (must be > 0)")
