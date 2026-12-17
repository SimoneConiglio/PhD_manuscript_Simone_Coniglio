"""
Panel-sizing-like test family with sparse linear constraints, n = 4 N^2 variables (N x N panels, 4 ply directions).

x[p, k] = thickness of ply direction k in panel p.
  bounds            0.05 <= x <= 1
  smoothness        |T_p - T_q| <= delta   for neighbouring panels p, q   (T_p = sum_k x[p, k], total thickness)
  ply percentages   x[p, k] >= 0.15 T_p   for every panel and direction
  balance-like      |x[p, 1] - x[p, 2]| <= 0.05 T_p   (+-45 plies kept close)
objective (convex, compliance-like):  sum_p  L_p / (sum_k c_k x[p, k])  +  w sum x  +  rho/2 sum_k ||grad x[:, k]||^2
with a load field L_p that varies strongly across the panel, so many smoothness and percentage rules are active.
"""
import numpy as np
import scipy.sparse as sp
import jax.numpy as jnp


def panel_problem(N, delta=0.15, seed=0):
    rng = np.random.default_rng(seed)
    P = N * N; n = 4 * P
    idx = np.arange(n).reshape(P, 4)
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    def add(cs, vs, bb):
        nonlocal r
        rows.extend([r] * len(cs)); cols.extend(cs); vals.extend(vs); rhs.append(bb); r += 1
    # bounds
    for j in range(n):
        add([j], [1.0], 1.0); add([j], [-1.0], -0.05)
    # neighbour smoothness on total thickness
    pid = np.arange(P).reshape(N, N)
    edges = [(pid[i, j], pid[i, j + 1]) for i in range(N) for j in range(N - 1)] + \
            [(pid[i, j], pid[i + 1, j]) for i in range(N - 1) for j in range(N)]
    for p, q in edges:
        cs = list(idx[p]) + list(idx[q])
        add(cs, [1.0] * 4 + [-1.0] * 4, delta); add(cs, [-1.0] * 4 + [1.0] * 4, delta)
    # ply percentages: 0.15 T - x_k <= 0
    for p in range(P):
        for k in range(4):
            v = [0.15] * 4; v[k] -= 1.0
            add(list(idx[p]), v, 0.0)
        # balance-like: |x1 - x2| <= 0.05 T
        add(list(idx[p]), [-0.05, 1 - 0.05, -1 - 0.05, -0.05], 0.0)
        add(list(idx[p]), [-0.05, -1 - 0.05, 1 - 0.05, -0.05], 0.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, n))
    b = np.array(rhs)
    nr = np.sqrt(np.asarray(A.multiply(A).sum(axis=1)).ravel())
    A = sp.diags(1 / nr) @ A; b = b / nr
    # load field: smooth bumps + hot spots
    yy, xx = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N), indexing="ij")
    L = 0.2 + np.exp(-((xx - 0.3) ** 2 + (yy - 0.6) ** 2) / 0.02) + 0.6 * np.exp(-((xx - 0.75) ** 2 + (yy - 0.25) ** 2) / 0.005)
    L = jnp.asarray(L.ravel() * (1 + 0.1 * rng.random(P)))
    c = jnp.asarray([1.0, 0.6, 0.6, 0.3])
    ei, ej = np.array([e[0] for e in edges]), np.array([e[1] for e in edges])
    w, rho = 1.0 / P, 0.05 / P
    def f(x):
        X = x.reshape(P, 4)
        stiff = X @ c
        dX = X[ei] - X[ej]
        return jnp.sum(L / stiff) / P + w * jnp.sum(x) + 0.5 * rho * jnp.sum(dX ** 2)
    x0 = np.full(n, 0.3)                                    # feasible: uniform 0.3 in every ply
    assert np.max(A @ x0 - b) <= 1e-12
    return A, b, f, x0
