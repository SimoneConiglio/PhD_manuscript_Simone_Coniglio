"""Analytical test problems  min f(x)  s.t.  A x <= b  (bounds included in A, b)."""
import numpy as np
import jax.numpy as jnp
from scipy.optimize import linprog, minimize

S3 = np.sqrt(3.0)


def box(lo, hi):
    n = len(lo)
    return np.vstack([np.eye(n), -np.eye(n)]), np.r_[hi, -np.asarray(lo)]


def stack(*pairs):
    return np.vstack([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])


def hock_schittkowski():
    P = []
    # HS21 (convex QP)
    A, b = stack((np.array([[-10.0, 1.0]]), np.array([-10.0])), box([2, -50], [50, 50]))
    P.append(dict(name="HS21", f=lambda x: 0.01 * x[0] ** 2 + x[1] ** 2 - 100, A=A, b=b, fstar=-99.96, convex=True))
    # HS24 (nonconvex objective, triangle)
    A = np.array([[-1 / S3, 1], [-1, -S3], [1, S3], [-1, 0], [0, -1]]); b = np.array([0, 0, 6, 0, 0.0])
    P.append(dict(name="HS24", f=lambda x: ((x[0] - 3) ** 2 - 9) * x[1] ** 3 / (27 * S3), A=A, b=b, fstar=-1.0, convex=False))
    # HS35 (convex QP, simplex-like)
    A, b = stack((np.array([[1.0, 1, 2]]), np.array([3.0])), (-np.eye(3), np.zeros(3)))
    f35 = lambda x: 9 - 8 * x[0] - 6 * x[1] - 4 * x[2] + 2 * x[0] ** 2 + 2 * x[1] ** 2 + x[2] ** 2 + 2 * x[0] * x[1] + 2 * x[0] * x[2]
    P.append(dict(name="HS35", f=f35, A=A, b=b, fstar=1 / 9, convex=True))
    # HS36 (nonconvex)
    A, b = stack((np.array([[1.0, 2, 2]]), np.array([72.0])), box([0, 0, 0], [20, 11, 42]))
    P.append(dict(name="HS36", f=lambda x: -x[0] * x[1] * x[2], A=A, b=b, fstar=-3300.0, convex=False))
    # HS37 (nonconvex)
    A, b = stack((np.array([[1.0, 2, 2], [-1, -2, -2]]), np.array([72.0, 0])), box([0, 0, 0], [42, 42, 42]))
    P.append(dict(name="HS37", f=lambda x: -x[0] * x[1] * x[2], A=A, b=b, fstar=-3456.0, convex=False))
    # HS44 (bilinear, several local minima)
    A = np.array([[1.0, 2, 0, 0], [4, 1, 0, 0], [3, 4, 0, 0], [0, 0, 2, 1], [0, 0, 1, 2], [0, 0, 1, 1]])
    A, b = stack((A, np.array([8.0, 12, 12, 8, 8, 5])), (-np.eye(4), np.zeros(4)))
    f44 = lambda x: x[0] - x[1] - x[2] - x[0] * x[2] + x[0] * x[3] + x[1] * x[2] - x[1] * x[3]
    P.append(dict(name="HS44", f=f44, A=A, b=b, fstar=-15.0, convex=False))
    # HS76 (convex QP)
    A = np.array([[1.0, 2, 1, 1], [3, 1, 2, -1], [0, -1, -4, 0]])
    A, b = stack((A, np.array([5.0, 4, -1.5])), (-np.eye(4), np.zeros(4)))
    f76 = lambda x: (x[0] ** 2 + 0.5 * x[1] ** 2 + x[2] ** 2 + 0.5 * x[3] ** 2 - x[0] * x[2] + x[2] * x[3]
                     - x[0] - 3 * x[1] + x[2] - x[3])
    P.append(dict(name="HS76", f=f76, A=A, b=b, fstar=-4.681818181818, convex=True))
    # LP on a triangle where stick-breaking has a spurious minimum
    A = np.array([[1.0, 1], [-1, 0], [0, -1]]); b = np.array([1.0, 0, 0])
    P.append(dict(name="LP-tri", f=lambda x: -x[0] - 2 * x[1], A=A, b=b, fstar=-2.0, convex=True))
    return P


def random_polytope(n, m, rng):
    A = rng.normal(size=(m, n)); A /= np.linalg.norm(A, axis=1)[:, None]
    b = rng.uniform(0.5, 1.5, m)
    A, b = stack((A, b), box(-2 * np.ones(n), 2 * np.ones(n)))
    return A, b


def random_problems(rng):
    P = []
    for n, m in [(5, 15), (10, 30)]:
        A, b = random_polytope(n, m, rng)
        c = rng.normal(size=n)
        lp = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * n, method="highs")
        cj = jnp.asarray(c)
        P.append(dict(name=f"LP-n{n}", f=lambda x, cj=cj: cj @ x, A=A, b=b, fstar=lp.fun, convex=True))
        xt = 3.0 * rng.normal(size=n)                       # projection of an outside point (convex QP)
        xtj = jnp.asarray(xt)
        ref = minimize(lambda x: 0.5 * np.sum((x - xt) ** 2), np.zeros(n), jac=lambda x: x - xt,
                       constraints=[dict(type="ineq", fun=lambda x: b - A @ x, jac=lambda x: -A)],
                       method="SLSQP", options=dict(ftol=1e-15, maxiter=1000))
        P.append(dict(name=f"QP-n{n}", f=lambda x, xtj=xtj: 0.5 * jnp.sum((x - xtj) ** 2), A=A, b=b,
                      fstar=ref.fun, convex=True))
    for n, m in [(3, 10), (6, 18)]:                        # concave QP: every vertex is a local minimum
        A, b = random_polytope(n, m, rng)
        x0 = jnp.asarray(0.3 * rng.normal(size=n))
        P.append(dict(name=f"cQP-n{n}", f=lambda x, x0=x0: -0.5 * jnp.sum((x - x0) ** 2), A=A, b=b,
                      fstar=None, convex=False))
    for n, m in [(4, 12), (8, 24)]:                        # Rosenbrock cut by a polytope
        A, b = random_polytope(n, m, rng)
        rosen = lambda x: jnp.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2)
        P.append(dict(name=f"Rosen-n{n}", f=rosen, A=A, b=b, fstar=None, convex=False))
    return P
