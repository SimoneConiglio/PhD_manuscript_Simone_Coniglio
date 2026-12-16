"""
polymap: maps from the box [0,1]^n onto a bounded polytope P = {x : A x <= b}.

Three maps, all with the same interface:

    m = Map(A, b)
    x  = m.forward(t)     # t in [0,1]^n  ->  x in P        (jax-differentiable)
    t  = m.inverse(x)     # x in P        ->  t in [0,1]^n  (numpy)

  SmoothRadial  : the smooth radial homeomorphism (new construction, see README.md)
  GaugeRadial   : exact radial (gauge) homeomorphism, piecewise smooth
  Triangular    : Fourier-Motzkin triangular map (generalised stick-breaking), may collapse
"""
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import linprog

jax.config.update("jax_enable_x64", True)


# ----------------------------------------------------------------------------- utilities
def normalize_rows(A, b):
    nrm = np.linalg.norm(A, axis=1)
    return A / nrm[:, None], b / nrm


def chebyshev_center(A, b):
    m, n = A.shape
    nrm = np.linalg.norm(A, axis=1)
    res = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.c_[A, nrm], b_ub=b,
                  bounds=[(None, None)] * n + [(0, None)], method="highs")
    assert res.status == 0 and res.x[-1] > 0, "polytope has empty interior"
    return res.x[:n]


def analytic_center(A, b, x0=None, iters=100):
    x = chebyshev_center(A, b) if x0 is None else x0.copy()
    for _ in range(iters):
        s = b - A @ x
        g = A.T @ (1 / s)
        H = A.T @ (A / s[:, None] ** 2)
        dx = -np.linalg.solve(H, g)
        lam2 = -g @ dx
        if lam2 < 1e-24:
            break
        step = 1.0
        while np.any(b - A @ (x + step * dx) <= 0):
            step *= 0.5
        # backtracking on the barrier
        phi = lambda y: -np.sum(np.log(b - A @ y))
        while phi(x + step * dx) > phi(x) - 0.25 * step * lam2:
            step *= 0.5
        x = x + step * dx
    return x


def _safe_log(v):
    """log(v) for v>0, -inf otherwise, with zero gradient on the masked entries."""
    pos = v > 0
    return jnp.where(pos, jnp.log(jnp.where(pos, v, 1.0)), -jnp.inf)


def _smoothmax(v, alpha):
    """alpha * log sum exp(v/alpha); -> max(v) as alpha -> 0. Stable for any alpha >= 1e-300."""
    vmax_s = jax.lax.stop_gradient(jnp.max(v))       # any shift gives the same value
    fin = jnp.isfinite(v)
    vs = jnp.where(fin, v, vmax_s)                     # safe values: no inf ever enters the graph
    e = jnp.where(fin, jnp.exp((vs - vmax_s) / alpha), 0.0)
    return vmax_s + alpha * jnp.log(jnp.sum(e))


# ----------------------------------------------------------------------------- radial maps
class _RadialBase:
    """Common preprocessing: affine normalisation x = c + M w, with P_w = {w : h_j(w)=g_j.w <= 1}."""

    def __init__(self, A, b):
        A, b = normalize_rows(np.asarray(A, float), np.asarray(b, float))
        self.A, self.b = A, b
        self.m, self.n = A.shape
        c = analytic_center(A, b)
        s = b - A @ c
        H = A.T @ (A / s[:, None] ** 2)
        Lc = np.linalg.cholesky(H)                 # H = L L^T, Dikin ellipsoid -> unit ball
        Minv = Lc.T                                # z = L^T (x - c)
        M = np.linalg.inv(Minv)                    # x = c + M z
        G = (A @ M) / s[:, None]                   # constraints g_j . z <= 1
        self.c, self.M, self.Minv, self.G = c, M, Minv, G

    def to_x(self, w):
        return self.c + self.M @ w

    def to_w(self, x):
        return self.Minv @ (np.asarray(x) - self.c)

    def gauge_P(self, w):
        return np.max(self.G @ w)


class GaugeRadial(_RadialBase):
    """Exact radial homeomorphism y -> y * ||y||_inf / gamma_P(y). Lipschitz, kinks along cones."""

    def forward(self, t):
        y = 2.0 * t - 1.0
        Gj = jnp.asarray(self.G)
        ninf = jnp.max(jnp.abs(y))
        gP = jnp.max(Gj @ y)
        safe = ninf > 0
        w = jnp.where(safe, y * ninf / jnp.where(safe, gP, 1.0), 0.0 * y)
        return jnp.asarray(self.c) + jnp.asarray(self.M) @ w

    def inverse(self, x):
        w = self.to_w(x)
        ninf = np.max(np.abs(w))
        if ninf == 0:
            return 0.5 * np.ones(self.n)
        y = w * self.gauge_P(w) / ninf
        return np.clip((y + 1) / 2, 0, 1)


class SmoothRadial(_RadialBase):
    """
    Smooth radial homeomorphism (v2), C^1 on the CLOSED box.

        y = 2t-1 in [-1,1]^n,   tau(y) = 1 - prod(1-y_i^2),   nu = sqrt(tau)   (nu = 1 on the box boundary)
        log G(y)  = smoothmax_alpha( log (g_j.y)_+ )          (>= log gamma_P(y), homogeneous of degree 1)
        log Gt(y) = beta log G(y) + (1-beta) log(kappa |y|_2),   beta = tau^q
        w = y * nu(y) / Gt(y)

    Image = K_alpha = {w : G(w) <= 1}, a smooth convex body with  m^-alpha P  <=  K_alpha  <=  P.
    alpha -> 0 recovers P (use continuation).  See README.md for the proofs.
    """

    def __init__(self, A, b, alpha=0.01, q=None):
        super().__init__(A, b)
        n, m = self.n, self.m
        self.alpha = alpha
        # range of log(G(u)/|u|) over unit directions u:  [log gamma_min, log gamma_max + alpha log m]
        gmax = np.max(np.linalg.norm(self.G, axis=1))                 # 1 / inradius (centred ball)
        zinf = 0.0
        for i in range(n):                                             # max ||z||_inf over P_z
            for sgn in (1, -1):
                e = np.zeros(n); e[i] = -sgn
                r = linprog(e, A_ub=self.G, b_ub=np.ones(m), bounds=[(None, None)] * n, method="highs")
                zinf = max(zinf, -r.fun)
        gmin = 1.0 / (np.sqrt(n) * zinf)                               # 1 / (bound on circumradius)
        lo, hi = np.log(gmin), np.log(gmax) + 0.1 * np.log(m)          # valid for every alpha <= 0.1
        self.log_kappa = 0.5 * (lo + hi)
        self.D = 0.5 * (hi - lo)
        self.q = min(1.0, 0.45 / self.D) if q is None else q

    def set_alpha(self, alpha):
        assert alpha <= 0.1
        self.alpha = alpha

    def _logscale(self, y, alpha):
        """log of the scalar s(y) with w = y * s(y)."""
        Gj = jnp.asarray(self.G)
        tau = 1.0 - jnp.prod(1.0 - y ** 2)
        beta = jnp.power(tau, self.q)
        logG = _smoothmax(_safe_log(Gj @ y), alpha)
        logr = 0.5 * jnp.log(jnp.sum(y ** 2)) + self.log_kappa
        return 0.5 * jnp.log(tau) - beta * logG - (1.0 - beta) * logr

    def w_of_y(self, y, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        nz = jnp.sum(y ** 2) > 1e-30
        ys = jnp.where(nz, y, jnp.ones_like(y))
        return jnp.where(nz, y * jnp.exp(self._logscale(ys, alpha)), 0.0 * y)

    def forward(self, t, alpha=None):
        y = 2.0 * t - 1.0
        return jnp.asarray(self.c) + jnp.asarray(self.M) @ self.w_of_y(y, alpha)

    def inverse(self, x, iters=200):
        w = self.to_w(x)
        R = np.linalg.norm(w)
        if R == 0:
            return 0.5 * np.ones(self.n)
        u = w / R
        rmax = 1.0 / np.max(np.abs(u))
        g = lambda r: float(np.linalg.norm(self.w_of_y(jnp.asarray(r * u))))
        lo, hi = 0.0, rmax
        if g(rmax) <= R:                  # x outside K_alpha (between K_alpha and P): take the boundary
            hi = lo = rmax
        for _ in range(iters):            # r -> |w(r u)| is strictly increasing
            mid = 0.5 * (lo + hi)
            if g(mid) < R:
                lo = mid
            else:
                hi = mid
        y = 0.5 * (lo + hi) * u
        return np.clip((y + 1) / 2, 0, 1)


# ----------------------------------------------------------------------------- triangular map
def _remove_redundant(A, b, tol=1e-9):
    keep = []
    for i in range(len(b)):
        idx = keep + list(range(i + 1, len(b)))
        if not idx:
            keep.append(i); continue
        r = linprog(-A[i], A_ub=A[idx], b_ub=b[idx], bounds=[(None, None)] * A.shape[1], method="highs")
        if r.status != 0 or -r.fun > b[i] + tol:
            keep.append(i)
    return A[keep], b[keep]


def _fm_eliminate_last(A, b):
    """Fourier-Motzkin: eliminate the last variable."""
    a = A[:, -1]
    P, N, Z = np.where(a > 1e-12)[0], np.where(a < -1e-12)[0], np.where(np.abs(a) <= 1e-12)[0]
    rows, rhs = [A[Z, :-1]], [b[Z]]
    for i in P:
        for j in N:
            rows.append((A[i, :-1] / a[i] - A[j, :-1] / a[j])[None])
            rhs.append(np.array([b[i] / a[i] - b[j] / a[j]]))
    A2, b2 = np.vstack(rows), np.concatenate(rhs)
    nz = np.linalg.norm(A2, axis=1) > 1e-12            # rows 0 <= b are trivially true
    A2, b2 = normalize_rows(A2[nz], b2[nz])
    return _remove_redundant(A2, b2)


class Triangular:
    """x_k = L_k(x_<k) + t_k (U_k - L_k), with the exact projected bounds (Fourier-Motzkin)."""

    def __init__(self, A, b):
        A, b = normalize_rows(np.asarray(A, float), np.asarray(b, float))
        A, b = _remove_redundant(A, b)
        self.n = A.shape[1]
        self.proj = [None] * self.n          # proj[k] = (A_k, b_k) description of P projected on x_0..x_k
        Ak, bk = A, b
        for k in range(self.n - 1, -1, -1):
            self.proj[k] = (Ak, bk)
            if k > 0:
                Ak, bk = _fm_eliminate_last(Ak, bk)
        self.levels = []
        for k in range(self.n):
            Ak, bk = self.proj[k]
            a = Ak[:, k]
            up, lo = a > 1e-12, a < -1e-12
            self.levels.append(dict(Au=Ak[up, :k], bu=bk[up], au=a[up],
                                    Al=Ak[lo, :k], bl=bk[lo], al=a[lo]))

    def _bounds(self, k, xprev, xp=jnp):
        L = self.levels[k]
        U = xp.min((L["bu"] - L["Au"] @ xprev) / L["au"])
        Lo = xp.max((L["bl"] - L["Al"] @ xprev) / L["al"])
        return Lo, U

    def forward(self, t):
        xs = []
        for k in range(self.n):
            xprev = jnp.stack(xs) if xs else jnp.zeros(0)
            Lo, U = self._bounds(k, xprev)
            xs.append(Lo + t[k] * (U - Lo))
        return jnp.stack(xs)

    def inverse(self, x):
        t = np.zeros(self.n)
        for k in range(self.n):
            Lo, U = self._bounds(k, np.asarray(x[:k]), np)
            t[k] = 0.5 if U - Lo < 1e-14 else (x[k] - Lo) / (U - Lo)
        return np.clip(t, 0, 1)
