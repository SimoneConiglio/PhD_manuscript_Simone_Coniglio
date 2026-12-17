"""
Exact, C-infinity, face-aligned map from a box onto P = {x : A x <= b}, evaluated lazily.

    x(t) = x0 + sum_v lambda_v(t) (v - x0),     lambda = phi(t),  t in [0,1]^{#vertices}

  * phi : [0,1]^k -> {lambda >= 0, sum lambda <= 1} is the simplex homeomorphism
        phi_i(t) = t_i * int_0^1 prod_{j != i} (1 - t_j u) du            (proved in the README)
  * v runs over the vertices of P, x0 is any point of P (the start point).
  * the map is exact (onto P), C-infinity, open (phi homeomorphism + linear map on a polytope),
    and face-aligned: the face of P spanned by vertices S is the image of a box face
    (t_v = 0 for v outside S, one t_v = 1 inside S).

Lazy evaluation: the vertices are never enumerated.  Coordinate t_v is kept at its bound 0 until
releasing it lowers f to first order, which is decided by the LP  min_{v in P} grad f(x) . v
(no function evaluation).  L-BFGS-B is run on the released coordinates.  The run stops when
the LP certifies first-order stationarity on the whole of P (Frank-Wolfe gap = 0).
"""
import numpy as np
import jax, jax.numpy as jnp
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, linprog

jax.config.update("jax_enable_x64", True)


def phi(t):
    """simplex map, exact Gauss-Legendre quadrature (polynomial of degree k-1 in u)."""
    k = t.shape[0]
    u, w = leggauss(max(k // 2 + 1, 1))
    u, w = jnp.asarray((u + 1) / 2), jnp.asarray(w / 2)
    F = 1.0 - t[None, :] * u[:, None]                    # (q,k), > 0 since u < 1
    full = jnp.prod(F, axis=1, keepdims=True)
    return t * jnp.sum(w[:, None] * full / F, axis=0)


class LazyLift:
    def __init__(self, f, A, b, gap_tol=1e-10, master_opts=None, inner="lbfgsb"):
        self.inner = inner
        self.f = f
        self.A, self.b = np.asarray(A, float), np.asarray(b, float)
        self.gap_tol = gap_tol
        self.master_opts = dict(maxiter=2000, ftol=1e-15, gtol=1e-11) if master_opts is None else master_opts
        self.vg = jax.jit(jax.value_and_grad(f))
        self._cache = {}

    def _minimize(self, fun, z0, jac=True, method=None, bounds=None, options=None):
        """inner bound-constrained solve: L-BFGS-B (scipy) or MMA (nlopt LD_MMA)."""
        if self.inner == "lbfgsb":
            return minimize(fun, z0, jac=True, method="L-BFGS-B", bounds=bounds, options=options)
        import nlopt
        from types import SimpleNamespace
        best = {"f": np.inf, "x": np.array(z0, float)}
        def obj(z, grad):
            fz, gz = fun(np.array(z))
            if grad.size:
                grad[:] = gz
            if fz < best["f"]:
                best["f"], best["x"], best["last"] = fz, np.array(z), self.last
            return fz
        opt = nlopt.opt(nlopt.LD_MMA, len(z0))
        opt.set_lower_bounds(np.zeros(len(z0))); opt.set_upper_bounds(np.ones(len(z0)))
        opt.set_min_objective(obj)
        opt.set_ftol_rel(1e-14); opt.set_xtol_rel(1e-12); opt.set_maxeval(2000); opt.set_maxtime(60)
        try:
            opt.optimize(np.clip(np.array(z0, float), 0, 1))
        except nlopt.RoundoffLimited:
            pass
        if "last" in best:
            self.last = best["last"]          # avoids a re-evaluation at the returned point
        return SimpleNamespace(x=best["x"])

    def _lp_vertex(self, g):
        r = linprog(g, A_ub=self.A, b_ub=self.b, bounds=[(None, None)] * self.A.shape[1], method="highs-ds")
        return r.x

    @staticmethod
    @jax.jit
    def _xt(t, x0, D):
        return x0 + phi(t) @ D

    @staticmethod
    @jax.jit
    def _xt_vjp(t, x0, D, gx):
        return jax.vjp(lambda tt: x0 + phi(tt) @ D, t)[1](gx)[0]

    def _objective(self, x0, V):
        """f(x(t)) and its t-gradient, and the x-space gradient kept for pricing.
        Columns are padded to a power of two with zero directions (t = 0 there, exact no-op)
        so that JAX compiles once per size class instead of once per added vertex."""
        k = V.shape[0]
        K = 1 << max(k - 1, 0).bit_length()
        D = np.zeros((K, len(x0))); D[:k] = V - x0
        x0j, Dj = jnp.asarray(x0), jnp.asarray(D)

        def fun(t):
            tp = np.zeros(K); tp[:k] = t
            tj = jnp.asarray(tp)
            x = self._xt(tj, x0j, Dj)
            fx, gx = self.vg(x)
            self.n_eval += 1
            self.last = (np.asarray(x), float(fx), np.asarray(gx), t.copy())
            return float(fx), np.asarray(self._xt_vjp(tj, x0j, Dj, gx))[:k]
        return fun

    def solve(self, x0):
        self.n_eval, self.n_lp = 0, 0
        x0 = np.asarray(x0, float)
        fx, gx = self.vg(jnp.asarray(x0)); self.n_eval += 1
        x, fx, gx = x0, float(fx), np.asarray(gx)
        V = np.zeros((0, len(x0))); t = np.zeros(0)
        history = []
        while True:
            v = self._lp_vertex(gx); self.n_lp += 1
            gap = gx @ (x - v)                                 # Frank-Wolfe gap: >= 0, = 0 iff stationary on P
            history.append((self.n_eval, fx, gap))
            if gap <= self.gap_tol * (1 + abs(fx)) or self.n_lp > 200:
                break
            if len(V) and np.min(np.linalg.norm(V - v, axis=1)) < 1e-12:
                # vertex already released: the master was not solved accurately enough -> tighten
                pass
            else:
                V = np.vstack([V, v]); t = np.r_[t, 0.0]
            fun = self._objective(x0, V)
            r = self._minimize(fun, t, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * len(t), options=self.master_opts)
            # recover the x-space data of the returned point
            if np.array_equal(self.last[3], r.x):
                x, fx, gx = self.last[0], self.last[1], self.last[2]
            else:
                fun(r.x); x, fx, gx = self.last[0], self.last[1], self.last[2]
            t = r.x
            # drop released coordinates that went back to 0 (keeps the master small)
            keep = t > 0
            if not np.all(keep) and keep.any():
                lam = np.asarray(phi(jnp.asarray(t)))
                # rebuild with the anchor at the current point: x = x + sum lambda (v - x) with t = 0
                V, t = V[keep], np.zeros(keep.sum())
                x0 = x
            elif not keep.any():
                V, t = np.zeros((0, len(x0))), np.zeros(0)
                x0 = x
        return dict(x=x, f=fx, nfev=self.n_eval, nlp=self.n_lp, history=history)


class AnchoredLift(LazyLift):
    """
    x(s, t) = a(s) + sum_v lambda_v(t) (v - a(s))

      a(s) : smooth radial homeomorphism of the box onto K_alpha (fixed alpha, no continuation:
             exactness comes from the vertex part, the anchor only gives smooth interior freedom)
      lambda = phi(t) over the released vertices (lazy, priced by LP)

    Exact, C^1 on the closed box, open (P = union of conv(a, vertices)), face-aligned.
    """

    def __init__(self, f, A, b, alpha=0.01, **kw):
        super().__init__(f, A, b, **kw)
        from polymap import SmoothRadial
        self.R = SmoothRadial(A, b, alpha=alpha)

    def _objective(self, n, V):
        Vj = jnp.asarray(V)
        R = self.R

        def xt(z):
            s, t = z[:n], z[n:]
            a = R.forward(s)
            return a + phi(t) @ (Vj - a[None, :]) if V.shape[0] else a
        xt_j = jax.jit(xt)
        vjp = jax.jit(lambda z, gx: jax.vjp(xt, z)[1](gx)[0])

        def fun(z):
            zj = jnp.asarray(z)
            x = xt_j(zj)
            fx, gx = self.vg(x)
            self.n_eval += 1
            self.last = (np.asarray(x), float(fx), np.asarray(gx), z.copy())
            return float(fx), np.asarray(vjp(zj, gx))
        return fun

    def _price(self, g, x, nmax):
        """vertex minimising g.v, plus vertices for slightly rotated gradients (LPs are free)."""
        out = [self._lp_vertex(g)]; self.n_lp += 1
        rng = np.random.default_rng(self.n_lp)
        for _ in range(nmax - 1):
            gp = g + 0.3 * np.linalg.norm(g) * rng.normal(size=len(g)) / np.sqrt(len(g))
            v = self._lp_vertex(gp); self.n_lp += 1
            if g @ (x - v) > 0 and min(np.linalg.norm(np.array(out) - v, axis=1)) > 1e-12:
                out.append(v)
        return out

    def solve(self, x0, n_price=None):
        self.n_eval, self.n_lp = 0, 0
        n = len(x0)
        n_price = n if n_price is None else n_price
        x0 = np.asarray(x0, float)
        # start: anchor at the radial preimage of x0; if x0 lies outside K_alpha, add x0 itself as a
        # generator with weight 1 (t = 1), so that the start point is exactly x0
        s = self.R.inverse(x0)
        a0 = np.asarray(self.R.forward(jnp.asarray(s)))
        if np.linalg.norm(a0 - x0) > 1e-12 * (1 + np.linalg.norm(x0)):
            V, t = x0[None, :], np.ones(1)
        else:
            V, t = np.zeros((0, n)), np.zeros(0)
        fun = self._objective(n, V)
        fx, _ = fun(np.r_[s, t]); x, fx, gx = self.last[0], self.last[1], self.last[2]
        history, gtol = [], 1e-3
        while True:
            vs = self._price(gx, x, n_price)
            gap = gx @ (x - vs[0])
            history.append((self.n_eval, fx, gap))
            if gap <= self.gap_tol * (1 + abs(fx)) or self.n_lp > 50 * n:
                break
            new = [v for v in vs if not len(V) or np.min(np.linalg.norm(V - v, axis=1)) > 1e-12]
            if new:
                V = np.vstack([V, new]); t = np.r_[t, np.zeros(len(new))]
            # inexact inner solve: tolerance follows the certified gap
            gtol = max(1e-12, min(gtol, 1e-2 * gap))
            fun = self._objective(n, V)
            z0 = np.r_[s, t]
            r = self._minimize(fun, z0, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * len(z0),
                         options=dict(maxiter=2000, ftol=1e-15, gtol=gtol))
            if not np.array_equal(self.last[3], r.x):
                fun(r.x)
            x, fx, gx = self.last[0], self.last[1], self.last[2]
            s, t = r.x[:n], r.x[n:]
            keep = t > 0                                  # dropping a coordinate at 0 leaves x unchanged
            V, t = V[keep], t[keep]
        return dict(x=x, f=fx, nfev=self.n_eval, nlp=self.n_lp, history=history)


class PreLift(LazyLift):
    """
    Lift anchored at x0 with generators pre-computed by LP (no function evaluation):
    the vertex for grad f(x0) and the extreme vertices along +-each coordinate.
    One L-BFGS-B run on [0,1]^k; LP pricing certifies stationarity on P and adds a vertex
    (and restarts) only when needed.
    """

    def solve(self, x0, lbfgs_m=20):
        self.n_eval, self.n_lp = 0, 0
        n = len(x0); x0 = np.asarray(x0, float)
        fx, gx = self.vg(jnp.asarray(x0)); self.n_eval += 1
        fx, gx = float(fx), np.asarray(gx)
        cand = [self._lp_vertex(gx)]
        for i in range(n):
            for sg in (1.0, -1.0):
                e = np.zeros(n); e[i] = sg
                cand.append(self._lp_vertex(e))
        self.n_lp += 1 + 2 * n
        V = []
        for v in cand:
            if np.linalg.norm(v - x0) > 1e-12 and (not V or min(np.linalg.norm(np.array(V) - v, axis=1)) > 1e-10):
                V.append(v)
        V = np.array(V); t = np.zeros(len(V))
        x, history = x0, []
        while True:
            fun = self._objective(x0, V)
            r = self._minimize(fun, t, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * len(t),
                         options=dict(maxiter=5000, ftol=1e-15, gtol=1e-11, maxcor=lbfgs_m))
            if not np.array_equal(self.last[3], r.x):
                fun(r.x)
            x, fx, gx, t = self.last[0], self.last[1], self.last[2], r.x
            v = self._lp_vertex(gx); self.n_lp += 1
            gap = gx @ (x - v)
            history.append((self.n_eval, fx, gap))
            if gap <= self.gap_tol * (1 + abs(fx)) or self.n_lp > 50 * n:
                break
            if np.min(np.linalg.norm(V - v, axis=1)) > 1e-12:
                V = np.vstack([V, v]); t = np.r_[t, 0.0]
        return dict(x=x, f=fx, nfev=self.n_eval, nlp=self.n_lp, history=history)
