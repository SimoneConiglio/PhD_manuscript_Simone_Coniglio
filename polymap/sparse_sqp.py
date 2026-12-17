"""
Large-scale version of LiftSQP: x-space limited-memory quasi-Newton, sparse linear constraints, feasible iterates.

Outer iteration k:  d = argmin g.d + 1/2 d^T B d  s.t.  A (x_k + d) <= b,  then Armijo on x_k + alpha d.
The subproblem is solved through its dual, which has bound constraints only:
    min_{mu >= 0}  psi(mu) = 1/2 r^T H r + mu.s,   r = g + A^T mu,   s = b - A x_k >= 0,   H = B^{-1} = h0 I + U K U^T,
    grad psi = s - A d(mu),   d(mu) = -H r.
Every operation is a sparse product with A or A^T, or a product with the n x 2m factor U: the memory is
O(nnz(A) + n m) and the cost of one dual iteration O(nnz(A) + n m).  The dual is warm-started across outer iterations.
The primal step d(mu) is feasible up to the dual accuracy; the step length is capped by a ratio test so that the
iterates satisfy A x <= b + feas_tol.
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize, Bounds
from scipy.linalg import solve_triangular
import jax, jax.numpy as jnp
from lift_sqp import LBFGSCompact

jax.config.update("jax_enable_x64", True)


class SparseSQP:
    def __init__(self, f, A, b, memory=10, tol=1e-9, max_eval=1000, feas_tol=1e-10, dual_rtol=1e-2, vg=None, maxcor=20, dual="pqn"):
        self.A = sp.csr_matrix(A); self.AT = self.A.T.tocsr(); self.b = np.asarray(b, float)
        self.vg = vg or jax.jit(jax.value_and_grad(f))
        self.memory, self.tol, self.max_eval, self.feas_tol, self.dual_rtol = memory, tol, max_eval, feas_tol, dual_rtol
        self.maxcor, self.dual = maxcor, dual
        self.eps_fix = 1e-8
        self.dual_mem = 5
        self.bounds = Bounds(np.zeros(self.A.shape[0]), np.full(self.A.shape[0], np.inf))

    def _eval(self, x):
        fx, gx = self.vg(jnp.asarray(x)); self.n_eval += 1
        return float(fx), np.asarray(gx, dtype=float)

    def _dual(self, g, s, h0, U, K, mu0, pg_tol):
        return (self._dual_pqn if self.dual == "pqn" else self._dual_lbfgsb)(g, s, h0, U, K, mu0, pg_tol)

    def _dual_pqn(self, g, s, h0, U, K, mu, pg_tol, mem=None, max_it=20000):
        mem = mem or self.dual_mem
        """Projected quasi-Newton for min_{mu>=0} psi(mu) (Kim, Sra & Dhillon 2010, NNLS-type problems):
        variables at 0 with positive gradient are fixed, L-BFGS two-loop on the free ones, exact step along the
        direction (psi is quadratic), projection on mu >= 0 and Armijo backtracking.  One iteration = O(nnz + m mem)."""
        A, AT = self.A, self.AT
        Hmul = (lambda r: h0 * r + U @ (K @ (U.T @ r))) if U.shape[1] else (lambda r: h0 * r)
        Mmul = lambda v: A @ Hmul(AT @ v)
        mu = mu.copy()
        r = g + AT @ mu; Hr = Hmul(r)
        psi = 0.5 * r @ Hr + mu @ s; G = s + A @ Hr
        mdim = len(mu)
        Sb, Yb = np.zeros((mem, mdim)), np.zeros((mem, mdim))   # ring buffers of pairs (slot order in `order`)
        SY, YY = np.zeros((mem, mem)), np.zeros((mem, mem))     # SY[i, j] = s_i . y_j  by slot
        order = []
        for it in range(max_it):
            pg = np.where(mu > 0, G, np.minimum(G, 0.0))
            if np.max(np.abs(pg)) <= pg_tol:
                break
            w = np.linalg.norm(mu - np.maximum(mu - G, 0.0))
            free = ~((mu <= min(self.eps_fix, w)) & (G > 0))
            q = np.where(free, G, 0.0)
            if order:                                          # compact inverse L-BFGS (Byrd, Nocedal & Schnabel 1994)
                o = np.array(order); last = order[-1]
                th = SY[last, last] / YY[last, last]
                a, c = (Sb @ q)[o], (Yb @ q)[o]
                SYo = SY[np.ix_(o, o)]
                R = np.triu(SYo)
                p1 = solve_triangular(R, a)
                top = solve_triangular(R, (np.diag(np.diag(SYo)) + th * YY[np.ix_(o, o)]) @ p1 - th * c, trans="T")
                tf, pf = np.zeros(mem), np.zeros(mem); tf[o] = top; pf[o] = p1
                q = th * q + Sb.T @ tf - th * (Yb.T @ pf)
            p = np.where(free, -q, -mu)                        # eps-active variables are sent to 0
            gp = G @ p
            if gp >= 0:                                        # not a descent direction: restart from the gradient
                order = []; p = np.where(free, -G, -mu); gp = G @ p
            Mp = Mmul(p); pMp = p @ Mp
            alpha = -gp / pMp if pMp > 0 else 1.0              # exact minimiser along p (before projection)
            for _ls in range(40):
                trial = mu + alpha * p
                mun = np.maximum(trial, 0.0)
                if not (trial < 0).any():                      # no projection: psi and G updated from Mp
                    dmu = alpha * p
                    Gn = G + alpha * Mp; psin = psi + alpha * gp + 0.5 * alpha ** 2 * pMp
                else:
                    dmu = mun - mu
                    Md = Mmul(dmu); Gn = G + Md; psin = psi + G @ dmu + 0.5 * dmu @ Md
                if psin <= psi + 1e-4 * (G @ dmu):
                    break
                alpha *= 0.5
            y = Gn - G
            sy = dmu @ y
            if sy > 1e-16 * (dmu @ dmu):
                slot = order.pop(0) if len(order) == mem else len(order) if not order else \
                    next(i for i in range(mem) if i not in order)
                Sb[slot] = dmu; Yb[slot] = y
                SY[:, slot] = Sb @ y; SY[slot, :] = Yb @ dmu
                YY[:, slot] = Yb @ y; YY[slot, :] = YY[:, slot]
                order.append(slot)
            mu, G, psi = mun, Gn, psin
            self.n_dual_it += 1
        r = g + AT @ mu
        return mu, -Hmul(r)

    def _dual_lbfgsb(self, g, s, h0, U, K, mu0, pg_tol):
        A, AT = self.A, self.AT
        def Hmul(r):
            return h0 * r + U @ (K @ (U.T @ r)) if U.shape[1] else h0 * r
        def fun(mu):
            r = g + AT @ mu
            Hr = Hmul(r)
            return 0.5 * r @ Hr + mu @ s, s + A @ Hr
        res = minimize(fun, mu0, jac=True, method="L-BFGS-B", bounds=self.bounds,
                       options=dict(maxiter=20000, maxcor=self.maxcor, ftol=0.0, gtol=pg_tol))
        self.n_dual_it += res.nit
        mu = res.x
        return mu, -Hmul(g + AT @ mu)

    def solve(self, x0):
        t0 = time.time()
        self.n_eval, self.n_dual_it = 0, 0
        A, b = self.A, self.b
        x = np.asarray(x0, float); n = len(x)
        f, g = self._eval(x)
        H = LBFGSCompact(n, self.memory)
        H.gamma = np.linalg.norm(g) / np.sqrt(n)            # first model step of size ~1 per variable (unit-scaled design)
        mu = np.zeros(A.shape[0])
        history = [(self.n_eval, f, np.nan, 0.0)]
        dec_prev = None
        while self.n_eval < self.max_eval:
            h0, U, K = H.inverse_factors()
            s = np.maximum(b - A @ x, 0.0)
            gn_scale = np.linalg.norm(g, np.inf) + 1e-300
            pg = self.feas_tol if dec_prev is None else max(self.feas_tol, self.dual_rtol * min(1.0, dec_prev))
            while True:
                mu, d = self._dual(g, s, h0, U, K, mu, pg)
                Ad = A @ d                                  # ratio test: stay in P (to feas_tol)
                viol = Ad > s + self.feas_tol
                amax = 1.0 if not viol.any() else min(1.0, np.min((s[viol] + self.feas_tol) / Ad[viol]))
                if amax >= 0.9 or pg <= self.feas_tol * 1.0001:
                    break
                pg = max(self.feas_tol, 1e-3 * pg)          # step cut by the dual error on active faces: tighten
            slope = g @ d
            dec = -slope
            history[-1] = history[-1][:2] + (dec, time.time() - t0)
            if dec <= self.tol * (1 + abs(f)) or slope >= 0 or amax < 1e-12:
                break
            alpha = amax
            while True:
                xn = x + alpha * d
                fn, gn = self._eval(xn)
                if fn <= f + 1e-4 * alpha * slope + 1e-15 * abs(f) or self.n_eval >= self.max_eval:
                    break
                if alpha < 1e-10:
                    history.append((self.n_eval, f, dec, time.time() - t0))
                    return dict(x=x, f=f, nfev=self.n_eval, ndual=self.n_dual_it, history=history, maxviol=float(np.max(A @ x - b)))
                alpha *= max(0.1, min(0.5, -slope * alpha / (2 * (fn - f - slope * alpha))))
            H.update(xn - x, gn - g)
            x, f, g = xn, fn, gn
            dec_prev = dec / (1 + abs(f))
            history.append((self.n_eval, f, np.nan, time.time() - t0))
        return dict(x=x, f=f, nfev=self.n_eval, ndual=self.n_dual_it, history=history, maxviol=float(np.max(A @ x - b)))
