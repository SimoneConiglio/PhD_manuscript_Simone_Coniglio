"""
Limited-memory quasi-Newton on the exact lift, memory kept in x-space.

Outer iteration k (one evaluation of (f, grad f), plus backtracking if needed):
    1. LP pricing at x_k: Frank-Wolfe gap; stop when it certifies stationarity on P.
    2. Model  q(x) = g.(x - x_k) + 1/2 (x - x_k)^T B (x - x_k),  B = compact L-BFGS matrix (memory m),
       minimised over P through the exact lift  x(t) = x_k + sum_v phi(t)_v (v - x_k)
       (vertices released lazily by LP on grad q, L-BFGS-B on the lifted box).  This inner solve
       uses NO evaluation of f.  The vertex set is kept from one outer iteration to the next.
    3. Line search on the segment [x_k, x_hat] (inside P by convexity), Armijo backtracking.
    4. Update the curvature pairs (s, y) with Powell damping.
The curvature information lives in x-space, so adding vertices to the lift never resets it.
"""
import numpy as np
import jax, jax.numpy as jnp
try:
    import highspy
except ImportError:
    highspy = None
from scipy.optimize import minimize, linprog
from lazylift import phi

jax.config.update("jax_enable_x64", True)


def _pow2(k):
    return 1 << max(k - 1, 0).bit_length()


@jax.jit
def _model_vg_t(t, xk, D, g, gamma, W, Minv):
    """value and t-gradient of the quadratic model through the lift, and the x-space gradient."""
    def q_of_t(tt):
        d = phi(tt) @ D
        Bd = gamma * d - W @ (Minv @ (W.T @ d))
        return g @ d + 0.5 * d @ Bd, (d, Bd)
    (q, (d, Bd)), qt = jax.value_and_grad(q_of_t, has_aux=True)(t)
    return q, qt, g + Bd, d


class Pricer:
    """argmin_{v in P} c.v with a persistent HiGHS model: only the cost changes, the simplex hot-starts from the last basis."""
    def __init__(self, A, b):
        self.A, self.b = A, b
        m, n = A.shape
        if highspy is None:
            self.h = None; return
        h = highspy.Highs(); h.setOptionValue("output_flag", False)
        for k_, v_ in dict(threads=1, presolve="off", simplex_strategy=4).items():
            h.setOptionValue(k_, v_)
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = n, m
        lp.col_cost_ = np.zeros(n); lp.col_lower_ = np.full(n, -highspy.kHighsInf); lp.col_upper_ = np.full(n, highspy.kHighsInf)
        lp.row_lower_ = np.full(m, -highspy.kHighsInf); lp.row_upper_ = np.asarray(b, float)
        Ac = A.T.copy()                                    # column-wise storage
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = np.arange(0, m * n + 1, m, dtype=np.int32)
        lp.a_matrix_.index_ = np.tile(np.arange(m, dtype=np.int32), n)
        lp.a_matrix_.value_ = Ac.ravel()
        h.passModel(lp)
        self.h, self.idx = h, np.arange(n, dtype=np.int32)

    def __call__(self, c):
        if self.h is None:
            return linprog(c, A_ub=self.A, b_ub=self.b, bounds=[(None, None)] * self.A.shape[1], method="highs-ds").x
        self.h.changeColsCost(len(c), self.idx, np.asarray(c, float))
        self.h.run()
        return np.array(self.h.getSolution().col_value)


def simplex_qp(Q, c, lam, tol=1e-14, max_iter=10000):
    """min c.l + 1/2 l^T Q l  s.t. l >= 0, sum l = 1  (Q PSD), primal active set warm-started at a feasible lam."""
    k = len(c)
    lam = lam.copy()
    F = lam > 0
    reg = 1e-13 * max(np.max(np.abs(np.diag(Q))), 1e-300)
    for _ in range(max_iter):
        idx = np.flatnonzero(F); nf = len(idx)
        K = np.zeros((nf + 1, nf + 1))
        K[:nf, :nf] = Q[np.ix_(idx, idx)] + reg * np.eye(nf); K[:nf, nf] = 1; K[nf, :nf] = 1
        sol = np.linalg.solve(K, np.r_[-c[idx], 1.0])
        p = sol[:nf]
        if np.all(p >= -1e-15):
            lam[:] = 0; lam[idx] = np.maximum(p, 0)
            gr = Q @ lam + c
            nu = gr[idx] @ lam[idx]                       # = common value of the gradient on the support
            out = np.flatnonzero(~F)
            if not len(out):
                return lam
            j = out[np.argmin(gr[out])]
            if gr[j] >= nu - tol * (1 + abs(nu)):
                return lam
            F[j] = True
        else:                                             # ratio test towards p, drop the blocking index
            li = lam[idx]; neg = p < 0
            a = np.min(li[neg] / (li[neg] - p[neg]))
            lam[idx] = li + a * (p - li)
            F = lam > 1e-16
            lam[~F] = 0
    return lam


class LBFGSCompact:
    def __init__(self, n, m=10):
        self.n, self.m = n, m
        self.S, self.Y = [], []
        self.gamma = None

    def ready(self):
        return len(self.S) > 0

    def matrices(self):
        """W (n x 2m) and Minv (2m x 2m), zero padded to the full memory size (exact no-op)."""
        n, m = self.n, self.m
        W = np.zeros((n, 2 * m)); Minv = np.zeros((2 * m, 2 * m))
        k = len(self.S)
        if k:
            S, Y = np.array(self.S).T, np.array(self.Y).T
            SY = S.T @ Y
            L = np.tril(SY, -1); Dg = np.diag(np.diag(SY))
            Mid = np.block([[self.gamma * S.T @ S, L], [L.T, -Dg]])
            Mi = np.linalg.inv(Mid)
            W[:, :k] = self.gamma * S; W[:, m:m + k] = Y
            Minv[:k, :k] = Mi[:k, :k]; Minv[:k, m:m + k] = Mi[:k, k:]
            Minv[m:m + k, :k] = Mi[k:, :k]; Minv[m:m + k, m:m + k] = Mi[k:, k:]
        return W, Minv

    def inverse_factors(self):
        """H = B^{-1} = h0 I + U K U^T (Woodbury on the compact form), U n x 2k."""
        k = len(self.S)
        if not k:
            return 1.0 / self.gamma, np.zeros((self.n, 0)), np.zeros((0, 0))
        S, Y = np.array(self.S).T, np.array(self.Y).T
        SY = S.T @ Y
        L = np.tril(SY, -1); Dg = np.diag(np.diag(SY))
        Mid = np.block([[self.gamma * S.T @ S, L], [L.T, -Dg]])
        U = np.hstack([self.gamma * S, Y])
        K = np.linalg.inv(Mid - (U.T @ U) / self.gamma) / self.gamma ** 2
        return 1.0 / self.gamma, U, K

    def Bmul(self, v):
        W, Minv = self.matrices()
        return self.gamma * v - W @ (Minv @ (W.T @ v))

    def update(self, s, y):
        sy = s @ y
        if self.gamma is None:
            self.gamma = (y @ y) / sy if sy > 0 else 1.0
        Bs = self.Bmul(s); sBs = s @ Bs
        if sy < 0.2 * sBs:                                  # Powell damping keeps B positive definite
            th = 0.8 * sBs / (sBs - sy)
            y = th * y + (1 - th) * Bs; sy = s @ y
        if sy <= 1e-16 * np.linalg.norm(s) * np.linalg.norm(y):
            return
        self.S.append(s); self.Y.append(y)
        if len(self.S) > self.m:
            self.S.pop(0); self.Y.pop(0)
        self.gamma = (y @ y) / sy


class LiftSQP:
    def __init__(self, f, A, b, memory=10, gap_tol=1e-10, max_eval=5000, inner="active-set", sub_rtol=1e-3):
        self.A, self.b = np.asarray(A, float), np.asarray(b, float)
        self.inner, self.sub_rtol = inner, sub_rtol
        self.pricer = Pricer(self.A, self.b)
        self.vg = jax.jit(jax.value_and_grad(f))
        self.memory, self.gap_tol, self.max_eval = memory, gap_tol, max_eval

    def _lp(self, g):
        self.n_lp += 1
        return self.pricer(g)

    def _eval(self, x):
        fx, gx = self.vg(jnp.asarray(x)); self.n_eval += 1
        return float(fx), np.asarray(gx)

    def _subproblem_active(self, xk, g, gamma, W, Minv, V, tol):
        """Same subproblem, solved exactly in the image coordinates of the lift.
        phi maps [0,1]^k onto {lam >= 0, sum lam <= 1}; adding the anchor x_k as a column with zero direction turns this
        into the unit simplex, where the quadratic model is a small dense QP solved by an active-set method
        warm-started from the previous round (one new column per LP pricing)."""
        n = len(xk)
        Bmul = lambda X: gamma * X - (X @ W) @ Minv.T @ W.T     # rows of X times B (B symmetric)
        D = np.zeros((1, n)) if not len(V) else np.vstack([np.zeros(n), V - xk])   # row 0: anchor
        BD = Bmul(D)
        Q = D @ BD.T; c = D @ g
        lam = np.zeros(len(D)); lam[0] = 1.0
        x_hat, gq = xk.copy(), g.copy()
        for _ in range(20 * n + 50):
            v = self._lp(gq)
            gap = gq @ (x_hat - v)
            if gap <= tol:
                break
            if np.min(np.linalg.norm(D[1:] + xk - v, axis=1), initial=np.inf) > 1e-12:
                d = v - xk; bd = Bmul(d[None, :])[0]
                qn = D @ bd
                Q = np.block([[Q, qn[:, None]], [qn[None, :], np.array([[d @ bd]])]])
                c = np.r_[c, d @ g]; D = np.vstack([D, d]); BD = np.vstack([BD, bd]); lam = np.r_[lam, 0.0]
            lam = simplex_qp(Q, c, lam)
            x_hat = xk + lam @ D
            gq = g + lam @ BD
        keep = lam[1:] > 1e-14
        return x_hat, D[1:][keep] + xk

    def _subproblem(self, xk, g, gamma, W, Minv, V, tol):
        """min over P of the quadratic model, through the lazily released lift (no f evaluations)."""
        if self.inner == "active-set":
            return self._subproblem_active(xk, g, gamma, W, Minv, V, tol)
        n = len(xk)
        xkj, gj, Wj, Mj = jnp.asarray(xk), jnp.asarray(g), jnp.asarray(W), jnp.asarray(Minv)
        x_hat, gq = xk.copy(), g.copy()
        t = np.zeros(len(V))
        for _ in range(20 * n + 50):
            v = self._lp(gq)
            gap = gq @ (x_hat - v)
            if gap <= tol:
                break
            if not len(V) or np.min(np.linalg.norm(V - v, axis=1)) > 1e-12:
                V = np.vstack([V, v]) if len(V) else v[None, :]; t = np.r_[t, 0.0]
            k = len(V); K = _pow2(k)
            D = np.zeros((K, n)); D[:k] = V - xk
            Dj = jnp.asarray(D)

            def fun(tt):
                tp = np.zeros(K); tp[:k] = tt
                q, qt, _, _ = _model_vg_t(jnp.asarray(tp), xkj, Dj, gj, gamma, Wj, Mj)
                return float(q), np.asarray(qt)[:k]
            r = minimize(fun, t, jac=True, method="L-BFGS-B", bounds=[(0, 1)] * k,
                         options=dict(maxiter=5000, ftol=1e-16, gtol=1e-13))
            t = r.x
            tp = np.zeros(K); tp[:k] = t
            _, _, gq, d = _model_vg_t(jnp.asarray(tp), xkj, Dj, gj, gamma, Wj, Mj)
            gq, x_hat = np.asarray(gq), xk + np.asarray(d)
        keep = t > 1e-12                                     # persistent set: vertices carrying weight
        return x_hat, (V[keep] if len(V) else V)

    def solve(self, x0):
        self.n_eval, self.n_lp = 0, 0
        x = np.asarray(x0, float); n = len(x)
        f, g = self._eval(x)
        H = LBFGSCompact(n, self.memory)
        V = np.zeros((0, n))
        history = []
        while self.n_eval < self.max_eval:
            v = self._lp(g)
            gap = g @ (x - v)
            history.append((self.n_eval, f, gap))
            if gap <= self.gap_tol * (1 + abs(f)):
                break
            if H.ready():
                gamma, (W, Minv) = H.gamma, H.matrices()
            else:                                   # first step: scale so that the model step reaches ~ the FW vertex
                gamma = max(np.linalg.norm(g) / max(np.linalg.norm(v - x), 1e-12), 1e-12)
                W, Minv = np.zeros((n, 2 * self.memory)), np.zeros((2 * self.memory, 2 * self.memory))
            x_hat, V = self._subproblem(x, g, gamma, W, Minv, V, tol=self.sub_rtol * gap + 1e-15)
            d = x_hat - x
            slope = g @ d
            if slope >= 0:                          # model step useless (should not happen): take the FW step
                d = v - x; slope = g @ d
            if -slope <= 1e-14 * (1 + abs(f)):      # predicted decrease below round-off: converged
                break
            alpha = 1.0
            while True:
                xn = x + alpha * d
                fn, gn = self._eval(xn)
                if fn <= f + 1e-4 * alpha * slope + 1e-15 * abs(f) or self.n_eval >= self.max_eval:
                    break
                if alpha < 1e-8:                    # line search failed at round-off level: stop at x
                    return dict(x=x, f=f, nfev=self.n_eval, nlp=self.n_lp, history=history)
                alpha *= max(0.1, min(0.5, -slope * alpha / (2 * (fn - f - slope * alpha))))  # safeguarded quadratic
            H.update(xn - x, gn - g)
            x, f, g = xn, fn, gn
            V = V[np.linalg.norm(V - x, axis=1) > 1e-12] if len(V) else V   # keep the vertex set
        return dict(x=x, f=f, nfev=self.n_eval, nlp=self.n_lp, history=history)

