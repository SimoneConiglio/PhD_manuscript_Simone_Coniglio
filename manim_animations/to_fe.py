"""Shared finite-element model of the half MBB beam (Q4 elements, unit size)
and a compact one-constraint MMA, used by the level-set and feature-based
animations (the SIMP animations use common.simp_mbb).

Element numbering follows top88: element e = i * nely + j (i: column, j: row
from the top).  Fields are returned as (nely, nelx) arrays, row 0 at the top.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from common import _ke

KE = _ke()


class MBB:
    """Half MBB beam: symmetry on the left edge, roller at the bottom right,
    unit load down at the top left corner."""

    def __init__(self, nelx=90, nely=30):
        self.nelx, self.nely = nelx, nely
        self.ndof = 2 * (nelx + 1) * (nely + 1)
        nodenrs = np.arange((nelx + 1) * (nely + 1)).reshape(nelx + 1, nely + 1).T
        edofVec = (2 * nodenrs[:-1, :-1] + 2).T.ravel()
        self.edofMat = edofVec[:, None] + np.array(
            [0, 1, 2 * nely + 2, 2 * nely + 3, 2 * nely, 2 * nely + 1, -2, -1])
        self.iK = np.kron(self.edofMat, np.ones((8, 1))).ravel().astype(int)
        self.jK = np.kron(self.edofMat, np.ones((1, 8))).ravel().astype(int)
        self.F = np.zeros(self.ndof)
        self.F[1] = -1.0
        fixed = np.union1d(np.arange(0, 2 * (nely + 1), 2), [self.ndof - 1])
        self.free = np.setdiff1d(np.arange(self.ndof), fixed)
        # element centres (x to the right, y up, origin bottom-left)
        i, j = np.meshgrid(np.arange(nelx), np.arange(nely), indexing="ij")
        self.xc = (i + 0.5).ravel()
        self.yc = (nely - j - 0.5).ravel()

    def solve(self, E):
        """E: element Young moduli (top88 order).  Returns compliance and the
        element energies ce = u_e^T k0 u_e (for unit modulus)."""
        sK = (KE.ravel()[None, :] * E[:, None]).ravel()
        K = sp.coo_matrix((sK, (self.iK, self.jK)), shape=(self.ndof, self.ndof)).tocsc()
        K = (K + K.T) / 2
        U = np.zeros(self.ndof)
        U[self.free] = spsolve(K[self.free][:, self.free], self.F[self.free])
        ce = np.einsum("ij,jk,ik->i", U[self.edofMat], KE, U[self.edofMat])
        return float((E * ce).sum()), ce

    def field(self, v):
        """top88-ordered element vector -> (nely, nelx) image, row 0 on top."""
        return v.reshape(self.nelx, self.nely).T


class MMA:
    """Method of Moving Asymptotes (Svanberg 1987) for
    min f(x)  s.t.  g(x) <= 0,  0 <= x <= 1  (a single constraint).
    The convex separable subproblem is solved through its 1-D dual."""

    def __init__(self, n, move=0.1):
        self.n, self.move = n, move
        self.x1 = self.x2 = None
        self.low = self.upp = None
        self.k = 0

    def update(self, x, df, g, dg):
        n, k = self.n, self.k
        if k < 2:
            self.low = x - 0.5
            self.upp = x + 0.5
        else:
            s = (x - self.x1) * (self.x1 - self.x2)
            gam = np.where(s > 0, 1.2, np.where(s < 0, 0.7, 1.0))
            self.low = x - gam * (self.x1 - self.low)
            self.upp = x + gam * (self.upp - self.x1)
            self.low = np.clip(self.low, x - 10, x - 0.01)
            self.upp = np.clip(self.upp, x + 0.01, x + 10)
        alpha = np.maximum.reduce([np.zeros(n), self.low + 0.1 * (x - self.low), x - self.move])
        beta = np.minimum.reduce([np.ones(n), self.upp - 0.1 * (self.upp - x), x + self.move])
        ux, xl = self.upp - x, x - self.low

        def pq(d):
            p = ux ** 2 * (1.001 * np.maximum(d, 0) + 0.001 * np.maximum(-d, 0) + 1e-5)
            q = xl ** 2 * (0.001 * np.maximum(d, 0) + 1.001 * np.maximum(-d, 0) + 1e-5)
            return p, q
        p0, q0 = pq(df)
        p1, q1 = pq(dg)
        b = -g + (p1 / ux + q1 / xl).sum()

        def xstar(lam):
            P, Q = p0 + lam * p1, q0 + lam * q1
            xs = (np.sqrt(P) * self.low + np.sqrt(Q) * self.upp) / (np.sqrt(P) + np.sqrt(Q))
            return np.clip(xs, alpha, beta)

        def gsub(xs):
            return (p1 / (self.upp - xs) + q1 / (xs - self.low)).sum() - b

        if gsub(xstar(0.0)) <= 0:
            xn = xstar(0.0)
        else:
            l1, l2 = 0.0, 1.0
            while gsub(xstar(l2)) > 0:
                l2 *= 2
            for _ in range(80):
                lm = 0.5 * (l1 + l2)
                if gsub(xstar(lm)) > 0:
                    l1 = lm
                else:
                    l2 = lm
            xn = xstar(l2)
        self.x2, self.x1 = self.x1 if self.x1 is not None else x.copy(), x.copy()
        self.k += 1
        return xn
