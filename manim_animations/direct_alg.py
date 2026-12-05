"""DIRECT (DIviding RECTangles, Jones et al. 1993) with a log of every
iteration, on a box domain.  Used by s13_direct.py.

The algorithm works in the unit hypercube.  A rectangle is stored as
(center, side lengths, f(center)).  At each iteration the potentially
optimal rectangles (lower-right convex hull of the points (d, f), d = half
diagonal) are trisected along their longest sides.
"""
import numpy as np


def _hull_po(d, f, eps=1e-4):
    """Indices of potentially optimal rectangles."""
    fmin = f.min()
    # best rectangle for every distinct size
    sizes = np.unique(np.round(d, 12))
    cand = []
    for s in sizes:
        idx = np.where(np.isclose(d, s))[0]
        cand.append(idx[np.argmin(f[idx])])
    cand = np.array(sorted(cand, key=lambda i: d[i]))
    # keep sizes >= size of the rectangle holding fmin
    i_min = cand[np.argmin(f[cand])]
    cand = cand[d[cand] >= d[i_min] - 1e-15]
    # lower-right convex hull (monotone chain)
    hull = []
    for i in cand:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            cross = (d[b] - d[a]) * (f[i] - f[a]) - (f[b] - f[a]) * (d[i] - d[a])
            if cross <= 0:
                hull.pop()
            else:
                break
        hull.append(i)
    # epsilon condition (sufficient improvement)
    po = []
    for k, i in enumerate(hull):
        if k + 1 < len(hull):
            j = hull[k + 1]
            K = (f[j] - f[i]) / (d[j] - d[i])
            if f[i] - K * d[i] > fmin - eps * abs(fmin) and k > 0:
                continue
        po.append(i)
    return po, hull


def direct(func, lb, ub, n_iter=20):
    lb = np.asarray(lb, float); ub = np.asarray(ub, float)
    n = len(lb)
    F = lambda u: func(*(lb + u * (ub - lb)))
    C = [np.full(n, 0.5)]
    S = [np.ones(n)]
    Fv = [F(C[0])]
    nfev = 1
    log = []
    for it in range(n_iter):
        Ca, Sa, Fa = np.array(C), np.array(S), np.array(Fv)
        d = 0.5 * np.linalg.norm(Sa, axis=1)
        po, hull = _hull_po(d, Fa)
        entry = dict(centers=Ca.copy(), sides=Sa.copy(), f=Fa.copy(), d=d, po=list(po), hull=list(hull))
        for i in po:
            c, s = C[i].copy(), S[i].copy()
            dims = np.where(np.isclose(s, s.max()))[0]
            delta = s.max() / 3
            samples = {}
            for k in dims:
                e = np.zeros(n); e[k] = delta
                samples[k] = ((c + e, F(c + e)), (c - e, F(c - e)))
                nfev += 2
            order = sorted(dims, key=lambda k: min(samples[k][0][1], samples[k][1][1]))
            for k in order:
                s[k] = delta
                for cc, ff in samples[k]:
                    C.append(cc); S.append(s.copy()); Fv.append(ff)
            S[i] = s.copy()
        entry["nfev"] = nfev
        log.append(entry)
    Ca, Sa, Fa = np.array(C), np.array(S), np.array(Fv)
    log.append(dict(centers=Ca, sides=Sa, f=Fa, d=0.5 * np.linalg.norm(Sa, axis=1),
                    po=[], hull=[], nfev=nfev))
    ib = np.argmin(Fa)
    return log, lb + Ca[ib] * (ub - lb), Fa[ib]
