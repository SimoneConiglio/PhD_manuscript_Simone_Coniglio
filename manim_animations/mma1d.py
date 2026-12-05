"""1-D MMA (Svanberg 1987 with the 2007 update rules shown on slide 60)."""
import numpy as np
from scipy.optimize import minimize_scalar


def mma_1d(f, df, x0, lb=0.0, ub=1.0, n_it=10, s_init=0.5, s_dec=0.7, s_inc=1.2):
    xs = [x0]
    Ls, Us, gammas, approx = [], [], [], []
    L = U = None
    for k in range(n_it):
        x = xs[-1]
        if k < 2:
            L = x - s_init * (ub - lb)
            U = x + s_init * (ub - lb)
            g = 1.0
        else:
            sgn = (xs[-1] - xs[-2]) * (xs[-2] - xs[-3])
            g = s_dec if sgn < 0 else (s_inc if sgn > 0 else 1.0)
            L = x - g * (xs[-2] - Ls[-1])
            U = x + g * (Us[-1] - xs[-2])
        d = df(x)
        p = (U - x) ** 2 * (1.001 * max(d, 0) + 0.001 * max(-d, 0) + 1e-5 / (ub - lb))
        q = (x - L) ** 2 * (0.001 * max(d, 0) + 1.001 * max(-d, 0) + 1e-5 / (ub - lb))
        r = f(x) - p / (U - x) - q / (x - L)
        alpha = max(lb, L + 0.1 * (x - L), x - 0.5 * (ub - lb))
        beta = min(ub, U - 0.1 * (U - x), x + 0.5 * (ub - lb))
        approx_f = (lambda p, q, r, L, U: (lambda y: p / (U - y) + q / (y - L) + r))(p, q, r, L, U)
        res = minimize_scalar(approx_f, bounds=(alpha, beta), method="bounded",
                              options={"xatol": 1e-10})
        Ls.append(L); Us.append(U); gammas.append(g)
        approx.append(dict(fun=approx_f, L=L, U=U, alpha=alpha, beta=beta, x=x, xnew=res.x))
        xs.append(float(res.x))
    return xs, approx, gammas
