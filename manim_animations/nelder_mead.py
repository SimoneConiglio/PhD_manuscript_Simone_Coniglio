"""Nelder-Mead with a log of every operation (used by s05 and s12)."""
import numpy as np


def nelder_mead(f, x0, step=0.6, n_it=40, tol=1e-4):
    n = len(x0)
    S = [np.array(x0, float)]
    for i in range(n):
        e = np.zeros(n); e[i] = step
        S.append(np.array(x0, float) + e)
    S = np.array(S)
    F = np.array([f(*s) for s in S])
    log = []
    nfev = n + 1
    for _ in range(n_it):
        o = np.argsort(F); S, F = S[o], F[o]
        best, worst = S[0], S[-1]
        c = S[:-1].mean(0)
        xr = c + (c - worst); fr = f(*xr); nfev += 1
        step_log = dict(simplex=S.copy(), centroid=c, xr=xr, nfev=None)
        if F[0] <= fr < F[-2]:
            S[-1], F[-1] = xr, fr; op = "reflection"
            step_log["trial"] = xr
        elif fr < F[0]:
            xe = c + 2 * (c - worst); fe = f(*xe); nfev += 1
            step_log["trial"] = xe
            if fe < fr:
                S[-1], F[-1] = xe, fe; op = "expansion"
            else:
                S[-1], F[-1] = xr, fr; op = "reflection"
        else:
            if fr < F[-1]:
                xc = c + 0.5 * (xr - c); op = "outside contraction"
            else:
                xc = c + 0.5 * (worst - c); op = "inside contraction"
            fc = f(*xc); nfev += 1
            step_log["trial"] = xc
            if fc < min(fr, F[-1]):
                S[-1], F[-1] = xc, fc
            else:
                op = "shrink"
                for i in range(1, n + 1):
                    S[i] = best + 0.5 * (S[i] - best); F[i] = f(*S[i]); nfev += 1
        step_log["op"] = op
        step_log["new"] = S.copy()
        step_log["nfev"] = nfev
        log.append(step_log)
        if np.ptp(F) < tol and np.ptp(S, axis=0).max() < 1e-3:
            break
    o = np.argsort(F)
    return log, S[o][0], F[o][0]
