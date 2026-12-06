"""Feature-based (geometry projection / moving morphable bars) topology
optimisation of the half MBB beam.

After Norato et al. (2015) and Zhang et al. (MMC, 2016):
  * the design is a set of bars (capsules), each described by 5 geometric
    variables: its end points (x1, y1), (x2, y2) and its width w;
  * each bar is projected onto the fixed FE mesh: rho_i = H((w/2 - d - 0.5)/r)
    with d the distance from the element centre to the bar axis, and the bars
    are combined with rho = 1 - prod(1 - rho_i);
  * SIMP stiffness E = Emin + rho^3, compliance minimised under a volume
    constraint with MMA (to_fe.MMA); the sensitivities are the SIMP ones
    chained with d rho_i / d(bar variables).
"""
import numpy as np

from to_fe import MBB, MMA

EMIN, PEN, R = 1e-6, 3.0, 0.8
WMAX = 6.0


def seg_dist(xc, yc, b):
    x1, y1, x2, y2 = b[:4]
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy + 1e-12
    t = np.clip(((xc - x1) * dx + (yc - y1) * dy) / L2, 0, 1)
    return np.hypot(xc - x1 - t * dx, yc - y1 - t * dy)


def bar_rho(xc, yc, b):
    return 0.5 + 0.5 * np.tanh((b[4] / 2 - seg_dist(xc, yc, b) - 0.5) / R)


def initial_bars(nelx, nely, ncx=5, ncy=2, w=3.0):
    """X-shaped pairs of bars in a regular array of cells."""
    bars = []
    sx, sy = nelx / ncx, nely / ncy
    m = 0.15
    for i in range(ncx):
        for j in range(ncy):
            x0, y0 = i * sx, j * sy
            bars.append([x0 + m * sx, y0 + m * sy, x0 + (1 - m) * sx, y0 + (1 - m) * sy, w])
            bars.append([x0 + m * sx, y0 + (1 - m) * sy, x0 + (1 - m) * sx, y0 + m * sy, w])
    return np.array(bars, float)


def project(fe, bars):
    rhos = np.array([bar_rho(fe.xc, fe.yc, b) for b in bars])
    rho = 1 - np.prod(1 - rhos, axis=0)
    return rho, rhos


def features_mbb(nelx=90, nely=30, volfrac=0.4, n_iter=150, move=0.02):
    fe = MBB(nelx, nely)
    bars = initial_bars(nelx, nely)
    nb = len(bars)
    scale = np.tile([nelx, nely, nelx, nely, WMAX], nb)
    lo = np.tile([0, 0, 0, 0, 0], nb).astype(float)
    x = (bars.ravel() - lo) / scale
    mma = MMA(len(x), move=move)
    hist = {"bars": [], "rho": [], "c": [], "v": []}
    h = 1e-3
    for it in range(n_iter):
        bars = (lo + x * scale).reshape(nb, 5)
        rho, rhos = project(fe, bars)
        E = EMIN + (1 - EMIN) * rho ** PEN
        c, ce = fe.solve(E)
        dc_drho = -PEN * (1 - EMIN) * rho ** (PEN - 1) * ce
        dv_drho = np.ones_like(rho) / rho.size
        hist["bars"].append(bars.copy())
        hist["rho"].append(fe.field(rho).copy())
        hist["c"].append(c)
        hist["v"].append(float(rho.mean()))
        dc = np.zeros(len(x))
        dv = np.zeros(len(x))
        for i in range(nb):
            others = np.prod(np.delete(1 - rhos, i, axis=0), axis=0)   # d rho / d rho_i
            for k in range(5):
                bp, bm = bars[i].copy(), bars[i].copy()
                bp[k] += h; bm[k] -= h
                dri = (bar_rho(fe.xc, fe.yc, bp) - bar_rho(fe.xc, fe.yc, bm)) / (2 * h)
                drho = others * dri * scale[5 * i + k]
                dc[5 * i + k] = dc_drho @ drho
                dv[5 * i + k] = dv_drho @ drho
        c0 = hist["c"][0]
        x = mma.update(x, dc / c0, rho.mean() / volfrac - 1, dv / volfrac)
    return hist


if __name__ == "__main__":
    import time
    t = time.time()
    hh = features_mbb()
    print(f"{time.time() - t:.1f}s", hh["c"][0], hh["c"][-1], hh["v"][0], hh["v"][-1])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(5, 1, figsize=(6, 8))
    for a, k in zip(ax[:4], [0, 20, 60, -1]):
        a.imshow(hh["rho"][k], cmap="gray_r", extent=[0, 90, 0, 30])
        for b in hh["bars"][k]:
            a.plot([b[0], b[2]], [b[1], b[3]], "r-", lw=0.8)
        a.set_title(str(k))
    ax[4].semilogy(hh["c"])
    plt.tight_layout(); plt.savefig("/tmp/claude-0/s/590471599641/scratchpad/ft.png", dpi=80)
