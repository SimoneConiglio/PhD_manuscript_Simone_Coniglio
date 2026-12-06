"""Level-set topology optimisation of the half MBB beam (compliance, volume).

After Allaire, Jouve & Toader (2004) and Challis (2010):
  * phi is stored at the FE nodes, the structure is {phi > 0};
  * ersatz material: each element gets the area fraction of {phi > 0}
    (bilinear phi sampled on a 4x4 sub-grid), with a small void stiffness;
  * the boundary moves with the normal velocity V = (strain energy density
    - lambda) by solving the Hamilton-Jacobi equation dphi/dt = V |grad phi|
    with an upwind scheme;  lambda is set by bisection so that the volume
    follows a target that decreases to VOLFRAC;
  * phi is re-initialised to a signed distance every few iterations.
No topological derivative: holes can merge or vanish but are not created.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt

from common import filter_matrix
from to_fe import MBB

EMIN = 1e-3


def initial_phi(nelx, nely, nx=8, ny=3, r=0.5):
    """Domain perforated by a regular array of holes (phi < 0 inside)."""
    X, Y = np.meshgrid(np.arange(nelx + 1), np.arange(nely + 1)[::-1])   # row 0 = top
    cc = np.cos(nx * np.pi * (X + 0.5 * nelx / nx) / nelx) * np.cos(ny * np.pi * Y / nely)
    phi = np.where(cc < r, 1.0, -1.0)       # holes around the maxima of cc
    return reinit(phi)


def reinit(phi):
    pos = phi > 0
    d = np.where(pos, distance_transform_edt(pos), -distance_transform_edt(~pos))
    return d - 0.5 * np.sign(d)        # zero level between nodes of opposite sign


_S = (np.arange(4) + 0.5) / 4           # 4x4 sub-samples of an element


def area_fraction(phi):
    """Nodal phi (nely+1, nelx+1) -> element area fraction (nely, nelx)."""
    a, b = phi[:-1, :-1], phi[:-1, 1:]   # top-left, top-right
    c, d = phi[1:, :-1], phi[1:, 1:]     # bottom-left, bottom-right
    tot = 0
    for s in _S:
        for t in _S:
            v = (1 - s) * (1 - t) * a + s * (1 - t) * b + (1 - s) * t * c + s * t * d
            tot = tot + (v > 0)
    return tot / len(_S) ** 2


def grad_norm(phi, F):
    """Godunov upwind |grad phi| for dphi/dt + F |grad phi| = 0."""
    p = np.pad(phi, 1, mode="edge")
    dxm = p[1:-1, 1:-1] - p[1:-1, :-2]
    dxp = p[1:-1, 2:] - p[1:-1, 1:-1]
    dym = p[1:-1, 1:-1] - p[:-2, 1:-1]
    dyp = p[2:, 1:-1] - p[1:-1, 1:-1]
    gp = np.sqrt(np.maximum(dxm, 0) ** 2 + np.minimum(dxp, 0) ** 2 +
                 np.maximum(dym, 0) ** 2 + np.minimum(dyp, 0) ** 2)
    gm = np.sqrt(np.minimum(dxm, 0) ** 2 + np.maximum(dxp, 0) ** 2 +
                 np.minimum(dym, 0) ** 2 + np.maximum(dyp, 0) ** 2)
    return np.where(F > 0, gp, gm)


def to_nodes(ef):
    """Element field (nely, nelx) -> nodal field (nely+1, nelx+1) by averaging."""
    p = np.pad(ef, 1, mode="edge")
    return 0.25 * (p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:])


def levelset_mbb(nelx=90, nely=30, volfrac=0.5, n_iter=120, n_ramp=40, steps=4,
                 reinit_every=5, cfl=0.5):
    fe = MBB(nelx, nely)
    H = filter_matrix(nelx, nely, 2.0)            # smoothing of the velocity
    phi = initial_phi(nelx, nely)
    v0 = area_fraction(phi).mean()
    hist = {"phi": [], "rho": [], "c": [], "v": [], "V": []}
    for it in range(n_iter):
        rho = area_fraction(phi)
        rv = rho.T.ravel()                       # top88 order
        E = EMIN + (1 - EMIN) * rv
        c, ce = fe.solve(E)
        g = H @ (E * ce)                         # strain energy density, smoothed
        g = fe.field(g)
        g = np.minimum(g / g[rho > 0.5].mean(), 4.0)
        gn = to_nodes(g)
        target = max(volfrac, v0 - (v0 - volfrac) * (it + 1) / n_ramp)

        def advance(lam, phi=phi):
            ph = phi.copy()
            V = gn - lam
            dt = cfl / (np.abs(V).max() + 1e-12)
            for _ in range(steps):
                ph = ph + dt * V * grad_norm(ph, -V)   # dphi/dt = V |grad phi|
            return ph

        l1, l2 = -5.0, 10.0
        for _ in range(40):
            lm = 0.5 * (l1 + l2)
            if area_fraction(advance(lm)).mean() > target:
                l1 = lm
            else:
                l2 = lm
        hist["phi"].append(phi.copy())
        hist["rho"].append(rho)
        hist["c"].append(c)
        hist["v"].append(float(rho.mean()))
        hist["V"].append(gn - 0.5 * (l1 + l2))
        phi = advance(0.5 * (l1 + l2))
        if (it + 1) % reinit_every == 0:
            phi = reinit(phi)
    return hist


if __name__ == "__main__":
    import time
    t = time.time()
    h = levelset_mbb()
    print(f"{time.time() - t:.1f}s", h["c"][0], h["c"][-1], h["v"][0], h["v"][-1])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(5, 1, figsize=(6, 8))
    for a, k in zip(ax[:4], [0, 10, 40, -1]):
        a.imshow(h["rho"][k], cmap="gray_r"); a.contour(h["phi"][k], [0], colors="r"); a.set_title(str(k))
    ax[4].semilogy(h["c"])
    plt.tight_layout(); plt.savefig("/tmp/claude-0/s/590471599641/scratchpad/ls.png", dpi=80)
