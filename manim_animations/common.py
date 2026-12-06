"""Shared style, test problems and numerical helpers for the course animations.

All scenes import from here so that colours, fonts and the 2-D "landscape"
problem are identical across the algorithm GIFs.
"""
from __future__ import annotations

import io

import numpy as np
from manim import (
    Axes, ImageMobject, Text, MathTex, VGroup, config, UP, LEFT, DOWN, RIGHT,
    WHITE,
)
from manim.utils.color import ManimColor
from PIL import Image

# --------------------------------------------------------------------------
# Style (matches the dark Arial deck)
# --------------------------------------------------------------------------
BG = "#1E2226"
FONT = "Liberation Sans"          # metric-compatible with Arial
TITLE_COLOR = WHITE
GREY = "#9AA0A6"
BLUE = "#4FA3E0"
RED = "#E5534B"
GREEN = "#57C46B"
ORANGE = "#F0A030"
YELLOW = "#F2D45C"
PURPLE = "#B07CE8"
CYAN = "#4FD1C5"

config.background_color = BG


def title(text: str, size: float = 34) -> Text:
    """Slide-like title in the upper-left corner."""
    t = Text(text.upper(), font=FONT, font_size=size, color=TITLE_COLOR)
    return t.to_corner(UP + LEFT, buff=0.4)


def label(text: str, size: float = 24, color=WHITE) -> Text:
    return Text(text, font=FONT, font_size=size, color=color)


# --------------------------------------------------------------------------
# 2-D "landscape" test problem: one local + one global minimum and a
# constraint that cuts off the lower-right corner of the design space.
# --------------------------------------------------------------------------
XR = (-3.0, 3.0)
YR = (-3.0, 3.0)
X_GLOBAL_GUESS = (0.9, 1.1)
X_LOCAL_GUESS = (-1.5, -1.2)


def obj(x, y):
    return (0.08 * (x ** 2 + y ** 2)
            - 1.6 * np.exp(-((x - 1.5) ** 2 + (y - 1.2) ** 2) / 1.0)
            - 1.0 * np.exp(-((x + 1.5) ** 2 + (y + 1.2) ** 2) / 0.7)
            + 0.15 * np.sin(1.3 * x) * np.cos(1.1 * y))


def con(x, y):
    """g(x, y) <= 0 is feasible."""
    return x - 1.0 - 0.15 * (y - 1.0) ** 2


def penalized(x, y, w=40.0):
    return obj(x, y) + w * np.maximum(0.0, con(x, y)) ** 2


def obj_grad(x, y, h=1e-6):
    return np.array([(penalized(x + h, y) - penalized(x - h, y)) / (2 * h),
                     (penalized(x, y + h) - penalized(x, y - h)) / (2 * h)])


def find_minima():
    from scipy.optimize import minimize
    out = []
    for g in (X_GLOBAL_GUESS, X_LOCAL_GUESS):
        r = minimize(lambda v: penalized(*v), g, method="BFGS")
        out.append(r.x)
    return out  # [global, local]


def landscape_image(func=obj, xr=XR, yr=YR, n=500, levels=26,
                    cmap="viridis", show_con=True, alpha=1.0) -> Image.Image:
    """Filled-contour picture of func, without any margin, for use as an
    ImageMobject stretched over manim Axes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = np.linspace(*xr, n)
    ys = np.linspace(*yr, n)
    X, Y = np.meshgrid(xs, ys)
    Z = func(X, Y)
    fig = plt.figure(figsize=(6, 6 * (yr[1] - yr[0]) / (xr[1] - xr[0])), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=alpha)
    ax.contour(X, Y, Z, levels=levels, colors="k", linewidths=0.35, alpha=0.35)
    if show_con:
        G = con(X, Y)
        ax.contourf(X, Y, G, levels=[0, 1e9], colors=["#000000"], alpha=0.55)
        ax.contourf(X, Y, G, levels=[0, 1e9], colors="none", hatches=["///"])
        ax.contour(X, Y, G, levels=[0], colors=[RED], linewidths=2.5)
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


def landscape_axes(width=6.2, height=6.2, with_labels=True, xr=XR, yr=YR):
    """Axes plus the contour image placed exactly under them."""
    ax = Axes(x_range=[xr[0], xr[1], 1], y_range=[yr[0], yr[1], 1],
              x_length=width, y_length=height, tips=False,
              axis_config={"color": GREY, "stroke_opacity": 0,
                           "include_ticks": False})
    img = ImageMobject(np.array(landscape_image(xr=xr, yr=yr)))
    img.stretch_to_fit_width(width)
    img.stretch_to_fit_height(height)
    img.move_to(ax.c2p((xr[0] + xr[1]) / 2, (yr[0] + yr[1]) / 2))
    from manim import Rectangle
    frame = Rectangle(width=width, height=height, color=GREY, stroke_width=1.5).move_to(img)
    grp = [img, ax, frame]
    if with_labels:
        lx = MathTex("x_1", font_size=30, color=GREY).next_to(frame, DOWN, buff=0.1)
        ly = MathTex("x_2", font_size=30, color=GREY).next_to(frame, LEFT, buff=0.1)
        grp += [lx, ly]
    return ax, img, grp


# --------------------------------------------------------------------------
# Image helper for density fields
# --------------------------------------------------------------------------
def density_rgba(rho, cmap="gray_r", vmin=0.0, vmax=1.0):
    """2-D array (rows = y from top) -> uint8 RGBA, black = solid."""
    import matplotlib
    cm = matplotlib.colormaps[cmap]
    a = np.clip((rho - vmin) / (vmax - vmin), 0, 1)
    return (cm(a) * 255).astype(np.uint8)


def density_mobject(rho, width, cmap="gray_r"):
    from manim import RESAMPLING_ALGORITHMS
    im = ImageMobject(density_rgba(rho, cmap))
    im.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    im.stretch_to_fit_width(width)
    im.stretch_to_fit_height(width * rho.shape[0] / rho.shape[1])
    return im


# --------------------------------------------------------------------------
# Compact SIMP solver for the MBB beam (after Andreassen et al., top88)
# --------------------------------------------------------------------------
def _ke():
    E, nu = 1.0, 0.3
    k = np.array([1 / 2 - nu / 6, 1 / 8 + nu / 8, -1 / 4 - nu / 12, -1 / 8 + 3 * nu / 8,
                  -1 / 4 + nu / 12, -1 / 8 - nu / 8, nu / 6, 1 / 8 - 3 * nu / 8])
    KE = E / (1 - nu ** 2) * np.array([
        [k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
        [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
        [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
        [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
        [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
        [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
        [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
        [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]]])
    return KE


def filter_matrix(nelx, nely, rmin):
    import scipy.sparse as sp
    if rmin <= 0:
        return sp.identity(nelx * nely, format="csr")
    r = int(np.ceil(rmin)) - 1
    iH, jH, sH = [], [], []
    for i1 in range(nelx):
        for j1 in range(nely):
            e1 = i1 * nely + j1
            for i2 in range(max(i1 - r, 0), min(i1 + r + 1, nelx)):
                for j2 in range(max(j1 - r, 0), min(j1 + r + 1, nely)):
                    e2 = i2 * nely + j2
                    w = max(0.0, rmin - np.hypot(i1 - i2, j1 - j2))
                    if w > 0:
                        iH.append(e1); jH.append(e2); sH.append(w)
    H = sp.coo_matrix((sH, (iH, jH)), shape=(nelx * nely, nelx * nely)).tocsr()
    Hs = np.asarray(H.sum(1)).ravel()
    return sp.diags(1 / Hs) @ H


def heaviside(xt, beta, eta=0.5):
    if beta <= 0:
        return xt.copy(), np.ones_like(xt)
    d = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    xp = (np.tanh(beta * eta) + np.tanh(beta * (xt - eta))) / d
    dx = beta * (1 - np.tanh(beta * (xt - eta)) ** 2) / d
    return xp, dx


def simp_mbb(nelx=90, nely=30, volfrac=0.5, schedule=None, rmin=2.0,
             move=0.2, record=True):
    """Half MBB beam, compliance minimisation, OC update.

    schedule: list of (n_iter, p, beta).  beta = 0 means no projection.
    Returns dict with 'frames' (list of nely x nelx physical densities),
    'c', 'v', 'p', 'beta' histories.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    if schedule is None:
        schedule = [(60, 3.0, 0)]
    Emin, E0 = 1e-9, 1.0
    KE = _ke()
    ndof = 2 * (nelx + 1) * (nely + 1)
    nodenrs = np.arange((nelx + 1) * (nely + 1)).reshape(nelx + 1, nely + 1).T
    edofVec = (2 * nodenrs[:-1, :-1] + 2).T.ravel()
    edofMat = edofVec[:, None] + np.array(
        [0, 1, 2 * nely + 2, 2 * nely + 3, 2 * nely, 2 * nely + 1, -2, -1])
    iK = np.kron(edofMat, np.ones((8, 1))).ravel().astype(int)
    jK = np.kron(edofMat, np.ones((1, 8))).ravel().astype(int)
    F = np.zeros(ndof); F[1] = -1.0
    fixed = np.union1d(np.arange(0, 2 * (nely + 1), 2), [ndof - 1])
    free = np.setdiff1d(np.arange(ndof), fixed)
    H = filter_matrix(nelx, nely, rmin)

    x = volfrac * np.ones(nelx * nely)
    hist = {"frames": [], "c": [], "v": [], "p": [], "beta": []}
    for n_it, penal, beta in schedule:
        for _ in range(n_it):
            xt = H @ x
            xp, dxp = heaviside(xt, beta)
            sK = (KE.ravel()[None, :] * (Emin + xp[:, None] ** penal * (E0 - Emin))).ravel()
            K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
            K = (K + K.T) / 2
            U = np.zeros(ndof)
            U[free] = spsolve(K[free][:, free], F[free])
            ce = np.einsum("ij,jk,ik->i", U[edofMat], KE, U[edofMat])
            c = float(((Emin + xp ** penal * (E0 - Emin)) * ce).sum())
            dc = -penal * (E0 - Emin) * xp ** (penal - 1) * ce
            dv = np.ones_like(x)
            dc = H.T @ (dc * dxp)
            dv = H.T @ (dv * dxp)
            if record:
                hist.setdefault("sens", []).append((-dc).reshape(nelx, nely).T.copy())
            l1, l2 = 0.0, 1e9
            while (l2 - l1) / (l1 + l2 + 1e-30) > 1e-4:
                lm = 0.5 * (l1 + l2)
                xn = np.clip(x * np.sqrt(np.maximum(-dc, 1e-30) / dv / lm),
                             np.maximum(0, x - move), np.minimum(1, x + move))
                xpn, _ = heaviside(H @ xn, beta)
                if xpn.mean() > volfrac:
                    l1 = lm
                else:
                    l2 = lm
            x = xn
            if record:
                xpp, _ = heaviside(H @ x, beta)
                hist["frames"].append(xpp.reshape(nelx, nely).T.copy())
                hist["c"].append(c)
                hist["v"].append(float(xpp.mean()))
                hist["p"].append(penal)
                hist["beta"].append(beta)
    hist["x"] = x
    return hist


def mirror(frame):
    """Half MBB -> full beam (mirror about the left symmetry edge)."""
    return np.hstack([frame[:, ::-1], frame])


# --------------------------------------------------------------------------
# Small 2-D plot with axes on the bottom/left edges (manim's Axes always
# crosses at 0, which is not what we want for convergence histories).
# --------------------------------------------------------------------------
class PlotBox(VGroup):
    def __init__(self, x_range, y_range, width=4.5, height=2.6, x_ticks=(), y_ticks=(),
                 x_label="", y_label="", font_size=20, fmt="{:g}", log_y=False, **kw):
        super().__init__(**kw)
        from manim import Line, VGroup as VG, Text as T, MathTex as MT, ORIGIN
        self.x0, self.x1 = x_range
        self.y0, self.y1 = y_range
        self.w, self.h = width, height
        self.log_y = log_y
        self.origin_pt = np.array([0.0, 0.0, 0.0])
        self.axes = VG(Line([0, 0, 0], [width, 0, 0], color=GREY, stroke_width=2),
                       Line([0, 0, 0], [0, height, 0], color=GREY, stroke_width=2))
        self.add(self.axes)
        self.ticks = VG()
        for xt in x_ticks:
            p = self._raw(xt, self.y0)
            self.ticks.add(Line(p, p + DOWN * 0.08, color=GREY, stroke_width=2))
            self.ticks.add(MT(fmt.format(xt), font_size=font_size, color=GREY).next_to(p, DOWN, buff=0.12))
        for yt in y_ticks:
            p = self._raw(self.x0, yt)
            self.ticks.add(Line(p, p + LEFT * 0.08, color=GREY, stroke_width=2))
            self.ticks.add(MT(fmt.format(yt) if not log_y else f"10^{{{int(np.log10(yt))}}}",
                              font_size=font_size, color=GREY).next_to(p, LEFT, buff=0.12))
        self.add(self.ticks)
        if x_label:
            self.xl = T(x_label, font=FONT, font_size=font_size, color=GREY)
            self.xl.next_to(self.axes[0], DOWN, buff=0.45)
            self.add(self.xl)
        if y_label:
            self.yl = T(y_label, font=FONT, font_size=font_size, color=GREY)
            self.yl.next_to(self.axes[1], UP, buff=0.12).align_to(self.axes[1], LEFT)
            self.add(self.yl)

    def _raw(self, x, y):
        fx = (x - self.x0) / (self.x1 - self.x0)
        if self.log_y:
            fy = (np.log10(y) - np.log10(self.y0)) / (np.log10(self.y1) - np.log10(self.y0))
        else:
            fy = (y - self.y0) / (self.y1 - self.y0)
        return self.origin_pt + np.array([fx * self.w, fy * self.h, 0.0])

    def c2p(self, x, y):
        # origin of the box follows the mobject when it is moved
        o = self.axes[0].get_start()
        return o + self._raw(x, y) - self.origin_pt
