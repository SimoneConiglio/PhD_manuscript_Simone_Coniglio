"""Static pictures for the DIRECT introduction slide (no animation).

Equations are rendered with LaTeX in black on white, like the equation
pictures of the MMA slides, plus a two-panel schematic (trisection of a
rectangle and the (d, f) diagram with the potentially optimal points).
Output: output/static/direct_*.png  (300 dpi, natural size = size on the slide)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from common import penalized, XR, YR
from direct_alg import direct

OUT = Path(__file__).parent / "output" / "static"
DPI = 300
plt.rcParams.update({"text.usetex": True, "font.family": "serif",
                     "text.latex.preamble": r"\usepackage{amsmath,amssymb}"})

EQS = {
    "problem": r"$\displaystyle \min_{\{x\}}\; o(\{x\}) \quad \text{s.t.}\quad \{l_b\}\le\{x\}\le\{u_b\}"
               r"\qquad \bar{x}_i=\frac{x_i-l_{b,i}}{u_{b,i}-l_{b,i}}\in[0,1]$",
    "bound": r"$\displaystyle \begin{aligned}&|o(\{x\})-o(\{c_i\})|\le K\,\|\{x\}-\{c_i\}\|\\[2pt]"
             r"&\Longrightarrow\quad o(\{x\})\ \ge\ o(\{c_i\})-K\,d_i\qquad \forall \{x\}\in R_i\end{aligned}$",
    "po": r"$\displaystyle \exists\,\tilde K>0:\quad\begin{cases}"
          r"o(\{c_j\})-\tilde K\,d_j\ \le\ o(\{c_i\})-\tilde K\,d_i & \forall\, i\\[4pt]"
          r"o(\{c_j\})-\tilde K\,d_j\ \le\ o_{\min}-\varepsilon\,|o_{\min}| &"
          r"\end{cases}$",
    "divide": r"$\displaystyle \begin{aligned}&\{c\}\pm\delta\,\{e_i\},\qquad \delta=\tfrac{1}{3}\,\max_k s_k\\[2pt]"
              r"&w_i=\min\big(o(\{c\}+\delta\{e_i\}),\,o(\{c\}-\delta\{e_i\})\big)\end{aligned}$",
}


def eq_png(name, tex, size=15):
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=size)
    fig.savefig(OUT / f"direct_{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.08,
                facecolor="white")
    plt.close(fig)


def schematic():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 2.45), gridspec_kw={"width_ratios": [1, 1.25]})
    fig.patch.set_facecolor("white")
    # (a) one division of the unit square
    for x0 in (0, 1 / 3, 2 / 3):
        a1.add_patch(Rectangle((x0, 0), 1 / 3, 1, fill=False, lw=1.2))
    a1.add_patch(Rectangle((1 / 3, 0), 1 / 3, 1, fc="#CFAB55", alpha=0.35, lw=0))
    for y0 in (1 / 3, 2 / 3):
        a1.plot([1 / 3, 2 / 3], [y0, y0], "k--", lw=0.9)
    a1.plot([0.5], [0.5], "ko", ms=5)
    a1.plot([1 / 6, 5 / 6], [0.5, 0.5], "o", color="#1f6fd1", ms=5)
    a1.plot([0.5, 0.5], [1 / 6, 5 / 6], "o", color="#1f6fd1", ms=5, mfc="white")
    a1.annotate("", xy=(5 / 6, 0.08), xytext=(0.5, 0.08), arrowprops=dict(arrowstyle="<->", lw=0.9))
    a1.text(2 / 3, 0.11, r"$\delta$", ha="center", fontsize=11)
    a1.text(0.53, 0.56, r"$\{c\}$", fontsize=10)
    a1.set_xlim(-0.02, 1.02); a1.set_ylim(-0.02, 1.02); a1.set_aspect("equal"); a1.axis("off")
    a1.set_title(r"1 rectangle $\rightarrow$ 3 (then 3 again)", fontsize=9)
    # (b) (d, f) diagram after a few iterations of the real run
    log, _, _ = direct(penalized, [XR[0], YR[0]], [XR[1], YR[1]], n_iter=6)
    e = log[5]
    d, f = np.asarray(e["d"]), np.clip(np.asarray(e["f"]), -1.2, 1.2)
    a2.plot(d, f, "o", color="0.6", ms=3.5)
    h = e["hull"]
    a2.plot(d[h], f[h], "-", color="#CFAB55", lw=1.8)
    a2.plot(d[e["po"]], f[e["po"]], "o", color="#CFAB55", mec="k", mew=0.6, ms=6)
    # one supporting line of slope K
    j = e["po"][len(e["po"]) // 2]
    K = 2.5
    xx = np.array([0, d.max() * 1.05])
    a2.plot(xx, f[j] + K * (xx - d[j]), "k--", lw=0.8)
    a2.text(xx[1], f[j] + K * (xx[1] - d[j]), r"slope $\tilde K$", fontsize=9, ha="right", va="bottom")
    a2.set_xlabel(r"half diagonal $d_i$", fontsize=10)
    a2.set_ylabel(r"$o(\{c_i\})$", fontsize=10)
    a2.set_title(r"potentially optimal = lower-right hull", fontsize=9)
    a2.tick_params(labelsize=8)
    a2.set_xlim(0, d.max() * 1.05)
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "direct_schematic.png", dpi=DPI, facecolor="white", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for k, v in EQS.items():
        eq_png(k, v)
    schematic()
    for p in sorted(OUT.glob("direct_*.png")):
        from PIL import Image
        w, h = Image.open(p).size
        print(p.name, f"{w / DPI:.2f} x {h / DPI:.2f} in")
