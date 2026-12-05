"""02 - Fully Stressed Design on bar trusses.

Slide 47 (FSD 1970).
Part 1: isostatic 2-bar truss -> converges in one iteration.
Part 2: hyperstatic 3-bar truss with two load cases -> converges to a fully
stressed design that is HEAVIER than the true minimum-weight design.
"""
import numpy as np
from manim import *
from scipy.optimize import minimize

from common import *

NODES = np.array([[-1, 0], [0, 0], [1, 0], [0, -1.0]])
P = 20.0
S_T, S_C = 20.0, -15.0       # allowable tension / compression


def truss_stress(bars, A, load_angles):
    n = len(NODES)
    K = np.zeros((2 * n, 2 * n))
    T = []
    for (i, j), a in zip(bars, A):
        d = NODES[j] - NODES[i]
        L = np.linalg.norm(d)
        c, s = d / L
        t = np.array([-c, -s, c, s])
        T.append((t, L))
        dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
        K[np.ix_(dofs, dofs)] += a / L * np.outer(t, t)
    free = [6, 7]
    S = []
    for ang in load_angles:
        F = np.zeros(2 * n)
        F[6], F[7] = P * np.cos(ang), -P * np.sin(ang)
        U = np.zeros(2 * n)
        U[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
        S.append([(t @ U[[2 * i, 2 * i + 1, 2 * j, 2 * j + 1]]) / L
                  for (i, j), (t, L) in zip(bars, T)])
    return np.array(S)


def ratio(S):
    return np.max(np.maximum(S / S_T, S / S_C), axis=0)


def run_fsd(bars, A0, angles, n_it):
    A = np.array(A0, float)
    hist = []
    for _ in range(n_it + 1):
        r = ratio(truss_stress(bars, A, angles))
        hist.append((A.copy(), r))
        A = np.maximum(A * r, 1e-3)
    return hist


def ratio_color(r):
    r = float(np.clip(r, 0, 1.6))
    if r <= 1:
        return interpolate_color(ManimColor(BLUE), ManimColor(GREEN), r ** 2)
    return interpolate_color(ManimColor(GREEN), ManimColor(RED), min(1, (r - 1) / 0.5))


class FSD(Scene):
    SCALE = 2.0

    def draw_truss(self, origin, bars, A, r, ghost=False, scale=None):
        sc = self.SCALE if scale is None else scale
        pts = [origin + sc * np.array([x, y, 0]) for x, y in NODES]
        grp = VGroup()
        for k, ((i, j), a) in enumerate(zip(bars, A)):
            col = GREY if ghost else ratio_color(r[k])
            ln = Line(pts[i], pts[j], stroke_width=(4 + 26 * a) * sc / self.SCALE, color=col)
            if ghost:
                ln.set_stroke(opacity=0.35)
            grp.add(ln)
        return grp

    def support(self, origin, scale=None):
        sc = self.SCALE if scale is None else scale
        left = origin + sc * np.array([-1.2, 0, 0])
        right = origin + sc * np.array([1.2, 0, 0])
        g = VGroup(Line(left, right, color=GREY, stroke_width=4))
        for x in np.linspace(-1.15, 1.15, 16):
            p = origin + sc * np.array([x, 0, 0])
            g.add(Line(p, p + 0.5 * sc * np.array([0.15, 0.2, 0]), color=GREY, stroke_width=2))
        return g

    def load_arrows(self, origin, angles):
        tip = origin + self.SCALE * np.array([0, -1, 0])
        g = VGroup()
        for k, ang in enumerate(angles):
            d = np.array([np.cos(ang), -np.sin(ang), 0])
            a = Arrow(tip, tip + 1.1 * d, buff=0.05, color=YELLOW, stroke_width=5)
            t = MathTex(f"P_{k + 1}" if len(angles) > 1 else "P", color=YELLOW,
                        font_size=32).next_to(a.get_end(), d, buff=0.1)
            g.add(a, t)
        return g

    def colorbar(self):
        bar = VGroup()
        n = 40
        for k in range(n):
            r = 1.5 * k / (n - 1)
            bar.add(Rectangle(width=0.12, height=0.08, fill_opacity=1,
                              stroke_width=0, fill_color=ratio_color(r)))
        bar.arrange(UP, buff=0)
        t0 = MathTex("0", font_size=24).next_to(bar, RIGHT, buff=0.1).align_to(bar, DOWN)
        t1 = MathTex(r"1\ \text{(fully stressed)}", font_size=24).next_to(bar, RIGHT, buff=0.1)
        t1.move_to(bar.get_bottom() + UP * bar.height / 1.5, coor_mask=[0, 1, 0])
        tt = MathTex(r"\sigma/\sigma_{max}", font_size=28).next_to(bar, UP, buff=0.15)
        return VGroup(bar, t0, t1, tt)

    def construct(self):
        ttl = title("Fully Stressed Design (FSD)")
        rule = MathTex(r"A_i^{(k+1)} = A_i^{(k)}\,\frac{\sigma_i^{(k)}}{\sigma_i^{max}}",
                       font_size=40).to_corner(UR, buff=0.45)
        self.add(ttl)
        self.play(Write(rule))
        cb = self.colorbar().to_corner(DR, buff=0.35).shift(UP * 0.4 + LEFT * 1.1)
        self.play(FadeIn(cb))

        # ---------------- Part 1: isostatic ----------------
        origin = np.array([-3.2, 1.3, 0])
        bars2 = [(0, 3), (2, 3)]
        ang1 = [np.pi / 3]
        hist = run_fsd(bars2, [1, 1], ang1, 3)
        sub = label("Isostatic truss: forces do not depend on A", 26, GREY)
        sub.next_to(ttl, DOWN, aligned_edge=LEFT, buff=0.3)
        sup = self.support(origin)
        tr = self.draw_truss(origin, bars2, *hist[0])
        loads = self.load_arrows(origin, ang1)
        it = label("iteration 0", 28).move_to(np.array([2.0, 0.6, 0]))
        self.play(FadeIn(sub), Create(sup), Create(tr), GrowArrow(loads[0]), Write(loads[1]), FadeIn(it))
        self.wait(0.8)
        for k in (1, 2):
            self.play(Transform(tr, self.draw_truss(origin, bars2, *hist[k])),
                      Transform(it, label(f"iteration {k}", 28).move_to(it)), run_time=1.2)
            self.wait(0.4)
        done = label("Converged in 1 iteration ✓", 30, GREEN).next_to(it, DOWN, buff=0.4)
        self.play(FadeIn(done))
        self.wait(1.5)
        self.play(*[FadeOut(m) for m in (sub, sup, tr, loads, it, done)])

        # ---------------- Part 2: hyperstatic ----------------
        bars3 = [(0, 3), (1, 3), (2, 3)]
        angs = [np.pi / 4, 3 * np.pi / 4]
        n_it = 30
        hist = run_fsd(bars3, [1, 1, 1], angs, n_it)
        Lb = np.array([np.sqrt(2), 1, np.sqrt(2)])
        W = [float(Lb @ a) for a, _ in hist]

        def cons(A):
            S = truss_stress(bars3, A, angs)
            return np.concatenate([(1 - S / S_T).ravel(), (1 - S / S_C).ravel()])
        opt = minimize(lambda A: Lb @ A, np.ones(3), method="SLSQP",
                       bounds=[(1e-3, None)] * 3,
                       constraints=[{"type": "ineq", "fun": cons}]).x
        W_opt = float(Lb @ opt)

        sub = label("Hyperstatic truss, 2 load cases: forces depend on A", 26, GREY)
        sub.next_to(ttl, DOWN, aligned_edge=LEFT, buff=0.3)
        origin = np.array([-4.5, 1.0, 0])
        self.SCALE = 1.6
        sup = self.support(origin)
        tr = self.draw_truss(origin, bars3, *hist[0])
        loads = self.load_arrows(origin, angs)
        it = label("iteration 0", 26).move_to(origin + UP * 0.45)
        self.play(FadeIn(sub), Create(sup), Create(tr), FadeIn(loads), FadeIn(it))

        axw = Axes(x_range=[0, n_it, 5], y_range=[2.2, 4.0, 0.4], x_length=4.2, y_length=2.6,
                   tips=False, axis_config={"color": GREY, "font_size": 20},
                   x_axis_config={"numbers_to_include": [0, 10, 20, 30]},
                   y_axis_config={"numbers_to_include": [2.6, 3.0, 3.4, 3.8]})
        axw.move_to(np.array([1.0, -1.25, 0]))
        xl = label("iteration", 20, GREY).next_to(axw.x_axis, DOWN, buff=0.35)
        yl = label("weight", 20, GREY).next_to(axw.y_axis, UP, buff=0.1)
        opt_line = DashedLine(axw.c2p(0, W_opt), axw.c2p(n_it, W_opt), color=YELLOW)
        opt_t = MathTex(r"W^{*}_{\text{true optimum}}", font_size=26, color=YELLOW)
        opt_t.next_to(opt_line, DOWN, buff=0.08).align_to(opt_line, RIGHT)
        self.play(Create(axw), FadeIn(xl), FadeIn(yl))
        self.play(Create(opt_line), FadeIn(opt_t))

        dots = VGroup(Dot(axw.c2p(0, W[0]), radius=0.05, color=WHITE))
        curve = VGroup()
        self.add(dots, curve)
        for k in range(1, n_it + 1):
            rt = 0.7 if k <= 4 else 0.18
            seg = Line(axw.c2p(k - 1, W[k - 1]), axw.c2p(k, W[k]), color=WHITE, stroke_width=3)
            self.play(Transform(tr, self.draw_truss(origin, bars3, *hist[k])),
                      Transform(it, label(f"iteration {k}", 26).move_to(it)),
                      Create(seg), run_time=rt, rate_func=linear)
            curve.add(seg)
        fs_t = label("FSD converges to a fully stressed design\n(middle bar vanishes) ...", 24, WHITE)
        fs_t.move_to(np.array([1.0, 1.45, 0]))
        self.play(FadeIn(fs_t))
        self.wait(1)
        # true optimum, drawn small with the same stress colours
        o2 = np.array([-6.0, -2.0, 0])
        sc2 = 0.7
        r_opt = ratio(truss_stress(bars3, opt, angs))
        opt_tr = VGroup(self.support(o2, sc2), self.draw_truss(o2, bars3, opt, r_opt, scale=sc2))
        opt_lab = label(f"true optimum  W* = {W_opt:.2f}\nmiddle bar NOT fully stressed", 20, YELLOW)
        opt_lab.next_to(opt_tr, RIGHT, buff=0.25)
        fsd_lab = label(f"FSD result  W = {W[-1]:.2f}", 22).next_to(origin + DOWN * 1.6, DOWN, buff=0.15)
        self.play(FadeOut(loads), FadeIn(opt_tr, shift=UP * 0.3), FadeIn(opt_lab), FadeIn(fsd_lab))
        gap = label(f"... which is {100 * (W[-1] / W_opt - 1):.0f}% heavier than the optimum!", 24, RED)
        gap.next_to(fs_t, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(gap))
        self.wait(3.5)
