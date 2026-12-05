"""06b - MMA approximation of a constraint for growing asymptote distance.

Slide 59.  g(x, y) = x^2/a^2 + y^2/b^2 - 1 <= 0 is approximated at
(x_k, y_k) with  U - x_k = x_k - L = Delta  in both directions.
Small Delta: conservative (small, safe region).  Large Delta: tends to the
linearisation, which is NOT conservative for a convex constraint.
"""
import numpy as np
import contourpy
from manim import *

from common import *

A, B = 0.55, 0.27
XK = 0.30
YK = B * np.sqrt(1 - (XK / A) ** 2)
XR, YR = (0.0, 0.65), (0.0, 0.32)


def g(x, y):
    return x ** 2 / A ** 2 + y ** 2 / B ** 2 - 1


def dg():
    return np.array([2 * XK / A ** 2, 2 * YK / B ** 2])


def g_mma(x, y, delta):
    d = dg()
    U = np.array([XK, YK]) + delta
    L = np.array([XK, YK]) - delta
    p = (U - [XK, YK]) ** 2 * np.maximum(d, 0)
    q = ([XK, YK] - L) ** 2 * np.maximum(-d, 0)
    r = g(XK, YK) - (p / (U - [XK, YK]) + q / ([XK, YK] - L)).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        val = (r + p[0] / (U[0] - x) + q[0] / (x - L[0])
               + p[1] / (U[1] - y) + q[1] / (y - L[1]))
    inside = (x > L[0]) & (x < U[0]) & (y > L[1]) & (y < U[1])
    return np.where(inside, val, 1e3)


def region_polys(func, n=260):
    xs = np.linspace(*XR, n)
    ys = np.linspace(*YR, n)
    X, Y = np.meshgrid(xs, ys)
    Z = func(X, Y)
    gen = contourpy.contour_generator(xs, ys, Z, fill_type="OuterOffset")
    pts, offs = gen.filled(-1e9, 0.0)
    polys = []
    for P, O in zip(pts, offs):
        polys.append(P[O[0]:O[1]])
    return polys


class MMAConstraint(Scene):
    def construct(self):
        ttl = title("MMA: approximating a constraint")
        self.add(ttl)
        box = PlotBox(list(XR), list(YR), width=7.2, height=4.4,
                      x_ticks=[0, 0.2, 0.4, 0.6], y_ticks=[0, 0.1, 0.2, 0.3],
                      x_label="x", y_label="y")
        box.move_to(DOWN * 0.5).to_edge(LEFT, buff=0.8)
        self.play(FadeIn(box))

        def polys_mob(func, color, opacity, stroke=0):
            g_ = VGroup()
            for P in region_polys(func):
                if len(P) < 3:
                    continue
                g_.add(Polygon(*[box.c2p(x, y) for x, y in P], fill_color=color,
                               fill_opacity=opacity, stroke_width=stroke, stroke_color=color))
            return g_

        true_reg = polys_mob(g, "#F4A6B0", 0.35, stroke=3)
        gl = MathTex(r"g(x,y)=\frac{x^2}{a^2}+\frac{y^2}{b^2}-1\le 0", font_size=34)
        right = np.array([2.3, 2.3, 0])
        gl.move_to(right, aligned_edge=LEFT)
        self.play(FadeIn(true_reg), Write(gl))
        pk = Dot(box.c2p(XK, YK), color=YELLOW, radius=0.08)
        pkl = MathTex("(x_k,y_k)", font_size=28, color=YELLOW).next_to(pk, UR, buff=0.08)
        self.play(FadeIn(pk, scale=2), FadeIn(pkl))

        # linearisation (limit Delta -> infinity)
        d = dg()
        lin = lambda x: YK - d[0] / d[1] * (x - XK)
        x_a, x_b = 0.05, 0.62
        lin_l = DashedLine(box.c2p(x_a, lin(x_a)), box.c2p(x_b, max(lin(x_b), 0)), color=GREY, stroke_width=3)
        lin_t = label("linearisation", 20, GREY).next_to(lin_l.get_end(), UP, buff=0.25).shift(LEFT * 0.4)

        rule = MathTex(r"U-x_k = x_k-L = \Delta", font_size=32, color=PURPLE)
        rule.next_to(gl, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(Write(rule))

        delta = ValueTracker(0.04)

        def approx_mob():
            dl = delta.get_value()
            reg = polys_mob(lambda x, y: g_mma(x, y, dl), CYAN, 0.45, stroke=3)
            U = [XK + dl, YK + dl]
            asy = VGroup()
            if U[0] < XR[1]:
                asy.add(DashedLine(box.c2p(U[0], 0), box.c2p(U[0], YR[1]), color=PURPLE, stroke_width=2))
            if U[1] < YR[1]:
                asy.add(DashedLine(box.c2p(0, U[1]), box.c2p(XR[1], U[1]), color=PURPLE, stroke_width=2))
            Lx, Ly = XK - dl, YK - dl
            if Lx > 0:
                asy.add(DashedLine(box.c2p(Lx, 0), box.c2p(Lx, YR[1]), color=PURPLE, stroke_width=2))
            if Ly > 0:
                asy.add(DashedLine(box.c2p(0, Ly), box.c2p(XR[1], Ly), color=PURPLE, stroke_width=2))
            return VGroup(reg, asy)

        appr = always_redraw(approx_mob)
        d_t = always_redraw(lambda: MathTex(rf"\Delta = {delta.get_value():.2f}", font_size=36)
                            .next_to(rule, DOWN, buff=0.35, aligned_edge=LEFT))
        leg = VGroup(
            VGroup(Square(0.25, fill_color="#F4A6B0", fill_opacity=0.5, stroke_width=0), label("true feasible region", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Square(0.25, fill_color=CYAN, fill_opacity=0.6, stroke_width=0), label("MMA approximation  g̃ ≤ 0", 20)).arrange(RIGHT, buff=0.15),
            VGroup(DashedLine(ORIGIN, RIGHT * 0.3, color=PURPLE), label("asymptotes L, U", 20)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        leg.move_to(np.array([2.3, -0.4, 0]), aligned_edge=LEFT)
        self.play(FadeIn(appr), FadeIn(d_t), FadeIn(leg))
        self.bring_to_front(pk)

        c1 = label("small Δ → conservative:\nsafe but small steps", 22, GREEN)
        c1.next_to(leg, DOWN, buff=0.4, aligned_edge=LEFT)
        self.play(FadeIn(c1))
        self.play(delta.animate.set_value(0.10), run_time=2.5)
        self.wait(0.8)
        self.play(delta.animate.set_value(0.20), run_time=2.5)
        self.wait(0.8)
        self.play(Create(lin_l), FadeIn(lin_t))
        c2 = label("large Δ → close to linearisation:\nbigger steps, can violate g ≤ 0", 22, ORANGE)
        c2.move_to(c1, aligned_edge=LEFT)
        self.play(FadeOut(c1), FadeIn(c2))
        self.play(delta.animate.set_value(0.60), run_time=4)
        self.wait(1)
        self.play(delta.animate.set_value(0.04), run_time=3)
        self.wait(1.5)
