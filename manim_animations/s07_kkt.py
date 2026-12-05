"""07 - KKT conditions, geometrically.

Slides 29-30.  Problem of slide 30:
    min x1 + x2,  g1 = x1^2/a^2 + x2^2/b^2 - 1 <= 0,
                  g2 = c - x2 (c + x1) <= 0,   a = 0.9, b = 0.45, c = 0.1
A point slides along the active constraint g2 = 0.  The descent direction
-grad(o) and grad(g2) become collinear exactly at x*, where
-grad(o) = mu2 grad(g2) with mu2 = 1/sqrt(c) > 0.
"""
import numpy as np
import contourpy
from manim import *

from common import *

A_, B_, C_ = 0.9, 0.45, 0.1
XS = np.sqrt(C_) - C_
YS = np.sqrt(C_)


def g1(x, y):
    return x ** 2 / A_ ** 2 + y ** 2 / B_ ** 2 - 1


def g2(x, y):
    return C_ - y * (C_ + x)


class KKT(Scene):
    def construct(self):
        ttl = title("KKT conditions: a geometric view")
        self.add(ttl)
        box = PlotBox([0, 1], [0, 0.6], width=6.4, height=4.2,
                      x_ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], y_ticks=[0, 0.2, 0.4, 0.6],
                      x_label="x1", y_label="x2")
        box.move_to(DOWN * 0.45).to_edge(LEFT, buff=0.8)
        self.play(FadeIn(box))

        # objective level lines x1 + x2 = const
        levels = VGroup()
        for c in np.arange(0.1, 1.6, 0.1):
            pts = [(x, c - x) for x in np.linspace(0, 1, 50) if 0 <= c - x <= 0.6]
            if len(pts) > 1:
                levels.add(Line(box.c2p(*pts[0]), box.c2p(*pts[-1]),
                                color=interpolate_color(ManimColor(BLUE), ManimColor(GREEN), c / 1.6),
                                stroke_width=1.5, stroke_opacity=0.6))
        # feasible region
        xs = np.linspace(0, 1, 300); ys = np.linspace(0, 0.6, 200)
        X, Y = np.meshgrid(xs, ys)
        Z = np.maximum(g1(X, Y), g2(X, Y))
        pts, offs = contourpy.contour_generator(xs, ys, Z, fill_type="OuterOffset").filled(-1e9, 0)
        feas = VGroup(*[Polygon(*[box.c2p(x, y) for x, y in P[O[0]:O[1]]], fill_color=GREY,
                                fill_opacity=0.35, stroke_width=0) for P, O in zip(pts, offs)])
        ell = VMobject(color=BLUE, stroke_width=3).set_points_smoothly(
            [box.c2p(A_ * np.cos(t), B_ * np.sin(t)) for t in np.linspace(0, np.pi / 2, 80)
             if B_ * np.sin(t) <= 0.6])
        hyp_x = np.linspace(0.07, 1.0, 120)
        hyp = VMobject(color=RED, stroke_width=3).set_points_smoothly(
            [box.c2p(x, C_ / (C_ + x)) for x in hyp_x if C_ / (C_ + x) <= 0.6])
        l1 = MathTex("g_1=0", font_size=28, color=BLUE).next_to(box.c2p(0.8, 0.2), UR, buff=0.05)
        l2 = MathTex("g_2=0", font_size=28, color=RED).next_to(box.c2p(0.85, C_ / (C_ + 0.85)), DOWN, buff=0.1)
        self.play(Create(levels), run_time=1.2)
        self.play(FadeIn(feas), Create(ell), Create(hyp), FadeIn(l1), FadeIn(l2), run_time=1.5)
        fl = label("feasible", 22, WHITE).move_to(box.c2p(0.5, 0.25))
        self.play(FadeIn(fl))

        prob = MathTex(r"\min_x\ o(x)=x_1+x_2", font_size=32)
        kkt = MathTex(r"\nabla o + \mu_1\nabla g_1 + \mu_2 \nabla g_2 = 0", font_size=32)
        cs = MathTex(r"\mu_j \ge 0,\quad \mu_j\, g_j(x) = 0", font_size=32)
        right = VGroup(prob, kkt, cs).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        right.to_edge(RIGHT, buff=0.3).align_to(box, UP).shift(UP * 0.35)
        self.play(Write(prob))

        t = ValueTracker(0.8)          # x1 of the moving point on g2 = 0

        def P():
            x = t.get_value()
            return np.array([x, C_ / (C_ + x)])

        def arrows():
            x, y = P()
            p = box.c2p(x, y)
            # screen-space unit vectors (axes are not equally scaled)
            sx = box.w / 1.0; sy = box.h / 0.6
            d_o = np.array([-1.0 * sx, -1.0 * sy, 0]); d_o /= np.linalg.norm(d_o)
            ng = np.array([-y * sx, -(C_ + x) * sy, 0]); ng /= np.linalg.norm(ng)
            a1 = Arrow(p, p + 1.4 * d_o, buff=0, color=WHITE, stroke_width=10, max_tip_length_to_length_ratio=0.2)
            a2 = Arrow(p, p + 1.0 * ng, buff=0, color=RED, stroke_width=4, max_tip_length_to_length_ratio=0.2)
            lvl = x + y
            x_a, x_b = max(0, lvl - 0.6), min(1, lvl)
            ll = DashedLine(box.c2p(x_a, lvl - x_a), box.c2p(x_b, lvl - x_b), color=YELLOW, stroke_width=2.5)
            dot = Dot(p, color=YELLOW, radius=0.08)
            return VGroup(ll, a1, a2, dot)

        arr = always_redraw(arrows)
        leg = VGroup(
            VGroup(Arrow(ORIGIN, RIGHT * 0.5, buff=0, color=WHITE), MathTex(r"-\nabla o", font_size=28)).arrange(RIGHT, buff=0.15),
            VGroup(Arrow(ORIGIN, RIGHT * 0.5, buff=0, color=RED), MathTex(r"\nabla g_2", font_size=28, color=RED)).arrange(RIGHT, buff=0.15),
            VGroup(DashedLine(ORIGIN, RIGHT * 0.5, color=YELLOW), label("level line of o", 20)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        leg.next_to(prob, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(FadeIn(arr), FadeIn(leg))

        def angle_txt():
            x, y = P()
            v1 = np.array([-1.0, -1.0]); v2 = np.array([-y, -(C_ + x)])
            ang = np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)))
            col = GREEN if ang < 0.5 else WHITE
            return MathTex(rf"\angle(-\nabla o,\nabla g_2) = {ang:4.1f}^\circ", font_size=30, color=col)\
                .next_to(leg, DOWN, buff=0.35, aligned_edge=LEFT)

        ang = always_redraw(angle_txt)
        note = label("the level line still cuts the feasible\nregion → o can still decrease", 20, GREY)
        note.next_to(leg, DOWN, buff=1.0, aligned_edge=LEFT)
        self.play(FadeIn(ang), FadeIn(note))
        self.play(t.animate.set_value(0.45), run_time=3, rate_func=smooth)
        self.play(t.animate.set_value(XS), run_time=3, rate_func=smooth)
        note2 = label("level line tangent to g₂ = 0:\nno feasible descent left", 20, GREEN).move_to(note, aligned_edge=LEFT)
        self.play(FadeOut(note), FadeIn(note2))
        self.wait(1)

        # KKT at x*
        self.play(FadeOut(note2), FadeOut(ang), FadeOut(leg))
        kkt.next_to(prob, DOWN, buff=0.35, aligned_edge=LEFT)
        cs.next_to(kkt, DOWN, buff=0.2, aligned_edge=LEFT)
        self.play(Write(kkt), Write(cs))
        res = VGroup(
            MathTex(r"g_1(x^*)<0 \Rightarrow \mu_1 = 0", font_size=30, color=BLUE),
            MathTex(r"-\nabla o = \mu_2 \nabla g_2 \Rightarrow \mu_2 = \tfrac{1}{\sqrt{c}} > 0", font_size=27, color=RED),
            MathTex(r"x^*=(\sqrt{c}-c,\ \sqrt{c})", font_size=32, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        res.next_to(cs, DOWN, buff=0.4, aligned_edge=LEFT)
        for r in res:
            self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=0.8)
        star = Star(5, outer_radius=0.16, color=YELLOW, fill_opacity=1).move_to(box.c2p(XS, YS))
        self.play(FadeIn(star, scale=2))
        self.wait(3)
