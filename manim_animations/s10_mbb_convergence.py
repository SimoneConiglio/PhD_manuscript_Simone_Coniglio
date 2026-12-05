"""10 - MBB beam: full SIMP run with continuation (p, then beta).

Slides 68-69 and 74.  Density field, compliance and volume histories;
each continuation step is marked: the compliance jumps, then decreases again.
"""
import numpy as np
from manim import *

from common import *

NELX, NELY = 90, 30
SCHEDULE = [(30, 1.0, 0), (25, 2.0, 0), (35, 3.0, 0),
            (25, 3.0, 2), (25, 3.0, 4), (25, 3.0, 8), (30, 3.0, 16)]


class MBBConvergence(Scene):
    def construct(self):
        ttl = title("Topology optimisation of the MBB beam")
        self.add(ttl)
        hist = simp_mbb(NELX, NELY, 0.5, schedule=SCHEDULE, rmin=2.5, move=0.1)
        frames, C, V = hist["frames"], hist["c"], hist["v"]
        N = len(frames)

        W = 9.0
        center = np.array([-1.3, 1.1, 0])
        Hh = W * NELY / (2 * NELX)
        # design domain + boundary conditions
        dom = Rectangle(width=W, height=Hh, color=GREY, stroke_width=2).move_to(center)
        load = Arrow(dom.get_top() + UP * 0.7, dom.get_top(), buff=0.02, color=YELLOW, stroke_width=6)
        lt = MathTex("F", color=YELLOW, font_size=34).next_to(load, RIGHT, buff=0.1)

        def support(p, roller):
            tri = Triangle(color=GREY, fill_opacity=1, fill_color=GREY).scale(0.15)
            tri.move_to(p + DOWN * 0.15)
            g = VGroup(tri)
            if roller:
                g.add(Circle(0.05, color=GREY).next_to(tri, DOWN, buff=0.01).shift(LEFT * 0.08),
                      Circle(0.05, color=GREY).next_to(tri, DOWN, buff=0.01).shift(RIGHT * 0.08))
            return g

        sups = VGroup(support(dom.get_corner(DL), False), support(dom.get_corner(DR), True))
        sub = label("Minimise compliance, volume ≤ 50%: where should the material go?", 24, YELLOW)
        sub.next_to(ttl, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(sub), Create(dom), GrowArrow(load), FadeIn(lt), FadeIn(sups))
        self.wait(1)

        k = ValueTracker(0)

        def img():
            i = int(np.clip(round(k.get_value()), 0, N - 1))
            return density_mobject(mirror(frames[i]), W).move_to(center)

        im = always_redraw(img)
        self.add(im)
        self.bring_to_front(dom, load, lt, sups)

        # histories
        cmax = 350
        pc = PlotBox([0, N], [0, cmax], width=6.0, height=2.2, x_ticks=[0, 50, 100, 150, 200],
                     y_ticks=[0, 100, 200, 300], x_label="iteration", y_label="compliance C", font_size=18)
        pc.move_to(np.array([-3.3, -2.2, 0]))
        self.play(FadeIn(pc))

        def curve(box, vals, col, lo, hi):
            def f():
                i = int(np.clip(round(k.get_value()), 1, N - 1))
                pts = [box.c2p(j, np.clip(v, lo, hi)) for j, v in enumerate(vals[:i + 1])]
                if len(pts) < 2:
                    pts = pts * 2
                return VMobject(color=col, stroke_width=3).set_points_as_corners(pts)
            return always_redraw(f)

        cc = curve(pc, C, CYAN, 0, cmax)
        self.add(cc)

        # continuation steps panel
        steps = []
        it0 = 0
        for n, p, b in SCHEDULE:
            steps.append((it0, p, b))
            it0 += n
        info = VGroup(label("Continuation", 24, WHITE),
                      label("p: 1 → 2 → 3   (penalisation)", 22, GREY),
                      label("β: 0 → 2 → 4 → 8 → 16   (projection)", 22, GREY)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        info.move_to(np.array([0.9, -1.25, 0]), aligned_edge=LEFT)
        state = always_redraw(lambda: self.state_text(steps, k.get_value(), C).next_to(info, DOWN, buff=0.35, aligned_edge=LEFT))
        self.play(FadeIn(info))
        self.add(state)

        markers = VGroup()
        last = 0
        for s_i, (start, p, b) in enumerate(steps):
            end = steps[s_i + 1][0] if s_i + 1 < len(steps) else N - 1
            if start > 0:
                mk = DashedLine(pc.c2p(start, 0), pc.c2p(start, cmax), color=PURPLE, stroke_width=1.5)
                tx = MathTex(f"p={p:g}" if b == 0 else rf"\beta={b:g}", font_size=18, color=PURPLE)
                tx.next_to(pc.c2p(start, cmax * 0.93), RIGHT, buff=0.04)
                self.add(mk, tx)
                markers.add(mk, tx)
            self.play(k.animate.set_value(end), run_time=max(0.8, 0.075 * (end - start)), rate_func=linear)
            last = end
        self.wait(0.5)
        fin = label(f"final: crisp 0/1 truss-like design\nC = {C[-1]:.0f}, volume = {100 * V[-1]:.0f}%", 24, GREEN)
        fin.next_to(state, DOWN, buff=0.3, aligned_edge=LEFT)
        self.play(FadeIn(fin))
        self.wait(3)

    @staticmethod
    def state_text(steps, kv, C):
        i = int(round(kv))
        p, b = steps[0][1], steps[0][2]
        for s, pp, bb in steps:
            if i >= s:
                p, b = pp, bb
        bt = "off" if b == 0 else f"{b:g}"
        return label(f"iteration {i:3d}    p = {p:g}    β = {bt}", 24, YELLOW)
