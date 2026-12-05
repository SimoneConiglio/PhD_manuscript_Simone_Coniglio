"""05 - Nelder-Mead simplex on the common landscape.

Slides 54-55.  Each move is labelled (reflection / expansion /
contraction / shrink).  A second start shows that the method is local.
"""
import numpy as np
from manim import *

from common import *
from nelder_mead import nelder_mead

START_GLOBAL = (0.0, -2.5)
START_LOCAL = (-2.4, 1.8)
OPS = ["reflection", "expansion", "outside contraction", "inside contraction", "shrink"]


class Simplex(Scene):
    def construct(self):
        ttl = title("Nelder-Mead Simplex")
        self.add(ttl)
        ax, img, grp = landscape_axes(width=5.8, height=5.8)
        plot = Group(*grp).to_edge(LEFT, buff=0.6).shift(DOWN * 0.35)
        self.play(FadeIn(plot))

        # right panel ---------------------------------------------------
        kinds = VGroup(
            VGroup(Dot(color=GREEN), label("best point", 22)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(color=BLUE), label("intermediate point", 22)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(color=RED), label("worst point", 22)).arrange(RIGHT, buff=0.15),
            VGroup(Circle(0.08, color=WHITE, stroke_width=3), label("trial point", 22)).arrange(RIGHT, buff=0.15),
        ).arrange_in_grid(rows=2, cols=2, buff=(0.4, 0.15), col_alignments="ll")
        ops = VGroup(*[label(o, 24, GREY) for o in OPS]).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        ops_h = label("move the worst point by:", 22, GREY)
        panel = VGroup(kinds, ops_h, ops).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        panel.next_to(plot, RIGHT, buff=0.8).align_to(plot, UP).shift(DOWN * 0.1)
        it_t = label("iteration 0", 24).next_to(panel, DOWN, buff=0.35, aligned_edge=LEFT)
        ev_t = label("function evaluations: 3", 24).next_to(it_t, DOWN, buff=0.12, aligned_edge=LEFT)
        self.play(FadeIn(panel), FadeIn(it_t), FadeIn(ev_t))

        def tri(S, color=WHITE, colored=True):
            p = [ax.c2p(*s) for s in S]
            g = VGroup(Polygon(*p, color=color, stroke_width=3, fill_opacity=0.12, fill_color=color))
            cols = [GREEN, BLUE, RED] if colored else [color] * 3
            for q, c in zip(p, cols):
                g.add(Dot(q, radius=0.07, color=c))
            return g

        def run(start, n_slow, color, trail_color):
            log, xbest, fbest = nelder_mead(penalized, start, n_it=60)
            T = tri(log[0]["simplex"], color)
            self.play(Create(T), run_time=0.8)
            # trail of best points: a new segment per iteration, earlier ones never move
            trail = VGroup()
            self.add(trail)
            pts = [ax.c2p(*log[0]["simplex"][0])]
            for k, st in enumerate(log):
                hi = OPS.index(st["op"])
                op_anims = [ops[j].animate.set_color(YELLOW if j == hi else GREY) for j in range(len(OPS))]
                cnt = [Transform(it_t, label(f"iteration {k + 1}", 24).move_to(it_t, aligned_edge=LEFT)),
                       Transform(ev_t, label(f"function evaluations: {st['nfev']}", 24).move_to(ev_t, aligned_edge=LEFT))]
                pts.append(ax.c2p(*st["new"][0]))
                seg = Line(pts[-2], pts[-1], color=trail_color, stroke_width=2.5)
                trail.add(seg)
                grow = [Create(seg)] if np.linalg.norm(pts[-1] - pts[-2]) > 1e-6 else []
                if k < n_slow:
                    w = ax.c2p(*st["simplex"][-1])
                    c = Dot(ax.c2p(*st["centroid"]), radius=0.04, color=WHITE)
                    trial = Circle(0.09, color=WHITE, stroke_width=3).move_to(ax.c2p(*st["trial"]))
                    ln = DashedLine(w, ax.c2p(*st["trial"]), color=WHITE, stroke_width=2, dash_length=0.08)
                    self.play(*op_anims, FadeIn(c), Create(ln), run_time=0.6)
                    self.play(FadeIn(trial, scale=2), run_time=0.4)
                    self.play(Transform(T, tri(st["new"], color)), FadeOut(ln), FadeOut(c), FadeOut(trial),
                              *grow, *cnt, run_time=0.8)
                else:
                    self.play(*op_anims, Transform(T, tri(st["new"], color)),
                              *grow, *cnt, run_time=0.28, rate_func=linear)
            return T, trail, log, xbest

        sub = label("start 1", 24, CYAN).next_to(ttl, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(sub))
        T1, tr1, log1, x1 = run(START_GLOBAL, 6, WHITE, CYAN)
        s1 = Star(5, outer_radius=0.17, color=YELLOW, fill_opacity=1).move_to(ax.c2p(*x1))
        self.play(FadeOut(T1), FadeIn(s1, scale=2))
        m1 = label("start 1 → global optimum", 22, CYAN).next_to(ev_t, DOWN, buff=0.25, aligned_edge=LEFT)
        self.play(FadeIn(m1))
        self.wait(1)

        sub2 = label("start 2: another initial simplex", 24, ORANGE).move_to(sub, aligned_edge=LEFT)
        self.play(FadeOut(sub), FadeIn(sub2))
        T2, tr2, log2, x2 = run(START_LOCAL, 0, ORANGE, ORANGE)
        d2 = Dot(ax.c2p(*x2), radius=0.12, color=ORANGE)
        self.play(FadeOut(T2), FadeIn(d2, scale=2))
        m2 = label("start 2 → stuck in the local minimum!", 22, ORANGE).next_to(m1, DOWN, buff=0.12, aligned_edge=LEFT)
        m3 = label("deterministic, derivative-free, but LOCAL", 22, WHITE).next_to(m2, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(m2))
        self.play(FadeIn(m3))
        self.wait(3)
