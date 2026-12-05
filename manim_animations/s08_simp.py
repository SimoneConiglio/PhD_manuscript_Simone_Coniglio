"""08 - SIMP penalisation: why p > 1 pushes densities to 0/1.

Slide 70.  Left: E/E0 = rho^p versus the mass (cost) line.  Right: the
MBB design and its density histogram obtained by actually running SIMP
with p = 1, 2, 3.
"""
import numpy as np
from manim import *

from common import *

NELX, NELY = 60, 20
PS = [1.0, 2.0, 3.0]


class SIMP(Scene):
    def construct(self):
        ttl = title("SIMP: penalise intermediate densities")
        self.add(ttl)
        law = MathTex(r"E(\rho)=E_{min}+(E_0-E_{min})\,\rho^{\,p}", font_size=34)
        law.next_to(ttl, DOWN, buff=0.2, aligned_edge=LEFT)
        self.play(Write(law))

        runs = {p: simp_mbb(NELX, NELY, 0.5, schedule=[(80, p, 0)], rmin=1.5)["frames"][-1] for p in PS}

        box = PlotBox([0, 1], [0, 1], width=4.0, height=4.0, x_ticks=[0, 0.5, 1], y_ticks=[0, 0.5, 1],
                      x_label="density ρ", y_label="stiffness E/E0")
        box.move_to(np.array([-4.2, -0.55, 0]))
        cost = DashedLine(box.c2p(0, 0), box.c2p(1, 1), color=BLUE, stroke_width=3)
        cost_t = label("mass (cost) ∝ ρ", 20, BLUE).next_to(box.c2p(0.42, 0.55), UL, buff=0.02)
        self.play(FadeIn(box), Create(cost), FadeIn(cost_t))

        p = ValueTracker(1.0)
        xs = np.linspace(0, 1, 120)
        curve = always_redraw(lambda: VMobject(color=RED, stroke_width=5).set_points_smoothly(
            [box.c2p(x, x ** p.get_value()) for x in xs]))
        p_t = always_redraw(lambda: MathTex(rf"p = {p.get_value():.1f}", font_size=36, color=RED)
                            .next_to(box.c2p(0.95, 0.15), UL, buff=0.05))

        def gap():
            pv = p.get_value()
            a, b = box.c2p(0.5, 0.5 ** pv), box.c2p(0.5, 0.5)
            ln = Line(a, b, color=YELLOW, stroke_width=4)
            d = Dot(a, color=RED, radius=0.06)
            t = label(f"ρ = 0.5 → {100 * 0.5 ** pv:.0f}% stiffness\nfor 50% mass", 20, YELLOW)
            t.next_to(box.c2p(0.02, 1.0), DR, buff=0.05)
            return VGroup(ln, d, t)

        gp = always_redraw(gap)
        self.play(Create(curve), FadeIn(p_t))
        self.add(gp)

        # right side: design + histogram
        def design(pv):
            im = density_mobject(mirror(runs[pv]), 6.0)
            im.move_to(np.array([2.9, 1.3, 0]))
            return im

        def hist(pv):
            h, _ = np.histogram(runs[pv], bins=10, range=(0, 1))
            h = h / h.sum()
            hb = PlotBox([0, 1], [0, 0.6], width=5.0, height=2.0, x_ticks=[0, 0.5, 1], y_ticks=[0, 0.3, 0.6],
                         x_label="element density", y_label="share of elements")
            hb.move_to(np.array([3.2, -1.5, 0]))
            bars = VGroup()
            for i, v in enumerate(h):
                x0, x1 = i / 10, (i + 1) / 10
                r = Rectangle(width=hb.c2p(x1, 0)[0] - hb.c2p(x0, 0)[0] - 0.04,
                              height=max(hb.c2p(0, min(v, 0.6))[1] - hb.c2p(0, 0)[1], 0.001),
                              fill_color=interpolate_color(ManimColor("#FFFFFF"), ManimColor("#000000"), (i + 0.5) / 10),
                              fill_opacity=1, stroke_color=GREY, stroke_width=1)
                r.move_to(hb.c2p((x0 + x1) / 2, 0), aligned_edge=DOWN)
                bars.add(r)
            grey = 100 * runs[pv][(runs[pv] > 0.1) & (runs[pv] < 0.9)].size / runs[pv].size
            gt = label(f"grey elements: {grey:.0f}%", 22, ORANGE).next_to(hb, UP, buff=0.05).align_to(hb, RIGHT)
            return VGroup(hb, bars, gt)

        frame = SurroundingRectangle(design(1.0), color=GREY, buff=0.03, stroke_width=1.5)
        d_mob = design(1.0)
        h_mob = hist(1.0)
        self.play(FadeIn(d_mob), Create(frame), FadeIn(h_mob))
        self.wait(1.5)
        for pv in PS[1:]:
            self.play(p.animate.set_value(pv), run_time=2)
            nd = design(pv)
            self.play(FadeOut(d_mob), FadeIn(nd), Transform(h_mob, hist(pv)), run_time=1.0)
            d_mob = nd
            self.wait(1.5)

        msg = label("p > 1: grey material is a bad deal → optimizer chooses 0 or 1", 24, YELLOW)
        msg.to_edge(DOWN, buff=0.25)
        self.play(FadeIn(msg))
        self.wait(3)
