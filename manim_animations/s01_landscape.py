"""01 - The common 2-D test problem used by every algorithm animation.

Slide: new slide before "Which optimization solver for which problem?" (45/46).
"""
from manim import *
from scipy.optimize import minimize

from common import *


class Landscape(Scene):
    def construct(self):
        ttl = title("One test problem for every algorithm")
        self.add(ttl)

        ax, img, grp = landscape_axes(width=6.0, height=6.0)
        plot = Group(*grp).to_edge(LEFT, buff=0.7).shift(DOWN * 0.35)
        self.play(FadeIn(plot), run_time=1.5)

        g_opt, l_opt = find_minima()
        u_opt = minimize(lambda v: obj(*v), (1.4, 1.1)).x

        # Right-hand legend, one item at a time
        lines = [
            (MathTex(r"\min_{x}\ o(x_1,x_2)", font_size=40), None),
            (label("colours = objective value (dark = low)", 24, GREY), None),
            (MathTex(r"g(x_1,x_2)\le 0", font_size=40, color=RED), None),
            (label("hatched = infeasible region", 24, GREY), None),
        ]
        legend = VGroup(*[l for l, _ in lines]).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        legend.next_to(plot, RIGHT, buff=0.6).align_to(plot, UP).shift(DOWN * 0.2)
        self.play(Write(legend[0]), FadeIn(legend[1]), run_time=1.2)
        self.play(Write(legend[2]), FadeIn(legend[3]), run_time=1.2)

        # Unconstrained minimum: infeasible
        pu = ax.c2p(*u_opt)
        mu = VGroup(Circle(0.13, color=WHITE, stroke_width=3).move_to(pu),
                    Cross(Square(0.18).move_to(pu), stroke_color=WHITE, stroke_width=3))
        tu = label("unconstrained minimum\n(infeasible!)", 22).next_to(pu, UP, buff=0.6)
        self.play(Create(mu), FadeIn(tu, shift=DOWN * 0.2))
        self.wait(0.8)

        # Constrained global optimum on the boundary
        pg = ax.c2p(*g_opt)
        star = Star(5, outer_radius=0.2, color=YELLOW, fill_opacity=1).move_to(pg)
        arrow = Arrow(pu, pg, buff=0.15, color=WHITE, stroke_width=4,
                      max_tip_length_to_length_ratio=0.35)
        self.play(GrowArrow(arrow))
        self.play(FadeIn(star, scale=2))
        tg = label("global optimum\n(constraint active)", 22, YELLOW)
        tg.next_to(pg, LEFT, buff=0.25).shift(UP * 0.6)
        self.play(FadeOut(tu), FadeIn(tg))

        # Local minimum
        pl = ax.c2p(*l_opt)
        dot = Dot(pl, radius=0.11, color=ORANGE)
        tl = label("local minimum\n(a trap)", 22, ORANGE).next_to(pl, UP, buff=0.25)
        self.play(FadeIn(dot, scale=2), FadeIn(tl))

        bullets = VGroup(
            label("•  2 continuous design variables", 24),
            label("•  1 inequality constraint", 24),
            label("•  1 local + 1 global minimum", 24),
            label("→ watch how each solver copes!", 26, YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        bullets.next_to(legend, DOWN, buff=0.6, aligned_edge=LEFT)
        for b in bullets:
            self.play(FadeIn(b, shift=RIGHT * 0.2), run_time=0.6)
        self.wait(3)
