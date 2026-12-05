"""11 - Direct vs adjoint sensitivities: count the linear solves.

Slides 75-76.  With n design variables and m responses:
    direct  : one extra solve with K per design variable  -> n solves
    adjoint : one extra solve with K per response         -> m solves
    compliance (self-adjoint): lambda = -U                -> 0 extra solves
"""
import numpy as np
from manim import *

from common import *

M_RESP = 3
T_SOLVE = 10.0          # seconds for one FE solve (illustrative)


def fmt_time(s):
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{s / 60:.0f} min"
    if s < 86400:
        return f"{s / 3600:.1f} h"
    if s < 86400 * 365:
        return f"{s / 86400:.0f} days"
    return f"{s / 86400 / 365:.1f} years"


class Adjoint(Scene):
    def construct(self):
        ttl = title("Sensitivities: direct vs adjoint")
        self.add(ttl)
        top = MathTex(r"\frac{dO}{dx}=\frac{\partial f}{\partial x}+\left(\frac{\partial f}{\partial U}\right)^{T}\frac{dU}{dx},"
                      r"\qquad K\frac{dU}{dx}=-\frac{\partial K}{\partial x}U", font_size=34)
        top.next_to(ttl, DOWN, buff=0.3).to_edge(LEFT, buff=0.6)
        self.play(Write(top))

        cols = VGroup(
            VGroup(label("Direct method", 26, ORANGE),
                   MathTex(r"K\,\delta_i=-\frac{\partial K}{\partial x_i}U", font_size=30),
                   label("one solve per design variable", 20, GREY)),
            VGroup(label("Adjoint method", 26, CYAN),
                   MathTex(r"K\,\lambda_j=\frac{\partial f_j}{\partial U}", font_size=30),
                   label("one solve per response", 20, GREY)),
            VGroup(label("Compliance", 26, GREEN),
                   MathTex(r"C=F^TU \Rightarrow \lambda=U", font_size=30),
                   label("self-adjoint: no extra solve!", 20, GREY)),
        )
        for c in cols:
            c.arrange(DOWN, buff=0.18)
        cols.arrange(RIGHT, buff=0.9, aligned_edge=UP).next_to(top, DOWN, buff=0.45)
        cols.set_x(0)
        for c in cols:
            self.play(FadeIn(c, shift=UP * 0.2), run_time=0.9)
        self.wait(0.8)

        # bar chart of number of solves, log scale
        logn = ValueTracker(1.0)
        x0 = -3.2
        wmax = 6.2                      # bar length for 10^7 solves
        ys = [-1.55, -2.25, -2.95]
        names = [("direct", ORANGE), ("adjoint", CYAN), ("compliance", GREEN)]
        lab = VGroup(*[label(n, 22, c).move_to(np.array([x0 - 0.3, y, 0]), aligned_edge=RIGHT)
                       for (n, c), y in zip(names, ys)])
        axis_t = label(f"FE solves per optimisation iteration, analysis included   (one solve ≈ {T_SOLVE:.0f} s)", 20, GREY)
        axis_t.move_to(np.array([x0, -0.95, 0]), aligned_edge=LEFT)
        self.play(FadeIn(lab), FadeIn(axis_t))

        def counts():
            n = 10 ** logn.get_value()
            return [n, M_RESP, 0]

        def bars():
            g = VGroup()
            for (name, col), y, c in zip(names, ys, counts()):
                total = c + 1                  # + the analysis K U = F itself
                L = max(0.05, wmax * np.log10(total) / 7.0)
                r = Rectangle(width=L, height=0.42, fill_color=col, fill_opacity=0.85, stroke_width=0)
                r.move_to(np.array([x0, y, 0]), aligned_edge=LEFT)
                t = label(f"{int(round(total)):,} solve{'s' if total > 1 else ''}  →  {fmt_time(total * T_SOLVE)}", 20)
                t.next_to(r, RIGHT, buff=0.15)
                g.add(r, t)
            return g

        b = always_redraw(bars)
        n_t = always_redraw(lambda: MathTex(rf"n = {int(round(10 ** logn.get_value())):,}\ \text{{design variables}},\quad m = {M_RESP}\ \text{{responses}}",
                                            font_size=30, color=YELLOW).move_to(np.array([0, -3.6, 0])))
        self.play(FadeIn(b), FadeIn(n_t))
        for target in (2, 4, 6):
            self.play(logn.animate.set_value(target), run_time=2.5, rate_func=smooth)
            self.wait(0.8)
        msg = label("Topology optimisation: n ~ 10⁶ variables, few responses → adjoint (and compliance!)", 22, YELLOW)
        msg.next_to(cols, DOWN, buff=0.15)
        self.play(FadeIn(msg))
        self.wait(3)
