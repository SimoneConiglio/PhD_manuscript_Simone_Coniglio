"""06a - MMA: convex approximations between moving asymptotes (1-D).

Slides 57-60.  o(x) = sin(10x) on [0, 1].
Each iteration: asymptotes L, U (purple), convex approximation (red),
its minimum -> next iterate.  The asymptotes are relaxed (gamma = 1.2)
while the iterates move steadily and tightened (gamma = 0.7) when they
oscillate.
"""
import numpy as np
from manim import *

from common import *
from mma1d import mma_1d

YMIN, YMAX = -1.6, 1.6


def o(x):
    return np.sin(10 * x)


def do(x):
    return 10 * np.cos(10 * x)


class MMAAsymptotes(Scene):
    def construct(self):
        ttl = title("MMA: Method of Moving Asymptotes")
        self.add(ttl)
        box = PlotBox([0, 1], [YMIN, YMAX], width=7.0, height=4.8,
                      x_ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], y_ticks=[-1, 0, 1],
                      x_label="x", y_label="o(x) = sin(10x)")
        box.move_to(DOWN * 0.45).to_edge(LEFT, buff=0.9)
        xs_plot = np.linspace(0, 1, 300)
        truth = VMobject(color=WHITE, stroke_width=3).set_points_smoothly(
            [box.c2p(x, o(x)) for x in xs_plot])
        self.play(FadeIn(box), Create(truth), run_time=1.5)

        # right panel: formulas
        f1 = MathTex(r"\tilde o(x)=\frac{p}{U-x}+\frac{q}{x-L}+r", font_size=36)
        f2 = MathTex(r"L^{(k)} = x^{(k)}-\gamma\,(x^{(k-1)}-L^{(k-1)})", font_size=28)
        f3 = MathTex(r"U^{(k)} = x^{(k)}+\gamma\,(U^{(k-1)}-x^{(k-1)})", font_size=28)
        panel = VGroup(f1, f2, f3).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        panel.to_edge(RIGHT, buff=0.35).align_to(box, UP).shift(UP * 0.3)
        self.play(Write(f1))
        note = label("convex, separable, exact value\nand slope at the current point", 20, GREY)
        note.next_to(f1, DOWN, buff=0.2, aligned_edge=LEFT)
        self.play(FadeIn(note))
        self.wait(1.0)
        self.play(FadeOut(note), FadeIn(f2), FadeIn(f3))

        xs, approx, gammas = mma_1d(o, do, 0.25, n_it=10, s_init=0.15)

        it_t = label("iteration 0", 24).next_to(panel, DOWN, buff=0.45, aligned_edge=LEFT)
        g_t = VGroup()
        self.play(FadeIn(it_t))

        cur = Dot(box.c2p(xs[0], o(xs[0])), color=YELLOW, radius=0.09)
        self.play(FadeIn(cur, scale=2))
        hist = VGroup()

        def vline(xv, col, lab):
            xv_c = np.clip(xv, 0, 1)
            ln = DashedLine(box.c2p(xv_c, YMIN), box.c2p(xv_c, YMAX), color=col, stroke_width=3)
            t = MathTex(lab, font_size=30, color=col).next_to(ln, UP, buff=0.08)
            if xv < 0 or xv > 1:
                ln.set_opacity(0)
                t.set_opacity(0)
            return VGroup(ln, t)

        prev = None
        for k, a in enumerate(approx):
            slow = k < 4
            rt = 1.0 if slow else 0.6
            # asymptotes + move limits
            Lm = vline(a["L"], PURPLE, "L")
            Um = vline(a["U"], PURPLE, "U")
            band = Rectangle(width=box.c2p(a["beta"], 0)[0] - box.c2p(a["alpha"], 0)[0],
                             height=box.h, fill_color=PURPLE, fill_opacity=0.12, stroke_width=0)
            band.move_to(box.c2p((a["alpha"] + a["beta"]) / 2, (YMIN + YMAX) / 2))
            # gamma text
            g = gammas[k]
            if k < 2:
                gtxt = label("first iterations: γ = 1 (initial width)", 22, GREY)
            elif g > 1:
                gtxt = label("steady progress → γ = 1.2 : relax", 22, GREEN)
            elif g < 1:
                gtxt = label("oscillation → γ = 0.7 : tighten", 22, ORANGE)
            else:
                gtxt = label("γ = 1", 22, GREY)
            gtxt.next_to(it_t, DOWN, buff=0.2, aligned_edge=LEFT)

            # approximation curve, kept where it is inside the plot
            ys = np.linspace(max(a["L"], 0) + 1e-4, min(a["U"], 1) - 1e-4, 400)
            vals = a["fun"](ys)
            m = (vals > YMIN) & (vals < YMAX)
            idx = np.where(m)[0]
            # keep the contiguous run that contains the current point
            ci = np.argmin(np.abs(ys - a["x"]))
            runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
            run = min(runs, key=lambda r: 0 if r[0] <= ci <= r[-1] else np.min(np.abs(r - ci)))
            appr = VMobject(color=RED, stroke_width=4).set_points_smoothly(
                [box.c2p(y, v) for y, v in zip(ys[run], vals[run])])
            amin = Dot(box.c2p(a["xnew"], a["fun"](a["xnew"])), color=RED, radius=0.08)

            new_objs = VGroup(band, Lm, Um, appr)
            anims = [Transform(it_t, label(f"iteration {k + 1}", 24).move_to(it_t, aligned_edge=LEFT))]
            if prev is None:
                self.play(FadeIn(band), Create(Lm), Create(Um), *anims, FadeIn(gtxt), run_time=rt)
                self.play(Create(appr), run_time=rt)
                prev = new_objs
                g_t = gtxt
            else:
                self.play(Transform(prev, new_objs), Transform(g_t, gtxt), *anims, run_time=rt)
            self.bring_to_front(truth, cur)
            self.play(FadeIn(amin, scale=2), run_time=0.5 * rt)
            newp = box.c2p(a["xnew"], o(a["xnew"]))
            drop = Arrow(amin.get_center(), newp, buff=0.05, color=YELLOW, stroke_width=4,
                         max_tip_length_to_length_ratio=0.25)
            ghost = Dot(cur.get_center(), radius=0.05, color=YELLOW).set_opacity(0.45)
            hist.add(ghost)
            self.add(ghost)
            if np.linalg.norm(newp - amin.get_center()) > 0.15:
                self.play(GrowArrow(drop), run_time=0.5 * rt)
                self.play(cur.animate.move_to(newp), FadeOut(drop), FadeOut(amin), run_time=0.6 * rt)
            else:
                self.play(cur.animate.move_to(newp), FadeOut(amin), run_time=0.6 * rt)

        star = Star(5, outer_radius=0.18, color=YELLOW, fill_opacity=1).move_to(cur)
        self.play(FadeOut(prev), Transform(cur, star))
        msg = VGroup(label("✓ millions of variables", 22, GREEN),
                     label("✓ many constraints", 22, GREEN),
                     label("✗ needs gradients, tuning", 22, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        msg.next_to(g_t, DOWN, buff=0.4, aligned_edge=LEFT)
        self.play(FadeIn(msg))
        self.wait(3)
