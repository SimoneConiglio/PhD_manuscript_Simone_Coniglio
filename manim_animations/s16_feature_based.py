"""16 - Feature-based (geometry projection, moving morphable bars) topology
optimisation: the concept.

Part 1: a bar is described by 5 geometric variables (end points and width);
it is projected onto the fixed FE mesh as an element density, several bars
are combined by a union; moving the bar changes the densities smoothly, so
the compliance can be differentiated with respect to the bar variables.
Part 2: real optimisation of the MBB beam with 20 bars and MMA
(to_features.py): the bars move, rotate, shrink and some vanish.
"""
import numpy as np
from manim import *

from common import *
from to_draw import Beam
from to_features import bar_rho, features_mbb

NELX, NELY = 90, 30
N_IT = 150
GX, GY, CS = 16, 8, 0.42                 # concept grid: cells and cell size
G0 = np.array([-6.3, -2.55, 0])          # bottom-left corner of the concept grid


def gpt(x, y):
    return G0 + np.array([x * CS, y * CS, 0])


def capsule(p1, p2, w, color=CYAN, width=3, opacity=1.0):
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    L = np.linalg.norm(p2 - p1)
    w = max(w, 1e-3)
    r = RoundedRectangle(width=L + w, height=w, corner_radius=0.4999 * w,
                         stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    r.rotate(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
    return r.move_to((p1 + p2) / 2)


def gray(v):
    return interpolate_color(ManimColor(WHITE), ManimColor(BLACK), float(np.clip(v, 0, 1)))


class FeatureBased(Scene):
    def construct(self):
        ttl = title("Feature-based topology optimisation")
        self.add(ttl)
        sub = label("The design is made of components (bars) with a few geometric variables", 24, YELLOW)
        sub.next_to(ttl, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(sub))

        # ---------------------------------------------------------------- one bar
        xc = np.repeat(np.arange(GX) + 0.5, GY)
        yc = np.tile(np.arange(GY) + 0.5, GX)
        cells = VGroup(*[Square(CS, stroke_color=GREY, stroke_width=1, fill_color=WHITE, fill_opacity=1)
                         .move_to(gpt(x, y)) for x, y in zip(xc, yc)])
        b1 = np.array([2.5, 2.0, 12.5, 6.0, 2.2])
        bar = capsule(gpt(*b1[:2]), gpt(*b1[2:4]), b1[4] * CS)
        e1, e2 = Dot(gpt(*b1[:2]), color=YELLOW), Dot(gpt(*b1[2:4]), color=YELLOW)
        l1 = MathTex(r"(x_1,y_1)", font_size=28, color=YELLOW).next_to(e1, DOWN + LEFT, buff=0.05)
        l2 = MathTex(r"(x_2,y_2)", font_size=28, color=YELLOW).next_to(e2, UP + RIGHT, buff=0.05)
        for m in (l1, l2):
            m.add_background_rectangle(color=BG, opacity=0.85, buff=0.04)
        ang = np.arctan2(b1[3] - b1[1], b1[2] - b1[0])
        nrm = np.array([-np.sin(ang), np.cos(ang), 0])
        mid = gpt(*(b1[:2] + b1[2:4]) / 2)
        wl = Line(mid - nrm * b1[4] * CS / 2, mid + nrm * b1[4] * CS / 2, color=YELLOW, stroke_width=3)
        wt = MathTex("w", font_size=30, color=YELLOW).next_to(wl.get_end(), UP + LEFT, buff=0.05)
        wt.add_background_rectangle(color=BG, opacity=0.85, buff=0.04)
        self.play(FadeIn(cells, lag_ratio=0.01), run_time=1)
        self.play(Create(bar), FadeIn(e1), FadeIn(e2), FadeIn(l1), FadeIn(l2), Create(wl), FadeIn(wt))
        vars_t = VGroup(label("1 bar = 5 variables", 26, CYAN),
                        MathTex(r"(x_1,\,y_1,\,x_2,\,y_2,\,w)", font_size=34, color=CYAN)
                        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        vars_t.move_to(np.array([1.2, 2.1, 0]), aligned_edge=LEFT)
        self.play(FadeIn(vars_t))
        self.wait(0.8)

        # projection on the mesh
        s2 = label("Projection: each element gets a density from its distance to the bar axis", 24, YELLOW)
        s2.move_to(sub, aligned_edge=LEFT)
        rho1 = bar_rho(xc, yc, b1)
        k_e = int(np.argmin(np.abs(xc - 8.5) + np.abs(yc - 6.5)))     # an element near the bar
        pe = np.array([xc[k_e], yc[k_e]])
        d_vec = b1[2:4] - b1[:2]
        t = np.clip((pe - b1[:2]) @ d_vec / (d_vec @ d_vec), 0, 1)
        foot = b1[:2] + t * d_vec
        axis = DashedLine(gpt(*b1[:2]), gpt(*b1[2:4]), color=CYAN, stroke_width=2)
        dl = Line(gpt(*pe), gpt(*foot), color=ORANGE, stroke_width=4)
        dt = MathTex("d_e", font_size=30, color=ORANGE).next_to(dl, RIGHT, buff=0.05)
        dt.add_background_rectangle(color=BG, opacity=0.85, buff=0.04)
        cells[k_e].set_stroke(ORANGE, width=3)
        f1 = MathTex(r"\rho_e = H\!\left(\frac{w/2-d_e}{r}\right)", font_size=36)
        f1.next_to(vars_t, DOWN, buff=0.5, aligned_edge=LEFT)
        f1t = label("H: smooth Heaviside (r ≈ element size)", 20, GREY).next_to(f1, DOWN, buff=0.12, aligned_edge=LEFT)
        self.play(FadeOut(sub), FadeIn(s2), Create(axis), FadeOut(wl), FadeOut(wt))
        self.play(Create(dl), FadeIn(dt), FadeIn(f1), FadeIn(f1t))
        self.play(*[c.animate.set_fill(gray(v)) for c, v in zip(cells, rho1)], run_time=1.5)
        self.bring_to_front(bar, axis, e1, e2, dl)
        self.wait(1)

        # a second bar: union
        b2 = np.array([3.0, 6.5, 13.0, 1.5, 1.8])
        bar2 = capsule(gpt(*b2[:2]), gpt(*b2[2:4]), b2[4] * CS)
        rho2 = bar_rho(xc, yc, b2)
        f2 = MathTex(r"\rho_e = 1-\prod_i\big(1-\rho_{e,i}\big)", font_size=36)
        f2.next_to(f1t, DOWN, buff=0.35, aligned_edge=LEFT)
        f2t = label("union of all the bars", 20, GREY).next_to(f2, DOWN, buff=0.12, aligned_edge=LEFT)
        self.play(FadeOut(dl), FadeOut(dt), FadeOut(axis), Create(bar2), FadeIn(f2), FadeIn(f2t),
                  *[c.animate.set_fill(gray(1 - (1 - a) * (1 - b))) for c, a, b in zip(cells, rho1, rho2)],
                  run_time=1.5)
        cells[k_e].set_stroke(GREY, width=1)
        self.wait(0.8)

        # moving a bar changes the densities smoothly
        s3 = label("Move, rotate, resize a bar → the densities change smoothly → ∂C/∂(x₁, …, w)", 24, YELLOW)
        s3.move_to(sub, aligned_edge=LEFT)
        tk = ValueTracker(0)
        bA, bB = b1.copy(), np.array([4.5, 1.5, 11.0, 7.0, 3.0])

        def bcur():
            a = tk.get_value()
            return (1 - a) * bA + a * bB

        def cells_now():
            r = 1 - (1 - bar_rho(xc, yc, bcur())) * (1 - rho2)
            return VGroup(*[Square(CS, stroke_color=GREY, stroke_width=1, fill_color=gray(v), fill_opacity=1)
                            .move_to(gpt(x, y)) for x, y, v in zip(xc, yc, r)])
        dyn_cells = always_redraw(cells_now)
        dyn_bar = always_redraw(lambda: capsule(gpt(*bcur()[:2]), gpt(*bcur()[2:4]), bcur()[4] * CS))
        dyn_e = always_redraw(lambda: VGroup(Dot(gpt(*bcur()[:2]), color=YELLOW), Dot(gpt(*bcur()[2:4]), color=YELLOW)))
        self.remove(cells, bar, e1, e2)
        self.add(dyn_cells, bar2, dyn_bar, dyn_e)
        self.play(FadeOut(s2), FadeIn(s3), FadeOut(l1), FadeOut(l2))
        self.play(tk.animate.set_value(1), run_time=2.5, rate_func=there_and_back_with_pause)
        f3 = label("chain rule: SIMP sensitivity × ∂ρₑ/∂(bar variables)", 20, CYAN)
        f3.next_to(f2t, DOWN, buff=0.3, aligned_edge=LEFT)
        self.play(FadeIn(f3))
        self.wait(1.2)

        # ---------------------------------------------------------------- MBB run
        hist = features_mbb(NELX, NELY, 0.4, n_iter=N_IT)
        BARS, RHO, C = hist["bars"], hist["rho"], hist["c"]
        N = len(RHO)
        s4 = label("MBB beam: 20 bars × 5 = 100 variables (2700 for the density approach), MMA", 24, YELLOW)
        s4.move_to(sub, aligned_edge=LEFT)
        self.play(FadeOut(Group(*self.mobjects).remove(ttl, s3)), FadeOut(s3), FadeIn(s4))
        self.clear()
        self.add(ttl, s4)
        bm = Beam(9.0, (-1.6, 1.2, 0), NELX, NELY)
        dom, load, sups = bm.frame()
        k = ValueTracker(0)

        def idx():
            return int(np.clip(round(k.get_value()), 0, N - 1))

        def design():
            return density_mobject(mirror(RHO[idx()]), bm.W).move_to(dom)

        def bars():
            g = VGroup()
            for b in BARS[idx()]:
                alive = b[4] > 0.8
                for side in (1, -1):
                    g.add(capsule(bm.pt(b[0], b[1], side), bm.pt(b[2], b[3], side), max(b[4], 0.3) * bm.s,
                                  color=CYAN if alive else GREY, width=2 if alive else 1,
                                  opacity=1 if alive else 0.5))
            return g
        D = always_redraw(design)
        Bs = always_redraw(bars)
        self.play(FadeIn(D), FadeIn(Bs), Create(dom), GrowArrow(load[0]), FadeIn(load[1]), FadeIn(sups))
        self.bring_to_front(Bs, dom, load, sups)
        cmin, cmax = 10 ** np.floor(np.log10(min(C))), 10 ** np.ceil(np.log10(max(C)))
        pc = PlotBox([0, N], [cmin, cmax], width=4.6, height=1.9, x_ticks=[0, 50, 100, 150],
                     y_ticks=[cmin, cmax], x_label="iteration", y_label="compliance C",
                     font_size=18, log_y=True)
        pc.move_to(np.array([-4.3, -2.25, 0]))
        cur = always_redraw(lambda: VMobject(color=CYAN, stroke_width=3).set_points_as_corners(
            [pc.c2p(j, C[j]) for j in range(max(idx(), 1) + 1)]))
        ctr = always_redraw(lambda: label(
            f"iteration {idx()}    C = {C[idx()]:.0f}    bars: {int((BARS[idx()][:, 4] > 0.8).sum())}/{len(BARS[0])}",
            22, CYAN).next_to(pc, UP, buff=0.15).align_to(pc, LEFT))
        note = VGroup(label("start: X-shaped bars, disconnected → huge C", 20, GREY),
                      label("bars move, rotate and grow; useless bars shrink", 20, GREY),
                      label("to w → 0 and disappear (grey)", 20, GREY)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        note.next_to(pc, RIGHT, buff=1.2).align_to(pc, UP)
        self.play(FadeIn(pc), FadeIn(note))
        self.add(cur, ctr)
        self.wait(0.5)
        self.play(k.animate.set_value(N - 1), run_time=13, rate_func=lambda t: t ** 1.5)
        self.wait(0.5)
        msg = VGroup(
            label("✓ few variables, explicit geometry (CAD-ready)", 22, GREEN),
            label("✓ member size controlled by the bar widths", 22, GREEN),
            label("✗ non-convex: the result depends on the", 22, RED),
            label("   initial layout and on the number of bars", 22, RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        msg.move_to(note, aligned_edge=LEFT)
        self.play(FadeOut(note), FadeIn(msg))
        self.wait(3)
