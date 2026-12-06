"""14 - Density-based topology optimisation: the concept.

Introduces the density approach before the SIMP slides: the design domain is
meshed, every element carries a density x_e in [0, 1] (the design is an
image), the stiffness is interpolated with SIMP, the sensitivities come from
the adjoint (free for compliance) and all the densities are updated at once.
Real run of the half MBB beam (common.simp_mbb), shown mirrored.
"""
import numpy as np
from manim import *

from common import *
from to_draw import Beam

NELX, NELY = 90, 30
SCHEDULE = [(80, 3.0, 0)]
NC = 5                        # coarse cells = NC x NC fine elements


class Density(Scene):
    def construct(self):
        ttl = title("Density-based topology optimisation")
        self.add(ttl)
        hist = simp_mbb(NELX, NELY, 0.5, schedule=SCHEDULE, rmin=2.5, move=0.2)
        frames, C, S = hist["frames"], hist["c"], hist["sens"]
        N = len(frames)

        bm = Beam(9.0, (-1.6, 1.2, 0), NELX, NELY)
        dom, load, sups = bm.frame()
        sub = label("Design domain, loads and supports: where should the material go?", 24, YELLOW)
        sub.next_to(ttl, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(sub), Create(dom), GrowArrow(load[0]), FadeIn(load[1]), FadeIn(sups))
        self.wait(0.5)

        # 1) mesh: one density per element ------------------------------------
        # a real (coarse) optimised design, to show what "a design = an image" means
        coarse = mirror(simp_mbb(NELX // NC, NELY // NC, 0.5, schedule=[(60, 3.0, 0)], rmin=1.2,
                                 move=0.2)["frames"][-1])
        ny, nx = coarse.shape
        cs = bm.W / nx
        cells = VGroup()
        for j in range(ny):
            for i in range(nx):
                sq = Square(cs, stroke_color=GREY, stroke_width=1, fill_color=WHITE, fill_opacity=1)
                sq.move_to(dom.get_corner(UL) + np.array([(i + 0.5) * cs, -(j + 0.5) * cs, 0]))
                cells.add(sq)
        s1 = label("1) mesh the domain: every element e gets a density xₑ ∈ [0, 1]", 24, YELLOW).move_to(sub, aligned_edge=LEFT)
        self.play(FadeOut(sub), FadeIn(s1), LaggedStart(*[FadeIn(c) for c in cells], lag_ratio=0.004), run_time=1.5)
        self.bring_to_front(dom, load, sups)

        def gray(v):
            return interpolate_color(ManimColor(WHITE), ManimColor(BLACK), float(np.clip(v, 0, 1)))
        self.play(*[c.animate.set_fill(gray(coarse.flat[k])) for k, c in enumerate(cells)], run_time=1.5)

        # three example cells: solid, grey, void
        picks = []
        for target in (1.0, 0.5, 0.0):
            err = np.abs(coarse - target)
            err[:, : int(0.6 * nx)] = 9                 # pick in the right part (short call-out lines)
            err[:, -1] = 9
            k = int(np.argmin(err.ravel()))
            picks.append((k, coarse.flat[k]))
        names = ["solid", "?? (grey)", "void"]
        zoom = VGroup()
        for r, ((k, v), nm) in enumerate(zip(picks, names)):
            big = Square(0.5, stroke_color=YELLOW, stroke_width=2, fill_color=gray(v), fill_opacity=1)
            big.move_to(np.array([3.75, 1.95 - 0.68 * r, 0]))
            txt = label(f"xₑ = {v:.1f}   {nm}", 22).next_to(big, RIGHT, buff=0.2)
            ln = Line(cells[k].get_center(), big.get_left(), color=YELLOW, stroke_width=1.5)
            cells[k].set_stroke(YELLOW, width=3)
            zoom.add(VGroup(ln, big, txt))
        self.play(LaggedStart(*[FadeIn(z) for z in zoom], lag_ratio=0.4), run_time=2)
        note = label("the design is an image: optimise the value of every pixel", 22, GREY)
        note.next_to(dom, DOWN, buff=0.6).align_to(dom, LEFT)
        self.play(FadeIn(note))
        self.wait(1.2)

        # 2) formulation ----------------------------------------------------------
        s2 = label("2) SIMP: stiffness interpolated from the density, grey is penalised", 24, YELLOW).move_to(s1, aligned_edge=LEFT)
        form = VGroup(
            MathTex(r"\min_{x}\; C(x)=F^{T}U(x)", font_size=34),
            MathTex(r"\text{s.t.}\;\; K(x)\,U=F,\quad \textstyle\sum_e x_e v_e\le V^*,\quad 0\le x_e\le 1", font_size=30),
            MathTex(r"E_e = E_{\min} + x_e^{\,p}\,(E_0-E_{\min}),\quad p=3", font_size=32, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        form.move_to(np.array([2.6, -1.85, 0]))
        self.play(FadeOut(note), FadeOut(s1), FadeIn(s2), FadeIn(form[:2]))
        self.play(FadeIn(form[2]))
        self.wait(1.5)

        # 3) fine mesh, sensitivities -------------------------------------------
        s3 = label(f"3) fine mesh: {2 * NELX} × {NELY} elements, uniform start xₑ = 0.5", 24, YELLOW).move_to(s1, aligned_edge=LEFT)
        img0 = density_mobject(mirror(np.full((NELY, NELX), 0.5)), bm.W).move_to(dom)
        self.play(FadeOut(cells), FadeOut(zoom), FadeIn(img0), FadeOut(s2), FadeIn(s3))
        self.bring_to_front(dom, load, sups)
        self.wait(0.6)
        s4 = label("4) sensitivity ∂C/∂xₑ by the adjoint (free for compliance): where is material useful?", 22, YELLOW).move_to(s1, aligned_edge=LEFT)
        sv = mirror(S[0])
        sv = np.sqrt(sv / sv.max())
        simg = density_mobject(sv, bm.W, cmap="inferno").move_to(dom)
        self.play(FadeOut(s3), FadeIn(s4), FadeIn(simg), run_time=1.2)
        self.bring_to_front(dom, load, sups)
        self.wait(1.8)

        # 5) iterations ------------------------------------------------------------
        s5 = label("5) update all the densities at once (OC / MMA), new FE analysis, repeat", 24, YELLOW).move_to(s1, aligned_edge=LEFT)
        k = ValueTracker(0)
        im = always_redraw(lambda: density_mobject(mirror(frames[int(np.clip(round(k.get_value()), 0, N - 1))]),
                                                   bm.W).move_to(dom))
        self.play(FadeOut(s4), FadeIn(s5), FadeOut(simg), FadeOut(img0), FadeIn(im))
        self.bring_to_front(dom, load, sups)
        cmin, cmax = 10 ** np.floor(np.log10(min(C))), 10 ** np.ceil(np.log10(max(C)))
        pc = PlotBox([0, N], [cmin, cmax], width=4.6, height=1.9, x_ticks=[0, 40, 80],
                     y_ticks=[cmin, cmax], x_label="iteration", y_label="compliance C",
                     font_size=18, log_y=True)
        pc.move_to(np.array([-4.3, -2.25, 0]))
        cur = always_redraw(lambda: VMobject(color=CYAN, stroke_width=3).set_points_as_corners(
            [pc.c2p(j, C[j]) for j in range(int(np.clip(round(k.get_value()), 1, N - 1)) + 1)]))
        ctr = always_redraw(lambda: label(
            f"iteration {int(round(k.get_value()))}    C = {C[int(np.clip(round(k.get_value()), 0, N - 1))]:.0f}",
            22, CYAN).next_to(pc, UP, buff=0.15).align_to(pc, LEFT))
        self.play(FadeIn(pc))
        self.add(cur, ctr)
        self.play(k.animate.set_value(N - 1), run_time=9, rate_func=lambda t: t ** 1.6)
        self.wait(0.5)

        # summary ------------------------------------------------------------------
        msg = VGroup(
            label("✓ any topology, simple and robust (SIMP + filter)", 22, GREEN),
            label(f"✓ adjoint gradients: {2 * NELX * NELY} variables here, millions OK", 22, GREEN),
            label("✗ grey elements, staircase boundaries", 22, RED),
            label("✗ needs a filter / projection (next slides)", 22, RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        msg.next_to(pc, RIGHT, buff=0.9).align_to(pc, UP)
        self.play(FadeOut(form), FadeIn(msg))
        self.wait(3)
