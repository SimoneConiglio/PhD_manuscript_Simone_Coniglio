"""09 - Checkerboards, density filter and Heaviside projection.

Slides 71-73.
A: SIMP without filter -> checkerboards.
B: density filter applied to that field, radius r growing (kernel shown).
C: Heaviside projection of the filtered field, beta growing.
D: real optimisation results: no filter / density filter / filter + projection.
"""
import numpy as np
from manim import *

from common import *

NELX, NELY = 60, 20
W_IMG = 9.0


class Filters(Scene):
    def construct(self):
        ttl = title("Filters and projection")
        self.add(ttl)

        raw = simp_mbb(NELX, NELY, 0.5, schedule=[(80, 3.0, 0)], rmin=0)["frames"][-1]
        filt_run = simp_mbb(NELX, NELY, 0.5, schedule=[(80, 3.0, 0)], rmin=2.0)["frames"][-1]
        proj_run = simp_mbb(NELX, NELY, 0.5, rmin=2.0, move=0.1,
                            schedule=[(40, 3, 1), (25, 3, 2), (25, 3, 4), (25, 3, 8), (25, 3, 16)])["frames"][-1]

        center = np.array([0, 0.95, 0])

        def field_mob(rho):
            # half beam only (symmetry), so that elements and the filter radius stay visible
            return density_mobject(rho, W_IMG).move_to(center)

        frame = Rectangle(width=W_IMG, height=W_IMG * NELY / NELX, color=GREY, stroke_width=1.5).move_to(center)

        # ---------------- A: checkerboards ----------------
        sub = label("1) SIMP without filter → checkerboards (numerical artefact)", 24, YELLOW)
        sub.next_to(ttl, DOWN, buff=0.15, aligned_edge=LEFT)
        img = field_mob(raw)
        self.play(FadeIn(sub), FadeIn(img), Create(frame))
        # zoom on a checkerboard patch
        ex = W_IMG / NELX                # element size on screen
        patch_c = center + np.array([(-NELX / 2 + 45) * ex, (NELY / 2 - 6) * ex, 0])
        zoom_box = Square(10 * ex, color=RED, stroke_width=3).move_to(patch_c)
        self.play(Create(zoom_box))
        ck = raw[1:11, 40:50]
        zoom = density_mobject(ck, 2.0).move_to(np.array([-4.5, -2.5, 0]))
        zf = SurroundingRectangle(zoom, color=RED, buff=0.02)
        links = VGroup(DashedLine(zoom_box.get_corner(DL), zf.get_corner(UL), color=RED, stroke_width=1.5),
                       DashedLine(zoom_box.get_corner(DR), zf.get_corner(UR), color=RED, stroke_width=1.5))
        zt = label("alternating solid/void elements:\nartificially stiff with Q4 elements", 22).next_to(zf, RIGHT, buff=0.4)
        self.play(FadeIn(zoom), Create(zf), Create(links), FadeIn(zt))
        self.wait(2)
        self.play(FadeOut(VGroup(zoom_box, zf, links, zt)), FadeOut(zoom))

        # ---------------- B: density filter ----------------
        sub2 = label("2) density filter: weighted average over a radius r", 24, YELLOW).move_to(sub, aligned_edge=LEFT)
        f1 = MathTex(r"\tilde x_e=\frac{\sum_{i\in N_e} H_{ei}\,x_i}{\sum_{i\in N_e} H_{ei}},\qquad H_{ei}=\max(0,\ r-\|X_e-X_i\|)",
                     font_size=32).move_to(np.array([0, -2.0, 0]))
        self.play(FadeOut(sub), FadeIn(sub2), Write(f1))
        r = ValueTracker(0.0)
        cache = {}

        def filtered(rv):
            key = round(rv, 2)
            if key not in cache:
                cache[key] = (filter_matrix(NELX, NELY, rv) @ raw.T.ravel()).reshape(NELX, NELY).T
            return cache[key]

        img2 = always_redraw(lambda: field_mob(filtered(r.get_value())))
        kern_pos = ValueTracker(0.0)

        def kernel():
            rv = max(r.get_value(), 0.05)
            x = -NELX / 2 + 5 + kern_pos.get_value() * (NELX - 10)
            c = center + np.array([x * ex, 2 * ex, 0])
            return VGroup(Circle(rv * ex, color=CYAN, stroke_width=4).move_to(c),
                          Dot(c, radius=0.04, color=CYAN))

        kern = always_redraw(kernel)
        r_t = always_redraw(lambda: MathTex(rf"r = {r.get_value():.1f}\ \text{{elements}}", font_size=34, color=CYAN)
                            .next_to(f1, DOWN, buff=0.35))
        self.remove(img)
        self.add(img2, frame, kern)
        self.play(FadeIn(r_t))
        self.play(r.animate.set_value(2.0), kern_pos.animate.set_value(1.0), run_time=5, rate_func=linear)
        b1 = label("✓ no checkerboards   ✓ minimum length scale   ✗ grey, blurry boundaries", 22)
        b1.next_to(r_t, DOWN, buff=0.3)
        self.play(FadeOut(kern), FadeIn(b1))
        self.wait(2)

        # ---------------- C: Heaviside projection ----------------
        base = filtered(2.0)
        sub3 = label("3) Heaviside projection: push the filtered field to 0/1", 24, YELLOW).move_to(sub, aligned_edge=LEFT)
        f2 = MathTex(r"\bar x_e=\frac{\tanh(\beta\eta)+\tanh(\beta(\tilde x_e-\eta))}{\tanh(\beta\eta)+\tanh(\beta(1-\eta))}",
                     font_size=32)
        f2.move_to(np.array([-2.6, -2.2, 0]))
        self.play(FadeOut(sub2), FadeIn(sub3), FadeOut(f1), FadeOut(r_t), FadeOut(b1))
        self.play(Write(f2))
        lb = 0.0  # log2 beta
        beta = ValueTracker(0.0)
        pb = PlotBox([0, 1], [0, 1], width=1.8, height=1.8, x_ticks=[0, 1], y_ticks=[0, 1],
                     x_label="x̃", y_label="x̄", font_size=18)
        pb.move_to(np.array([4.2, -2.35, 0]))
        xs = np.linspace(0, 1, 120)

        def bval():
            return 2 ** beta.get_value() if beta.get_value() > 0 else 1e-3

        pc = always_redraw(lambda: VMobject(color=CYAN, stroke_width=4).set_points_as_corners(
            [pb.c2p(x, y) for x, y in zip(xs, heaviside(xs, bval())[0])]))
        b_t = always_redraw(lambda: MathTex(rf"\beta = {bval():.0f}" if bval() >= 1 else r"\beta \to 0",
                                            font_size=34, color=CYAN).next_to(f2, DOWN, buff=0.35))
        img3 = always_redraw(lambda: field_mob(heaviside(base, bval())[0]))
        self.remove(img2)
        self.add(img3, frame)
        self.play(FadeIn(pb), FadeIn(pc), FadeIn(b_t))
        self.play(beta.animate.set_value(6.0), run_time=5, rate_func=linear)
        self.wait(1.5)

        # ---------------- D: real optimised designs ----------------
        self.play(*[FadeOut(m) for m in (sub3, f2, pb, pc, b_t, img3, frame)])
        sub4 = label("Optimised designs (same problem, same volume)", 24, YELLOW).move_to(sub, aligned_edge=LEFT)
        w = 6.4
        designs = Group()
        for rho, txt in [(raw, "no filter"), (filt_run, "density filter"),
                         (proj_run, "filter + Heaviside (β continuation)")]:
            im = density_mobject(mirror(rho), w)
            t = label(txt, 22).next_to(im, LEFT, buff=0.3)
            designs.add(Group(im, SurroundingRectangle(im, color=GREY, buff=0.02, stroke_width=1), t))
        designs.arrange(DOWN, buff=0.35)
        for d in designs:
            d.shift(RIGHT * (1.6 - d[0].get_center()[0]))
        designs.move_to(designs.get_center() * [1, 0, 0] + DOWN * 0.45)
        self.play(FadeIn(sub4))
        for d in designs:
            self.play(FadeIn(d, shift=UP * 0.2), run_time=0.8)
        self.wait(3.5)
