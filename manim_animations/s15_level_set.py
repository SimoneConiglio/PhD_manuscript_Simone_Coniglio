"""15 - Level-set topology optimisation: the concept.

Part 1 (3-D): the structure is the region where a level-set function phi is
positive; its boundary is the zero level, the cut of the surface by the plane
phi = 0.  Moving the surface up or down moves the boundary, and holes merge
or vanish without any remeshing.
Part 2: real level-set optimisation of the MBB beam (to_levelset.py): crisp
boundary at every iteration, holes merging and vanishing, compliance history.
"""
import numpy as np
from manim import *
from scipy.ndimage import label as cc_label

from common import *
from to_draw import Beam
from to_levelset import levelset_mbb

NELX, NELY = 90, 30
N_IT = 80


def phi0(x, y):
    """Concept surface: a plate with three dents (future holes)."""
    return (0.85 - 1.25 * np.exp(-((x - 1.25) ** 2 + (y - 0.2) ** 2) / 0.45)
            - 1.25 * np.exp(-((x + 1.1) ** 2 + (y + 0.25) ** 2) / 0.5)
            - 0.9 * np.exp(-((x - 0.05) ** 2 + (y - 0.25) ** 2) / 0.25))


def zero_contours(Z, X, Y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure()
    cs = plt.contour(X, Y, Z, levels=[0.0])
    segs = [s for s in cs.allsegs[0] if len(s) > 2]
    plt.close(fig)
    return segs


class LevelSet(ThreeDScene):
    def construct(self):
        ttl = title("Level-set topology optimisation")
        self.add_fixed_in_frame_mobjects(ttl)

        # ---------------------------------------------------------------- 3-D concept
        self.set_camera_orientation(phi=62 * DEGREES, theta=-62 * DEGREES, zoom=0.95)
        ax = ThreeDAxes(x_range=[-3, 3, 1], y_range=[-2, 2, 1], z_range=[-1.5, 1.5, 1],
                        x_length=7, y_length=4.7, z_length=3.2, tips=False,
                        axis_config={"stroke_opacity": 0}).shift(DOWN * 0.3)
        s = ValueTracker(0.0)

        def phi(u, v):
            return phi0(u, v) + s.get_value()

        def surf():
            sf = Surface(lambda u, v: ax.c2p(u, v, phi(u, v)), u_range=[-3, 3], v_range=[-2, 2],
                         resolution=(36, 24), fill_opacity=0.75, stroke_width=0.3, stroke_color=GREY)
            sf.set_fill_by_value(axes=ax, colorscale=[(BLUE, -0.9), (GREY, 0.0), (ORANGE, 0.9)], axis=2)
            return sf

        plane = Polygon(*[ax.c2p(x, y, 0) for x, y in [(-3, -2), (3, -2), (3, 2), (-3, 2)]],
                        fill_color=WHITE, fill_opacity=0.12, stroke_color=WHITE, stroke_width=1.5)
        xs, ys = np.linspace(-3, 3, 241), np.linspace(-2, 2, 161)
        XX, YY = np.meshgrid(xs, ys)

        def bound():
            g = VGroup()
            for seg in zero_contours(phi0(XX, YY) + s.get_value(), XX, YY):
                g.add(VMobject(color=YELLOW, stroke_width=5).set_points_as_corners(
                    [ax.c2p(px, py, 0) for px, py in seg]))
            return g

        S = always_redraw(surf)
        B = always_redraw(bound)

        # top view of the structure: material where phi > 0
        mat_rgb = np.array([0xE0, 0x9A, 0x3A, 255], np.uint8)
        void_rgb = np.array([0x2B, 0x31, 0x37, 255], np.uint8)
        xi, yi = np.linspace(-3, 3, 300), np.linspace(2, -2, 200)
        XI, YI = np.meshgrid(xi, yi)

        def top_view():
            pos = (phi0(XI, YI) + s.get_value()) > 0
            im = ImageMobject(np.where(pos[..., None], mat_rgb, void_rgb))
            im.stretch_to_fit_width(2.7).stretch_to_fit_height(1.8)
            return im.to_corner(UR, buff=0.5).shift(DOWN * 0.75)
        TV = always_redraw(top_view)
        tv_frame = Rectangle(width=2.7, height=1.8, color=WHITE, stroke_width=1.5).to_corner(UR, buff=0.5).shift(DOWN * 0.75)
        tv_t = label("top view: the structure", 20, GREY).next_to(tv_frame, DOWN, buff=0.1)
        cap1 = VGroup(
            MathTex(r"\phi(x) > 0", r"\;:\ \text{material}", font_size=34, color=ORANGE),
            MathTex(r"\phi(x) = 0", r"\;:\ \text{boundary } \partial\Omega", font_size=34, color=YELLOW),
            MathTex(r"\phi(x) < 0", r"\;:\ \text{void}", font_size=34, color=BLUE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).to_corner(DR, buff=0.5)
        sub = label("The design is the region where a function φ is positive", 24, YELLOW)
        sub.next_to(ttl, DOWN, buff=0.15, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(sub, cap1)
        self.remove(sub, cap1)
        self.play(FadeIn(sub), Create(plane))
        self.play(FadeIn(S), run_time=1.5)
        self.play(FadeIn(cap1[0]), FadeIn(cap1[2]))
        self.play(Create(B), FadeIn(cap1[1]))
        self.add_fixed_in_frame_mobjects(TV, tv_frame, tv_t)
        self.remove(TV, tv_frame, tv_t)
        self.play(FadeIn(TV), FadeIn(tv_frame), FadeIn(tv_t))
        self.wait(1)
        sub2 = label("Move φ up / down: the boundary moves, holes merge or vanish, no remeshing", 24, YELLOW)
        sub2.move_to(sub, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(sub2)
        self.remove(sub2)
        self.play(FadeOut(sub), FadeIn(sub2))
        self.begin_ambient_camera_rotation(rate=0.08)
        self.play(s.animate.set_value(-0.45), run_time=4, rate_func=smooth)
        self.play(s.animate.set_value(0.45), run_time=4, rate_func=smooth)
        self.play(s.animate.set_value(0.0), run_time=2, rate_func=smooth)
        self.stop_ambient_camera_rotation()
        hj = MathTex(r"\frac{\partial \phi}{\partial t} = V\,|\nabla \phi|", font_size=40, color=WHITE)
        hj_t = label("Hamilton-Jacobi: the boundary moves\nwith the normal velocity V", 22, GREY)
        hjg = VGroup(hj, hj_t).arrange(DOWN, aligned_edge=LEFT, buff=0.15).to_corner(DL, buff=0.5)
        self.add_fixed_in_frame_mobjects(hjg)
        self.remove(hjg)
        self.play(FadeIn(hjg))
        self.wait(2)

        # ---------------------------------------------------------------- MBB run
        self.play(FadeOut(S), FadeOut(B), FadeOut(plane), FadeOut(cap1), FadeOut(hjg), FadeOut(sub2),
                  FadeOut(TV), FadeOut(tv_frame), FadeOut(tv_t))
        self.set_camera_orientation(phi=0, theta=-90 * DEGREES, zoom=1)
        hist = levelset_mbb(NELX, NELY, 0.5, n_iter=N_IT)
        PHI, RHO, C = hist["phi"], hist["rho"], hist["c"]
        N = len(RHO)
        bm = Beam(9.0, (-1.6, 1.2, 0), NELX, NELY)
        dom, load, sups = bm.frame()
        sub3 = label("MBB beam: start from a perforated domain, the velocity comes from the strain energy",
                     22, YELLOW).move_to(sub2, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(sub3)
        self.remove(sub3)
        k = ValueTracker(0)
        Xn = np.arange(NELX + 1)
        Yn = NELY - np.arange(NELY + 1)

        def idx():
            return int(np.clip(round(k.get_value()), 0, N - 1))

        def design():
            return density_mobject(mirror(RHO[idx()]), bm.W).move_to(dom)

        def contour():
            i = idx()
            g = VGroup()
            for seg in zero_contours(PHI[i], *np.meshgrid(Xn, Yn)):
                for side in (1, -1):
                    g.add(VMobject(color=YELLOW, stroke_width=3).set_points_as_corners(
                        [bm.pt(px, py, side) for px, py in seg]))
            return g

        D = always_redraw(design)
        Bd = always_redraw(contour)
        self.play(FadeIn(sub3), FadeIn(D), FadeIn(Bd), Create(dom), GrowArrow(load[0]), FadeIn(load[1]), FadeIn(sups))
        self.bring_to_front(Bd, dom, load, sups)

        def n_holes(i):
            void = mirror(RHO[i]) < 0.5
            return int(cc_label(void)[1])

        cmin, cmax = 10 ** np.floor(np.log10(min(C))), 10 ** np.ceil(np.log10(max(C)))
        pc = PlotBox([0, N], [cmin, cmax], width=4.6, height=1.9, x_ticks=[0, 40, 80],
                     y_ticks=[cmin, cmax], x_label="iteration", y_label="compliance C",
                     font_size=18, log_y=True)
        pc.move_to(np.array([-4.3, -2.25, 0]))
        cur = always_redraw(lambda: VMobject(color=CYAN, stroke_width=3).set_points_as_corners(
            [pc.c2p(j, C[j]) for j in range(max(idx(), 1) + 1)]))
        ctr = always_redraw(lambda: label(
            f"iteration {idx()}    C = {C[idx()]:.0f}    holes: {n_holes(idx())}", 22, CYAN)
            .next_to(pc, UP, buff=0.15).align_to(pc, LEFT))
        form = VGroup(
            MathTex(r"\Omega=\{x:\ \phi(x)>0\}", font_size=32),
            MathTex(r"\frac{\partial \phi}{\partial t}=V\,|\nabla\phi|,\qquad V = \varepsilon(u):A\,\varepsilon(u)-\lambda",
                    font_size=30),
            label("V > 0: material added where the strain energy is high", 20, GREY),
            label("λ is set so that the volume reaches 50%", 20, GREY),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        form.next_to(pc, RIGHT, buff=0.9).align_to(pc, UP).shift(UP * 0.4)
        self.play(FadeIn(pc), FadeIn(form))
        self.add(cur, ctr)
        self.wait(0.5)
        self.play(k.animate.set_value(N - 1), run_time=12, rate_func=lambda t: t ** 1.3)
        self.wait(0.5)
        msg = VGroup(
            label("✓ crisp, smooth boundary at every iteration (no grey)", 22, GREEN),
            label("✓ topology changes: holes merge and vanish", 22, GREEN),
            label("✗ no new holes (without topological derivative):", 22, RED),
            label("   the result depends on the initial holes", 22, RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        msg.move_to(form, aligned_edge=LEFT)
        self.play(FadeOut(form), FadeIn(msg))
        self.wait(3)
