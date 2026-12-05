"""06c - Gradient-based methods in a narrow curved valley (Rosenbrock).

Slide 46 tree (Gradient based / Order 1 / Order 2).
Steepest descent zig-zags; conjugate gradient and BFGS use the gradient
history; Newton uses the exact curvature.  MMA, like Newton, replaces
the function by an approximation it can minimise easily.
"""
import numpy as np
from manim import *
from scipy.optimize import minimize, rosen, rosen_der, rosen_hess

from common import *

XR2, YR2 = (-2.0, 2.0), (-1.0, 3.0)
X0 = np.array([-1.2, 1.0])


def rosen_xy(x, y):
    return np.log10(1e-3 + (1 - x) ** 2 + 100 * (y - x ** 2) ** 2)


def armijo(x, d, g, max_move=None):
    t = 1.0 if max_move is None else min(1.0, max_move / np.linalg.norm(d))
    while rosen(x + t * d) > rosen(x) + 1e-4 * t * g @ d and t > 1e-10:
        t *= 0.5
    return t


def path_sd(n=3000):
    x = X0.copy(); P = [x]
    for _ in range(n):
        g = rosen_der(x)
        if np.linalg.norm(g) < 1e-5:
            break
        x = x + armijo(x, -g, g, max_move=0.15) * (-g); P.append(x)
    return np.array(P)


def path_newton(n=100):
    x = X0.copy(); P = [x]
    for _ in range(n):
        g = rosen_der(x)
        if np.linalg.norm(g) < 1e-8:
            break
        d = -np.linalg.solve(rosen_hess(x), g)
        if g @ d >= 0:
            d = -g
        x = x + armijo(x, d, g) * d; P.append(x)
    return np.array(P)


def path_scipy(method):
    P = [X0.copy()]
    minimize(rosen, X0, jac=rosen_der, method=method, callback=lambda xk: P.append(xk.copy()),
             options={"gtol": 1e-8})
    return np.array(P)


class GradientMethods(Scene):
    def construct(self):
        ttl = title("Gradient-based methods in a narrow valley")
        self.add(ttl)
        ax, img, grp = landscape_axes(width=5.8, height=5.8, xr=XR2, yr=YR2)
        # replace landscape picture with the Rosenbrock one
        new_img = ImageMobject(np.array(landscape_image(rosen_xy, xr=XR2, yr=YR2, levels=30,
                                                        cmap="viridis", show_con=False)))
        new_img.stretch_to_fit_width(5.8).stretch_to_fit_height(5.8).move_to(img)
        grp[0] = new_img
        plot = Group(*grp).to_edge(LEFT, buff=0.6).shift(DOWN * 0.35)
        self.play(FadeIn(plot))
        sub = MathTex(r"o(x)=(1-x_1)^2+100\,(x_2-x_1^2)^2", font_size=32, color=GREY)
        sub.next_to(ttl, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(sub))

        start = Dot(ax.c2p(*X0), color=WHITE, radius=0.09)
        opt = Star(5, outer_radius=0.16, color=YELLOW, fill_opacity=1).move_to(ax.c2p(1, 1))
        self.play(FadeIn(start, scale=2), FadeIn(opt, scale=2))

        methods = [
            ("Steepest descent", RED, path_sd(), "order 1"),
            ("Conjugate gradient", ORANGE, path_scipy("CG"), "order 1"),
            ("BFGS (quasi-Newton)", CYAN, path_scipy("BFGS"), "order 1 + history"),
            ("Newton", "#FFFFFF", path_newton(), "order 2"),
        ]
        rows = VGroup()
        counters = []
        for name, col, P, order in methods:
            r = VGroup(Line(ORIGIN, RIGHT * 0.45, color=col, stroke_width=5),
                       label(name, 22), label(f"({order})", 18, GREY))
            r.arrange(RIGHT, buff=0.15)
            rows.add(r)
        rows.arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        rows.next_to(plot, RIGHT, buff=0.6).align_to(plot, UP).shift(DOWN * 0.3)
        for r, (name, col, P, order) in zip(rows, methods):
            c = label("0", 22, col).move_to(np.array([6.0, r.get_y(), 0]))
            counters.append(c)
        hdr = label("iterations", 20, GREY).next_to(counters[0], UP, buff=0.25)
        self.play(FadeIn(rows), FadeIn(hdr), *[FadeIn(c) for c in counters])

        K = 45
        trails = []
        for name, col, P, _ in methods:
            t = VMobject(color=col, stroke_width=3.5 if col != "#FFFFFF" else 3)
            t.set_points_as_corners([ax.c2p(*X0), ax.c2p(*X0)])
            trails.append(t)
            self.add(t)
        heads = [Dot(ax.c2p(*X0), radius=0.06, color=col) for _, col, _, _ in methods]
        self.add(*heads)
        for k in range(1, K + 1):
            anims = []
            for i, (name, col, P, _) in enumerate(methods):
                kk = min(k, len(P) - 1)
                pts = [ax.c2p(*p) for p in P[:kk + 1]]
                if len(pts) < 2:
                    pts = pts * 2
                new = VMobject(color=col, stroke_width=trails[i].get_stroke_width()).set_points_as_corners(pts)
                anims.append(Transform(trails[i], new))
                anims.append(heads[i].animate.move_to(pts[-1]))
                txt = f"{kk}" if kk < len(P) - 1 else f"{len(P) - 1} ✓"
                anims.append(Transform(counters[i], label(txt, 22, col).move_to(counters[i], aligned_edge=LEFT)))
            self.play(*anims, run_time=0.45 if k > 6 else 0.8, rate_func=linear)

        # zoom on the steepest-descent zig-zag
        P = methods[0][2][2:K + 1]
        wx, wy = (-1.075, -0.955), (0.91, 1.07)
        size = 2.0
        win = Rectangle(width=ax.c2p(wx[1], 0)[0] - ax.c2p(wx[0], 0)[0],
                        height=ax.c2p(0, wy[1])[1] - ax.c2p(0, wy[0])[1], color=RED, stroke_width=2)
        win.move_to(ax.c2p(np.mean(wx), np.mean(wy)))
        inset_bg = Square(size, fill_color=BG, fill_opacity=0.92, color=RED, stroke_width=2)
        inset_bg.move_to(ax.c2p(-1.28, -0.28))
        o_in = inset_bg.get_center()

        def zin(p):
            return o_in + size * np.array([(p[0] - np.mean(wx)) / (wx[1] - wx[0]) * 0.95,
                                           (p[1] - np.mean(wy)) / (wy[1] - wy[0]) * 0.95, 0])
        zz = VMobject(color=RED, stroke_width=2.5).set_points_as_corners([zin(p) for p in P])
        zd = VGroup(*[Dot(zin(p), radius=0.03, color=RED) for p in P])
        links = VGroup(DashedLine(win.get_corner(DR), inset_bg.get_corner(UR), color=RED, stroke_width=1.5),
                       DashedLine(win.get_corner(DL), inset_bg.get_corner(UL), color=RED, stroke_width=1.5))
        zl = label("zoom", 18, RED).move_to(inset_bg.get_corner(DL) + np.array([0.35, 0.2, 0]))
        self.play(Create(win), Create(links), FadeIn(inset_bg), FadeIn(zl))
        self.play(Create(zz), FadeIn(zd), run_time=2)

        n_sd = len(methods[0][2]) - 1
        sd_t = label(f"{n_sd}!" if n_sd < 3000 else "3000+", 22, RED).move_to(counters[0], aligned_edge=LEFT)
        self.play(Transform(counters[0], sd_t))
        msg = VGroup(
            label("Steepest descent zig-zags: the gradient", 22),
            label("alone ignores the curvature of the valley.", 22),
            label("Curvature (exact or approximated) gives", 22, YELLOW),
            label("much better steps → idea behind SQP, MMA.", 22, YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        msg.next_to(rows, DOWN, buff=0.6, aligned_edge=LEFT)
        self.play(FadeIn(msg[:2]))
        self.wait(0.8)
        self.play(FadeIn(msg[2:]))
        self.wait(3)
