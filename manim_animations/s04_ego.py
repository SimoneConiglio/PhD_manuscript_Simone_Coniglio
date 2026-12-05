"""04 - Efficient Global Optimization (Kriging + Expected Improvement), 1-D.

Slide 52 (replaces the static 6-panel figure).
"""
import numpy as np
from manim import *
from scipy.stats import norm

from common import *

X0, X1 = 0.0, 25.0


def f(x):
    return x * np.sin(x)


def gp_fit(X, Y, xs):
    """Simple ordinary Kriging with a Gaussian kernel; the length scale is
    chosen by maximum likelihood on a grid."""
    best = None
    for ell in np.linspace(0.8, 6.0, 60):
        K = np.exp(-0.5 * (X[:, None] - X[None, :]) ** 2 / ell ** 2) + 1e-8 * np.eye(len(X))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            continue
        Ki1 = np.linalg.solve(K, np.ones(len(X)))
        mu = Ki1 @ Y / Ki1.sum()
        r = Y - mu
        s2 = r @ np.linalg.solve(K, r) / len(X)
        nll = len(X) * np.log(s2 + 1e-12) + 2 * np.log(np.diag(L)).sum()
        if best is None or nll < best[0]:
            best = (nll, ell, mu, s2, K)
    _, ell, mu, s2, K = best
    k = np.exp(-0.5 * (xs[:, None] - X[None, :]) ** 2 / ell ** 2)
    Kinv = np.linalg.inv(K)
    m = mu + k @ Kinv @ (Y - mu)
    v = s2 * np.maximum(1 - np.einsum("ij,jk,ik->i", k, Kinv, k), 1e-12)
    return m, np.sqrt(v)


def expected_improvement(m, s, ybest):
    z = (ybest - m) / s
    return (ybest - m) * norm.cdf(z) + s * norm.pdf(z)


class EGO(Scene):
    def construct(self):
        ttl = title("Efficient Global Optimization (EGO)")
        self.add(ttl)

        xs = np.linspace(X0, X1, 400)
        top = PlotBox([X0, X1], [-30, 30], width=8.0, height=3.0,
                      x_ticks=[0, 5, 10, 15, 20, 25], y_ticks=[-20, 0, 20],
                      y_label="o(x)")
        top.move_to(np.array([-2.5, 0.45, 0]))
        bot = PlotBox([X0, X1], [0, 1], width=8.0, height=1.4,
                      x_ticks=[], y_ticks=[], y_label="Expected Improvement")
        bot.shift(top.c2p(X0, -30) - bot.c2p(X0, 1) + DOWN * 0.75)
        self.play(FadeIn(top), FadeIn(bot))

        def curve(box, ys, **kw):
            return VMobject(**kw).set_points_smoothly([box.c2p(x, y) for x, y in zip(xs, ys)])

        truth = DashedVMobject(curve(top, f(xs), color=GREY, stroke_width=2.5), num_dashes=90)
        self.play(Create(truth), run_time=1.2)

        # legend
        leg = VGroup(
            VGroup(DashedLine(ORIGIN, RIGHT * 0.5, color=GREY), label("true function (unknown)", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=GREEN, stroke_width=4), label("Kriging prediction", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Rectangle(width=0.5, height=0.2, fill_color=GREEN, fill_opacity=0.3, stroke_width=0), label("95% confidence", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Dot(color=YELLOW), label("evaluated points", 20)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.5, color=RED, stroke_width=4), label("expected improvement", 20)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        leg.move_to(np.array([1.75, 1.6, 0]), aligned_edge=LEFT)
        self.play(FadeIn(leg))

        # initial DOE (parallel)
        X = np.array([1.0, 8.0, 15.0, 22.0])
        Y = f(X)
        doe_t = label("1) initial design of experiments (run in parallel)", 24, YELLOW)
        doe_t.next_to(ttl, DOWN, aligned_edge=LEFT, buff=0.15)
        pts = VGroup(*[Dot(top.c2p(x, y), color=YELLOW, radius=0.08) for x, y in zip(X, Y)])
        self.play(FadeIn(doe_t), LaggedStart(*[FadeIn(p, scale=2) for p in pts], lag_ratio=0.2))

        def gp_mobs(X, Y):
            m, s = gp_fit(X, Y, xs)
            up = np.clip(m + 1.96 * s, -30, 30)
            lo = np.clip(m - 1.96 * s, -30, 30)
            band = Polygon(*[top.c2p(x, y) for x, y in zip(xs, up)],
                           *[top.c2p(x, y) for x, y in zip(xs[::-1], lo[::-1])],
                           fill_color=GREEN, fill_opacity=0.28, stroke_width=0)
            mean = curve(top, np.clip(m, -30, 30), color=GREEN, stroke_width=4)
            ei = expected_improvement(m, s, Y.min())
            ein = ei / max(ei.max(), 1e-12)
            eic = curve(bot, ein, color=RED, stroke_width=4)
            eif = Polygon(*[bot.c2p(x, y) for x, y in zip(xs, ein)], bot.c2p(X1, 0), bot.c2p(X0, 0),
                          fill_color=RED, fill_opacity=0.2, stroke_width=0)
            return VGroup(band, mean), VGroup(eif, eic), xs[np.argmax(ei)]

        gp, ei, xnext = gp_mobs(X, Y)
        t2 = label("2) build the Kriging surrogate: prediction + uncertainty", 24, YELLOW).move_to(doe_t, aligned_edge=LEFT)
        self.play(FadeOut(doe_t), FadeIn(t2), FadeIn(gp[0]), Create(gp[1]), run_time=1.5)
        self.bring_to_front(pts)
        t3 = label("3) maximise Expected Improvement: low prediction OR high uncertainty", 24, YELLOW).move_to(doe_t, aligned_edge=LEFT)
        self.play(FadeOut(t2), FadeIn(t3), FadeIn(ei[0]), Create(ei[1]), run_time=1.5)

        it_t = label("iteration 0", 24).next_to(leg, DOWN, buff=0.5, aligned_edge=LEFT)
        best_t = label(f"best so far: {Y.min():.2f}", 24).next_to(it_t, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(it_t), FadeIn(best_t))

        t4 = label("4) evaluate the true function there, update, repeat (sequential)", 24, YELLOW).move_to(doe_t, aligned_edge=LEFT)
        first = True
        for k in range(1, 9):
            ei_dot = Dot(bot.c2p(xnext, 1.0), color=RED, radius=0.08)
            vline = DashedLine(bot.c2p(xnext, 1.0), top.c2p(xnext, f(xnext)), color=WHITE, stroke_width=2)
            newp = Dot(top.c2p(xnext, f(xnext)), color=YELLOW, radius=0.08)
            slow = 1.0 if k <= 3 else 0.55
            anims = [FadeIn(ei_dot, scale=2)]
            if first:
                anims += [FadeOut(t3), FadeIn(t4)]
                first = False
            self.play(*anims, run_time=0.5 * slow)
            self.play(Create(vline), run_time=0.6 * slow)
            self.play(FadeIn(newp, scale=2.5), run_time=0.4 * slow)
            pts.add(newp)
            X = np.append(X, xnext)
            Y = np.append(Y, f(xnext))
            gp2, ei2, xnext = gp_mobs(X, Y)
            self.play(Transform(gp, gp2), Transform(ei, ei2), FadeOut(vline), FadeOut(ei_dot),
                      Transform(it_t, label(f"iteration {k}", 24).move_to(it_t, aligned_edge=LEFT)),
                      Transform(best_t, label(f"best so far: {Y.min():.2f}", 24).move_to(best_t, aligned_edge=LEFT)),
                      run_time=1.0 * slow)
            self.bring_to_front(pts)

        xm = X[np.argmin(Y)]
        star = Star(5, outer_radius=0.18, color=YELLOW, fill_opacity=1).move_to(top.c2p(xm, Y.min()))
        self.play(FadeIn(star, scale=2))
        msg = VGroup(label("✓ global, deterministic, no gradients", 20, GREEN),
                     label(f"✓ only {len(X)} evaluations of o(x)", 20, GREEN),
                     label("✗ surrogate cost grows with dimension", 20, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        msg.next_to(best_t, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(FadeIn(msg))
        self.wait(3)
