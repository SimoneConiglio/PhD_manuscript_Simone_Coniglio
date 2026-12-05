"""13 - DIRECT (DIviding RECTangles), as in scipy.optimize.direct.

New slide after the EGO slides.  Left: the common landscape is divided into
rectangles, each sampled at its centre.  Right: every rectangle as a point
(size d, value f); the potentially optimal ones lie on the lower-right convex
hull: for SOME Lipschitz constant K they could contain the best point.
"""
import numpy as np
from manim import *

from common import *
from direct_alg import direct

N_IT = 18
FMIN, FMAX = -1.2, 1.2


class Direct(Scene):
    def construct(self):
        ttl = title("DIRECT: dividing rectangles")
        self.add(ttl)
        ax, img, grp = landscape_axes(width=5.6, height=5.6)
        plot = Group(*grp).to_edge(LEFT, buff=0.6).shift(DOWN * 0.4)
        self.play(FadeIn(plot))

        log, xbest, fbest = direct(penalized, [XR[0], YR[0]], [XR[1], YR[1]], n_iter=N_IT)

        def to_dom(u):
            return np.array([XR[0] + u[0] * (XR[1] - XR[0]), YR[0] + u[1] * (YR[1] - YR[0])])

        def rect_mob(c, s):
            lo, hi = to_dom(c - s / 2), to_dom(c + s / 2)
            p0, p1 = ax.c2p(*lo), ax.c2p(*hi)
            r = Rectangle(width=p1[0] - p0[0], height=p1[1] - p0[1],
                          stroke_color=WHITE, stroke_width=1.2, stroke_opacity=0.8)
            return r.move_to((p0 + p1) / 2)

        def dot_mob(c):
            return Dot(ax.c2p(*to_dom(c)), radius=0.035, color=WHITE)

        # right: (d, f) diagram
        box = PlotBox([0, 0.75], [FMIN, FMAX], width=4.6,
                      x_ticks=[0, 0.25, 0.5, 0.75], y_ticks=[-1, 0, 1], fmt="{:g}", height=2.6,
                      x_label="rectangle size d (half diagonal)", y_label="f at the centre")
        box.next_to(plot, RIGHT, buff=1.1).align_to(plot, UP).shift(DOWN * 0.35)

        def scatter(entry):
            g = VGroup()
            po = set(entry["po"])
            for i, (dd, ff) in enumerate(zip(entry["d"], entry["f"])):
                g.add(Dot(box.c2p(dd, np.clip(ff, FMIN, FMAX)), radius=0.05 if i in po else 0.035,
                          color=YELLOW if i in po else GREY))
            if len(entry["hull"]) > 1:
                pts = [box.c2p(entry["d"][i], np.clip(entry["f"][i], FMIN, FMAX)) for i in entry["hull"]]
                g.add(VMobject(color=YELLOW, stroke_width=2.5).set_points_as_corners(pts))
            return g

        cap = label("", 22)

        def caption(txt, color=YELLOW):
            return label(txt, 22, color).next_to(box, DOWN, buff=0.6).align_to(box, LEFT)

        self.play(FadeIn(box))

        e0 = log[0]
        R = [rect_mob(e0["centers"][0], e0["sides"][0])]      # one mobject per rectangle, never re-created
        D = [dot_mob(e0["centers"][0])]
        cap = caption("1) sample f at the centre of the domain")
        self.play(Create(R[0]), FadeIn(D[0], scale=2), FadeIn(cap))
        Sc = scatter(dict(e0, po=[], hull=[]))
        self.play(FadeIn(Sc))
        counter = lambda k, n: label(f"iteration {k}   ·   {n} function evaluations", 22, WHITE).to_corner(UR, buff=0.45)
        it_t = counter(0, 1)
        self.play(FadeIn(it_t))

        texts = {
            0: "2) trisect along the longest side,\n    sample the two new centres",
            1: "3) select the potentially optimal rectangles:\n    lower-right convex hull of (d, f)",
            2: "big d = explore,  low f = exploit:\n    every slope K of the hull is tried",
        }
        for k in range(N_IT):
            e, nxt = log[k], log[k + 1]
            slow = k < 4
            po = e["po"]
            if k in texts:
                self.play(Transform(cap, caption(texts[k])), run_time=0.6)
            # 1) highlight the potentially optimal rectangles
            hl = VGroup(*[rect_mob(e["centers"][i], e["sides"][i]).set_fill(YELLOW, opacity=0.35)
                          .set_stroke(YELLOW, width=2.5, opacity=1) for i in po])
            hd = VGroup(*[Dot(D[i].get_center(), radius=0.06, color=YELLOW) for i in po])
            new_sc = scatter(e)
            self.play(FadeIn(hl), FadeIn(hd), FadeOut(Sc), FadeIn(new_sc), run_time=0.8 if slow else 0.3)
            Sc = new_sc
            if slow:
                self.wait(1.0 if k < 3 else 0.4)
            # 2) divide: the selected rectangles shrink, the new ones appear
            n_old = len(R)
            shrink = [R[i].animate.become(rect_mob(nxt["centers"][i], nxt["sides"][i])) for i in po]
            for j in range(n_old, len(nxt["centers"])):
                R.append(rect_mob(nxt["centers"][j], nxt["sides"][j]))
                D.append(dot_mob(nxt["centers"][j]))
            new_r = VGroup(*R[n_old:])
            new_d = VGroup(*D[n_old:])
            new_sc = scatter(dict(nxt, po=[], hull=[]))
            self.play(*shrink, FadeOut(hl), FadeOut(hd), FadeIn(new_r), *[FadeIn(d, scale=2) for d in new_d],
                      FadeOut(Sc), FadeIn(new_sc),
                      Transform(it_t, counter(k + 1, nxt["nfev"])),
                      run_time=1.0 if slow else 0.35)
            Sc = new_sc
            if k == 3:
                self.play(Transform(cap, caption("... repeat", WHITE)), run_time=0.5)

        star = Star(5, outer_radius=0.16, color=YELLOW, fill_opacity=1).move_to(ax.c2p(*xbest))
        self.play(FadeIn(star, scale=2), FadeOut(cap))
        msg = VGroup(
            label(f"best point after {log[-1]['nfev']} evaluations", 20, YELLOW),
            label("✓ global, deterministic, no gradients, no tuning", 20, GREEN),
            label("✗ only bounds (constraints via penalty), slow final", 20, RED),
            label("   refinement, practical up to ~10-20 variables", 20, RED),
            Text("scipy.optimize.direct(f, bounds)", font="DejaVu Sans Mono", font_size=20, color=CYAN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        msg.next_to(box, DOWN, buff=0.4).align_to(box, LEFT)
        self.play(FadeIn(msg))
        self.wait(3)
