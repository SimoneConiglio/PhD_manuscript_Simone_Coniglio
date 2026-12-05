"""12 - Closing comparison: GA vs Nelder-Mead vs gradient-based (SLSQP).

Placed after the MMA slides (61/62).  All three solvers run on the same
landscape and are synchronised on the number of function evaluations.
The two local methods are started from the same two points.
"""
import numpy as np
from manim import *
from scipy.optimize import minimize

from common import *
from nelder_mead import nelder_mead
from s03_genetic import run_ga, POP

STARTS = [((0.0, -2.5), CYAN), ((-2.4, 1.8), ORANGE)]


def slsqp_path(x0):
    cnt = [0]

    def f(v):
        cnt[0] += 1
        return obj(*v)

    def j(v):
        cnt[0] += 1          # one adjoint solve
        h = 1e-6
        return np.array([(obj(v[0] + h, v[1]) - obj(v[0] - h, v[1])) / 2 / h,
                         (obj(v[0], v[1] + h) - obj(v[0], v[1] - h)) / 2 / h])
    path = [(np.array(x0, float), 0)]
    minimize(f, x0, jac=j, method="SLSQP", bounds=[(-3, 3)] * 2,
             constraints=[{"type": "ineq", "fun": lambda v: -con(*v)}],
             callback=lambda xk: path.append((xk.copy(), cnt[0])))
    return path


def nm_path(x0):
    log, _, _ = nelder_mead(penalized, x0, n_it=60)
    path = [(np.array(x0, float), 3)]
    for st in log:
        path.append((st["new"][0].copy(), st["nfev"]))
    return path


def upto(path, budget):
    pts = [p for p, n in path if n <= budget]
    return pts if pts else [path[0][0]]


class Race(Scene):
    def construct(self):
        ttl = title("Same problem, three families of solvers")
        self.add(ttl)
        W = 3.9
        panels = []
        names = ["Genetic algorithm\n(order 0, global, stochastic)",
                 "Nelder-Mead simplex\n(order 0, local)",
                 "SLSQP\n(order 1, local, gradients)"]
        grp_all = Group()
        for nm in names:
            ax, img, grp = landscape_axes(width=W, height=W, with_labels=False)
            g = Group(*grp)
            t = label(nm, 20).next_to(g, UP, buff=0.15)
            grp_all.add(Group(g, t))
            panels.append(ax)
        grp_all.arrange(RIGHT, buff=0.45).move_to(UP * 0.15)
        self.play(FadeIn(grp_all))
        g_opt, l_opt = find_minima()
        for ax in panels:
            self.add(Star(5, outer_radius=0.11, color=YELLOW, fill_opacity=1).move_to(ax.c2p(*g_opt)))

        gens = run_ga()
        nm = [nm_path(s) for s, _ in STARTS]
        sq = [slsqp_path(s) for s, _ in STARTS]
        budget = ValueTracker(0)

        def ga_mob():
            b = budget.get_value()
            k = int(np.clip(b // POP - 1, 0, len(gens) - 1)) if b >= POP else None
            if k is None:
                return VGroup()
            return VGroup(*[Dot(panels[0].c2p(*p), radius=0.05, color=WHITE) for p in gens[k]["pop"]])

        def local_mob(i, paths):
            def f():
                b = budget.get_value()
                g = VGroup()
                for path, (_, col) in zip(paths, STARTS):
                    pts = upto(path, b)
                    pp = [panels[i].c2p(*p) for p in pts]
                    if len(pp) == 1:
                        pp = pp * 2
                    g.add(VMobject(color=col, stroke_width=3).set_points_as_corners(pp))
                    g.add(Dot(pp[-1], radius=0.06, color=col))
                return g
            return f

        self.add(always_redraw(ga_mob), always_redraw(local_mob(1, nm)), always_redraw(local_mob(2, sq)))

        def counters():
            b = budget.get_value()
            g = VGroup()
            # GA
            if b >= POP:
                k = int(np.clip(b // POP - 1, 0, len(gens) - 1))
                best = gens[k]["f"].min()
                g.add(label(f"{POP * (k + 1)} evals, best {best:.2f}", 20))
            else:
                g.add(label("0 evals", 20))
            for paths, i in ((nm, 1), (sq, 2)):
                txt = []
                for path, (_, col) in zip(paths, STARTS):
                    used = max([n for _, n in path if n <= b] + [0])
                    done = b >= path[-1][1]
                    txt.append((f"{used} evals" + (" ✓" if done else ""), col))
                g.add(VGroup(*[label(t, 20, c) for t, c in txt]).arrange(DOWN, buff=0.08))
            for m, ax in zip(g, panels):
                m.next_to(ax, DOWN, buff=0.25)
            return g

        ct = always_redraw(counters)
        b_t = always_redraw(lambda: label(f"function evaluations used: {int(budget.get_value())}", 26, YELLOW)
                            .to_edge(DOWN, buff=0.35))
        self.add(ct, b_t)
        self.play(budget.animate.set_value(70), run_time=7, rate_func=linear)
        self.wait(0.8)
        self.play(budget.animate.set_value(POP * (len(gens) + 1)), run_time=6, rate_func=linear)
        self.wait(1)
        self.play(FadeOut(b_t))
        msg = label("Local methods are cheap but depend on the start;  GA is global but costly.", 24, YELLOW)
        msg.to_edge(DOWN, buff=0.35)
        self.play(FadeIn(msg))
        self.wait(3)
