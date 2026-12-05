"""03 - Genetic algorithm on the common landscape.

Slides 49-50.  The first generation is decomposed step by step
(fitness -> selection -> recombination -> mutation -> elitism),
then the evolution is played fast with a best-fitness history and an
evaluation counter.
"""
import numpy as np
from manim import *

from common import *

POP = 24
N_GEN = 18
ELITE = 2
P_MUT = 0.15
SIGMA_MUT = 0.6


def run_ga(seed=4):
    rng = np.random.default_rng(seed)
    pop = rng.uniform(-2.8, 2.8, size=(POP, 2))
    pop[:, 1] = rng.uniform(-2.8, 2.8, POP)
    gens = []
    for g in range(N_GEN + 1):
        f = penalized(pop[:, 0], pop[:, 1])
        fit = (f.max() - f) + 1e-9                       # to maximise
        order = np.argsort(f)
        elite = order[:ELITE]
        prob = fit / fit.sum()
        n_child = POP - ELITE
        parents = rng.choice(POP, size=(n_child, 2), p=prob)
        alpha = rng.uniform(-0.25, 1.25, size=(n_child, 1))      # BLX blend
        children = alpha * pop[parents[:, 0]] + (1 - alpha) * pop[parents[:, 1]]
        children = np.clip(children, -2.95, 2.95)
        mutated = rng.random(n_child) < P_MUT
        mutants = children.copy()
        mutants[mutated] += rng.normal(0, SIGMA_MUT, size=(mutated.sum(), 2))
        mutants = np.clip(mutants, -2.95, 2.95)
        gens.append(dict(pop=pop.copy(), f=f, elite=elite, parents=parents,
                         children=children, mutants=mutants, mutated=mutated))
        pop = np.vstack([pop[elite], mutants])
    return gens


class GeneticAlgorithm(Scene):
    def construct(self):
        ttl = title("Genetic Algorithm")
        self.add(ttl)
        ax, img, grp = landscape_axes(width=5.8, height=5.8)
        plot = Group(*grp).to_edge(LEFT, buff=0.6).shift(DOWN * 0.35)
        self.play(FadeIn(plot))

        gens = run_ga()
        g_opt, _ = find_minima()
        f_opt = penalized(*g_opt)
        star = Star(5, outer_radius=0.15, color=YELLOW, fill_opacity=0.9).move_to(ax.c2p(*g_opt))
        self.add(star)

        fmin, fmax = -1.1, 1.0

        def fit_color(f):
            a = np.clip((f - fmin) / (fmax - fmin), 0, 1)
            return interpolate_color(ManimColor("#FFFFFF"), ManimColor("#FF4040"), a)

        def make_dots(P, F=None, color=WHITE):
            return VGroup(*[Dot(ax.c2p(*p), radius=0.08,
                                color=fit_color(F[i]) if F is not None else color,
                                stroke_color=BLACK, stroke_width=1.5)
                            for i, p in enumerate(P)])

        # step panel on the right
        steps = ["1. Initial population", "2. Fitness evaluation", "3. Selection",
                 "4. Recombination", "5. Mutation", "6. Elitism", "7. New generation"]
        step_txt = VGroup(*[label(s, 26, GREY) for s in steps]).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        step_txt.next_to(plot, RIGHT, buff=0.7).align_to(plot, UP).shift(DOWN * 0.1)
        self.play(FadeIn(step_txt))

        def highlight(i):
            return [step_txt[j].animate.set_color(YELLOW if j == i else GREY) for j in range(len(steps))]

        G = gens[0]
        dots = make_dots(G["pop"])
        self.play(*highlight(0), LaggedStart(*[FadeIn(d, scale=2) for d in dots], lag_ratio=0.04))
        self.wait(0.4)

        # fitness
        self.play(*highlight(1), *[d.animate.set_color(fit_color(G["f"][i])) for i, d in enumerate(dots)])
        legend = VGroup(Dot(color=WHITE), label("good", 20), Dot(color="#FF4040"), label("bad", 20)).arrange(RIGHT, buff=0.15)
        legend.next_to(step_txt, DOWN, buff=0.4, aligned_edge=LEFT)
        self.play(FadeIn(legend))
        self.wait(0.4)

        # selection: chance proportional to fitness
        sel = np.unique(G["parents"])
        self.play(*highlight(2), *[d.animate.set_opacity(1.0 if i in sel else 0.15)
                                   for i, d in enumerate(dots)])
        self.wait(0.6)

        # recombination (show a subset of pairs to keep it readable)
        show = range(0, len(G["parents"]), 1)
        lines = VGroup(*[DashedLine(ax.c2p(*G["pop"][a]), ax.c2p(*G["pop"][b]),
                                    color=CYAN, stroke_width=2, dash_length=0.06)
                         for a, b in G["parents"][list(show)]])
        kids = make_dots(G["children"], color=CYAN)
        self.play(*highlight(3), Create(lines), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(k, scale=1.6) for k in kids], lag_ratio=0.03), run_time=1.0)
        self.play(FadeOut(lines))

        # mutation
        mut_idx = np.where(G["mutated"])[0]
        arrows = VGroup(*[Arrow(ax.c2p(*G["children"][i]), ax.c2p(*G["mutants"][i]), buff=0.05,
                                color=PURPLE, stroke_width=4, max_tip_length_to_length_ratio=0.3)
                          for i in mut_idx])
        self.play(*highlight(4), *[kids[i].animate.set_color(PURPLE) for i in mut_idx])
        self.play(*[GrowArrow(a) for a in arrows],
                  *[kids[i].animate.move_to(ax.c2p(*G["mutants"][i])) for i in mut_idx], run_time=1.0)
        self.play(FadeOut(arrows))

        # elitism
        rings = VGroup(*[Circle(0.17, color=YELLOW, stroke_width=4).move_to(dots[i]) for i in G["elite"]])
        self.play(*highlight(5), Create(rings), *[dots[i].animate.set_opacity(1) for i in G["elite"]])
        self.wait(0.5)

        # new generation
        others = [i for i in range(POP) if i not in G["elite"]]
        self.play(*highlight(6), FadeOut(VGroup(*[dots[i] for i in others])), FadeOut(rings),
                  *[k.animate.set_color(WHITE) for k in kids])
        new = VGroup(*[dots[i] for i in G["elite"]], *kids)
        self.remove(*dots)
        self.add(new)
        dots = new
        self.wait(0.5)

        # ---------------- fast evolution ----------------
        self.play(FadeOut(step_txt), FadeOut(legend))
        hax = PlotBox([0, N_GEN], [-1.1, 0.5], width=4.6, height=2.6,
                      x_ticks=[0, 6, 12, 18], y_ticks=[-1.0, -0.5, 0.0, 0.5],
                      x_label="generation", y_label="best objective")
        hax.next_to(plot, RIGHT, buff=1.2).align_to(plot, UP).shift(DOWN * 0.45)
        hxl, hyl = VGroup(), VGroup()
        opt_line = DashedLine(hax.c2p(0, f_opt), hax.c2p(N_GEN, f_opt), color=YELLOW)
        gen_t = label("generation 0", 26).next_to(hax, DOWN, buff=0.5).align_to(hax, LEFT)
        ev_t = label(f"function evaluations: {POP}", 26).next_to(gen_t, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(Create(hax), FadeIn(hxl, hyl), Create(opt_line), FadeIn(gen_t, ev_t))

        best = [g["f"].min() for g in gens]
        prev = hax.c2p(0, best[0])
        self.add(Dot(prev, radius=0.04))
        for k in range(1, N_GEN + 1):
            G = gens[k]
            target = [ax.c2p(*p) for p in G["pop"]]
            seg = Line(prev, hax.c2p(k, best[k]), color=WHITE, stroke_width=3)
            prev = hax.c2p(k, best[k])
            self.play(*[d.animate.move_to(t).set_color(fit_color(G["f"][i]))
                        for i, (d, t) in enumerate(zip(dots, target))],
                      Create(seg),
                      Transform(gen_t, label(f"generation {k}", 26).move_to(gen_t, aligned_edge=LEFT)),
                      Transform(ev_t, label(f"function evaluations: {POP * (k + 1)}", 26).move_to(ev_t, aligned_edge=LEFT)),
                      run_time=0.55 if k > 3 else 0.9)
        msg = VGroup(label("✓ no derivatives, global exploration", 24, GREEN),
                     label("✗ many evaluations, stochastic", 24, RED)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        msg.next_to(ev_t, DOWN, buff=0.35, aligned_edge=LEFT)
        self.play(FadeIn(msg))
        self.wait(3)
