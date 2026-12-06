"""Drawing helpers shared by the topology-optimisation scenes (14-16):
the full MBB beam (half beam mirrored about the symmetry axis) with its
supports and load, and the mapping from half-beam element coordinates to
scene points."""
import numpy as np
from manim import (Arrow, Circle, DOWN, LEFT, MathTex, RIGHT, Rectangle, Triangle,
                   UP, VGroup)

from common import GREY, YELLOW


class Beam:
    """Full MBB beam of width W (scene units) centred at `center`, built from a
    half-beam model of nelx x nely elements (x to the right from the symmetry
    axis, y up from the bottom)."""

    def __init__(self, W, center, nelx, nely):
        self.W, self.nelx, self.nely = W, nelx, nely
        self.h = W * nely / (2 * nelx)
        self.center = np.array(center, float)
        self.s = W / (2 * nelx)                      # scene units per element

    def pt(self, x, y, side=1):
        """Half-beam coordinates -> scene point (side=-1: mirrored half)."""
        return self.center + np.array([side * x * self.s, (y - self.nely / 2) * self.s, 0.0])

    def frame(self):
        dom = Rectangle(width=self.W, height=self.h, color=GREY, stroke_width=2).move_to(self.center)
        load = Arrow(dom.get_top() + UP * 0.7, dom.get_top(), buff=0.02, color=YELLOW, stroke_width=6)
        lt = MathTex("F", color=YELLOW, font_size=34).next_to(load, RIGHT, buff=0.1)

        def support(p, roller):
            tri = Triangle(color=GREY, fill_opacity=1, fill_color=GREY).scale(0.15)
            tri.move_to(p + DOWN * 0.15)
            g = VGroup(tri)
            if roller:
                g.add(Circle(0.05, color=GREY).next_to(tri, DOWN, buff=0.01).shift(LEFT * 0.08),
                      Circle(0.05, color=GREY).next_to(tri, DOWN, buff=0.01).shift(RIGHT * 0.08))
            return g
        sups = VGroup(support(dom.get_corner(DOWN + LEFT), False), support(dom.get_corner(DOWN + RIGHT), True))
        return dom, VGroup(load, lt), sups
