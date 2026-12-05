"""Insert the rendered GIFs into the course deck as new full-slide slides.

Each animation gets its own slide, placed right after the slide it
illustrates; the original slides are left untouched.

usage: python insert_into_deck.py input.pptx output.pptx
"""
import sys
from pathlib import Path

from pptx import Presentation

HERE = Path(__file__).parent
GIF = HERE / "output" / "gif"

# (gif name, insert after ORIGINAL slide number, alt text, speaker notes)
PLAN = [
    ("s07_kkt", 30, "Animation: KKT conditions on the slide-30 problem",
     "A point slides along the active constraint g2 = 0. While the level line of o still cuts the "
     "feasible region, o can decrease. At x* the level line is tangent: -grad o and grad g2 are "
     "collinear, mu2 = 1/sqrt(c) > 0, and g1 is inactive so mu1 = 0."),
    ("s01_landscape", 45, "Animation: the common 2-D test problem",
     "This landscape is reused by the GA, simplex and race animations. Note the unconstrained "
     "minimum is infeasible: the optimum sits on the constraint. The lower-left basin is a local trap."),
    ("s02_fsd", 47, "Animation: Fully Stressed Design on bar trusses",
     "Isostatic truss: forces do not depend on the areas, FSD converges in one iteration. "
     "Hyperstatic 3-bar truss with two load cases: FSD converges to a fully stressed design "
     "(middle bar vanishes) that is about 6% heavier than the true minimum-weight design, "
     "whose middle bar is NOT fully stressed."),
    ("s03_genetic", 49, "Animation: genetic algorithm on the test problem",
     "First generation in detail: fitness, selection proportional to fitness, recombination, "
     "mutation, elitism. Then the population converges; watch the evaluation counter (hundreds)."),
    ("s04_ego", 52, "Animation: Efficient Global Optimization on x sin x",
     "Initial DOE in parallel, Kriging prediction with its 95% band, expected improvement is "
     "large where the prediction is low or the uncertainty high. One new point per iteration."),
    ("s05_simplex", 54, "Animation: Nelder-Mead simplex on the test problem",
     "Every move is labelled. Start 1 reaches the global optimum, start 2 converges to the local "
     "minimum: derivative-free but local."),
    ("s06c_gradient_methods", 56, "Animation: gradient-based methods on the Rosenbrock valley",
     "Steepest descent zig-zags (see zoom) and needs thousands of iterations; CG and BFGS use "
     "gradient history; Newton uses curvature. Approximation-based methods (SQP, MMA) exploit "
     "the same idea."),
    ("s06a_mma_asymptotes", 58, "Animation: MMA moving asymptotes in 1-D",
     "At each iteration MMA builds a convex approximation between the asymptotes L and U, "
     "exact in value and slope at the current point, and jumps to its minimum. Steady progress: "
     "gamma = 1.2 relaxes the asymptotes; oscillation: gamma = 0.7 tightens them."),
    ("s06b_mma_constraint", 59, "Animation: MMA constraint approximation versus Delta",
     "Small Delta: the approximated feasible region is small and inside the true one "
     "(conservative). Large Delta: it tends to the linearisation and can violate the constraint."),
    ("s12_race", 61, "Animation: GA versus Nelder-Mead versus SLSQP",
     "Same problem, synchronised on function evaluations. Local methods need tens of evaluations "
     "but depend on the start; the GA needs hundreds but finds the global optimum."),
    ("s08_simp", 70, "Animation: SIMP penalisation and density histograms",
     "With p = 1 intermediate density is as efficient as solid material, so the design is grey. "
     "With p = 3 half the mass gives only 12% of the stiffness: the optimizer goes to 0/1."),
    ("s09_filters", 73, "Animation: checkerboards, density filter, Heaviside projection",
     "Without filter: checkerboards. Density filter: smooth, minimum length scale, but grey "
     "boundaries. Heaviside projection with beta continuation: crisp 0/1 design."),
    ("s10_mbb_convergence", 74, "Animation: MBB beam optimisation with continuation",
     "Continuation on p (1 -> 2 -> 3) then on beta (2 -> 16). Each step makes the compliance "
     "jump, then the optimizer recovers; the final design is crisp."),
    ("s11_adjoint", 76, "Animation: direct versus adjoint sensitivity cost",
     "Direct method: one extra solve per design variable; adjoint: one per response; compliance "
     "is self-adjoint and needs none. With 10^6 variables: 116 days versus seconds."),
]


def main(src, dst):
    prs = Presentation(src)
    W, H = prs.slide_width, prs.slide_height
    blank = next(l for l in prs.slide_layouts if l.name == "BLANK")
    sld_ids = prs.slides._sldIdLst
    original = list(sld_ids)            # sldId elements in original order
    for name, after, alt, notes in PLAN:
        slide = prs.slides.add_slide(blank)
        for ph in list(slide.placeholders):
            ph._element.getparent().remove(ph._element)
        pic = slide.shapes.add_picture(str(GIF / f"{name}.gif"), 0, 0, width=W, height=H)
        pic.name = f"Animation {name}"
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        slide.notes_slide.notes_text_frame.text = notes
        new_id = sld_ids[-1]
        sld_ids.remove(new_id)
        anchor = original[after - 1]
        # insert after the anchor and after any animation already placed behind it
        idx = list(sld_ids).index(anchor) + 1
        while idx < len(sld_ids) and sld_ids[idx] not in original:
            idx += 1
        sld_ids.insert(idx, new_id)
    prs.save(dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
