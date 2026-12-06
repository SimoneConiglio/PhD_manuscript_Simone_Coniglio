"""Insert the rendered GIFs into the course deck as new full-slide slides.

Each animation gets its own slide, placed right after the slide it
illustrates; the original slides are left untouched.

usage: python insert_into_deck.py input.pptx output.pptx
"""
import copy
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

HERE = Path(__file__).parent
GIF = HERE / "output" / "gif"

# (gif name, insert after ORIGINAL slide number, alt text, speaker notes)
# Algorithm-tree slides: the tree of slide TREE_SRC is put on every
# "next algorithm" slide with the algorithm(s) introduced next highlighted.
TREE_SRC = 35
GOLD = RGBColor(0xCF, 0xAB, 0x55)
# existing per-algorithm slides: their bullet list is replaced by the tree
TREE_EXISTING = {
    46: ["FSD"],
    48: ["Genetic Algorithms (GA)"],
    51: ["Efficient Global Optimization"],
    53: ["Simplex"],
    56: ["MMA"],
}
# new tree slides: (title, highlighted boxes, insert after ORIGINAL slide)
TREE_NEW = [
    ("GRADIENT-BASED METHODS", ["Steepest Descent", "Conjugate gradient", "Quasi-Newton", "BFGS", "Newton"], 55),
    ("COMPARING SOLVER FAMILIES", ["Genetic Algorithms (GA)", "Simplex", "SQP"], 61),
    # after the EGO animation (priority 2 > 1 of the gifs), followed by the DIRECT gif
    ("DIRECT (DIVIDING RECTANGLES)", ["DIRECT"], 52, 2),
]
# order of new slides sharing the same anchor: trees 0, gifs 1, unless given here
GIF_PRIO = {"s13_direct": 3}


# ORIGINAL slides to delete (36: duplicate "Some optimization algorithms"
# slide whose tree boxes are empty)
REMOVE = [36]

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
    ("s13_direct", 52, "Animation: DIRECT (dividing rectangles) on the test problem",
     "DIRECT (Jones 1993, scipy.optimize.direct): the box is trisected along its longest side and "
     "f is sampled at each centre. Each rectangle is a point (size d, value f); the potentially "
     "optimal ones lie on the lower-right convex hull: for some Lipschitz constant K they could hold "
     "the best value. Large d = exploration, low f = exploitation, no K to tune. Deterministic, "
     "global, no gradients; bounds only (constraints via penalty), best for few variables."),
    ("s05_simplex", 54, "Animation: Nelder-Mead simplex on the test problem",
     "Every move is labelled. Start 1 reaches the global optimum, start 2 converges to the local "
     "minimum: derivative-free but local."),
    ("s06c_gradient_methods", 55, "Animation: gradient-based methods on the Rosenbrock valley",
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
    ("s14_density", 69, "Animation: density-based topology optimisation, the concept",
     "The domain is meshed and every element carries a density x_e between 0 (void) and 1 (solid): "
     "the design is an image. SIMP interpolates the stiffness, E = Emin + x^p (E0 - Emin), so grey is "
     "inefficient. For compliance the adjoint is free (self-adjoint), so the sensitivity of every "
     "element costs nothing; OC or MMA updates all the densities at once. Real MBB run, 80 iterations."),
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
    ("s15_level_set", 79, "Animation: level-set topology optimisation, the concept",
     "The structure is the region where phi > 0, its boundary the zero level set. Moving the surface "
     "moves the boundary: holes merge or vanish with no remeshing. The boundary moves with the normal "
     "velocity V (Hamilton-Jacobi equation); for compliance V = strain energy density - lambda, lambda "
     "set by the volume constraint. MBB run from a perforated domain (Allaire, Jouve, Toader 2004 "
     "style, ersatz material). Without a topological derivative no hole is created, so the initial "
     "holes matter."),
    ("s16_feature_based", 81, "Animation: feature-based (moving bars) topology optimisation, the concept",
     "Each bar has 5 variables (end points and width). It is projected on the fixed FE mesh: the "
     "element density is a smooth Heaviside of the distance to the bar axis, bars are combined by a "
     "union. The sensitivities are the SIMP ones times d rho / d bar variables. MBB with 20 bars = "
     "100 variables, optimised with MMA: bars move, rotate, grow, and useless bars shrink to zero "
     "width (geometry projection, Norato 2015; MMC, Zhang and Guo 2016)."),
]


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def tree_group(src_el, highlight):
    """Deep copy of the algorithm tree with the given boxes highlighted."""
    el = copy.deepcopy(src_el)
    for c in el.iter(qn("p:cNvPr")):                                # unique ids
        c.set("id", str(20000 + int(c.get("id"))))
    targets = {norm(h) for h in highlight}
    found = set()
    for sp in el.iter(qn("p:sp")):
        txt = norm("".join(t.text or "" for t in sp.iter(qn("a:t"))))
        if txt not in targets:
            continue
        found.add(txt)
        spPr = sp.find(qn("p:spPr"))
        nofill = spPr.find(qn("a:noFill"))
        fill = spPr.makeelement(qn("a:solidFill"), {})
        clr = fill.makeelement(qn("a:srgbClr"), {"val": str(GOLD)})
        fill.append(clr)
        if nofill is not None:
            nofill.addprevious(fill)
            spPr.remove(nofill)
        else:
            geom = spPr.find(qn("a:prstGeom"))
            geom.addnext(fill)
        for r in sp.iter(qn("a:rPr")):
            r.set("b", "1")
            r.set("sz", "1000")
    missing = targets - found
    if missing:
        raise ValueError(f"tree boxes not found: {missing}")
    return el


def add_direct_box(grp):
    """Add a "DIRECT" box to the gradient-less column of the tree, below Simplex
    (copies of the Simplex box, its text and its bracket connector)."""
    def find(k):
        return next(el for el in grp if el.find(".//" + qn("p:cNvPr")) is not None
                    and f";{k};" in el.find(".//" + qn("p:cNvPr")).get("name", ""))
    box, txt, conn = find(755), find(756), find(705)
    if any("DIRECT" == norm("".join(t.text or "" for t in el.iter(qn("a:t")))).upper() for el in grp):
        return
    dy = 402336                       # same pitch as the other boxes of the column (0.44 in)
    nid = max(int(c.get("id")) for c in grp.iter(qn("p:cNvPr"))) + 1
    new = []
    for el, name in ((box, "DIRECT box"), (txt, "DIRECT text")):
        e = copy.deepcopy(el)
        off = e.find(".//" + qn("a:off"))
        off.set("y", str(int(off.get("y")) + dy))
        new.append((e, name))
    c = copy.deepcopy(conn)
    ext = c.find(".//" + qn("a:ext"))
    ext.set("cy", str(int(ext.get("cy")) + dy))
    new.append((c, "DIRECT connector"))
    ts = [t for t in new[1][0].iter(qn("a:t"))]
    ts[0].text = "DIRECT"
    for t in ts[1:]:
        t.text = ""
    anchor = txt
    for e, name in new:
        nv = e.find(".//" + qn("p:cNvPr"))
        nv.set("id", str(nid)); nv.set("name", name); nid += 1
        anchor.addnext(e); anchor = e


STATIC = HERE / "output" / "static"
# static (no animation) slides: (builder name, insert after ORIGINAL slide, priority)
INTRO = [("direct_intro", 52, 2.5),       # after the DIRECT tree slide, before the DIRECT gif
         ("definitions", 25, 0)]          # replaces original 25 (moved to the backup)
INTRO_NOTES = {
    "direct_intro":
        "DIRECT = DIviding RECTangles (Jones, Perttunen, Stuckman 1993). Only bound constraints: the "
        "box is mapped to the unit hypercube. If o were Lipschitz with a known K, the centre value minus "
        "K times the half diagonal would bound o on each rectangle (Shubert/Piyavskii). K is unknown, so "
        "DIRECT divides every rectangle that would be the most promising for SOME K: these are the "
        "lower-right convex hull of the (d, o) points. Small K favours low values (local search), large "
        "K favours big rectangles (global search). The epsilon condition avoids wasting evaluations on "
        "tiny improvements. Division: sample c +/- delta e_i along the longest sides, split first along "
        "the direction with the best w_i so the best values end up in the largest pieces. "
        "scipy.optimize.direct uses the locally biased variant DIRECT-L by default. "
        "Rectangle j is potentially optimal if some K~ > 0 gives o(c_j) - K~ d_j <= o(c_i) - K~ d_i for "
        "all i AND o(c_j) - K~ d_j <= o_min - eps |o_min| (eps = 1e-4 in scipy).",
    "definitions":
        "Design variables x: what the optimizer changes. Design parameters p: operating conditions "
        "(loads, boundary conditions applied to the model). Design constants: physical quantities that "
        "cannot change, e.g. gravity. Objective o(x, p): to minimize or maximize. Bounds x_min <= x <= x_max "
        "for each continuous design variable. (Original slide with the full definitions in the backup.)",
}


def _text(slide, x, y, w, h, runs, size=16):
    """Text box in the deck style (Century Gothic, light text).  runs: list of (text, bold, color)."""
    tb = slide.shapes.add_textbox(Emu(int(x * 914400)), Emu(int(y * 914400)),
                                  Emu(int(w * 914400)), Emu(int(h * 914400)))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    for txt, bold, col in runs:
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.name = "Century Gothic"
        if col is None:
            r.font.color.theme_color = MSO_THEME_COLOR.LIGHT_1
        else:
            r.font.color.rgb = col
    return tb


def _pic(slide, name, x, y, scale=1.0, width=None):
    from PIL import Image
    path = STATIC / f"{name}.png"
    w, h = Image.open(path).size
    win = width if width is not None else w / 300 * scale
    return slide.shapes.add_picture(str(path), Emu(int(x * 914400)), Emu(int(y * 914400)),
                                    width=Emu(int(win * 914400)))


def build_direct_intro(slide):
    """Light version: three ideas, two one-line equations, one schematic."""
    L = 0.75
    num = lambda n: (f"{n}  ", True, GOLD)
    _text(slide, L, 1.5, 6.2, 0.8, [num(1), ("If o is K-Lipschitz, each rectangle Rᵢ (centre cᵢ, "
                                         "half diagonal dᵢ) has a lower bound:", False, None)], size=20)
    _pic(slide, "direct_lb", L + 0.15, 2.55, width=5.4)
    _text(slide, L, 3.3, 6.2, 0.8, [num(2), ("K is unknown → divide every rectangle that is the best "
                                         "for ", False, None), ("SOME", True, GOLD), (" K̃:", False, None)],
          size=20)
    _pic(slide, "direct_po", L + 0.15, 4.35, width=5.4)
    _text(slide, L, 5.15, 6.2, 0.8, [num(3), ("Small K̃ → low o (exploit),  large K̃ → large d "
                                          "(explore): both at once, nothing to tune", False, None)], size=20)
    _pic(slide, "direct_schematic", 7.1, 1.7, width=5.9)
    code = _text(slide, 7.1, 4.8, 5.9, 0.4, [("scipy.optimize.direct(fun, bounds)",
                                             False, RGBColor(0x7F, 0xD8, 0xF0))], size=18)
    for r in code.text_frame.paragraphs[0].runs:
        r.font.name = "Courier New"


DEFINITIONS = [
    ("Design variables  {x}", "what the optimizer changes (sizes, shape, material…)"),
    ("Design parameters  {p}", "operating conditions: loads, boundary conditions"),
    ("Design constants", "fixed physics, e.g. gravity g"),
    ("Objective  o({x}, {p})", "the quantity to minimize (or maximize)"),
    ("Bounds  xᵢ,min ≤ xᵢ ≤ xᵢ,max", "allowed range of each continuous variable"),
]


def build_definitions(slide):
    y = 1.75
    for term, meaning in DEFINITIONS:
        _text(slide, 0.9, y, 4.6, 0.5, [(term, True, GOLD)], size=22)
        _text(slide, 5.6, y, 7.2, 0.5, [(meaning, False, None)], size=22)
        y += 0.95


BUILDERS = {"direct_intro": build_direct_intro, "definitions": build_definitions}
TITLES = {"direct_intro": "DIRECT (DIVIDING RECTANGLES)", "definitions": "SOME DEFINITIONS"}

# ---------------------------------------------------------------- lighter deck
# ORIGINAL slides moved to a hidden "BACKUP" section at the end of the deck
BACKUP = [25,   # definitions (picture of text): replaced by a lighter native slide
          37, 44,           # "feeling lost" photos (the last one, 62, is kept)
          42,               # structural optimization diagram, contained in 43
          49,               # GA process text: shown step by step by the GA animation
          54,               # simplex sketch: shown by the simplex animation (flowchart moved to 55)
          58, 59,           # static MMA figures, replaced by the MMA animations
          60,               # MMA asymptote update formulas (very dense)
          80]               # reference list of "more recent approaches" (diagram of 81 kept)
G, Y, R_ = RGBColor(0x92, 0xD0, 0x50), RGBColor(0xFF, 0xFF, 0x00), RGBColor(0xFF, 0x00, 0x00)
# ORIGINAL slide -> condensed bullet list (text, colour) and font size
BULLETS = {
    33: ([("Design variables: choose them with sensitivity studies / DOE", None),
          ("Formulation: equivalent formulations can give different results", None),
          ("Solver: no universal solver, every problem needs some tuning", None),
          ("Budget: CPU time, parallelism, surrogates → global optimum rarely reached", None),
          ("Simulation accuracy must be consistent with the optimization", None),
          ("Coupling codes and disciplines (MDO, robust, multi-criteria) needs skills and experts", None)], 22),
    50: ([("Global search, no derivatives", G),
          ("Parallel population, multi-objective", G),
          ("Continuous, discrete and categorical variables", G),
          ("Stochastic, depends on the encoding", Y),
          ("Many evaluations, poor with many variables", R_)], 20),
    52: ([("Global and deterministic, no derivatives", G),
          ("Few evaluations: suited to expensive simulations", G),
          ("Continuous variables, parallel start then sequential", Y),
          ("Depends on the surrogate hyperparameters", R_),
          ("Few variables only: the surrogate grows with the points", R_)], 22),
    55: ([("Deterministic, no derivatives", G),
          ("Simple: n+1 points, reflection / expansion / contraction / shrink", G),
          ("Local only: depends on the starting simplex", R_),
          ("Slow, poor with many variables", R_)], 22),
    61: ([("Huge problems (up to 10⁹ variables) and many constraints", G),
          ("Conservative convex approximations: stable iterations", G),
          ("Needs gradients, continuous variables only", R_),
          ("Asymptote tuning: can oscillate or be slow", R_)], 22),
}


def set_bullets(shape, items, size):
    """Replace the paragraphs of a text box, keeping the format of its first paragraph."""
    txBody = shape.text_frame._txBody
    paras = txBody.findall(qn("a:p"))
    tpl = next(p for p in paras if "".join(t.text or "" for t in p.iter(qn("a:t"))).strip())
    for p in paras:
        txBody.remove(p)
    for txt, col in items:
        p = copy.deepcopy(tpl)
        pPr = p.find(qn("a:pPr"))
        if pPr is not None:
            pPr.set("lvl", "0")
            for k in ("marL", "indent"):
                pPr.attrib.pop(k, None)
        runs = p.findall(qn("a:r"))
        for r in runs[1:]:
            p.remove(r)
        for br in p.findall(qn("a:br")):
            p.remove(br)
        r = runs[0]
        r.find(qn("a:t")).text = txt
        rPr = r.find(qn("a:rPr"))
        if rPr is None:
            rPr = r.makeelement(qn("a:rPr"), {}); r.insert(0, rPr)
        rPr.set("sz", str(size * 100))
        rPr.attrib.pop("b", None)
        if col is not None:
            for f in rPr.findall(qn("a:solidFill")):
                rPr.remove(f)
            fill = rPr.makeelement(qn("a:solidFill"), {})
            fill.append(fill.makeelement(qn("a:srgbClr"), {"val": str(col)}))
            rPr.insert(0, fill)
        sp = p.find(qn("a:pPr"))
        if sp is not None:
            for tag in ("a:spcBef", "a:spcAft"):
                e = sp.find(qn(tag))
                if e is not None:
                    sp.remove(e)
            bef = sp.makeelement(qn("a:spcBef"), {})
            bef.append(bef.makeelement(qn("a:spcPts"), {"val": "900"}))
            sp.insert(0, bef) if sp.find(qn("a:lnSpc")) is None else sp.find(qn("a:lnSpc")).addnext(bef)
        txBody.append(p)


def lighten(orig):
    """orig: ORIGINAL slide number -> slide.  Condense the pros/cons slides."""
    E = 914400
    for n, (items, size) in BULLETS.items():
        s = orig[n]
        box = max((sh for sh in s.shapes if sh.has_text_frame and not sh.is_placeholder
                   and len(sh.text_frame.paragraphs) > 3), key=lambda sh: len(sh.text_frame.text))
        set_bullets(box, items, size)
    # EGO: the 6-panel figure is replaced by the animation that follows
    ego = orig[52]
    for sh in list(ego.shapes):
        if sh.shape_type == 13:
            sh._element.getparent().remove(sh._element)
    box = next(sh for sh in ego.shapes if sh.has_text_frame and not sh.is_placeholder)
    box.left, box.top, box.width = Emu(int(0.6 * E)), Emu(int(2.5 * E)), Emu(int(11.5 * E))
    # simplex: pros/cons on the left, flowchart (from the sketch slide 54) on the right
    sx = orig[55]
    box = next(sh for sh in sx.shapes if sh.has_text_frame and not sh.is_placeholder)
    box.left, box.top, box.width = Emu(int(0.6 * E)), Emu(int(2.0 * E)), Emu(int(7.6 * E))
    flow = next(sh for sh in orig[54].shapes if sh.shape_type == 13 and sh.width < 4 * E)
    el = copy.deepcopy(flow._element)
    sx.shapes._spTree.append(el)
    pic = sx.shapes[-1]
    rid = flow._element.blipFill.blip.rEmbed
    img_part = orig[54].part.related_part(rid)
    pic._element.blipFill.blip.rEmbed = sx.part.relate_to(img_part, RT.IMAGE)
    pic.height = Emu(int(5.6 * E)); pic.width = Emu(int(flow.width * 5.6 * E / flow.height))
    pic.left, pic.top = Emu(int(12.9 * E) - pic.width), Emu(int(1.3 * E))
    # practical aspects: below the title
    pa = orig[33]
    box = next(sh for sh in pa.shapes if sh.has_text_frame and not sh.is_placeholder)
    box.top = Emu(int(1.9 * E))
    # MMA pros/cons: a bit lower than the title
    mma = orig[61]
    box = next(sh for sh in mma.shapes if sh.has_text_frame and not sh.is_placeholder)
    box.top = Emu(int(2.3 * E))


def put_tree(slide, tree_el):
    tree = slide.shapes._spTree
    for sh in list(slide.shapes):
        if sh.has_text_frame and "Optimality Criteria" in sh.text_frame.text:
            tree.remove(sh._element)
    tree.append(tree_el)


def set_title(shape, text):
    paras = shape.text_frame.paragraphs
    p = paras[0]._p
    runs = p.findall(qn("a:r"))
    for extra in runs[1:] + p.findall(qn("a:br")):
        p.remove(extra)
    runs[0].find(qn("a:t")).text = text
    for q in paras[1:]:
        q._p.getparent().remove(q._p)


def place(sld_ids, original, new_id, after):
    sld_ids.remove(new_id)
    anchor = original[after - 1]
    # insert after the anchor and after anything already placed behind it
    idx = list(sld_ids).index(anchor) + 1
    while idx < len(sld_ids) and sld_ids[idx] not in original:
        idx += 1
    sld_ids.insert(idx, new_id)


def main(src, dst):
    prs = Presentation(src)
    W, H = prs.slide_width, prs.slide_height
    blank = next(l for l in prs.slide_layouts if l.name == "BLANK")
    sld_ids = prs.slides._sldIdLst
    original = list(sld_ids)            # sldId elements in original order
    orig = {i + 1: s for i, s in enumerate(prs.slides)}

    # slides are looked up before anything is inserted (indices shift afterwards)
    src_grp = next(sh for sh in prs.slides[TREE_SRC - 1].shapes if sh.shape_type == 6)._element
    model = prs.slides[56 - 1]          # MMA slide: layout and title position for new tree slides
    content = prs.slides[57 - 1]        # MMA equation slide: layout and title for static slides
    content_title = next(sh for sh in content.shapes if sh.is_placeholder)._element
    add_direct_box(src_grp)             # also updates the tree of the original slide
    title_src = next(sh for sh in model.shapes
                     if sh.has_text_frame and "Optimality" not in sh.text_frame.text)._element

    # 1) algorithm trees on the existing "next algorithm" slides
    for n, hl in TREE_EXISTING.items():
        put_tree(prs.slides[n - 1], tree_group(src_grp, hl))

    lighten(orig)

    # 2) new slides, in plan order: tree slides first, then animations
    items = [("tree", t[2], t[3] if len(t) > 3 else 0, (t[0], t[1])) for t in TREE_NEW]
    items += [("gif", after, GIF_PRIO.get(name, 1), (name, alt, notes)) for name, after, alt, notes in PLAN]
    items += [("static", after, prio, (name,)) for name, after, prio in INTRO]
    items.sort(key=lambda it: (it[1], it[2]))
    for kind, after, _, data in items:
        if kind == "tree":
            ttl, hl = data
            slide = prs.slides.add_slide(model.slide_layout)
            for ph in list(slide.placeholders):
                ph._element.getparent().remove(ph._element)
            el = copy.deepcopy(title_src)
            slide.shapes._spTree.append(el)
            set_title(slide.shapes[-1], ttl)
            put_tree(slide, tree_group(src_grp, hl))
        elif kind == "static":
            name, = data
            slide = prs.slides.add_slide(content.slide_layout)
            for ph in list(slide.placeholders):
                ph._element.getparent().remove(ph._element)
            el = copy.deepcopy(content_title)
            slide.shapes._spTree.append(el)
            t = slide.shapes[-1]
            set_title(t, TITLES[name])
            t.top, t.height = Emu(int(0.45 * 914400)), Emu(int(0.9 * 914400))
            BUILDERS[name](slide)
            slide.notes_slide.notes_text_frame.text = INTRO_NOTES[name]
        else:
            name, alt, notes = data
            slide = prs.slides.add_slide(blank)
            for ph in list(slide.placeholders):
                ph._element.getparent().remove(ph._element)
            pic = slide.shapes.add_picture(str(GIF / f"{name}.gif"), 0, 0, width=W, height=H)
            pic.name = f"Animation {name}"
            pic._element.nvPicPr.cNvPr.set("descr", alt)
            slide.notes_slide.notes_text_frame.text = notes
        place(sld_ids, original, sld_ids[-1], after)

    # 3) backup: hidden slides at the end, after a hidden "BACKUP" divider
    slide = prs.slides.add_slide(model.slide_layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    slide.shapes._spTree.append(copy.deepcopy(title_src))
    set_title(slide.shapes[-1], "BACKUP")
    slide._element.set("show", "0")
    for n in BACKUP:
        sid = original[n - 1]
        sld_ids.remove(sid)
        sld_ids.append(sid)
        orig[n]._element.set("show", "0")
    # 4) delete slides (after everything is placed: anchors use original numbers)
    for n in REMOVE:
        sid = original[n - 1]
        prs.part.drop_rel(sid.get(qn("r:id")))
        sld_ids.remove(sid)
    prs.save(dst)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
