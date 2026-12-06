# Manim animations: Structural and Topology Optimization course

Animations for the algorithm and topology-optimization part of the deck
*Structural_and_Topology_Optimizationv2.pptx*. Every scene uses the deck's
dark background (`#1E2226`) and an Arial-metric font, so the GIFs/MP4s can be
dropped straight onto the slides.

Rendered files:

* `output/mp4/` – 1920×1080, 30 fps (best quality, use *Insert ▸ Video* in PowerPoint)
* `output/gif/` – 960 px wide, 15 fps, infinite loop (autoplays in PowerPoint and Google Slides)

| # | File | Scene | Slide(s) | What it shows |
|---|------|-------|----------|---------------|
| 01 | `s01_landscape.py` | `Landscape` | new slide before 45/46 | The common 2-D test problem: objective contours, one constraint, unconstrained minimum (infeasible), constrained global optimum, local minimum |
| 02 | `s02_fsd.py` | `FSD` | 47 | Fully Stressed Design. Isostatic 2-bar truss converges in 1 iteration; hyperstatic 3-bar truss with 2 load cases converges to a fully stressed design that is ~6 % heavier than the true optimum |
| 03 | `s03_genetic.py` | `GeneticAlgorithm` | 49–50 | First generation step by step (fitness, selection, recombination, mutation, elitism), then fast evolution with best-objective history and evaluation counter |
| 04 | `s04_ego.py` | `EGO` | 52 | EGO on `x sin x`: initial DOE, Kriging mean + 95 % band, expected improvement, sequential infill. Replaces the 6-panel static figure |
| 13 | `s13_direct.py` | `Direct` | new slide after the EGO animation (52) | DIRECT (dividing rectangles, `scipy.optimize.direct`) on the common problem: trisection of the box, (size, value) diagram with the potentially optimal rectangles on the lower-right convex hull, sampling concentrating on both basins |
| 14 | `s14_density.py` | `Density` | after 69 (before SIMP) | Density-based TO concept: mesh, one density per element (coarse design = an image), SIMP formulation, adjoint sensitivity map, real MBB iterations |
| 15 | `s15_level_set.py` | `LevelSet` | after 79 | Level-set concept in 3-D (φ surface cut by φ = 0, holes merging / vanishing), then a real level-set MBB run (`to_levelset.py`: Hamilton–Jacobi, ersatz material, reinitialisation) |
| 16 | `s16_feature_based.py` | `FeatureBased` | after 81 | Feature-based concept: a bar = 5 variables, projection on the mesh, union of bars, smooth dependence; then 20 bars optimised with MMA on the MBB beam (`to_features.py`) |
| 05 | `s05_simplex.py` | `Simplex` | 54–55 | Nelder–Mead: every move labelled (reflection, expansion, contraction, shrink). Start 1 reaches the global optimum, start 2 gets stuck in the local minimum |
| 06a | `s06a_mma_asymptotes.py` | `MMAAsymptotes` | 57–60 | 1-D MMA on `sin(10x)`: asymptotes L/U, move limits, convex approximation, its minimum → next iterate; γ = 1.2 (relax) vs γ = 0.7 (tighten) |
| 06b | `s06b_mma_constraint.py` | `MMAConstraint` | 59 | MMA approximation of the ellipse constraint as Δ = U−x = x−L grows: conservative for small Δ, tends to the (non-conservative) linearisation for large Δ |
| 06c | `s06c_gradient_methods.py` | `GradientMethods` | 46 (gradient-based branch) | Rosenbrock valley: steepest descent zig-zags (zoom inset, 3000+ iterations) vs conjugate gradient, BFGS, Newton |
| 07 | `s07_kkt.py` | `KKT` | 29–30 | Problem of slide 30. A point slides along g₂ = 0 until −∇o and ∇g₂ are collinear; then μ₁ = 0, μ₂ = 1/√c, x* = (√c − c, √c) |
| 08 | `s08_simp.py` | `SIMP` | 70 | ρᵖ curve vs the mass line for p = 1 → 3, with real SIMP results (design + density histogram) for p = 1, 2, 3 |
| 09 | `s09_filters.py` | `Filters` | 71–73 | Checkerboards without a filter; the density filter (kernel radius growing); Heaviside projection (β growing); final optimised designs compared |
| 10 | `s10_mbb_convergence.py` | `MBBConvergence` | 67–69, 74 | Full MBB optimisation with continuation p: 1→2→3 then β: 2→4→8→16. Density field + compliance history with the jumps at each step |
| 11 | `s11_adjoint.py` | `Adjoint` | 75–76 | Direct vs adjoint vs self-adjoint compliance: number of FE solves and wall time as the number of design variables grows from 10 to 10⁶ |
| 12 | `s12_race.py` | `Race` | after 61 (closing) | GA, Nelder–Mead and SLSQP side by side on the same problem, synchronised on function evaluations, local methods from two starts |

All numbers in the animations are computed, not hand-drawn. They come from a
compact SIMP/OC solver (88-line style), a 3-bar truss FE model, a small
Kriging model, a Nelder–Mead implementation that logs each operation, a level-set solver (`to_levelset.py`), a
geometry-projection solver with a one-constraint MMA (`to_features.py`,
`to_fe.py`), a DIRECT
implementation (`direct_alg.py`, checked against scipy) and a
1-D MMA with the asymptote update rules of slide 60.

## Re-rendering

```bash
pip install manim scipy matplotlib      # needs ffmpeg, LaTeX (texlive-latex-extra) and pango/cairo dev libs
./render_all.sh                         # all scenes, 1080p MP4 + GIF
QUALITY=l ./render_all.sh s05_simplex.py   # quick 480p preview of one scene
GIF_WIDTH=1280 GIF_FPS=20 ./render_all.sh  # larger / smoother GIFs
```

Parameters to tweak live at the top of each file, for example the GA
population size, the Nelder–Mead starting points, the MMA starting point,
the SIMP continuation schedule or the FE solve time used in the adjoint
cost estimate. The shared test problem, colours and the SIMP solver are in
`common.py`.

## Tips for the slides

* GIFs loop forever and start when the slide is shown. MP4s can be paused
  while you talk (set *Start: Automatically* in PowerPoint's *Playback* tab).
* Each animation holds its final frame for about 3 s before it loops.

## Animated deck

`deck/Structural_and_Topology_Optimizationv3_animated.pptx` is the original
deck with one extra full-slide GIF slide per animation, inserted right after
the slide it illustrates (speaker notes added to each new slide). The
algorithm tree of the "Some optimization algorithms" slide is also shown
before each algorithm with the next one highlighted in gold: it replaces the
bullet list on the FSD, GA, EGO, Simplex and MMA divider slides, and new
tree slides introduce DIRECT (before 13), the gradient-based methods (before
06c) and the solver comparison (before 12). DIRECT also gets a static
slide with the equations (bounds/normalisation, Lipschitz lower bound,
potentially optimal rectangles, division rule) between its tree slide and
its animation; its pictures are made by `make_direct_intro.py` into
`output/static/`. A "DIRECT" box is added to the
gradient-less column of the tree, below Simplex. The deck is also lightened (nine slides fewer on screen; 84 shown in total, with the three topology-optimisation animations): the pros/cons
slides of GA, EGO, Simplex and MMA and the "Practical aspects" slide are
condensed to 4–6 short bullets; "Some definitions" is rebuilt as a short
native-text slide; slides made redundant by the animations or by another
slide (original 25, 37, 42, 44, 49, 54, 58, 59, 60, 80) are moved, hidden, to a
"BACKUP" section at the end of the deck. The lists are `BACKUP` and `BULLETS`
in `insert_into_deck.py`. Rebuild it after re-rendering with:

```bash
python make_direct_intro.py          # equation pictures of the DIRECT slide
python insert_into_deck.py Structural_and_Topology_Optimizationv2.pptx deck/Structural_and_Topology_Optimizationv3_animated.pptx
```
