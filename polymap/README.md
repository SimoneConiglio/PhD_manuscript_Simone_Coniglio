# polymap — box-to-polytope homeomorphisms for linear inequality constraints

Goal: replace  `min f(x)  s.t.  A x <= b`  (P bounded, nonempty interior) by
`min f(Φ(t))  s.t.  t ∈ [0,1]^n`  and solve it with L-BFGS-B, such that

1. **feasible by construction**: Φ(t) ∈ P for every t,
2. **open** (here: a homeomorphism): no spurious local minima,
3. **C¹ on the closed box**: bound-constrained first-order methods are not fooled at the box boundary,
4. **generic and cheap**: only the H-representation (A, b), O(mn) per evaluation.

## Files
| file | content |
|---|---|
| `polymap.py` | `SmoothRadial` (the construction below), `GaugeRadial` (exact radial map), `Triangular` (Fourier–Motzkin / stick-breaking type) |
| `check_maps.py` | numerical check of feasibility, boundary→boundary, det J > 0, inverse, ray monotonicity |
| `problems.py` | analytical problems: HS21, 24, 35, 36, 37, 44, 76, LP-triangle trap, random LP / QP / concave QP / Rosenbrock |
| `bench.py` | multistart L-BFGS-B benchmark, SLSQP on the original problem as reference |
| `alpha_study.py` | gap vs. smoothing temperature α |

## Construction (`SmoothRadial`)

**Normalisation.** c = analytic center of P, H = Aᵀ diag(s⁻²) A (s = b − Ac), x = c + M w with
MᵀHM = I (Dikin ellipsoid → unit ball). In w-coordinates P = {w : g_j·w ≤ 1}, 0 ∈ int P.

**Smoothed gauge.** With p = 1/α,

  G_α(w) = ‖(g·w)₊‖_p = ( Σ_j (g_j·w)₊^p )^{1/p},   γ_P ≤ G_α ≤ m^α γ_P.

G_α is convex, positively homogeneous, C¹ for α < 1 (w ≠ 0). Its unit ball
K_α = {G_α ≤ 1} is a smooth convex body with **m^{−α} P ⊂ K_α ⊂ P**.

**Map.** y = 2t − 1 ∈ [−1,1]^n and

  τ(y) = 1 − ∏(1 − y_i²),  ν = √τ,  β = τ^q,
  G̃(y) = G_α(y)^β (κ|y|)^{1−β},
  **Φ(y) = y · ν(y) / G̃(y)**.

τ is a polynomial, τ = 0 only at the center, τ = 1 exactly on the box boundary, and it increases along rays.
κ is chosen so that L(u) = log(G_α(u)/(κ|u|)) satisfies |L| ≤ D, with D computed from 2n LPs,
and q = min(1, 0.45/D).

### Theorem
For 0 < α ≤ 0.1, Φ is a homeomorphism of the closed box onto K_α and is C¹ on the closed box.
Its Jacobian determinant is > 0 in the interior and on the open box facets, and = 0 only on box edges and corners.

*Proof.*
- **Rays are preserved.** Φ(y) is a positive multiple of y. Along y = r u, the log-radius is
  ψ(r) = log ν(ru) − β(ru) L(u) − log(κ|u|), because the factors r cancel by homogeneity.
- **Monotonicity.** ψ′(r) = (∂_rτ/τ)(½ − q τ^q L(u)) ≥ 0.05 ∂_rτ/τ > 0, using qD ≤ 0.45. Here
  ∂_rτ = Σ_i 2 r u_i² ∏_{j≠i}(1 − r²u_j²) > 0 inside the box.
- **End points.** As r → 0, ν → 0, so Φ → 0. On the box boundary τ = β = ν = 1, so Φ(y) = y/G_α(y) ∈ ∂K_α.
  Each ray of the box is therefore mapped bijectively and continuously onto the corresponding ray of K_α.
- **Homeomorphism.** Φ is a continuous bijection from a compact set onto a Hausdorff space.
- **Smoothness.** All ingredients are C¹ on the box minus the center: τ is a polynomial, τ > 0, and G_α is C¹.
  At the center, √τ/|y| = 1 + O(|y|²) and βL = O(|y|^{2q}) with ∇(βL) = O(|y|^{2q−1}), so DΦ(0) = I/κ.
- **Jacobian.** For a radial map y·S(y), det J = Sⁿ · r ψ′(r). This is > 0 wherever ∂_rτ > 0. On a box edge or
  corner, ∇τ = 0, so det J = 0. ∎

### Consequences for optimization
- Every local minimizer of f∘Φ on the box maps to a local minimizer of f on K_α, because Φ is open.
- KKT points correspond exactly wherever det J > 0, which includes the open box facets.
  On box edges and corners J is singular. A spurious KKT point there needs ∇f tangent-free,
  which takes n−1 equations on a set of dimension ≤ n−2, so it is non-generic, and it is never a minimum.
- **The price is an inner approximation.** min over K_α overestimates min over P by O(α log m).
  Use continuation α = 0.1 → 0.03 → … → small, warm-starting each stage with t₀ = Φ_α⁻¹(x).
  The inverse is a 1-D bisection on each ray.

### Why not exact (α = 0) on the boundary?
A first version used α → 0 on the box boundary and ‖y‖_∞ as the radius. It is a homeomorphism onto P
itself, but it is **not differentiable on box edges and corners**.
L-BFGS-B's projected steps land there and stop with a zero projected gradient at non-optimal points.
For example, on HS36 it stopped at f = −2472 instead of −3300.
Being merely Lipschitz on the boundary is not enough: the map must be C¹ on the closed box.

## Results (L-BFGS-B, 20 feasible starts per problem; full tables in `bench_out.txt`, `alpha_out.txt`)

**Gap vs α** (median relative gap after each continuation stage): exactly proportional to α, from 0.1 down to
1e-6, on HS36, HS44, HS76 and random LPs and QPs (n = 5, 10). Total cost: 300–900 function evaluations.

**Benchmark** (smooth map with α → 1e-6, then an exact polish at α = 0):

| problem | smooth radial: share of runs within 1e-5 of the best | gauge radial (exact, kinked) | triangular |
|---|---|---|---|
| HS21, 24, 35, 36, 37, 76, LP-triangle trap | 100 % | 0–100 % | 30–100 % |
| HS44 (bilinear, local minima) | 70 % (SLSQP on the original: 55 %) | 10 % | 35 % |
| random LP / QP, n = 5 and 10 | 100 % | 0 % | 0 % |
| Rosenbrock in a polytope, n = 4 / 8 | 100 % / 80 % (SLSQP: 100 % / 85 %) | 90 % / 75 % | 95 % / – |
| concave QP (every vertex is a local minimum), n = 3 / 6 | 10 % / 40 % (SLSQP: 35 % / 10 %) | 10 % / 0 % | 5 % / 10 % |

- **Smooth radial:** no run ended at a non-optimal point on any convex problem.
  On nonconvex problems the runs end at genuine local minima.
- The KKT column of `bench_out.txt` shows 0 % for the smooth map on the random LPs and QPs. That is an artefact of the check:
  the end points sit about 1e-6 inside P (max viol ≈ −2e-6), outside the check's active-set tolerance of 1e-6.
  The gap column shows they are optimal to 1e-6.
- **Gauge radial** stalls at its kinks.
- **Triangular** works on box-like polytopes (most Hock–Schittkowski problems) and fails on generic polytopes.
- **Cost:** 5–50× the evaluations of SLSQP on the original problem.
  The map is meant for solvers or surrogates that only accept bounds (MMA, L-BFGS-B, CMA-ES, Bayesian optimization),
  not to beat SQP on small problems.
