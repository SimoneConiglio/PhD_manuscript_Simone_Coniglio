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
| `lift_sqp.py` | `LiftSQP`: limited-memory quasi-Newton with x-space memory, QP subproblems over P solved through the vertex lift (restricted master solved exactly by an active set in the lift's image coordinates, LP pricing by a hot-started HiGHS model) |
| `sparse_sqp.py` | `SparseSQP`: large-scale version, sparse A, subproblem solved through its bound-constrained dual by a projected quasi-Newton |
| `panels.py`, `bench_panels.py` | panel-sizing-like family with sparse constraints (n = 4N², up to 10 000 variables), scaling benchmark |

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

## Exact construction without α-continuation (`lazylift.py`)

### Why the radial family cannot be both exact and C¹
For a map that keeps rays (y ↦ y·S(y)), points on the box boundary must land on ∂P, which forces S = 1/γ_P there.
But γ_P = max_j g_j·y is kinked across the cones over the ridges of P.
So an exact map that keeps rays is never C¹ on the boundary.
Fixing that needs a change of direction with zero derivative across every ridge cone.
In addition, any exact C¹ map that sends a vertex of P to the interior of a box facet must have a singular
Jacobian there. If the optimum sits at such a point, L-BFGS-B has to find it through curvature instead of bound
activity, which costs many evaluations.
**Design rule: speed needs exactness, C¹, and *face alignment* (faces of P ↔ faces of the box).**

### Face-aligned exact map: lift through the vertices
x(t) = x₀ + Σ_v λ_v(t)(v − x₀), with λ = φ(t) the simplex homeomorphism and v running over the vertices of P.
- **Exact and smooth:** onto P, C^∞, open (φ is a homeomorphism; a linear map restricted to a polytope is open).
- **Face-aligned:** a vertex is a box corner, and a face spanned by vertices S is a box face.
- **At a constrained optimum the map adds no curvature in the free directions.** The term Σ_v (∇f·(v−x₀)) ∇²λ_v
  reduces to c·∇²(Σλ) because ∇f ⟂ face, and Σλ ≡ 1 on the active box face.
- **Lazy evaluation, no vertex enumeration:** coordinate t_v is released only when the LP min_{v∈P} ∇f·v says
  it lowers f. The LP costs no function evaluations.
  The run stops when that LP certifies first-order stationarity on the whole of P (Frank–Wolfe gap = 0),
  so every end point is an exact KKT point.

Variants: `LazyLift` (generators added one at a time), `PreLift` (axis-extreme vertices pre-computed by LP),
`AnchoredLift` (anchor moved by the radial map: worse, because the radial distortion breaks quasi-Newton).

### Function evaluations against SLSQP
Medians over 10 starts, first feasible point within 1e-6 of f* (`target_out.txt`).
SLSQP is counted as f calls + gradient calls; the lift counts one per (f, ∇f) pair.

| problem | SLSQP calls (f only) | LazyLift | PreLift |
|---|---|---|---|
| HS21 | 12 (7) | 104 | 156 |
| HS24 | 8 (4) | 5 | 5 |
| HS35 | 11 (6) | 28 | 18 |
| HS36 | 3 (2) | 5 | 12 |
| HS37 | 18 (10) | 26 | 14 |
| HS44 | 7 (4) | 7 | 20 |
| HS76 | 9 (5) | 25 | 37 |
| LP-tri | 3 (2) | 4 | 5 |
| LP-n5 | 15 (8) | **3** | 12 |
| QP-n5 | 3 (2) | 19 | 39 |
| LP-n10 | 15 (8) | **3** | 34 |
| QP-n10 | 3 (2) | 53 | 92 |

- **The lift wins when the optimum is at a vertex.** For LPs it takes 3 evaluations against 15.
- **SLSQP wins when curvature matters.** On QPs and on optima interior to a face it needs 2–12 calls; the lift needs 20–150.

The cause is structural. SQP treats linear constraints exactly, at no cost in evaluations, and keeps the curvature of f.
Any smooth exact chart is nonlinear somewhere away from the optimum, and the lift is redundant (k ≥ n coordinates),
so L-BFGS-B must relearn a distorted, higher-dimensional Hessian.

## Comparison with MMA (`bench_mma.py`, `mma_out.txt`)
MMA is nlopt `LD_MMA` (Svanberg's CCSA). Medians over 5 starts, evaluations to the first feasible point within 1e-6 of f*,
with the share of runs that reach it. A median of inf means fewer than half the runs reached it (HS44: local minima).

| problem | MMA on the original (constraints in MMA) | lift + MMA (bounds only) | lift + L-BFGS-B |
|---|---|---|---|
| HS21 | 33 | ~23 000 | 103 |
| HS24 | 6 | 6 | 4 |
| HS35 | 11 | 101–134 | 29 |
| HS36 | 22 (80 %) | 5 | 3 |
| HS37 | 30 | 54–59 | 22 |
| HS76 | 14 | 107–149 | 32 |
| LP-tri | 11 | 5 | 3 |
| LP-n5 | 76 | 5–8 | 3 |
| QP-n5 | 18 | 59–74 | 29 |
| LP-n10 | 84 (60 %) | 5–8 | 3 |
| QP-n10 | 27 | 73–86 | 47 |

## Scaling with the dimension (`bench_scale.py`, `scale_out.txt`)
Random polytopes, n variables, 3n inequalities plus the box. 3 starts per case; evaluations to 1e-6, with [wall time in s].
MMA was stopped after 60 s.

| case | SLSQP (f + grad calls) | MMA (original) | lift + L-BFGS-B |
|---|---|---|---|
| LP n=10 | 17 [0.0] | 145 [60] | **3** [0.0] |
| LP n=25 | 33 [0.2] | not reached | **3** [0.0] |
| LP n=50 | 25 [0.2] | not reached | **3** [0.1] |
| LP n=100 | 61 [0.3] | not reached | **3** [0.1] |
| QP n=10 | 19 [0.1] | 33 [0.8] | 81 [0.1] |
| QP n=25 | 42 [0.2] | 356 [19] | 832 [4] |
| QP n=50 | 68 [0.4] | not reached | 2061 [8] |
| QP n=100 | 97 [0.5] | not reached | 4463 [16] |

- **LP-like optima:** the lift needs 3 evaluations at every size.
- **Convex QP:** the optimum lies inside a face whose dimension grows with n. That face needs dim + 1 vertices, one pricing
  round each, and each round restarts L-BFGS-B. So the lift's evaluation count grows about like n × (inner solve).
- **SLSQP:** up to n = 100 its count grows roughly linearly and its time stays under a second.
  Its O(n³) dense algebra only matters for much larger n.

## Keeping the curvature memory: `LiftSQP` (`lift_sqp.py`, `target_out.txt`, `scale_sqp_out.txt`)
The curvature pairs live in **x-space**, so adding a vertex to the lift no longer erases them.

- **Memory.** Pairs (s, y) = (Δx, Δ∇f), compact L-BFGS matrix B = γI − W M⁻¹ Wᵀ, memory 10, Powell damping (B stays SPD).
- **Outer iteration k.**
  1. **Pricing.** One LP gives the exact Frank–Wolfe gap; stop when it is ≤ 1e-10 (1 + |f|).
  2. **Subproblem.** Minimise the model q(x) = gᵀ(x − x_k) + ½ (x − x_k)ᵀ B (x − x_k) over P, through the exact lift
     x(t) = x_k + Σ_v φ(t)_v (v − x_k). Vertices are released lazily by LP on ∇q, and t is found by L-BFGS-B on [0,1]^|V|.
     This step costs **no evaluation of f**. Vertices that carry weight are kept from one iteration to the next.
  3. **Line search.** Armijo backtracking on the segment [x_k, x̂], which lies in P by convexity, so every iterate is
     feasible. Usually α = 1 is accepted: one evaluation per iteration.
- **Nature of the method.** This is SQP with a limited-memory Hessian, where the lift is the QP solver for the subproblem.
  The objective only ever sees the exact, face-aligned parametrisation of P.
  Linear algebra is O(n·m_mem) per model product; there is no dense n×n matrix.

### Evaluations to 1e-6 (10 starts, medians; SLSQP f + grad calls / f only)
| problem | SLSQP calls | SLSQP f | LazyLift | LiftSQP |
|---|---|---|---|---|
| HS21 | 12 | 7 | 104 | **7** |
| HS24 | 8 | 4 | 5 | **3** |
| HS35 | 11 | 6 | 28 | **6** |
| HS36 | 3 | 2 | 5 | 3 |
| HS37 | 18 | 10 | 26 | **8** |
| HS44 | 7 | 4 | 7 | **4** |
| HS76 | 9 | 5 | 25 | 6 |
| LP-tri | 3 | 2 | 4 | 3 |
| LP-n5 | 15 | 8 | 3 | 5 |
| QP-n5 | 3 | 2 | 19 | 3 |
| LP-n10 | 15 | 8 | 3 | 4 |
| QP-n10 | 3 | 2 | 51 | 3 |

LiftSQP counts (f, ∇f) together as one call. It uses no more calls than SLSQP's total call count on any problem.
It is about level with SLSQP's f-only count (within ±2 everywhere).

### Scaling (3 starts; evaluations to 1e-6 [wall time, s])
| case | SLSQP | LazyLift | LiftSQP |
|---|---|---|---|
| LP n=10 | 17 [0.0] | 3 [0.0] | 5 [0.1] |
| LP n=25 | 33 [0.1] | 3 [0.1] | 5 [1.4] |
| LP n=50 | 25 [0.3] | 3 [0.1] | 5 [6.2] |
| LP n=100 | 61 [0.3] | 3 [0.1] | 6 [3.2] |
| QP n=10 | 19 [0.1] | 81 [0.1] | **11** [0.5] |
| QP n=25 | 42 [0.3] | 832 [4.4] | **16** [25] |
| QP n=50 | 68 [0.1] | 2061 [3.5] | **14** [6.5] |
| QP n=100 | 97 [0.4] | 4463 [14] | **14** [45] |

- **Evaluations.** With x-space memory, the evaluation count no longer grows with the dimension of the optimal face:
  it stays at 11–16 for n = 10 to 100. SLSQP needs 19 to 97, and its count grows roughly linearly.
- **Wall time.** The time is spent in the f-free subproblem: one inner L-BFGS-B solve per vertex released, in
  Python/JAX. It is not optimised, but for a structural FE objective an evaluation costs far more than this.
  Ways to speed it up: release several vertices per pricing round, warm-start t, or swap in any dedicated QP solver
  (the method only needs argmin_P q).

## Wall time and large scale (`sparse_sqp.py`, `panels_out.txt`, `scale_sparse_out.txt`)

### Where LiftSQP spent its time
- **Inner solve.** 92 % of the time was the inner L-BFGS-B on t. The lift maps [0,1]^k onto {λ ≥ 0, Σλ ≤ 1}, so for the
  quadratic model the restricted master can be solved exactly in λ: an active set on the simplex, warm-started, one new
  column per pricing round. With this, n = 100 dropped from 45 s to about 1 s.
- **LP pricing.** This is then the bottleneck. One LP is needed per dimension of the optimal face, with about 90 simplex
  iterations each, even with a hot-started HiGHS model. So the vertex representation cannot scale to n = 10⁴, where the
  optimal face has thousands of dimensions.

### Scalable subproblem: the dual
With H = B⁻¹ = h₀I + UKUᵀ (Woodbury on the compact L-BFGS form), the subproblem
min gᵀd + ½dᵀBd s.t. A(x+d) ≤ b has a dual with bound constraints only:

  min_{μ≥0} ψ(μ) = ½ rᵀHr + μᵀs,   r = g + Aᵀμ,   ∇ψ = s − A d(μ),   d(μ) = −Hr.

- **Dual solver.** Projected quasi-Newton (Kim–Sra–Dhillon style) with ε-active variables sent to 0, a compact L-BFGS
  operator in ring buffers, and an exact step along the direction (ψ is quadratic), then projection and Armijo.
  It is warm-started across outer iterations.
- **Cost.** One dual iteration costs two or three sparse products plus O(m) vector operations. Memory is
  O(nnz(A) + n·memory).
- **Feasibility.** A ratio test keeps A x ≤ b + 1e-10. If the dual error on the active faces cuts the step below 0.9,
  the dual tolerance is tightened and the step recomputed.
- **Tried and dropped.** scipy L-BFGS-B on the dual works, but costs 13–45 ms per iteration at m = 22 000–45 000
  (its Cauchy-point search), against 0.3–0.5 ms for the products. Levenberg–Marquardt Newton-CG was not robust on
  these degenerate duals (m > n).

### Panel-sizing family (`bench_panels.py`)
N×N panels, 4 plies each (n = 4N²). Constraints: bounds, smoothness |T_p − T_q| ≤ δ of total thickness between
neighbours, ply percentages ≥ 15 %, and ±45 balance within 5 %. Objective: convex compliance-like.
Evaluations to 1e-6, total time, peak memory (tracemalloc; for SLSQP, the dense Jacobian alone).

| n | m | SLSQP calls | SLSQP time | SLSQP mem | SparseSQP evals | time | mem |
|---|---|---|---|---|---|---|---|
| 100 | 430 | 21 | 0.08 s | 0.3 MB | 11 | 0.10 s | 0.2 MB |
| 400 | 1 760 | 43 | 7.3 s | 5.6 MB | 11 | 0.14 s | 0.5 MB |
| 900 | 3 990 | 53 | 86 s | 29 MB | 11 | 0.43 s | 1.1 MB |
| 1 600 | 7 120 | – | – | – | 11 | 0.76 s | 2.0 MB |
| 4 900 | 21 910 | – | – | – | 11 | 1.2 s | 6.2 MB |
| 10 000 | 44 800 | – | – | – | 11 | 3.1 s | 12.6 MB |

- **Evaluations** do not depend on n.
- **Memory** is linear in n.
- **Time** grows roughly linearly: it follows nnz(A) × the number of dual iterations (1 000–2 000 in total per run).
- **SLSQP** (dense, O(n³)) needs 86 s already at n = 900, and would need ~16 GB of dense Jacobian at n = 10⁴.

### Dense random LP/QP (`bench_scale.py`, 3 starts; m = 3n dense rows plus the box)
| case | SLSQP | LiftSQP (vertex lift) | SparseSQP |
|---|---|---|---|
| LP n=10 / 25 / 50 / 100 | 17 / 33 / 25 / 61 | 3 / 3 / 4 / 4 | 5 / 5 / 5 / 6 |
| QP n=10 / 25 / 50 / 100 | 19 / 42 / 68 / 97 | 11 / 16 / 14 / 16 | 11 / 15 / 15 / 14 |
| time at n=100 (LP / QP) | 0.3 / 0.4 s | 0.2 / 1.4 s | 1.2 / 0.8 s |

Here A is dense (nnz = 3n²), which is the worst case for the sparse method.

### What remains of the lift in the fast methods
In LiftSQP and SparseSQP, f is evaluated only at points x_k + α d. These lie in P, to 1e-10 for SparseSQP. The objective is
never composed with a map: the remapping has become a way to solve the model subproblem.
- The vertex lift is exactly that for LiftSQP.
- SparseSQP replaces it with the dual, because a vertex representation needs one LP per face dimension.

The guarantees still hold:
- feasible iterates;
- no spurious stationary points (the stopping test is the KKT condition of the model, and the FW gap is available as a
  certificate);
- curvature memory independent of the constraint structure.
