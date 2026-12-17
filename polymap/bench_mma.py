"""
Evaluations to reach a target with MMA (nlopt LD_MMA, Svanberg's CCSA):
  - MMA on the ORIGINAL problem, the linear inequalities passed as MMA constraints,
  - MMA bound-only on the lifted box (LazyLift and PreLift, inner solver = MMA),
  - L-BFGS-B on the lifted box (LazyLift), for reference.
Target: first evaluated FEASIBLE point with (f - f*)/(1 + |f*|) <= 1e-6. One (f, grad f) pair = 1 evaluation.
"""
import sys, numpy as np, jax, jax.numpy as jnp, nlopt
from polymap import normalize_rows
from problems import hock_schittkowski, random_problems
from bench import hit_and_run
from lazylift import LazyLift, PreLift
NSTART = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
TARGET = 1e-6
rng = np.random.default_rng(1)
probs = [p for p in hock_schittkowski() + random_problems(np.random.default_rng(7)) if p["fstar"] is not None]


def mma_original(vg, A, b, x0, rec, maxeval=3000):
    def obj(x, grad):
        fx, gx = vg(jnp.asarray(x)); rec(np.array(x), float(fx))
        if grad.size:
            grad[:] = np.asarray(gx)
        return float(fx)
    def cons(result, x, grad):
        result[:] = A @ x - b
        if grad.size:
            grad[:] = A
    opt = nlopt.opt(nlopt.LD_MMA, len(x0))
    opt.set_min_objective(obj)
    opt.add_inequality_mconstraint(cons, np.full(len(b), 1e-10))
    opt.set_ftol_rel(1e-14); opt.set_xtol_rel(1e-12); opt.set_maxeval(maxeval); opt.set_maxtime(60)
    try:
        opt.optimize(np.array(x0, float))
    except (nlopt.RoundoffLimited, ValueError, RuntimeError):
        pass


if __name__ == "__main__":
    print(f"{NSTART} starts; median evaluations until a feasible point within {TARGET:g} of f*;"
          f" [share of runs that reach it]")
    print(f"{'problem':10s} {'MMA on original':>18s} {'LazyLift+MMA':>15s} {'PreLift+MMA':>14s} {'LazyLift+LBFGSB':>17s}")
    tot = {k: 0 for k in range(4)}
    for P in probs:
        A, b = normalize_rows(P["A"], P["b"]); fs = P["fstar"]
        vg = jax.jit(jax.value_and_grad(P["f"]))
        res = [[] for _ in range(4)]
        for x0 in hit_and_run(A, b, NSTART, rng):
            for k in range(4):
                st = {"n": 0, "hit": None}
                def rec(x, fx, st=st):
                    st["n"] += 1
                    if st["hit"] is None and np.max(A @ x - b) <= 1e-8 and (fx - fs) / (1 + abs(fs)) <= TARGET:
                        st["hit"] = st["n"]
                if k == 0:
                    mma_original(vg, A, b, x0, rec)
                else:
                    cls, inner = [(LazyLift, "mma"), (PreLift, "mma"), (LazyLift, "lbfgsb")][k - 1]
                    solver = cls(P["f"], A, b, inner=inner)
                    def vg_rec(x, vg=solver.vg):
                        fx, gx = vg(x); rec(np.asarray(x), float(fx)); return fx, gx
                    solver.vg = vg_rec
                    solver.solve(x0)
                res[k].append(np.inf if st["hit"] is None else st["hit"])
        cells = []
        for k in range(4):
            r = np.array(res[k]); ok = np.isfinite(r)
            med = np.median(r) if ok.any() else np.inf
            tot[k] += med
            cells.append(f"{med:6.0f} [{ok.mean():4.0%}]")
        print(f"{P['name']:10s} {cells[0]:>18s} {cells[1]:>15s} {cells[2]:>14s} {cells[3]:>17s}", flush=True)
    print(f"{'total':10s} {tot[0]:18.0f} {tot[1]:15.0f} {tot[2]:14.0f} {tot[3]:17.0f}")
