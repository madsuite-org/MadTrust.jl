# MadTrust

An interior-point method with Byrd–Omojokun trust-region steps, built on `MadCore`'s
callbacks, KKT systems and linear solvers. It follows Knitro's Interior/CG algorithm (Byrd,
Hribar & Nocedal, 1999). `MadCore` is its only dependency.

MadTrust solves any `NLPModels.AbstractNLPModel`:
```
min  f(x)   s.t.   lcon ≤ c(x) ≤ ucon,   lvar ≤ x ≤ uvar
```
```julia
using MadTrust, NLPModels
using MUMPS_seq_jll, OpenBLAS32_jll   # or LDLFactorizations, or `using MadNLP` for MUMPS by default

stats = madtrust(nlp; linear_solver = MumpsSolver)
stats.status, stats.objective, stats.solution, stats.multipliers
```
`madtrust(nlp; options...)` is `solve!(TrustSolver(nlp; options...))`. All options are listed
in the docstring of `TrustOptions`. The solver works in `Float32` and `Float64`, and the
tests run in both.

## Algorithm

Each iteration approximately solves the barrier subproblem `min φ_μ(u) s.t. c(u) = 0`, where
`u = [x; s]` and the slacks `s` turn inequalities into equalities. The step `d = v + h` has
two parts:

- **Normal step `v`** reduces `‖c + J v‖` within `ξΔ`. It is a dogleg between the Cauchy
  point and the least-norm solution of `J v = -c`.
- **Tangential step `h`** reduces the quadratic model of `φ_μ` in the null space of `J`. It
  is computed by the projected conjugate gradient, inside the trust region `‖D⁻¹d‖ ≤ Δ`.

Both steps stay a fraction τ away from the bounds. The scaling `D` is the distance to the
bounds.

Each projection onto the null space of `J` is a solve with the projection matrix
`K_P = [D⁻² Jᵀ; J -Δ_c]`. `K_P` is factorized once per iteration with `MadCore`'s
`SparseKKTSystem`. Its regularization `Δ_c` makes it quasi-definite, so linear solvers
without pivoting can factorize it, including LDLFactorizations. Rank-deficient Jacobians are
handled the same way.

The step is accepted by the ratio test on the merit function `φ_μ + ν‖c‖₂`, as in NITRO.
The barrier parameter μ decreases with Ipopt's monotone rule.

When `‖c‖` stops decreasing, the solver enters a **feasibility phase**, which minimizes
`‖c‖` with the same kind of trust-region steps. Its iterations are marked `r` in the log.
It ends either back in the regular phase once `‖c‖` has decreased, or with
`INFEASIBLE_PROBLEM_DETECTED` at an infeasible stationary point of `‖c‖`.

## Output

The first six columns of the log are those of MadNLP's log, up to `lg(mu)`. Four columns
follow:

- `radius`: the trust-region radius Δ;
- `||d||`: the scaled norm of the step;
- `cg`: the CG iterations of the step;
- `tr`: the number of trial steps.

The status is one of `MadCore`'s statuses:

- `SOLVE_SUCCEEDED`, `SOLVED_TO_ACCEPTABLE_LEVEL`;
- `INFEASIBLE_PROBLEM_DETECTED`;
- `DIVERGING_ITERATES` when `‖x‖∞` exceeds `diverging_iterates_tol`, or when the objective
  falls below `-obj_range` at a feasible point;
- `SEARCH_DIRECTION_BECOMES_TOO_SMALL`, `MAXIMUM_ITERATIONS_EXCEEDED`, ...

## Status

Interior/CG is implemented (milestones M0 to M3 of the plan):

- equality and inequality constraints, and bounds;
- infeasibility and unboundedness detection;
- rank-deficient Jacobians.

Not done yet:

- the Interior/Direct hybrid;
- condensed and GPU KKT systems (only `SparseKKTSystem`);
- quasi-Newton Hessians;
- adaptive barrier updates.

The design, the choices made along the way with their evidence, and comparisons with MadNLP
are in [`notes/trust_region.md`](../notes/trust_region.md).

## Tests

```bash
julia --project -e 'using Pkg; Pkg.test()'
```
The tests cover:

- 23 Hock–Schittkowski problems;
- the MadNLPTests instances;
- 12 robustness problems: infeasible, rank-deficient, degenerate, unbounded, and
  Wächter–Biegler's example.

Each runs with MUMPS and with LDLFactorizations, and almost all of them in both `Float32`
and `Float64`. The problems are in `test/models.jl`.
