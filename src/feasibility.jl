#=
    Feasibility phase and infeasibility detection

    The merit function φ_ν = φ_μ + ν‖c‖ can have a minimizer at an infeasible point when ν
    stays bounded, and the iterates then creep toward it without making ‖c‖ stationary. On
    x₁² + x₂² ≤ -1 the penalty stopped at ν ≈ 100 and ‖c‖ decreased by 0.5% in 80
    iterations. When ‖c‖ stalls, the solver turns to the feasibility problem

        min ‖c(u)‖₂   s.t.   xl ≤ u ≤ xu

    with Byrd–Omojokun steps on the second-order model of ½‖c‖² (feasibility_step!), in the
    trust region and with the fraction to the boundary of the regular phase. This is the
    restoration phase of Ipopt (Wächter & Biegler, 2006, §3.3), which also minimizes the
    infeasibility with second-order steps. The phase ends when ‖c‖ has decreased by the factor
    `feasibility_exit_factor`, or with `INFEASIBLE_PROBLEM_DETECTED` at a stationary point of
    ‖c‖ that is not feasible.
=#

"""
    infeasibility_stationarity(solver::TrustSolver) -> χ

Stationarity of the infeasibility at the current iterate: `χ = ‖DJᵀc‖∞ / ‖c‖₂`, the
scaled gradient of `‖c‖₂`. On a component at a bound, `D` is the distance to the bound, so
`χ` measures the complementarity of the bound multipliers of the feasibility problem; on a
free component, its dual infeasibility. The projection matrix must hold the scaling `D` at
the current iterate.
"""
function infeasibility_stationarity(solver::TrustSolver{T}) where {T}
    buffer = solver.ws.Jtl
    jtprod!(buffer, solver.kkt_proj, solver.c)
    # in place: mapreduce over two vectors allocates their map
    buffer ./= sqrt.(solver.kkt_proj.pr_diag)
    return norm(buffer, Inf) / norm(solver.c)
end

# The infeasibility is small when it is within the tolerance, or below θ_min = 1e-4 max(1, θ₀)
# (Ipopt's θ_min, with θ₀ = ‖c(x₀)‖).
small_infeasibility(solver::TrustSolver, theta) =
    theta <= solver.theta_min || solver.inf_pr <= solver.opt.tol

function enter_feasibility!(solver::TrustSolver, theta)
    @debug(solver.logger, @sprintf("Entering the feasibility phase at ‖c‖ = %6.2e.", theta))
    solver.feasibility = true
    solver.theta_ref = theta
    solver.stall_cnt = 0
    solver.cnt.tiny_step = false
    return
end

function leave_feasibility!(solver::TrustSolver, theta)
    @debug(solver.logger, @sprintf("Leaving the feasibility phase at ‖c‖ = %6.2e.", theta))
    solver.feasibility = false
    solver.theta_ref = theta
    solver.stall_cnt = 0
    return
end

"""
    check_feasibility!(solver::TrustSolver)

Count the iterations in which `‖c‖` stalls, and start the feasibility phase after
`feasibility_stall_iter` of them: an iteration stalls when the infeasibility is not small
and `‖c‖` is above `feasibility_stall_factor` times its value at the last reset. In the
feasibility phase, return to the trust-region steps once `‖c‖` is below
`feasibility_exit_factor` times its value at the start of the phase, and return
`INFEASIBLE_PROBLEM_DETECTED` when the infeasibility is stationary,
`infeasibility_stationarity(solver) ≤ tol`.
"""
function check_feasibility!(solver::TrustSolver{T}) where {T}
    solver.m == 0 && return REGULAR
    opt = solver.opt
    theta = norm(solver.c)
    small = small_infeasibility(solver, theta)
    if solver.feasibility
        if small || theta <= opt.feasibility_exit_factor * solver.theta_ref
            leave_feasibility!(solver, theta)
            return REGULAR
        end
    elseif small
        # the count starts again from the first iterate whose infeasibility is not small
        solver.theta_ref = T(Inf)
        solver.stall_cnt = 0
        return REGULAR
    elseif theta <= opt.feasibility_stall_factor * solver.theta_ref
        solver.theta_ref = theta
        solver.stall_cnt = 0
        return REGULAR
    else
        solver.stall_cnt += 1
        solver.stall_cnt >= opt.feasibility_stall_iter || return REGULAR
        enter_feasibility!(solver, theta)
    end
    # in the feasibility phase, from its first iterate on: at a stationary point of ‖c‖ the
    # step is zero. The scaling D of the stationarity is that of K_P, which a primal-dual step
    # leaves unfactorized.
    status = ensure_projection!(solver)
    status == REGULAR || return status
    infeasibility_stationarity(solver) <= opt.tol && return INFEASIBLE_PROBLEM_DETECTED
    return REGULAR
end

"""
    feasibility_step!(solver::TrustSolver)

One iteration of the feasibility phase: a Byrd–Omojokun step on the model
```
½‖c + J d‖² + ½ dᵀC d,   C = Σᵢ cᵢ ∇²cᵢ,
```
the second-order model of `½‖c(u + d)‖²`. Its normal step `v` is the dogleg step of the
regular phase, which minimizes the first term, with its parts on the variables and on the
slacks shortened to the minimizer of the whole model (`shorten_normal_step!`). On the null
space of `J` only the second term changes, and the tangential step minimizes it with the
projected conjugate gradient (zero gradient and multipliers, Hessian `C` from
`eval_lag_hess_wrapper!` with `y = c` and no objective). The slacks of each trial point are
then moved toward their constraints (`reset_slacks!`). Trial steps are computed in a shrinking
trust region until the ratio of the actual to the predicted decrease of `½‖c‖²` is at least `η`. On entry, the projection matrix is
factorized at the current iterate. Return `RESTORATION_FAILED` when the step falls below the
resolution of the iterate.

The term with `C` is what makes the phase converge at a stationary point where `c ≠ 0`. With
the Gauss–Newton model alone, on x₁² + x₂² ≤ -1 the steps crossed x = 0 back and forth with
ratios of 0.005 to 0.2, and the phase did not reach the stationary point in 300 iterations.
Without the shortening, on x₁² + x₂² = -1 (one constraint, so that the tangential step cannot
correct `v`) the normal step crossed x = 0 with a negative predicted decrease, and the radius
had to shrink to the distance to 0 at every iteration.
"""
function feasibility_step!(solver::TrustSolver{T}) where {T}
    opt = solver.opt
    cnt = solver.cnt
    ws = solver.ws
    kkt = solver.kkt
    d = primal(solver.d)

    @phase_region cnt :step_setup_time begin
        fill!(ws.g, zero(T))
        fill!(solver.jacl, zero(T))
        eval_lag_hess_wrapper!(solver, kkt, solver.x, solver.c; is_resto = true)
        # no barrier term: the fraction to the boundary keeps the iterates inside the bounds
        fill!(kkt.pr_diag, zero(T))
        normal_points!(solver)
    end
    half_c2 = norm(solver.c)^2 / 2
    slack = 10 * eps(T) * max(one(T), half_c2)
    solver.cg_iter = 0
    solver.n_trial = 0
    while true
        solver.n_trial += 1
        @phase_region cnt :step_setup_time begin
            dogleg!(solver, opt.xi * solver.delta, solver.tau / 2)
            shorten_normal_step!(solver)
            cg_iter = tangential_step!(solver, ws.g)
            solver.cg_iter += cg_iter
            solver.cg_total += cg_iter
            solver.norm_d = scaled_norm(solver, d)
        end
        if norm(d, Inf) <= 10 * eps(T) * max(one(T), norm(full(solver.x), Inf))
            return RESTORATION_FAILED
        end
        accepted = @phase_region cnt :line_search_time begin
            # J h = 0: the linear term from the normal step, as in ratio_test!
            jprod!(ws.c_lin, solver.kkt_proj, ws.v)
            ws.c_lin .+= solver.c
            ws.Hv .+= ws.Hh # C d
            pred = half_c2 - norm(ws.c_lin)^2 / 2 - dot(d, ws.Hv) / 2
            full(solver.x_trial) .= full(solver.x) .+ d
            eval_cons_wrapper!(solver, solver.c_trial, solver.x_trial)
            reset_slacks!(solver)
            ratio = if is_valid(solver.c_trial) && pred + slack > zero(T)
                (half_c2 - norm(solver.c_trial)^2 / 2 + slack) / (pred + slack)
            else
                T(-Inf)
            end
            @debug(
                solver.logger,
                @sprintf(
                    "feasibility trial %2i: radius %6.2e ‖d‖ %6.2e pred % 6.2e ratio % 6.2e%s",
                    solver.n_trial, solver.delta, solver.norm_d, pred, ratio,
                    ratio >= opt.eta ? " accepted" : "",
                )
            )
            update_radius!(solver, ratio, ratio >= opt.eta)
            ratio >= opt.eta
        end
        accepted && break
    end

    @phase_region cnt :update_time begin
        copyto!(full(solver.x), full(solver.x_trial))
        copyto!(solver.c, solver.c_trial)
        solver.obj_val = eval_f_wrapper(solver, solver.x)
        adjust_boundary!(solver.x_lr, solver.xl_r, solver.x_ur, solver.xu_r, solver.mu)
        status = new_iterate!(solver)
    end
    return status
end

"""
    reset_slacks!(solver::TrustSolver)

Move each slack of the trial point `x_trial` toward the value of its constraint, `s = g(x)`,
within the fraction to the boundary `τ` from the current iterate, and update `c_trial = g(x) - s`
accordingly. For a fixed `x`, the feasibility problem is separable in the slacks, and this is
its exact minimizer over each slack: it decreases every `|cᵢ|` of an inequality. This is the
slack reset of NITRO (Byrd, Hribar & Nocedal, 1999), restricted to the feasibility phase.

The step itself moves a slack slowly when the scaled Jacobian of the variables dominates the
one of the slack: on x₁² + x₂² ≤ -1, from x ≈ 3e-5 and a slack at 2.6e-5 from its bound, the
slack took a share of the step that decreased with its distance to the bound, and the phase
did not end in 300 iterations.
"""
function reset_slacks!(solver::TrustSolver{T}) where {T}
    tau = solver.tau
    cs = view(solver.c_trial, solver.ind_ineq)
    st = slack(solver.x_trial)
    s, sl, su = slack(solver.x), slack(solver.xl), slack(solver.xu)
    cs .+= st # g(x) on the rows of the inequalities
    st .= clamp.(cs, s .- tau .* (s .- sl), s .+ tau .* (su .- s))
    cs .-= st
    return
end

"""
    shorten_normal_step!(solver::TrustSolver)

Scale the normal step `v = [vₓ; vₛ]` of the feasibility phase, on the variables and on the
slacks, by the minimizer `(a, b) ∈ [0, 1]²` of the model
```
½‖c + J(a vₓ + b vₛ)‖² + ½ a² vₓᵀC vₓ,
```
when `vₓᵀC vₓ` makes it convex; otherwise keep `v`. `C = Σ cᵢ∇²cᵢ` is zero on the slacks, since
the constraints `c(x) - s` are linear in them, so that `vₓᵀC vₓ = vᵀC v`. Uses `ws.Hv`,
`ws.c_lin` and `ws.scaled` as buffers.

Without inequality constraints, this is the minimizer along `v`. With them, one factor along
`v` was set by the curvature of the variables and shrank the slacks as well: on x₁² + x₂² ≤ -1,
from x ≈ 3e-5 and a slack at 2.6e-5 from its bound, the steps moved the slack by 1e-4 of its
distance to the bound and the phase did not end in 300 iterations.
"""
function shorten_normal_step!(solver::TrustSolver{T}) where {T}
    ws = solver.ws
    ns = length(solver.ind_ineq)
    nx = solver.n - ns
    v = ws.v
    vs = view(v, (nx + 1):solver.n)
    mul_hess_blk!(ws.Hv, solver.kkt, v) # C v: zero on the slacks
    kappa = dot(v, ws.Hv)
    # p = J vₓ in c_lin; J vₛ = -vₛ on the rows of the inequalities
    copyto!(ws.scaled, v)
    view(ws.scaled, (nx + 1):solver.n) .= zero(T)
    jprod!(ws.c_lin, solver.kkt_proj, ws.scaled)
    cs = view(solver.c, solver.ind_ineq)
    ps = view(ws.c_lin, solver.ind_ineq)
    a, b = box_minimizer(
        dot(ws.c_lin, ws.c_lin) + kappa, -dot(ps, vs), dot(vs, vs),
        dot(solver.c, ws.c_lin), -dot(cs, vs),
    )
    view(v, 1:nx) .*= a
    vs .*= b
    return
end

# Minimizer (a, b) ∈ [0, 1]² of ½ [a b] [haa hab; hab hbb] [a; b] + ga a + gb b when the matrix is
# positive semidefinite, and (1, 1) otherwise. The minimizer lies inside the box or on one of its
# edges, each a minimization in one variable.
function box_minimizer(haa::T, hab::T, hbb::T, ga::T, gb::T) where {T}
    (haa >= zero(T) && hbb >= zero(T) && haa * hbb >= hab^2) || return (one(T), one(T))
    model(a, b) = (haa * a^2 + 2 * hab * a * b + hbb * b^2) / 2 + ga * a + gb * b
    # a variable with no curvature in the model takes its full step on the other edges
    argmin_a(b) = haa > zero(T) ? clamp(-(ga + hab * b) / haa, zero(T), one(T)) : one(T)
    argmin_b(a) = hbb > zero(T) ? clamp(-(gb + hab * a) / hbb, zero(T), one(T)) : one(T)
    best = (argmin_a(one(T)), one(T))
    for (a, b) in ((argmin_a(zero(T)), zero(T)), (one(T), argmin_b(one(T))), (zero(T), argmin_b(zero(T))))
        model(a, b) < model(best...) && (best = (a, b))
    end
    det = haa * hbb - hab^2
    if det > zero(T)
        a = (hab * gb - hbb * ga) / det
        b = (hab * ga - haa * gb) / det
        if zero(T) <= a <= one(T) && zero(T) <= b <= one(T) && model(a, b) < model(best...)
            best = (a, b)
        end
    end
    return best
end
