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
    # step is zero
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
regular phase, which minimizes the first term, shortened to the minimizer of the whole model
along `v` when `C` has positive curvature along `v`. On the null space of `J` only the second
term changes, and the tangential step minimizes it with the projected conjugate gradient
(zero gradient and multipliers, Hessian `C` from `eval_lag_hess_wrapper!` with `y = c` and no
objective). Trial steps are computed in a shrinking trust region until the ratio of the actual
to the predicted decrease of `½‖c‖²` is at least `η`. On entry, the projection matrix is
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

# Scale the normal step v by t = argmin ½‖c + t J v‖² + ½ t² vᵀC v when t < 1 (positive
# curvature along v). Uses ws.Hv and ws.c_lin as buffers.
function shorten_normal_step!(solver::TrustSolver{T}) where {T}
    ws = solver.ws
    mul_hess_blk!(ws.Hv, solver.kkt, ws.v)
    jprod!(ws.c_lin, solver.kkt_proj, ws.v)
    curvature = dot(ws.c_lin, ws.c_lin) + dot(ws.v, ws.Hv)
    slope = dot(solver.c, ws.c_lin)
    if curvature > zero(T) && -slope < curvature
        ws.v .*= max(-slope, zero(T)) / curvature
    end
    return
end
