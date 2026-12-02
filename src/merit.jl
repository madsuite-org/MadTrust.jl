#=
    Merit function φ_ν = φ_μ + ν ‖c‖₂ and ratio test (Byrd, Hribar & Nocedal, 1999, §3.3)

    For the step d = v + h, with q(d) = gᵀd + ½ dᵀH d the model of the barrier function φ_μ
    (g = ∇φ_μ, H = W + Σ):
      vpred = ‖c‖ - ‖c + J v‖     predicted decrease of the infeasibility (J h = 0)
      pred  = -q(d) + ν vpred      predicted decrease of φ_ν
      ared  = φ_ν(x) - φ_ν(x + d)  actual decrease of φ_ν
    The step is accepted when ared ≥ η pred.
=#

"""
    update_penalty!(solver::TrustSolver, q, vpred)

Increase the penalty parameter ν so that `pred ≥ ρ ν vpred`: when the test fails, set
`ν = q / ((1 - ρ) vpred)`, which satisfies it with equality.
"""
function update_penalty!(solver::TrustSolver{T}, q::T, vpred::T) where {T}
    rho = solver.opt.rho
    nu = solver.nu
    if vpred > zero(T) && -q + nu * vpred < rho * nu * vpred
        solver.nu = q / ((one(T) - rho) * vpred)
    end
    return
end

# Evaluate the objective and the constraints at x_trial. Return the ratio ared / pred, or
# -Inf when an evaluation is not a finite number.
function trial_ratio!(solver::TrustSolver{T}, phi::T, pred::T, slack::T) where {T}
    solver.obj_val_trial = eval_f_wrapper(solver, solver.x_trial)
    eval_cons_wrapper!(solver, solver.c_trial, solver.x_trial)
    if !(isfinite(solver.obj_val_trial) && is_valid(solver.c_trial))
        return T(-Inf)
    end
    phi_trial = barrier_objective(solver, solver.obj_val_trial, solver.x_trial)
    ared = phi - (phi_trial + solver.nu * norm(solver.c_trial))
    # Both reductions are relaxed by a multiple of the unit roundoff, so that the ratio
    # stays meaningful when they are at the level of the rounding errors.
    return (ared + slack) / (pred + slack)
end

"""
    second_order_correction!(solver::TrustSolver)

Correct the trial point for the curvature of the constraints: solve
`K_P [w; λ] = [0; -c(x + d)]` with the factorization at `x`, and move the trial point to
`x + α (d + w)`, with `α ≤ 1` the fraction to the boundary of `d + w` (as in Ipopt). This
avoids the Maratos effect near a solution. Return `false` when the solve fails.
"""
function second_order_correction!(solver::TrustSolver{T}) where {T}
    p, w = solver.p, solver._w2
    fill!(full(p), zero(T))
    dual(p) .= .-solver.c_trial
    solve_projection!(solver, w, p) || return false
    d = primal(solver.d)
    d .+= primal(w)
    d .*= max_step_to_bounds(solver, nothing, d, solver.tau, one(T))
    full(solver.x_trial) .= full(solver.x) .+ d
    return true
end

"""
    update_radius!(solver::TrustSolver, ratio, accepted)

Update the trust-region radius as in NITRO: shrink it to a fraction of the rejected step,
and enlarge it after a successful step.
"""
function update_radius!(solver::TrustSolver{T}, ratio::T, accepted::Bool) where {T}
    if !accepted
        solver.delta = T(0.3) * min(solver.delta, solver.norm_d)
    elseif ratio >= T(0.9)
        solver.delta = max(solver.delta, 7 * solver.norm_d)
    elseif ratio >= T(0.3)
        solver.delta = max(solver.delta, 2 * solver.norm_d)
    end
    return
end

"""
    ratio_test!(solver::TrustSolver, g, phi_mu, norm_c, newton) -> Bool

Update the penalty parameter, evaluate the trial point `x + d` and test the ratio of the
actual and predicted decreases of the merit function, with `g` the gradient and `phi_mu` the
value of the barrier function at `x`, and `norm_c = ‖c(x)‖`. A rejected step whose normal
component is the Newton point gets one second-order correction. Update the trust-region
radius and return whether the step is accepted.
"""
function ratio_test!(
        solver::TrustSolver{T}, g::AbstractVector{T}, phi_mu::T, norm_c::T, newton::Bool,
    ) where {T}
    opt = solver.opt
    ws = solver.ws
    d = primal(solver.d)

    # vpred from the normal step: J h = 0 in exact arithmetic, but the projections leave an
    # error in J h. With J d, vpred turned negative on HS23 in Float32, the penalty stopped
    # increasing, and steps that increased the infeasibility were accepted. With J v, vpred ≥ 0
    # and the error of J h shows in ared only, so the radius shrinks until the error is small.
    jprod!(ws.c_lin, solver.kkt_proj, ws.v)
    ws.c_lin .+= solver.c
    vpred = norm_c - norm(ws.c_lin)
    ws.Hv .+= ws.Hh # H d
    q = dot(g, d) + dot(d, ws.Hv) / 2
    update_penalty!(solver, q, vpred)
    nu = solver.nu
    pred = -q + nu * vpred
    phi = phi_mu + nu * norm_c
    slack = 10 * eps(T) * max(one(T), abs(phi))

    full(solver.x_trial) .= full(solver.x) .+ d
    ratio = pred + slack > zero(T) ? trial_ratio!(solver, phi, pred, slack) : T(-Inf)
    accepted = ratio >= opt.eta
    soc = false
    if !accepted && newton && isfinite(ratio) && second_order_correction!(solver)
        soc = true
        ratio = trial_ratio!(solver, phi, pred, slack)
        accepted = ratio >= opt.eta
    end
    @debug(
        solver.logger,
        @sprintf(
            "trial %2i: radius %6.2e ‖d‖ %6.2e vpred % 6.2e q % 6.2e ν %6.2e ratio % 6.2e%s%s",
            solver.n_trial, solver.delta, solver.norm_d, vpred, q, nu, ratio,
            soc ? " soc" : "", accepted ? " accepted" : "",
        )
    )
    update_radius!(solver, ratio, accepted)
    return accepted
end
