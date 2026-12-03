#=
    Primal-dual steps: Knitro's Interior/Direct algorithm (Waltz, Morales, Nocedal & Orban,
    2006), with `algorithm = :direct`

    Each iteration first tries the Newton step on the primal-dual equations of the barrier
    subproblem, the step of Ipopt and MadNLP. It is computed with the primal-dual matrix

        K_PD = [W + Σ + δ_w I   Jᵀ ]
               [J              -Δ_c]

    held in `kkt`, with Δ_c = δ_c min(1, diag(JD²Jᵀ)) as in K_P. The step is computed with
    set_aug_diagonal! and MadCore's set_aug_rhs! and solve_refine_wrapper!, and accepted by a
    backtracking line search on the merit function φ_ν = φ_μ + ν‖c‖₂ of the trust-region
    steps, with the same penalty parameter ν. The iteration takes a trust-region
    step instead (trust_step!) when:
    - K_PD has the wrong inertia after `bar_maxrefactor` refactorizations with a larger δ_w:
      the barrier subproblem is not convex on the null space of J, and the trust region
      handles its negative curvature;
    - the linear solve fails;
    - the step is not a descent direction of φ_ν;
    - the fraction to the boundary cuts the step below `DIRECT_ALPHA_MIN`;
    - the line search finds no sufficient decrease after `bar_maxbacktrack` backtracks.
    After such a fallback, the next `bar_directinterval` iterations take trust-region steps.

    An accepted primal-dual step updates the multipliers with the step, as in Ipopt:
    y + α dy and z + α_z dz. A trust-region step takes the least-squares multipliers of K_P
    instead (update_multipliers!). Only the trust-region steps need K_P, so it is factorized
    when one is taken (ensure_projection!), and not after a primal-dual step.
=#

# The fraction to the boundary cuts a primal-dual step shorter than this: the step falls back
# to a trust-region step, whose scaling D keeps it away from the bounds. Knitro also falls
# back on short steps, as recalled from Waltz et al. (2006) and not checked against the paper;
# the threshold is a choice of MadTrust and is not tuned.
const DIRECT_ALPHA_MIN = 1.0e-4

# After a primal-dual step αd, the trust-region radius becomes at least this multiple of
# ‖D⁻¹αd‖, so that a trust-region step that follows is not limited by a radius left over
# from an earlier trust-region step. Knitro's rule as recalled from Waltz et al. (2006), not
# checked against the paper.
const DIRECT_RADIUS_FACTOR = 5

# The diagonal D⁻² of the trust-region scaling at the current iterate u, in `buffer`:
# 1/(u - xl)² + 1/(xu - u)² on the bounded components and 1 on the free ones, as in
# set_projection_diagonal!. It does not need the projection matrix.
function affine_scaling!(buffer::AbstractVector{T}, solver::TrustSolver{T}) where {T}
    fill!(buffer, one(T))
    view(buffer, solver.ind_lb) .= zero(T)
    view(buffer, solver.ind_ub) .= zero(T)
    view(buffer, solver.ind_lb) .+= one(T) ./ (solver.x_lr .- solver.xl_r) .^ 2
    view(buffer, solver.ind_ub) .+= one(T) ./ (solver.xu_r .- solver.x_ur) .^ 2
    return buffer
end

# The norm ‖D⁻¹d‖ of the trust region, with the scaling at the current iterate.
function affine_scaled_norm(solver::TrustSolver{T}, d::AbstractVector{T}) where {T}
    buffer = affine_scaling!(solver.ws.scaled, solver)
    buffer .*= d .^ 2
    return sqrt(sum(buffer))
end

# Ipopt's schedule of the Hessian perturbation (first_hessian_perturbation = 1e-4,
# min_hessian_perturbation = 1e-20, perturb_dec_fact = 1/3, perturb_inc_fact_first = 100,
# perturb_inc_fact = 8): start from a third of the last perturbation, then increase it.
function next_hessian_perturbation(solver::TrustSolver{T}) where {T}
    if solver.del_w == zero(T)
        return solver.del_w_last == zero(T) ? T(1.0e-4) : max(T(1.0e-20), solver.del_w_last / 3)
    end
    return solver.del_w * (solver.del_w_last == zero(T) ? 100 : 8)
end

# A linear solver that does not compute the inertia is trusted: the line search and the
# descent test still guard the step.
function primal_dual_inertia_correct(solver::TrustSolver)
    linear_solver = solver.kkt.linear_solver
    is_inertia(linear_solver) || return true
    return is_inertia_correct(solver.kkt, inertia(linear_solver)...)
end

"""
    factorize_primal_dual!(solver::TrustSolver) -> Bool

Evaluate the Hessian of the Lagrangian at the current iterate, assemble the primal-dual
matrix in `kkt` with the Jacobian of `kkt_proj`, the diagonal `Σ` of the bound multipliers and
the dual regularization `-δ_c min(1, (JD²Jᵀ)ᵢᵢ)`, and factorize it. While its inertia is wrong, refactorize it up to
`bar_maxrefactor` times with a larger Hessian perturbation `δ_w`. Return `false` when the
inertia is still wrong.
"""
function factorize_primal_dual!(solver::TrustSolver{T}) where {T}
    kkt = solver.kkt
    copyto!(get_jacobian(kkt), get_jacobian(solver.kkt_proj))
    compress_jacobian!(kkt)
    eval_lag_hess_wrapper!(solver, kkt, solver.x, solver.y)
    set_aug_diagonal!(kkt, solver)
    # The dual regularization relative to the rows of JD²Jᵀ, as in K_P
    # (set_projection_diagonal!): -δ_c min(1, (JD²Jᵀ)ᵢᵢ). With -δ_c I, on the degenerate dense
    # QP of MadNLPTests (fixed variables and equalities, all at their bounds at the solution),
    # the regularization dominated rows of size O(μ²): at the smallest μ, the steps reduced
    # the infeasibility by 0.3% each, for 15 iterations.
    jac_scaled_row_norms!(kkt.du_diag, kkt, affine_scaling!(solver.ws.scaled, solver))
    kkt.du_diag .= .-solver.opt.default_dual_regularization .* clamp.(kkt.du_diag, eps(T), one(T))
    solver.del_w = zero(T)
    n_refactor = 0
    while true
        factorize_wrapper!(solver)
        primal_dual_inertia_correct(solver) && break
        n_refactor < solver.opt.bar_maxrefactor || return false
        n_refactor += 1
        del_w = next_hessian_perturbation(solver)
        @debug(solver.logger, @sprintf("Wrong inertia of the primal-dual matrix: δ_w = %6.2e.", del_w))
        regularize_diagonal!(kkt, del_w - solver.del_w, zero(T))
        solver.del_w = del_w
    end
    solver.del_w > zero(T) && (solver.del_w_last = solver.del_w)
    return true
end

function reject_direct_step!(solver::TrustSolver, reason::String)
    @debug(solver.logger, "Primal-dual step rejected: $(reason).")
    solver.fallback_cnt += 1
    solver.direct_wait = solver.opt.bar_directinterval
    return nothing
end

"""
    direct_step!(solver::TrustSolver)

Try a primal-dual step from the current iterate (Waltz et al., 2006): factorize
the primal-dual matrix, solve for the Newton step `(dx, dy, dz)` of the barrier subproblem,
and search along it (`direct_line_search!`). On success, move to the new iterate, update the
multipliers with the step and return `REGULAR`. Return `nothing` when the step is rejected
(`reject_direct_step!`): the iteration then falls back to a trust-region step.
"""
function direct_step!(solver::TrustSolver{T}) where {T}
    cnt = solver.cnt
    jtprod!(solver.jacl, solver.kkt_proj, solver.y)
    correct = @phase_region cnt :inertia_time factorize_primal_dual!(solver)
    correct || return reject_direct_step!(solver, "wrong inertia of the primal-dual matrix")
    solved = @phase_region cnt :step_setup_time begin
        set_aug_rhs!(solver, solver.kkt, solver.c, solver.mu)
        solve_refine_wrapper!(solver.d, solver, solver.p, solver._w1)
    end
    solved || return reject_direct_step!(solver, "the linear solve failed")
    reason = @phase_region cnt :line_search_time direct_line_search!(solver)
    reason === nothing || return reject_direct_step!(solver, reason)
    @phase_region cnt :update_time accept_direct_step!(solver)
    return REGULAR
end

"""
    direct_line_search!(solver::TrustSolver)

Search along the primal-dual step `d` from the current iterate: update the penalty parameter,
then backtrack from the fraction to the boundary `α_max` until
```
φ_ν(x + α dx) ≤ φ_ν(x) + η α Dφ_ν(dx),   Dφ_ν(dx) = ∇φ_μᵀdx - ν (‖c‖ - ‖c + J dx‖),
```
halving `α` at most `bar_maxbacktrack` times. Return `nothing` when a trial point is accepted,
with the step lengths in `solver.alpha` and `solver.alpha_z` and the trial point in
`x_trial`, or the reason of the rejection.

The penalty parameter follows the rule of the trust-region steps (`update_penalty!`), with
the model `q = ∇φ_μᵀdx + σ/2 dxᵀ(W + Σ + δ_w I)dx`, σ = 1 when the curvature is positive and 0
otherwise: then `Dφ_ν(dx) ≤ -ρ ν vpred - σ/2 dxᵀ(W + Σ + δ_w I)dx`, and the step is a descent
direction of φ_ν (the rule of line-search SQP methods, Nocedal & Wright, 2006, ch. 18).

A step below the resolution of the iterate is taken without line search, and the barrier
parameter decreases at the next iteration, as in Ipopt. At an infeasible point, or at the
smallest barrier parameter, it is rejected instead, and the trust-region step decides between
the feasibility phase and `SEARCH_DIRECTION_BECOMES_TOO_SMALL`.
"""
function direct_line_search!(solver::TrustSolver{T}) where {T}
    opt = solver.opt
    ws = solver.ws
    d = solver.d
    dx = primal(d)

    norm_c = norm(solver.c)
    tiny = norm(dx, Inf) <= 10 * eps(T) * max(one(T), norm(full(solver.x), Inf))
    if tiny && (
            (solver.m > 0 && !small_infeasibility(solver, norm_c)) ||
                solver.mu <= max(opt.mu_min, opt.tol / 10)
        )
        return "tiny step"
    end
    alpha_max = get_alpha_max(full(solver.x), full(solver.xl), full(solver.xu), dx, solver.tau)
    alpha_z = get_alpha_z(solver.zl_r, solver.zu_r, dual_lb(d), dual_ub(d), solver.tau)
    if !tiny && min(alpha_max, alpha_z) < T(DIRECT_ALPHA_MIN)
        @debug(solver.logger, @sprintf("Fraction to the boundary: α = %6.2e, α_z = %6.2e.", alpha_max, alpha_z))
        return "short step"
    end

    # penalty parameter and directional derivative of φ_ν
    g = barrier_gradient!(solver)
    mul_hess_blk!(ws.Hv, solver.kkt, dx) # (W + Σ + δ_w I) dx
    curvature = dot(dx, ws.Hv)
    gd = dot(g, dx)
    jprod!(ws.c_lin, solver.kkt_proj, dx)
    ws.c_lin .+= solver.c
    vpred = norm_c - norm(ws.c_lin)
    update_penalty!(solver, gd + max(curvature, zero(T)) / 2, vpred)
    nu = solver.nu
    dphi = gd - nu * vpred
    if !tiny && dphi >= zero(T)
        @debug(solver.logger, @sprintf("Dφ_ν = %6.2e.", dphi))
        return "not a descent direction"
    end
    phi = barrier_objective(solver, solver.obj_val, solver.x) + nu * norm_c
    slack = 10 * eps(T) * max(one(T), abs(phi))

    alpha = alpha_max
    solver.n_trial = 0
    while true
        solver.n_trial += 1
        full(solver.x_trial) .= full(solver.x) .+ alpha .* dx
        solver.obj_val_trial = eval_f_wrapper(solver, solver.x_trial)
        eval_cons_wrapper!(solver, solver.c_trial, solver.x_trial)
        tiny && break
        if isfinite(solver.obj_val_trial) && is_valid(solver.c_trial)
            phi_trial = barrier_objective(solver, solver.obj_val_trial, solver.x_trial) +
                nu * norm(solver.c_trial)
            @debug(
                solver.logger,
                @sprintf(
                    "primal-dual trial %2i: α %6.2e Dφ % 6.2e ν %6.2e decrease % 6.2e",
                    solver.n_trial, alpha, dphi, nu, phi - phi_trial,
                )
            )
            phi_trial <= phi + opt.eta * alpha * dphi + slack && break
        end
        solver.n_trial > opt.bar_maxbacktrack && return "the line search failed"
        alpha /= 2
    end
    solver.alpha = alpha
    solver.alpha_z = alpha_z
    return nothing
end

"""
    accept_direct_step!(solver::TrustSolver)

Move to the trial point of `direct_line_search!` and update the multipliers with the step,
as in Ipopt: `y + α dy`, `z + α_z dz`, with `z` kept within a factor `κ_Σ` of `μ / (u - xl)`.
Raise the trust-region radius to `DIRECT_RADIUS_FACTOR ‖D⁻¹αd‖`, and evaluate the derivatives
at the new iterate. The projection matrix is not factorized there.
"""
function accept_direct_step!(solver::TrustSolver{T}) where {T}
    opt = solver.opt
    d = solver.d
    dx = primal(d)
    alpha, alpha_z, mu = solver.alpha, solver.alpha_z, solver.mu

    solver.norm_d = alpha * affine_scaled_norm(solver, dx) # with D at the current iterate
    solver.cnt.tiny_step = norm(dx, Inf) <= 10 * eps(T) * max(one(T), norm(full(solver.x), Inf))
    copyto!(full(solver.x), full(solver.x_trial))
    solver.obj_val = solver.obj_val_trial
    copyto!(solver.c, solver.c_trial)
    adjust_boundary!(solver.x_lr, solver.xl_r, solver.x_ur, solver.xu_r, mu)
    axpy!(alpha, dual(d), solver.y)
    solver.zl_r .+= alpha_z .* dual_lb(d)
    solver.zu_r .+= alpha_z .* dual_ub(d)
    reset_bound_dual!(solver.zl_r, solver.x_lr, solver.xl_r, mu, opt.kappa_sigma)
    reset_bound_dual!(solver.zu_r, solver.xu_r, solver.x_ur, mu, opt.kappa_sigma)
    solver.delta = max(solver.delta, DIRECT_RADIUS_FACTOR * solver.norm_d)
    eval_grad_f_wrapper!(solver, solver.f, solver.x)
    eval_jac_wrapper!(solver, solver.kkt_proj, solver.x)
    solver.proj_ready = false
    solver.cg_iter = 0
    solver.step_type = 'd'
    solver.direct_cnt += 1
    return
end
