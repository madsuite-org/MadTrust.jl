#=
    Initialization
=#

"""
    least_squares_multipliers!(solver::TrustSolver)

Estimate the multipliers `y` of the equality constraints by least squares, for the gradient
`g = solver.ws.g` and with the current factorization of the projection matrix: solve
```
[D⁻²  Jᵀ] [w]   [-g]
[J     0] [y] = [ 0]
```
so that `y` minimizes `‖D(g + Jᵀy)‖`. Return `false` when the solve fails.

K_P has the dual regularization `-Δ_c` in place of the zero block (`set_projection_diagonal!`),
which biases `y` by about `(JD²Jᵀ)⁻¹ Δ_c y`: on HS62 the bias was 3e-8, above the tolerance on
the dual infeasibility. One step of iterative refinement on the unregularized matrix
removes it: the residual of the unregularized system is `[0; -Δ_c y]`, and the correction
solves `K_P [w; Δy] = [0; -Δ_c y]`. The remaining bias is `O(Δ_c²)`.
"""
function least_squares_multipliers!(solver::TrustSolver{T}) where {T}
    p, w = solver.p, solver._w2
    fill!(full(p), zero(T))
    primal(p) .= .-solver.ws.g
    solve_projection!(solver, w, p) || return false
    copyto!(solver.y, dual(w))
    if solver.delta_c > zero(T)
        fill!(full(p), zero(T))
        dual(p) .= solver.kkt_proj.du_diag .* solver.y # -Δ_c y
        solve_projection!(solver, w, p) || return false
        solver.y .+= dual(w)
    end
    return true
end

"""
    update_multipliers!(solver::TrustSolver)

Estimate the multipliers at the current iterate: `y` by least squares on the gradient
`∇φ_μ` of the barrier function in the scaled norm (NITRO's estimate), then the bound
multipliers from `y` (`set_bound_duals!`). The projection matrix must be factorized at the
current iterate.
"""
function update_multipliers!(solver::TrustSolver)
    barrier_gradient!(solver)
    least_squares_multipliers!(solver)
    jtprod!(solver.jacl, solver.kkt_proj, solver.y)
    set_bound_duals!(solver)
    return
end

"""
    factorize_at_iterate!(solver::TrustSolver; scaling = true)

Factorize the projection matrix at the current iterate. On a wrong inertia, refactorize with
a more accurate linear solver while `improve!` can raise its pivot tolerance: in `Float32`,
MUMPS found K_P of HS60 singular with its default tolerance. Then multiply the dual
regularization `δ_c` by 100, up to 1, until the factorization succeeds: a wrong inertia that
remains comes from a Jacobian that is rank-deficient, or from a linear solver without
pivoting that eliminates the `-Δ_c` block first (LDLFactorizations on HS100 in `Float32`).
The larger `δ_c` stays for the rest of the solve.
"""
function factorize_at_iterate!(solver::TrustSolver{T}; scaling::Bool = true) where {T}
    set_projection_diagonal!(solver; scaling)
    factorize_projection!(solver) && return true
    while improve!(solver.kkt_proj.linear_solver)
        @debug(solver.logger, "Wrong inertia of the projection matrix: refactorizing with a higher pivot tolerance.")
        factorize_projection!(solver) && return true
    end
    while solver.delta_c < one(T)
        solver.delta_c = min(100 * max(solver.delta_c, eps(T)), one(T))
        @debug(solver.logger, @sprintf("Wrong inertia of the projection matrix: dual regularization %6.2e.", solver.delta_c))
        set_projection_diagonal!(solver; scaling)
        factorize_projection!(solver) && return true
    end
    @warn(solver.logger, "The projection matrix has the wrong inertia with the largest dual regularization.")
    return false
end

function initialize!(solver::TrustSolver{T}) where {T}
    opt = solver.opt

    @trace(solver.logger, "Initializing variables.")
    initialize!(
        solver.cb,
        solver.x,
        solver.xl,
        solver.xu,
        solver.y,
        solver.rhs,
        solver.ind_ineq;
        tol = opt.bound_relax_factor,
        bound_push = opt.bound_push,
        bound_fac = opt.bound_fac,
    )
    fill!(solver.jacl, zero(T))
    fill!(full(solver.zl), zero(T))
    fill!(full(solver.zu), zero(T))
    fill!(solver.zl_r, one(T))
    fill!(solver.zu_r, one(T))

    if opt.nlp_scaling
        set_scaling!(
            solver.cb,
            solver.x,
            solver.xl,
            solver.xu,
            solver.y,
            solver.rhs,
            solver.ind_ineq,
            opt.nlp_scaling_max_gradient,
        )
    end

    initialize!(solver.kkt)
    initialize!(solver.kkt_proj)

    # The Jacobian is evaluated in kkt_proj; kkt holds the Hessian of the Lagrangian only.
    eval_jac_wrapper!(solver, solver.kkt_proj, solver.x)
    eval_grad_f_wrapper!(solver, solver.f, solver.x)
    solver.obj_val = eval_f_wrapper(solver, solver.x)
    eval_cons_wrapper!(solver, solver.c, solver.x)

    solver.mu = opt.mu_init
    solver.tau = max(opt.tau_min, one(T) - opt.mu_init)
    solver.delta = opt.delta

    solver.nu = one(T)
    solver.delta_c = opt.default_dual_regularization
    solver.norm_d = zero(T)
    solver.cg_iter = 0
    solver.cg_total = 0
    solver.n_trial = 0
    solver.step_type = ' '
    solver.direct_wait = 0
    solver.alpha = zero(T)
    solver.alpha_z = zero(T)
    solver.del_w = zero(T)
    solver.del_w_last = zero(T)
    solver.direct_cnt = 0
    solver.fallback_cnt = 0
    solver.feasibility = false
    solver.theta_min = T(1.0e-4) * max(one(T), norm(solver.c))
    solver.theta_ref = T(Inf)
    solver.stall_cnt = 0

    # Least-squares multipliers with D = I, as Ipopt's starting point. They are discarded
    # when the solve fails or when they exceed constr_mult_init_max.
    @trace(solver.logger, "Initializing constraint duals.")
    factorize_at_iterate!(solver; scaling = false) || return ERROR_IN_STEP_COMPUTATION
    solver.ws.g .= primal(solver.f) .- primal(solver.zl) .+ primal(solver.zu)
    if !least_squares_multipliers!(solver) || norm(solver.y, Inf) > opt.constr_mult_init_max
        fill!(solver.y, zero(T))
    end
    # A trust-region step at x₀ needs K_P with the scaling D at x₀, which is I when there is
    # no bound. With algorithm = :direct, it is factorized when a trust-region step needs it.
    solver.proj_ready = solver.nlb + solver.nub == 0
    if !solver.proj_ready && opt.algorithm === :cg
        factorize_at_iterate!(solver) || return ERROR_IN_STEP_COMPUTATION
        solver.proj_ready = true
    end
    return REGULAR
end

#=
    Termination
=#

"""
    check_convergence!(solver::TrustSolver)

Update the infeasibilities at the current iterate, log the iterate and test the
termination criteria. Return `REGULAR` to continue, or the final status.
"""
function check_convergence!(solver::TrustSolver{T}) where {T}
    opt = solver.opt
    cnt = solver.cnt

    jtprod!(solver.jacl, solver.kkt_proj, solver.y)
    sd = get_sd(solver.y, solver.zl_r, solver.zu_r, opt.s_max)
    sc = get_sc(solver.zl_r, solver.zu_r, opt.s_max)
    solver.inf_pr = get_inf_pr(solver.c)
    solver.inf_du = get_inf_du(full(solver.f), full(solver.zl), full(solver.zu), solver.jacl, sd)
    solver.inf_compl = get_inf_compl(solver, sc; mu = zero(T))
    solver.inf_compl_mu = get_inf_compl(solver, sc; mu = solver.mu)

    print_iter(solver)

    @trace(solver.logger, "Evaluating termination criteria.")
    inf_total = get_inf_total(solver)
    inf_total <= opt.tol && return SOLVE_SUCCEEDED
    if inf_total <= opt.acceptable_tol
        cnt.acceptable_cnt >= opt.acceptable_iter && return SOLVED_TO_ACCEPTABLE_LEVEL
        cnt.acceptable_cnt += 1
    else
        cnt.acceptable_cnt = 0
    end
    norm(variable(solver.x), Inf) > opt.diverging_iterates_tol && return DIVERGING_ITERATES
    # In Float32, f = -x² overflows at x ≈ 1.8e19, before ‖x‖∞ reaches 1e20: the objective
    # shows the divergence first (Knitro's objrange).
    if solver.inf_pr <= opt.tol && solver.obj_val < -opt.obj_range * solver.cb.obj_scale[]
        return DIVERGING_ITERATES
    end
    cnt.k >= opt.max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
    _now() - cnt.start_time >= opt.max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED
    return REGULAR
end

function print_iter(solver::TrustSolver; options...)
    logger = solver.logger
    k = solver.cnt.k
    mod(k, 10) == 0 && @info(
        logger,
        "iter    objective    inf_pr   inf_du inf_compl lg(mu) radius   ||d||   cg tr s",
    )
    # iterations of the feasibility phase are marked with an r, as the restoration phase of
    # Ipopt. The last column is the type of the step: d (primal-dual), c (trust region), or
    # f (trust region after a rejected primal-dual step).
    @info(
        logger,
        @sprintf(
            "%4i%s% 10.7e %6.2e %6.2e %7.2e %5.1f %6.2e %6.2e %4i %2i %c",
            k,
            solver.feasibility ? "r" : " ",
            unpack_obj(solver.cb, solver.obj_val),
            get_inf_pr_orig(solver),
            solver.inf_du,
            solver.inf_compl,
            log10(solver.mu),
            solver.delta,
            solver.norm_d,
            solver.cg_iter,
            solver.n_trial,
            solver.step_type,
        )
    )
    return
end

#=
    Trust-region iteration
=#

"""
    prepare_step!(solver::TrustSolver)

Evaluate `Jᵀy`, the gradient `∇φ_μ` of the barrier function (in `solver.ws.g`) and the
Hessian of the Lagrangian at the current iterate, the latter in the primal-dual matrix, and
compute the points of the normal step. None of them depends on the trust-region radius, so
the trials of one iteration share them.
"""
function prepare_step!(solver::TrustSolver)
    jtprod!(solver.jacl, solver.kkt_proj, solver.y)
    barrier_gradient!(solver)
    eval_lag_hess_wrapper!(solver, solver.kkt, solver.x, solver.y)
    # pr_diag = Σ = Zl/(u - xl) + Zu/(xu - u) (plus the primal regularization), so that
    # mul_hess_blk! gives (W + Σ) t
    _set_aug_diagonal!(solver.kkt, solver)
    normal_points!(solver)
    return
end

"""
    compute_step!(solver::TrustSolver, g) -> Bool

Compute the step `d = v + h` in the current trust region, in `primal(solver.d)`: `v` the
dogleg normal step and `h` the tangential step, for the gradient `g` of the barrier
function. Return `true` when `v` is the Newton point.
"""
function compute_step!(solver::TrustSolver, g::AbstractVector)
    newton = dogleg!(solver, solver.opt.xi * solver.delta, solver.tau / 2)
    cg_iter = tangential_step!(solver, g)
    solver.cg_iter += cg_iter
    solver.cg_total += cg_iter
    solver.norm_d = scaled_norm(solver, primal(solver.d))
    return newton
end

# The derivatives, the factorization of K_P and the multipliers at a new iterate.
function new_iterate!(solver::TrustSolver)
    eval_grad_f_wrapper!(solver, solver.f, solver.x)
    eval_jac_wrapper!(solver, solver.kkt_proj, solver.x)
    solver.proj_ready = false
    return ensure_projection!(solver)
end

"""
    ensure_projection!(solver::TrustSolver)

Factorize the projection matrix at the current iterate and estimate the multipliers by least
squares, unless this is done already. A trust-region step needs both. After a primal-dual step
(`direct.jl`), neither is done, and the multipliers are those of the step.
"""
function ensure_projection!(solver::TrustSolver)
    solver.proj_ready && return REGULAR
    factorize_at_iterate!(solver) || return ERROR_IN_STEP_COMPUTATION
    update_multipliers!(solver)
    solver.proj_ready = true
    return REGULAR
end

"""
    trust_step!(solver::TrustSolver)

One iteration of the Byrd–Omojokun method on the barrier subproblem (Byrd, Hribar & Nocedal,
1999): compute trial steps in a shrinking trust region until the ratio test accepts one,
then move to the new iterate. On entry, the projection matrix is factorized at the current
iterate and `y` holds the least-squares multipliers.

When the trial step falls below the resolution of the iterate, the iterate does not move.
If the infeasibility is not small, the merit function cannot decrease further at an
infeasible point, and the feasibility phase starts. Otherwise the barrier parameter
decreases at the next iteration (as after a tiny step in Ipopt), and at the smallest barrier
parameter the solve stops with `SEARCH_DIRECTION_BECOMES_TOO_SMALL`.
"""
function trust_step!(solver::TrustSolver{T}) where {T}
    opt = solver.opt
    cnt = solver.cnt

    @phase_region cnt :step_setup_time prepare_step!(solver)
    g = solver.ws.g
    norm_c = norm(solver.c)
    phi_mu = barrier_objective(solver, solver.obj_val, solver.x)
    solver.cg_iter = 0
    solver.n_trial = 0
    while true
        solver.n_trial += 1
        newton = @phase_region cnt :step_setup_time compute_step!(solver, g)
        # As in Ipopt, the step is tiny when it is below the resolution of the iterate.
        if norm(primal(solver.d), Inf) <= 10 * eps(T) * max(one(T), norm(full(solver.x), Inf))
            if solver.m > 0 && !small_infeasibility(solver, norm_c)
                enter_feasibility!(solver, norm_c)
                return REGULAR
            end
            solver.mu > max(opt.mu_min, opt.tol / 10) || return SEARCH_DIRECTION_BECOMES_TOO_SMALL
            cnt.tiny_step = true
            return REGULAR
        end
        accepted = @phase_region cnt :line_search_time ratio_test!(solver, g, phi_mu, norm_c, newton)
        accepted && break
    end

    @phase_region cnt :update_time begin
        copyto!(full(solver.x), full(solver.x_trial))
        solver.obj_val = solver.obj_val_trial
        copyto!(solver.c, solver.c_trial)
        adjust_boundary!(solver.x_lr, solver.xl_r, solver.x_ur, solver.xu_r, solver.mu)
        status = new_iterate!(solver)
    end
    return status
end

"""
    regular_step!(solver::TrustSolver)

One iteration on the barrier subproblem. With `algorithm = :direct`, try a primal-dual step
(`direct_step!`), unless one was rejected in the last `bar_directinterval` iterations, and
take a trust-region step when it is rejected. With `algorithm = :cg`, take a trust-region step.
"""
function regular_step!(solver::TrustSolver)
    step_type = 'c'
    if solver.opt.algorithm === :direct
        if solver.direct_wait == 0
            status = direct_step!(solver)
            status === nothing || return status
            step_type = 'f'
        else
            solver.direct_wait -= 1
        end
    end
    status = ensure_projection!(solver)
    status == REGULAR || return status
    status = trust_step!(solver)
    solver.step_type = step_type
    return status
end

function trust_region!(solver::TrustSolver)
    cnt = solver.cnt
    while true
        status = @phase_region cnt :convergence_time check_convergence!(solver)
        status == REGULAR || return status
        status = check_feasibility!(solver)
        status == REGULAR || return status
        if solver.feasibility
            status = feasibility_step!(solver)
            solver.step_type = 'c'
        else
            @phase_region cnt :barrier_time update_barrier!(solver)
            status = regular_step!(solver)
        end
        status == REGULAR || return status
        cnt.k += 1
    end
    return
end

#=
    Solve
=#

introduce_madtrust() = "MadTrust version v$(pkgversion(@__MODULE__))"

"""
    solve!(solver::TrustSolver[, stats::MadNLPExecutionStats]; options...)

Solve the nonlinear program held by `solver` and return the result in `stats`.
A solver solves its problem once: create a new `TrustSolver` to solve it again.
"""
solve!(solver::TrustSolver; kwargs...) = solve!(solver, MadNLPExecutionStats(solver); kwargs...)

function solve!(solver::TrustSolver, stats::MadNLPExecutionStats; kwargs...)
    if solver.status != INITIAL
        error("This TrustSolver has already solved its problem: create a new TrustSolver to solve it again.")
    end
    if !isempty(kwargs)
        set_options!(solver.opt, kwargs)
    end

    # If the problem has no free variable, do nothing
    if solver.n == 0
        update!(stats, solver)
        return stats
    end

    cnt = solver.cnt
    _reset_regions!(cnt)
    try
        @notice(solver.logger, "This is $(introduce_madtrust()), running with $(introduce(solver.kkt_proj.linear_solver))\n")
        print_init(solver)
        solver.status = @phase_region cnt :initialize_time initialize!(solver)
        if solver.status == REGULAR
            solver.status = trust_region!(solver)
        end
    catch e
        if e isa InvalidNumberException
            solver.status = if e.callback == :obj
                INVALID_NUMBER_OBJECTIVE
            elseif e.callback == :grad
                INVALID_NUMBER_GRADIENT
            elseif e.callback == :cons
                INVALID_NUMBER_CONSTRAINTS
            elseif e.callback == :jac
                INVALID_NUMBER_JACOBIAN
            elseif e.callback == :hess
                INVALID_NUMBER_HESSIAN_LAGRANGIAN
            else
                INVALID_NUMBER_DETECTED
            end
        elseif e isa NotEnoughDegreesOfFreedomException
            solver.status = NOT_ENOUGH_DEGREES_OF_FREEDOM
        elseif e isa LinearSolverException
            solver.status = ERROR_IN_STEP_COMPUTATION
            solver.opt.rethrow_error && rethrow(e)
        elseif e isa InterruptException
            solver.status = USER_REQUESTED_STOP
            solver.opt.rethrow_error && rethrow(e)
        else
            solver.status = INTERNAL_ERROR
            solver.opt.rethrow_error && rethrow(e)
        end
    finally
        timer_flush!(cnt.timer, cnt)
        cnt.total_time = _now() - cnt.start_time
        if !(solver.status < SOLVE_SUCCEEDED)
            print_summary(solver)
        end
        @notice(solver.logger, "EXIT: $(get_status_output(solver.status, solver.opt))")
        finalize(solver.logger)
        update!(stats, solver)
    end
    return stats
end

"""
    madtrust(nlp::AbstractNLPModel; options...)

Solve the nonlinear program `nlp` with the trust-region interior-point method.
See [`TrustOptions`](@ref) for the options.
"""
madtrust(nlp::AbstractNLPModel; kwargs...) = solve!(TrustSolver(nlp; kwargs...))
