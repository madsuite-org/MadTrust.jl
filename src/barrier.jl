#=
    Barrier subproblem (Byrd, Hribar & Nocedal, 1999)

        min  φ_μ(u) = f(u) - μ Σ log(u - xl) - μ Σ log(xu - u)   s.t.   c(u) = 0

    with the sums over the bounded components (ind_lb, ind_ub) of u = [x; s]. The slacks and
    the bounded variables are treated alike.

    The reductions below are loops over the bounded components, like MadCore's
    get_alpha_max and MadNLPCore's get_varphi: they run on the CPU, and a GPU backend
    overloads them (M5).
=#

"""
    barrier_gradient!(solver::TrustSolver)

Write the gradient `∇φ_μ = f - μ/(u - xl) + μ/(xu - u)` of the barrier function into
`solver.ws.g` and return it.
"""
function barrier_gradient!(solver::TrustSolver)
    g = solver.ws.g
    mu = solver.mu
    copyto!(g, primal(solver.f))
    view(g, solver.ind_lb) .-= mu ./ (solver.x_lr .- solver.xl_r)
    view(g, solver.ind_ub) .+= mu ./ (solver.xu_r .- solver.x_ur)
    return g
end

"""
    barrier_objective(solver::TrustSolver, obj, x::PrimalVector)

The barrier function `φ_μ(x) = obj - μ Σ log(x - xl) - μ Σ log(xu - x)`, for the value `obj`
of the objective at `x`. It is `Inf` when `x` is not strictly inside its bounds, which
happens to a trial point when `τ` is close to 1 and rounding puts it on a bound.
"""
function barrier_objective(solver::TrustSolver{T}, obj::T, x::PrimalVector{T}) where {T}
    u, xl, xu = full(x), full(solver.xl), full(solver.xu)
    mu = solver.mu
    phi = obj
    for i in solver.ind_lb
        gap = u[i] - xl[i]
        gap > zero(T) || return T(Inf)
        phi -= mu * log(gap)
    end
    for i in solver.ind_ub
        gap = xu[i] - u[i]
        gap > zero(T) || return T(Inf)
        phi -= mu * log(gap)
    end
    return phi
end

"""
    max_step_to_bounds(solver::TrustSolver, d, dir, tau, tmax) -> t

The largest `t ∈ [0, tmax]` such that the step `d + t dir` from the current iterate `u`
satisfies the fraction to the boundary `tau`:
```
d + t dir ≥ -tau (u - xl)   on the lower bounds,
d + t dir ≤  tau (xu - u)   on the upper bounds.
```
`d = nothing` stands for `d = 0`. The step `d` must satisfy the rule.
"""
function max_step_to_bounds(solver::TrustSolver{T}, d, dir::AbstractVector{T}, tau::T, tmax::T) where {T}
    u, xl, xu = full(solver.x), full(solver.xl), full(solver.xu)
    t = tmax
    for i in solver.ind_lb
        di = d === nothing ? zero(T) : d[i]
        gap = min(-tau * (u[i] - xl[i]) - di, zero(T))
        t = dir[i] * t < gap ? gap / dir[i] : t
    end
    for i in solver.ind_ub
        di = d === nothing ? zero(T) : d[i]
        gap = max(tau * (xu[i] - u[i]) - di, zero(T))
        t = dir[i] * t > gap ? gap / dir[i] : t
    end
    return t
end

# Bound multipliers of one component, for ρ = (f + Jᵀy)ᵢ and the gaps gl = u - xl and
# gu = xu - u (Inf without a bound): zl - zu = ρ, the dual feasibility, and the bound
# farther away keeps its primal value μ/g.
@inline function _dual_lower(rho, u, xl, xu, mu)
    isfinite(xl) || return zero(rho)
    gl, gu = u - xl, xu - u
    return gl <= gu ? rho + mu / gu : mu / gl
end
@inline function _dual_upper(rho, u, xl, xu, mu)
    isfinite(xu) || return zero(rho)
    gl, gu = u - xl, xu - u
    return gl <= gu ? mu / gu : mu / gl - rho
end

"""
    set_bound_duals!(solver::TrustSolver)

Estimate the bound multipliers from the multipliers `y` of the constraints, with
`solver.jacl = Jᵀy`. On a component with one bound, the multiplier satisfies the dual
feasibility `f - zl + zu + Jᵀy = 0`: `zl = f + Jᵀy` or `zu = -(f + Jᵀy)`. On a component with
two bounds, the closer bound takes the multiplier that satisfies the dual feasibility, and
the farther one its primal value `μ / (xu - u)` (or `μ / (u - xl)`). The multipliers are then
kept within a factor `κ_Σ` of their primal values `μ / (u - xl)` (`reset_bound_dual!`), which
also makes them positive.

This generalizes NITRO, where the multipliers of the slack bounds are those of the
inequality constraints (Byrd, Hribar & Nocedal, 1999, §3.5). With `y` the least-squares
multipliers of `∇φ_μ` in the scaled norm, `(u - xl) zl - μ = (u - xl) (∇φ_μ + Jᵀy)` on a
component with one lower bound: the complementarity is the scaled residual that `y`
minimizes. The primal-dual update of Ipopt, which drives `zl` toward `μ / (u - xl)` instead,
left a dual infeasibility of 1e-4 on HS15, where the active bounds are at 1e-11 of the
iterate and the iterate cannot resolve the change of `μ / (u - xl)` that would remove it.
"""
function set_bound_duals!(solver::TrustSolver)
    u, xl, xu = full(solver.x), full(solver.xl), full(solver.xu)
    f, jacl, mu = primal(solver.f), solver.jacl, solver.mu
    full(solver.zl) .= _dual_lower.(f .+ jacl, u, xl, xu, mu)
    full(solver.zu) .= _dual_upper.(f .+ jacl, u, xl, xu, mu)
    reset_bound_dual!(solver.zl_r, solver.x_lr, solver.xl_r, mu, solver.opt.kappa_sigma)
    reset_bound_dual!(solver.zu_r, solver.xu_r, solver.x_ur, mu, solver.opt.kappa_sigma)
    return
end

"""
    update_barrier!(solver::TrustSolver)

Monotone update of the barrier parameter (Knitro's `bar_murule = monotone`, Ipopt's
`mu_strategy = monotone`): decrease `μ` while the barrier subproblem is solved to the
tolerance `barrier_tol_factor * μ`, or once after a tiny step. Update the fraction to the
boundary with `μ`. When `μ` decreases, the multipliers are estimated again for the new
barrier function, and the trust-region radius is raised to the initial radius `delta`, so
that the next subproblem does not start from the radius at which the trial steps of the
previous one stalled.
"""
function update_barrier!(solver::TrustSolver{T}) where {T}
    opt = solver.opt
    sc = get_sc(solver.zl_r, solver.zu_r, opt.s_max)
    tiny = solver.cnt.tiny_step
    solver.cnt.tiny_step = false
    decreased = false
    while solver.mu > max(opt.mu_min, opt.tol / 10) &&
            (tiny || max(solver.inf_pr, solver.inf_du, solver.inf_compl_mu) <= opt.barrier_tol_factor * solver.mu)
        tiny = false
        mu = get_mu(
            solver.mu,
            opt.mu_min,
            opt.mu_linear_decrease_factor,
            opt.mu_superlinear_decrease_power,
            opt.tol,
            opt.barrier_tol_factor,
        )
        mu == solver.mu && break
        solver.mu = mu
        solver.tau = get_tau(mu, opt.tau_min)
        solver.inf_compl_mu = get_inf_compl(solver, sc; mu = mu)
        decreased = true
    end
    # Without bounds, μ changes neither the problem nor the multipliers.
    if decreased && solver.nlb + solver.nub > 0
        solver.delta = max(solver.delta, opt.delta)
        # The least-squares multipliers estimate ∇φ_μ, which changes with μ. After a
        # primal-dual step, the multipliers are those of the step, as in Ipopt, and K_P is not
        # factorized.
        solver.proj_ready && update_multipliers!(solver)
    end
    return
end
