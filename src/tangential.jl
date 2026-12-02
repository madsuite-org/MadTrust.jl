#=
    Tangential step: projected conjugate gradient (Gould, Hribar & Nocedal, 2001) with
    Steihaug's stopping rules, on the subproblem

        min  (g + H v)ᵀh + ½ hᵀH h   s.t.   J h = 0,   ‖D⁻¹h‖² ≤ Δ² - ‖D⁻¹v‖²,
             v + h ≥ -τ (u - xl),   v + h ≤ τ (xu - u)

    with g = ∇φ_μ and H = W + Σ. The step is d = v + h, and the radius of h follows from the
    orthogonality of v and h in the scaled metric (normal.jl). The projection matrix K_P
    preconditions the conjugate gradient with D⁻² on the null space of J, the metric of the
    trust region, so the norms ‖D⁻¹h‖ of the iterates increase monotonically (Steihaug, 1983).
    The fraction to the boundary is treated like the boundary of the trust region: the
    conjugate gradient stops where its next iterate would cross it (Byrd, Hribar & Nocedal,
    1999, §3.2).
=#

# τ ≥ 0 such that ‖D⁻¹(h + τ dir)‖² = radius2, with hh = ‖D⁻¹h‖², hd = ⟨h, dir⟩ and
# dd = ‖D⁻¹dir‖² in the scaled metric. hypot avoids the overflow of hd² + dd (radius2 - hh),
# which reached 7.6e40 in Float32 on an unbounded problem.
function boundary_step(hh::T, hd::T, dd::T, radius2::T) where {T}
    gap = max(radius2 - hh, zero(T))
    return (-hd + hypot(hd, sqrt(dd) * sqrt(gap))) / dd
end

"""
    tangential_step!(solver::TrustSolver, g) -> number of CG iterations

Compute the tangential step `h` for the normal step `v` in `solver.ws`, with `g` the
gradient of the barrier function and `solver.jacl = Jᵀy`, and the step `d = v + h` in
`primal(solver.d)`. On return, `ws.Hv` holds `H v` and `ws.Hh` holds `H h`, so that
`H d = H v + H h`.

The conjugate gradient stops on negative curvature or on the boundary of the trust region
(both with a step to the boundary), on the fraction to the boundary of the bounds, when the
projected residual satisfies `‖r‖ ≤ min(cg_tol, √‖r₀‖) ‖r₀‖`, or after `cg_maxit`
iterations. Each iteration costs one product with H and one solve with K_P.

It also stops when the projected residual is below the accuracy of the projection,
`√(rᵀz) ≤ √eps ‖D r‖` (Gould, Hribar & Nocedal, 2001, §6): the projection is orthogonal in
the scaled metric, so `√(rᵀz) ≤ ‖D r‖`, and below that level `z` is rounding error. On
eigmina (101 equality constraints in 101 variables, so that the null space of `J` is {0}), the
projections returned `‖z‖ ≈ 1e-11` with `‖J z‖ ≈ 5 ‖z‖`, and the conjugate gradient followed
this noise to the boundary of the trust region: the steps left the linearized constraints
(`‖J h‖ = 0.27` for `‖D⁻¹h‖ = 0.01`) and were rejected.
"""
function tangential_step!(solver::TrustSolver{T}, g::AbstractVector{T}) where {T}
    opt = solver.opt
    ws = solver.ws
    kkt = solver.kkt
    h, r, z, dir = ws.h, ws.r, ws.z, ws.dir
    Hdir, Hh, scaled = ws.Hdir, ws.Hh, ws.scaled
    Dinv2 = solver.kkt_proj.pr_diag
    d = primal(solver.d)
    tau = solver.tau

    copyto!(d, ws.v)
    fill!(h, zero(T))
    fill!(Hh, zero(T))
    radius2 = max(solver.delta^2 - scaled_dot(solver, ws.v, ws.v), zero(T))
    hh = zero(T) # ‖D⁻¹h‖²

    # Gradient of the model at v, plus Jᵀy. On the null space of J the term Jᵀy changes
    # nothing, but with the least-squares multipliers y it removes most of the range component
    # of r. The multipliers λ of the projections are then of the size of the dual
    # infeasibility, and so is the error J z = δ_c λ that the dual regularization introduces.
    mul_hess_blk!(ws.Hv, kkt, ws.v)
    r .= g .+ solver.jacl .+ ws.Hv
    noise = eps(T) * dual_scaled_norm2(solver, r)
    project!(solver, z, r) || return 0
    rz = dot(r, z)
    rz > noise || return 0
    norm_r0 = sqrt(rz)
    tol = min(opt.cg_tol, sqrt(norm_r0)) * norm_r0
    dir .= .-z

    maxit = opt.cg_maxit > 0 ? opt.cg_maxit : solver.n
    for iter in 1:maxit
        mul_hess_blk!(Hdir, kkt, dir)
        kappa = dot(dir, Hdir)
        scaled .= Dinv2 .* dir
        hd = dot(scaled, h)
        dd = dot(scaled, dir)
        alpha = rz / kappa
        if kappa <= zero(T) || hh + 2 * alpha * hd + alpha^2 * dd >= radius2
            # negative curvature or trust-region boundary: stop on the boundary, or before
            # it on the fraction to the boundary of the bounds
            t = boundary_step(hh, hd, dd, radius2)
            t = max_step_to_bounds(solver, d, dir, tau, t)
            h .+= t .* dir
            d .+= t .* dir
            Hh .+= t .* Hdir
            return iter
        end
        t = max_step_to_bounds(solver, d, dir, tau, alpha)
        if t < alpha
            # the next iterate crosses the fraction to the boundary: stop on it
            h .+= t .* dir
            d .+= t .* dir
            Hh .+= t .* Hdir
            return iter
        end
        h .+= alpha .* dir
        d .+= alpha .* dir
        Hh .+= alpha .* Hdir
        hh += 2 * alpha * hd + alpha^2 * dd
        r .+= alpha .* Hdir
        noise = eps(T) * dual_scaled_norm2(solver, r)
        project!(solver, z, r) || return iter
        rz_next = dot(r, z)
        (rz_next <= noise || sqrt(max(rz_next, zero(T))) <= tol) && return iter
        beta = rz_next / rz
        rz = rz_next
        dir .= .-z .+ beta .* dir
    end
    return maxit
end
