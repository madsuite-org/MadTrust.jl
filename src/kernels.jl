#=
    Functions of MadNLP's interior-point method that MadCore leaves to the solvers built on
    it (they are in MadNLPCore). MadTrust keeps its own copies, so that MadCore stays its only
    dependency.
=#

"""
    get_tolerance(T, kkt_system)

Default tolerance `tol`: `10^round(log10(eps(T))/2)`, i.e. `1e-8` in `Float64` and `1e-4` in
`Float32`, as in MadNLP.
"""
get_tolerance(::Type{T}, ::Type) where {T} = 10^round(log10(eps(T)) / 2)

"""
    set_aug_diagonal!(kkt, solver::TrustSolver)

Set the diagonal of the primal-dual matrix `kkt` from the current iterate: the bound terms
(Xˡ - X), (X - Xᵘ), Zl, Zu, and the regularizations `default_primal_regularization` and
`default_dual_regularization` of the options.
"""
function set_aug_diagonal!(kkt::AbstractKKTSystem{T}, solver::TrustSolver{T}) where {T}
    fill!(kkt.reg, solver.opt.default_primal_regularization)
    fill!(kkt.du_diag, -solver.opt.default_dual_regularization)
    kkt.l_diag .= solver.xl_r .- solver.x_lr # (Xˡ - X)
    kkt.u_diag .= solver.x_ur .- solver.xu_r # (X - Xᵘ)
    copyto!(kkt.l_lower, solver.zl_r)
    copyto!(kkt.u_lower, solver.zu_r)
    set_aug_diagonal!(kkt)
    return
end

# Distance of g to the interval [l, u].
bound_violation(g, l, u) = max(l - g, g - u, zero(g))

"""
    get_inf_pr_orig(solver)

Primal infeasibility of the original constraints, as Ipopt and MadNLP report it: for an
inequality, the violation of its bounds by `c(x)` and not by the slack, or `|y| |c|` when
larger.
"""
function get_inf_pr_orig(solver::TrustSolver)
    buf = dual(solver._w4)
    ind_ineq = solver.ind_ineq
    copyto!(buf, solver.c)
    c = view(solver.c, ind_ineq)
    y = view(solver.y, ind_ineq)
    s = slack(solver.x)
    view(buf, ind_ineq) .= max.(
        bound_violation.(c .+ s, slack(solver.xl), slack(solver.xu)),
        abs.(y) .* abs.(c),
    )
    return norm(buf, Inf)
end

get_inf_total(solver::TrustSolver) = max(get_inf_pr_orig(solver), solver.inf_du, solver.inf_compl)

# MadCore's solve_refine_wrapper! reaches the iterative refinement of the primal-dual matrix
# through get_iterator, which each solver defines (it is not one of MadCore.SOLVER_FIELDS).
MadCore.get_iterator(solver::TrustSolver) = solver.iterator
