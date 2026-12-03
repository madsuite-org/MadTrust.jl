const SUPPORTED_KKT_SYSTEMS = (SparseKKTSystem,)

"""
    TrustWorkspace{VT}

Buffers of the Byrd–Omojokun step. They all have the size `n` of the primal vector
`[x; s]`, except `c_lin` and `Jv_cauchy`, which have the size `m` of the constraints.
"""
struct TrustWorkspace{VT}
    g::VT # gradient of the barrier function φ_μ
    v::VT # normal step
    v_newton::VT # Newton point of the normal subproblem
    v_cauchy::VT # Cauchy point of the normal subproblem
    h::VT # tangential step, in the null space of J
    r::VT # residual of the conjugate gradient
    z::VT # projected residual
    dir::VT # direction of the conjugate gradient
    Hv::VT # (W + Σ) v, then (W + Σ) d
    Hh::VT # (W + Σ) h
    Hdir::VT # (W + Σ) dir
    Jtl::VT # Jᵀ λ, for the residual update of the projections
    scaled::VT # D⁻² u, for the inner products in the scaled norm
    c_lin::VT # c + J d
    Jv_cauchy::VT # J v_C
end

function TrustWorkspace(::Type{VT}, n::Int, m::Int) where {T, VT <: AbstractVector{T}}
    primal_buffer() = fill!(VT(undef, n), zero(T))
    dual_buffer() = fill!(VT(undef, m), zero(T))
    return TrustWorkspace(
        primal_buffer(), primal_buffer(), primal_buffer(), primal_buffer(),
        primal_buffer(), primal_buffer(), primal_buffer(), primal_buffer(),
        primal_buffer(), primal_buffer(), primal_buffer(), primal_buffer(),
        primal_buffer(), dual_buffer(), dual_buffer(),
    )
end

"""
    TrustSolver(nlp::AbstractNLPModel; options...)

Interior-point method with Byrd–Omojokun trust-region steps for the nonlinear program
`nlp`. The constructor allocates all the memory used by the algorithm.

The solver holds two KKT systems built on the same callback:
- `kkt_proj`, the projection matrix `K_P = [D⁻² Jᵀ; J -Δ_c]`. Its Hessian block is never
  evaluated and stays zero. It gives the least-squares multipliers, the normal step and the
  projections of the conjugate gradient. The Jacobian is evaluated into it.
- `kkt`, the primal-dual matrix `K_PD = [W+Σ+δ_w I Jᵀ; J -Δ_c]`. It holds the Hessian of
  the Lagrangian, for the Hessian-vector products of the conjugate gradient, and with
  `algorithm = :direct` it is factorized for the primal-dual steps (`direct.jl`), with a copy
  of the Jacobian of `kkt_proj` and the dual regularization `Δ_c` of `kkt_proj`.

The fields shared with `MadNLPSolver` have the same names, so the helpers of MadCore
(callbacks, statistics, logging) apply to `TrustSolver` as they are.
"""
mutable struct TrustSolver{
        T,
        VT <: AbstractVector{T},
        VI <: AbstractVector{Int},
        KKTSystem <: AbstractKKTSystem{T},
        KKTProj <: AbstractKKTSystem{T},
        Model <: AbstractNLPModel{T, VT},
        CB <: AbstractCallback{T},
        Iterator <: AbstractIterator{T},
        IteratorProj <: AbstractIterator{T},
        KKTVec <: AbstractKKTVector{T, VT},
    } <: AbstractMadNLPSolver{T}
    nlp::Model
    cb::CB
    kkt::KKTSystem # primal-dual matrix K_PD
    kkt_proj::KKTProj # projection matrix K_P
    iterator::Iterator # iterative refinement on kkt
    iterator_proj::IteratorProj # iterative refinement on kkt_proj

    opt::TrustOptions{T}
    cnt::MadNLPCounters
    logger::MadNLPLogger

    n::Int # number of variables, slacks included
    m::Int # number of constraints
    nlb::Int # number of lower bounds
    nub::Int # number of upper bounds

    x::PrimalVector{T, VT, VI}
    y::VT
    zl::PrimalVector{T, VT, VI}
    zu::PrimalVector{T, VT, VI}
    xl::PrimalVector{T, VT, VI}
    xu::PrimalVector{T, VT, VI}

    obj_val::T
    f::PrimalVector{T, VT, VI} # gradient of the objective
    c::VT # residual of the constraints c(x) - s - rhs
    jacl::VT # Jᵀ y

    d::KKTVec # step, in primal(d)
    p::KKTVec # right-hand side of the linear solves
    _w1::KKTVec # workspace of the iterative refinement
    _w2::KKTVec # solution of the projections
    _w4::KKTVec # scratch space of MadCore's get_inf_pr_orig

    x_trial::PrimalVector{T, VT, VI}
    c_trial::VT
    obj_val_trial::T

    ws::TrustWorkspace{VT}

    rhs::VT
    ind_ineq::VI
    ind_fixed::VI
    ind_lb::VI
    ind_ub::VI
    ind_llb::VI
    ind_uub::VI

    x_lr::SubVector{T, VT, VI}
    x_ur::SubVector{T, VT, VI}
    xl_r::SubVector{T, VT, VI}
    xu_r::SubVector{T, VT, VI}
    zl_r::SubVector{T, VT, VI}
    zu_r::SubVector{T, VT, VI}

    inf_pr::T
    inf_du::T
    inf_compl::T
    inf_compl_mu::T # complementarity of the barrier subproblem

    mu::T # barrier parameter
    tau::T # fraction to the boundary
    delta::T # trust-region radius, in the norm ‖D⁻¹ d‖
    nu::T # penalty parameter of the merit function φ_ν = φ_μ + ν ‖c‖₂
    delta_c::T # dual regularization δ_c of the projection matrix
    norm_d::T # ‖D⁻¹ d‖ of the last trial step
    cg_iter::Int # CG iterations of the last step, over all its trials
    cg_total::Int # CG iterations of the solve
    n_trial::Int # trial steps of the last step, or trial points of its line search
    step_type::Char # the last step: 'd' primal-dual, 'c' trust region, 'f' trust region after a failed primal-dual step

    # Primal-dual steps (direct.jl)
    proj_ready::Bool # kkt_proj is factorized at the current iterate, and y holds its least-squares multipliers
    direct_wait::Int # trust-region iterations left before the next primal-dual step
    alpha::T # primal step length of the last primal-dual step
    alpha_z::T # step length of the bound multipliers
    del_w::T # Hessian perturbation δ_w of the primal-dual matrix
    del_w_last::T # last nonzero δ_w
    direct_cnt::Int # primal-dual steps of the solve
    fallback_cnt::Int # failed primal-dual steps of the solve

    # Feasibility phase (feasibility.jl)
    feasibility::Bool # in the feasibility phase
    theta_min::T # ‖c‖ below which the infeasibility is small
    theta_ref::T # ‖c‖ at the start of the stall count, or of the feasibility phase
    stall_cnt::Int # iterations since ‖c‖ last decreased by feasibility_stall_factor

    status::Status
end

function TrustSolver(nlp::AbstractNLPModel{T, VT}; kwargs...) where {T, VT}
    options = load_trust_options(nlp; kwargs...)
    opt = options.trust
    logger = options.logger

    if !any(K -> opt.kkt_system <: K, SUPPORTED_KKT_SYSTEMS)
        error(
            "MadTrust does not support the KKT system $(opt.kkt_system). " *
                "Use one of $(join(SUPPORTED_KKT_SYSTEMS, ", "))."
        )
    end
    @assert is_supported(opt.linear_solver, T)

    cnt = MadNLPCounters(start_time = _now(), timer = create_timer(VT))
    cb = create_callback(
        SparseCallback,
        nlp;
        fixed_variable_treatment = opt.fixed_variable_treatment,
        equality_treatment = opt.equality_treatment,
    )

    ind_lb = cb.ind_lb
    ind_ub = cb.ind_ub
    ns = length(cb.ind_ineq)
    nx = n_variables(cb)
    n = nx + ns
    m = n_constraints(cb)
    nlb = length(ind_lb)
    nub = length(ind_ub)

    @trace(logger, "Initializing KKT systems.")
    kkt = create_kkt_system(
        opt.kkt_system,
        cb,
        opt.linear_solver;
        opt_linear_solver = options.linear_solver,
    )
    # The Hessian of K_P is never evaluated: it stays zero after initialize!(kkt_proj).
    kkt_proj = create_kkt_system(
        opt.kkt_system,
        cb,
        opt.linear_solver;
        opt_linear_solver = options.linear_solver,
    )
    hasproperty(kkt, :linear_solver) && attach_counters!(kkt.linear_solver, cnt)
    hasproperty(kkt_proj, :linear_solver) && attach_counters!(kkt_proj.linear_solver, cnt)
    iterator = opt.iterator(kkt; cnt = cnt, logger = logger, opt = options.iterative_refinement)
    iterator_proj = opt.iterator(kkt_proj; cnt = cnt, logger = logger, opt = options.iterative_refinement)

    x = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    xl = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    xu = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    zl = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    zu = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    f = PrimalVector(VT, nx, ns, ind_lb, ind_ub)
    x_trial = PrimalVector(VT, nx, ns, ind_lb, ind_ub)

    d = UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)
    p = UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)
    _w1 = UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)
    _w2 = UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)
    _w4 = UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)

    y = fill!(VT(undef, m), zero(T))
    c = fill!(VT(undef, m), zero(T))
    c_trial = fill!(VT(undef, m), zero(T))
    rhs = fill!(VT(undef, m), zero(T))
    jacl = fill!(VT(undef, n), zero(T))
    ws = TrustWorkspace(VT, n, m)

    x_lr = view(full(x), ind_lb)
    x_ur = view(full(x), ind_ub)
    xl_r = view(full(xl), ind_lb)
    xu_r = view(full(xu), ind_ub)
    zl_r = view(full(zl), ind_lb)
    zu_r = view(full(zu), ind_ub)

    cnt.init_time = _now() - cnt.start_time

    return TrustSolver(
        nlp, cb, kkt, kkt_proj, iterator, iterator_proj,
        opt, cnt, logger,
        n, m, nlb, nub,
        x, y, zl, zu, xl, xu,
        zero(T), f, c, jacl,
        d, p, _w1, _w2, _w4,
        x_trial, c_trial, zero(T),
        ws,
        rhs,
        cb.ind_ineq, cb.ind_fixed, ind_lb, ind_ub, cb.ind_llb, cb.ind_uub,
        x_lr, x_ur, xl_r, xu_r, zl_r, zu_r,
        zero(T), zero(T), zero(T), zero(T),
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), 0, 0, 0, ' ',
        false, 0, zero(T), zero(T), zero(T), zero(T), 0, 0,
        false, zero(T), T(Inf), 0,
        INITIAL,
    )
end
