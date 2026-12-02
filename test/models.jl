using NLPModels

#=
    HS71 (Hock & Schittkowski, 1981):
    min  x₁x₄(x₁ + x₂ + x₃) + x₃
    s.t. x₁x₂x₃x₄ ≥ 25,  x₁² + x₂² + x₃² + x₄² = 40,  1 ≤ x ≤ 5
=#
struct HS71{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
end

function HS71(::Type{T} = Float64) where {T}
    meta = NLPModels.NLPModelMeta(
        4;
        ncon = 2,
        nnzj = 8,
        nnzh = 10,
        x0 = T[1, 5, 5, 1],
        y0 = zeros(T, 2),
        lvar = fill(T(1), 4),
        uvar = fill(T(5), 4),
        lcon = T[25, 40],
        ucon = T[Inf, 40],
    )
    return HS71{T}(meta, NLPModels.Counters())
end

NLPModels.obj(::HS71, x::AbstractVector) = x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3]

function NLPModels.grad!(::HS71, x::AbstractVector, g::AbstractVector)
    g[1] = x[4] * (2 * x[1] + x[2] + x[3])
    g[2] = x[1] * x[4]
    g[3] = x[1] * x[4] + 1
    g[4] = x[1] * (x[1] + x[2] + x[3])
    return g
end

function NLPModels.cons!(::HS71, x::AbstractVector, c::AbstractVector)
    c[1] = x[1] * x[2] * x[3] * x[4]
    c[2] = x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2
    return c
end

function NLPModels.jac_structure!(::HS71, I::AbstractVector, J::AbstractVector)
    I .= [1, 1, 1, 1, 2, 2, 2, 2]
    J .= [1, 2, 3, 4, 1, 2, 3, 4]
    return I, J
end

function NLPModels.jac_coord!(::HS71, x::AbstractVector, J::AbstractVector)
    J[1] = x[2] * x[3] * x[4]
    J[2] = x[1] * x[3] * x[4]
    J[3] = x[1] * x[2] * x[4]
    J[4] = x[1] * x[2] * x[3]
    J[5:8] .= 2 .* x
    return J
end

# Lower triangle of the Hessian of the Lagrangian, column by column.
function NLPModels.hess_structure!(::HS71, I::AbstractVector, J::AbstractVector)
    I .= [1, 2, 3, 4, 2, 3, 4, 3, 4, 4]
    J .= [1, 1, 1, 1, 2, 2, 2, 3, 3, 4]
    return I, J
end

function NLPModels.hess_coord!(
        ::HS71, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = one(eltype(x)),
    )
    σ = obj_weight
    H[1] = σ * 2 * x[4] + 2 * y[2]
    H[2] = σ * x[4] + y[1] * x[3] * x[4]
    H[3] = σ * x[4] + y[1] * x[2] * x[4]
    H[4] = σ * (2 * x[1] + x[2] + x[3]) + y[1] * x[2] * x[3]
    H[5] = 2 * y[2]
    H[6] = y[1] * x[1] * x[4]
    H[7] = σ * x[1] + y[1] * x[1] * x[3]
    H[8] = 2 * y[2]
    H[9] = σ * x[1] + y[1] * x[1] * x[2]
    H[10] = 2 * y[2]
    return H
end

#=
    Equality-constrained quadratic program, started at its solution:
    min  x₁² + x₂²   s.t.   x₁ + x₂ = 2
    with x = (1, 1) and the multiplier y = -2 (L = f + yᵀc).
=#
struct QuadEq{T} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
end

function QuadEq(::Type{T} = Float64) where {T}
    meta = NLPModels.NLPModelMeta(
        2;
        ncon = 1,
        nnzj = 2,
        nnzh = 2,
        x0 = T[1, 1],
        y0 = zeros(T, 1),
        lcon = T[2],
        ucon = T[2],
    )
    return QuadEq{T}(meta, NLPModels.Counters())
end

NLPModels.obj(::QuadEq, x::AbstractVector) = x[1]^2 + x[2]^2

function NLPModels.grad!(::QuadEq, x::AbstractVector, g::AbstractVector)
    g .= 2 .* x
    return g
end

function NLPModels.cons!(::QuadEq, x::AbstractVector, c::AbstractVector)
    c[1] = x[1] + x[2]
    return c
end

function NLPModels.jac_structure!(::QuadEq, I::AbstractVector, J::AbstractVector)
    I .= [1, 1]
    J .= [1, 2]
    return I, J
end

function NLPModels.jac_coord!(::QuadEq, x::AbstractVector, J::AbstractVector)
    fill!(J, one(eltype(J)))
    return J
end

function NLPModels.hess_structure!(::QuadEq, I::AbstractVector, J::AbstractVector)
    I .= [1, 2]
    J .= [1, 2]
    return I, J
end

function NLPModels.hess_coord!(
        ::QuadEq, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = one(eltype(x)),
    )
    fill!(H, 2 * obj_weight)
    return H
end

#=
    Dense model with derivatives from ForwardDiff, for small test problems:
    min f(x)  s.t.  lcon ≤ c(x) ≤ ucon,  lvar ≤ x ≤ uvar
=#
using ForwardDiff

struct ADModel{T, F, C} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    f::F
    c::C
end

function ADModel(
        f, c, x0::Vector{T}, ncon::Int;
        lcon = zeros(T, ncon), ucon = zeros(T, ncon),
        lvar = fill(T(-Inf), length(x0)), uvar = fill(T(Inf), length(x0)),
    ) where {T}
    n = length(x0)
    meta = NLPModels.NLPModelMeta(
        n;
        ncon = ncon,
        nnzj = ncon * n,
        nnzh = div(n * (n + 1), 2),
        x0 = x0,
        y0 = zeros(T, ncon),
        lvar = T.(lvar),
        uvar = T.(uvar),
        lcon = T.(lcon),
        ucon = T.(ucon),
    )
    return ADModel(meta, NLPModels.Counters(), f, c)
end

NLPModels.obj(nlp::ADModel, x::AbstractVector) = nlp.f(x)
NLPModels.grad!(nlp::ADModel, x::AbstractVector, g::AbstractVector) = ForwardDiff.gradient!(g, nlp.f, x)
NLPModels.cons!(nlp::ADModel, x::AbstractVector, c::AbstractVector) = (c .= nlp.c(x); c)

# Dense Jacobian, column by column
function NLPModels.jac_structure!(nlp::ADModel, I::AbstractVector, J::AbstractVector)
    m, n = nlp.meta.ncon, nlp.meta.nvar
    I .= repeat(1:m, n)
    J .= repeat(1:n; inner = m)
    return I, J
end
function NLPModels.jac_coord!(nlp::ADModel, x::AbstractVector, vals::AbstractVector)
    vals .= vec(ForwardDiff.jacobian(nlp.c, x))
    return vals
end

# Dense lower triangle of the Hessian of the Lagrangian, column by column
function NLPModels.hess_structure!(nlp::ADModel, I::AbstractVector, J::AbstractVector)
    n = nlp.meta.nvar
    I .= [i for j in 1:n for i in j:n]
    J .= [j for j in 1:n for i in j:n]
    return I, J
end
function NLPModels.hess_coord!(
        nlp::ADModel, x::AbstractVector, y::AbstractVector, vals::AbstractVector;
        obj_weight = one(eltype(x)),
    )
    n = nlp.meta.nvar
    H = ForwardDiff.hessian(u -> obj_weight * nlp.f(u) + sum(y .* nlp.c(u)), x)
    vals .= [H[i, j] for j in 1:n for i in j:n]
    return vals
end

#=
    Equality-constrained problems of Hock & Schittkowski (1981), with their optimal value.
=#
const HS_EQUALITY = Dict(
    "HS6" => (
        x -> (1 - x[1])^2,
        x -> [10 * (x[2] - x[1]^2)],
        [-1.2, 1.0], 1, 0.0,
    ),
    "HS7" => (
        x -> log(1 + x[1]^2) - x[2],
        x -> [(1 + x[1]^2)^2 + x[2]^2 - 4],
        [2.0, 2.0], 1, -sqrt(3),
    ),
    "HS26" => (
        x -> (x[1] - x[2])^2 + (x[2] - x[3])^4,
        x -> [(1 + x[2]^2) * x[1] + x[3]^4 - 3],
        [-2.6, 2.0, 2.0], 1, 0.0,
    ),
    "HS27" => (
        x -> 0.01 * (x[1] - 1)^2 + (x[2] - x[1]^2)^2,
        x -> [x[1] + x[3]^2 + 1],
        [2.0, 2.0, 2.0], 1, 0.04,
    ),
    "HS28" => (
        x -> (x[1] + x[2])^2 + (x[2] + x[3])^2,
        x -> [x[1] + 2 * x[2] + 3 * x[3] - 1],
        [-4.0, 1.0, 1.0], 1, 0.0,
    ),
    "HS39" => (
        x -> -x[1],
        x -> [x[2] - x[1]^3 - x[3]^2, x[1]^2 - x[2] - x[4]^2],
        [2.0, 2.0, 2.0, 2.0], 2, -1.0,
    ),
    "HS40" => (
        x -> -x[1] * x[2] * x[3] * x[4],
        x -> [x[1]^3 + x[2]^2 - 1, x[1]^2 * x[4] - x[3], x[4]^2 - x[2]],
        [0.8, 0.8, 0.8, 0.8], 3, -0.25,
    ),
)

function hs_equality(name::String, ::Type{T} = Float64) where {T}
    f, c, x0, ncon, _ = HS_EQUALITY[name]
    return ADModel(f, c, T.(x0), ncon)
end
hs_optimal_value(name::String) = HS_EQUALITY[name][5]

#=
    Problems of Hock & Schittkowski (1981) with bounds or inequality constraints, with their
    optimal value: (f, c, x0, lcon, ucon, lvar, uvar, f*).
=#
const HS_BOUNDS = Dict(
    "HS1" => (
        x -> 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2, x -> eltype(x)[],
        [-2.0, 1.0], Float64[], Float64[], [-Inf, -1.5], [Inf, Inf], 0.0,
    ),
    "HS3" => (
        x -> x[2] + 1.0e-5 * (x[2] - x[1])^2, x -> eltype(x)[],
        [10.0, 1.0], Float64[], Float64[], [-Inf, 0.0], [Inf, Inf], 0.0,
    ),
    "HS4" => (
        x -> (x[1] + 1)^3 / 3 + x[2], x -> eltype(x)[],
        [1.125, 0.125], Float64[], Float64[], [1.0, 0.0], [Inf, Inf], 8 / 3,
    ),
    "HS5" => (
        x -> sin(x[1] + x[2]) + (x[1] - x[2])^2 - 1.5 * x[1] + 2.5 * x[2] + 1, x -> eltype(x)[],
        [0.0, 0.0], Float64[], Float64[], [-1.5, -3.0], [4.0, 3.0], -sqrt(3) / 2 - pi / 3,
    ),
    "HS15" => (
        x -> 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2, x -> [x[1] * x[2], x[1] + x[2]^2],
        [-2.0, 1.0], [1.0, 0.0], [Inf, Inf], [-Inf, -Inf], [0.5, Inf], 306.5,
    ),
    "HS21" => (
        x -> 0.01 * x[1]^2 + x[2]^2 - 100, x -> [10 * x[1] - x[2]],
        [-1.0, -1.0], [10.0], [Inf], [2.0, -50.0], [50.0, 50.0], -99.96,
    ),
    "HS23" => (
        x -> x[1]^2 + x[2]^2,
        x -> [x[1] + x[2], x[1]^2 + x[2]^2, 9 * x[1]^2 + x[2]^2, x[1]^2 - x[2], x[2]^2 - x[1]],
        [3.0, 1.0], [1.0, 1.0, 9.0, 0.0, 0.0], fill(Inf, 5), [-50.0, -50.0], [50.0, 50.0], 2.0,
    ),
    "HS35" => (
        x -> 9 - 8 * x[1] - 6 * x[2] - 4 * x[3] + 2 * x[1]^2 + 2 * x[2]^2 + x[3]^2 +
            2 * x[1] * x[2] + 2 * x[1] * x[3],
        x -> [x[1] + x[2] + 2 * x[3]],
        [0.5, 0.5, 0.5], [-Inf], [3.0], zeros(3), fill(Inf, 3), 1 / 9,
    ),
    "HS38" => (
        x -> 100 * (x[2] - x[1]^2)^2 + (1 - x[1])^2 + 90 * (x[4] - x[3]^2)^2 + (1 - x[3])^2 +
            10.1 * ((x[2] - 1)^2 + (x[4] - 1)^2) + 19.8 * (x[2] - 1) * (x[4] - 1),
        x -> eltype(x)[],
        [-3.0, -1.0, -3.0, -1.0], Float64[], Float64[], fill(-10.0, 4), fill(10.0, 4), 0.0,
    ),
    "HS43" => (
        x -> x[1]^2 + x[2]^2 + 2 * x[3]^2 + x[4]^2 - 5 * x[1] - 5 * x[2] - 21 * x[3] + 7 * x[4],
        x -> [
            8 - x[1]^2 - x[2]^2 - x[3]^2 - x[4]^2 - x[1] + x[2] - x[3] + x[4],
            10 - x[1]^2 - 2 * x[2]^2 - x[3]^2 - 2 * x[4]^2 + x[1] + x[4],
            5 - 2 * x[1]^2 - x[2]^2 - x[3]^2 - 2 * x[1] + x[2] + x[4],
        ],
        zeros(4), zeros(3), fill(Inf, 3), fill(-Inf, 4), fill(Inf, 4), -44.0,
    ),
    "HS60" => (
        x -> (x[1] - 1)^2 + (x[1] - x[2])^2 + (x[2] - x[3])^4,
        x -> [x[1] * (1 + x[2]^2) + x[3]^4],
        [2.0, 2.0, 2.0], [4 + 3 * sqrt(2)], [4 + 3 * sqrt(2)], fill(-10.0, 3), fill(10.0, 3),
        0.03256820025,
    ),
    "HS62" => (
        x -> -32.174 * (
            255 * log((x[1] + x[2] + x[3] + 0.03) / (0.09 * x[1] + x[2] + x[3] + 0.03)) +
                280 * log((x[2] + x[3] + 0.03) / (0.07 * x[2] + x[3] + 0.03)) +
                290 * log((x[3] + 0.03) / (0.13 * x[3] + 0.03))
        ),
        x -> [x[1] + x[2] + x[3]],
        [0.7, 0.2, 0.1], [1.0], [1.0], zeros(3), ones(3), -26272.51448,
    ),
    "HS65" => (
        x -> (x[1] - x[2])^2 + (x[1] + x[2] - 10)^2 / 9 + (x[3] - 5)^2,
        x -> [48 - x[1]^2 - x[2]^2 - x[3]^2],
        [-5.0, 5.0, 0.0], [0.0], [Inf], [-4.5, -4.5, -5.0], [4.5, 4.5, 5.0], 0.9535288567,
    ),
    "HS71" => (
        x -> x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3],
        x -> [x[1] * x[2] * x[3] * x[4], x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2],
        [1.0, 5.0, 5.0, 1.0], [25.0, 40.0], [Inf, 40.0], ones(4), fill(5.0, 4), 17.0140173,
    ),
    "HS76" => (
        x -> x[1]^2 + 0.5 * x[2]^2 + x[3]^2 + 0.5 * x[4]^2 - x[1] * x[3] + x[3] * x[4] -
            x[1] - 3 * x[2] + x[3] - x[4],
        x -> [
            x[1] + 2 * x[2] + x[3] + x[4],
            3 * x[1] + x[2] + 2 * x[3] - x[4],
            x[2] + 4 * x[3],
        ],
        fill(0.5, 4), [-Inf, -Inf, 1.5], [5.0, 4.0, Inf], zeros(4), fill(Inf, 4), -4.681818181,
    ),
    "HS100" => (
        x -> (x[1] - 10)^2 + 5 * (x[2] - 12)^2 + x[3]^4 + 3 * (x[4] - 11)^2 + 10 * x[5]^6 +
            7 * x[6]^2 + x[7]^4 - 4 * x[6] * x[7] - 10 * x[6] - 8 * x[7],
        x -> [
            127 - 2 * x[1]^2 - 3 * x[2]^4 - x[3] - 4 * x[4]^2 - 5 * x[5],
            282 - 7 * x[1] - 3 * x[2] - 10 * x[3]^2 - x[4] + x[5],
            196 - 23 * x[1] - x[2]^2 - 6 * x[6]^2 + 8 * x[7],
            -4 * x[1]^2 - x[2]^2 + 3 * x[1] * x[2] - 2 * x[3]^2 - 5 * x[6] + 11 * x[7],
        ],
        [1.0, 2.0, 0.0, 4.0, 0.0, 1.0, 1.0], zeros(4), fill(Inf, 4), fill(-Inf, 7), fill(Inf, 7),
        680.6300573,
    ),
)

function hs_bounds(name::String, ::Type{T} = Float64) where {T}
    f, c, x0, lcon, ucon, lvar, uvar, _ = HS_BOUNDS[name]
    return ADModel(f, c, T.(x0), length(lcon); lcon, ucon, lvar, uvar)
end
hs_bounds_optimal_value(name::String) = HS_BOUNDS[name][8]

#=
    Robustness problems: infeasible, degenerate or hard for line-search methods, as
    (f, c, x0, lcon, ucon, lvar, uvar, expected), with expected the optimal value, `nothing`
    when only the status is tested, or the status symbol :infeasible or :diverging.
=#
const ROBUSTNESS = Dict(
    # x ≥ 1 and x = 0 (MadNLPTests' `infeasible`)
    "infeasible_bound" => (
        x -> x[1]^2, x -> [x[1]], [0.0], [0.0], [0.0], [1.0], [Inf], :infeasible,
    ),
    # x₁² + x₂² = -1: stationary point of the infeasibility at x = 0, without bounds
    "infeasible_circle" => (
        x -> x[1] + x[2], x -> [x[1]^2 + x[2]^2], [1.0, 1.0], [-1.0], [-1.0],
        fill(-Inf, 2), fill(Inf, 2), :infeasible,
    ),
    # x₁² + x₂² ≤ -1: the slack goes to its bound
    "infeasible_inequality" => (
        x -> (x[1] - 1)^2 + x[2]^2, x -> [x[1]^2 + x[2]^2], [1.0, 1.0], [-Inf], [-1.0],
        fill(-Inf, 2), fill(Inf, 2), :infeasible,
    ),
    # x₁ + x₂ = 1 and x₁ + x₂ = 2: rank-deficient and inconsistent
    "infeasible_parallel" => (
        x -> x[1]^2 + x[2]^2, x -> [x[1] + x[2], x[1] + x[2]], [0.0, 0.0], [1.0, 2.0], [1.0, 2.0],
        fill(-Inf, 2), fill(Inf, 2), :infeasible,
    ),
    # x₁x₂ = 2 with 0 ≤ x ≤ 1
    "infeasible_box" => (
        x -> x[1] + x[2], x -> [x[1] * x[2]], [0.5, 0.5], [2.0], [2.0], zeros(2), ones(2), :infeasible,
    ),
    # x₁ + x₂ = 1 written twice (MadNLP's RedundantEqualityModel)
    "redundant" => (
        x -> (x[1] - 3)^4 + x[2]^2, x -> [x[1] + x[2], x[1] + x[2]], [-5.0, 9.0], [1.0, 1.0], [1.0, 1.0],
        fill(-Inf, 2), fill(Inf, 2), 1.8433476,
    ),
    # HS71 with its equality constraint written twice
    "redundant_hs71" => (
        x -> x[1] * x[4] * (x[1] + x[2] + x[3]) + x[3],
        x -> [
            x[1] * x[2] * x[3] * x[4],
            x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2,
            x[1]^2 + x[2]^2 + x[3]^2 + x[4]^2,
        ],
        [1.0, 5.0, 5.0, 1.0], [25.0, 40.0, 40.0], [Inf, 40.0, 40.0], ones(4), fill(5.0, 4), 17.0140173,
    ),
    # Wächter & Biegler (2000): line-search methods with Newton steps fail from this point
    "wachter_biegler" => (
        x -> x[1], x -> [x[1]^2 - x[2] - 1, x[1] - x[3] - 0.5], [-2.0, 1.0, 1.0], [0.0, 0.0], [0.0, 0.0],
        [-Inf, 0.0, 0.0], fill(Inf, 3), 1.0,
    ),
    # MadNLPTests' `lootsma`, with the fixed parameter replaced by its value 6
    "lootsma" => (
        x -> x[1]^3 + 11 * x[1] - 6 * sqrt(x[1]) + x[3],
        x -> [-sqrt(x[1]) - sqrt(x[2]) + sqrt(x[3]), sqrt(x[1]) + sqrt(x[2]) + sqrt(x[3])],
        [0.0, 0.0, 0.0], [0.0, 4.0], [Inf, Inf], zeros(3), fill(5.0, 3), 3.1822277,
    ),
    # MadNLPTests' `eigmina`: 101 equality constraints in 101 variables
    "eigmina" => (
        x -> x[101],
        x -> vcat(sum(abs2, x[1:100]), [x[i] * x[101] - i * x[i] for i in 1:100]),
        fill(0.1, 101), vcat(1.0, zeros(100)), vcat(1.0, zeros(100)), fill(-1.0, 101), fill(1.0, 101), 1.0,
    ),
    # x₁x₂ ≤ 0 with x ≥ 0: MFCQ fails at the solutions (1, 0) and (0, 1). From the symmetric
    # point (1, 1), the iterates follow x₁ = x₂ toward (0, 0), and only rounding errors break
    # the symmetry (notes/trust_region.md, M3).
    "complementarity" => (
        x -> (x[1] - 1)^2 + (x[2] - 1)^2, x -> [x[1] * x[2]], [1.0, 0.5], [-Inf], [0.0],
        zeros(2), fill(Inf, 2), 1.0,
    ),
    # max x² (MadNLPTests' `unbounded`)
    "unbounded" => (
        x -> -x[1]^2, x -> eltype(x)[], [1.0], Float64[], Float64[], [-Inf], [Inf], :diverging,
    ),
)

function robustness(name::String, ::Type{T} = Float64) where {T}
    f, c, x0, lcon, ucon, lvar, uvar, _ = ROBUSTNESS[name]
    return ADModel(f, c, T.(x0), length(lcon); lcon, ucon, lvar, uvar)
end
robustness_expected(name::String) = ROBUSTNESS[name][8]
