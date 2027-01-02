using Test
using TensorKit
using BlockTensorKit
using BlockTensorKit: sprand
using LinearAlgebra: mul!
using VectorInterface

Vtr = (
    SumSpace(ℂ^2, ℂ^1),
    SumSpace(ℂ^4)',
    SumSpace(ℂ^2, ℂ^2, ℂ^1),
    SumSpace(ℂ^2, ℂ^2, ℂ^2),
    SumSpace(ℂ^2, ℂ^2, ℂ^3)',
)

V = Vtr

storagename(sparse) = sparse ? "SparseBlockTensorMap" : "BlockTensorMap"
makestorage(sparse, W) = sparse ? sprand(Float64, W, 0.5) : rand(W)

@testset "VectorInterface $(storagename(sparse_y)) ← $(storagename(sparse_x))" for (
        sparse_y, sparse_x,
    ) in (
        (false, false), (true, true), (false, true), (true, false),
    )
    W = *(V[1:3]...) ← *(V[4], V[5])
    t = makestorage(sparse_y, W)
    t′ = makestorage(sparse_x, W)

    @testset "scalartype" begin
        @test Float64 === @inferred scalartype(t)
    end

    @testset "zerovector" begin
        tmp = deepcopy(t)
        t1 = @inferred zerovector(tmp)
        t2 = @inferred zerovector!(tmp)
        t3 = @inferred zerovector!!(tmp)

        @test norm(t1) == norm(t2) == norm(t3) == 0
        @test t1 !== tmp
        @test t2 === t3 === tmp

        t4 = @inferred zerovector(t, ComplexF64)
        @test t4 !== t
        @test scalartype(t4) === ComplexF64
        @test iszero(norm(t4))

        t5 = @inferred zerovector!!(tmp, Float64)
        t6 = @inferred zerovector!!(tmp, ComplexF64)
        @test t5 === tmp
        @test t6 !== tmp
    end

    @testset "scale" begin
        α = randn()
        β = randn()

        t1 = @inferred scale(t, α)
        @test norm(t1) ≈ abs(α) * norm(t)
        @test t1 !== t
        @test scale(t, α * β) ≈ scale(scale(t, α), β)

        t2 = @inferred scale!!(t1, inv(α))
        @test t2 === t1
        @test t2 ≈ t

        t3 = @inferred scale!(t1, α)
        @test t3 === t1
        @test t1 ≈ scale(t, α)

        γ = randn(ComplexF64)
        t4 = zerovector(t)
        t5 = @inferred scale!!(t4, t, γ)
        @test t5 !== t
        @test t5 !== t4
        @test scalartype(t5) == typeof(γ)
        @test norm(t5) ≈ norm(t) * abs(γ)

        t6 = zerovector(t, ComplexF64)
        t7 = zerovector(t6)
        t8 = @inferred scale!(t6, t, γ)
        t9 = @inferred scale!!(t7, t, γ)
        @test t6 === t8
        @test t7 === t9
        @test t8 == t9 == t5
    end

    @testset "add" begin
        α, β = rand(2)
        γ, δ = rand(ComplexF64, 2)

        t3 = @inferred add(t, t′)
        @test t3 == add(t′, t)

        @test add(t, t) ≈ scale(t, 2)
        @test @inferred add(t, t, α) ≈ scale(t, (1 + α))
        @test @inferred add(t, t, α, β) ≈ scale(t, (α + β))
        @test add(t, t′, α, β) ≈ add(scale(t, β), scale(t′, α))
        @test @inferred add(t, t′, γ, δ) ≈ @inferred add(scale(t, δ), scale(t′, γ))

        tmp = deepcopy(t)
        t2 = @inferred add!(tmp, t′)
        @test t2 ≈ add(t, t′)
        @test t2 === tmp
        t2 = @inferred add!(deepcopy(t), t′, α)
        @test t2 ≈ add(t, t′, α)
        t2 = @inferred add!(deepcopy(t), t′, α, β)
        @test t2 ≈ add(t, t′, α, β)

        tmp = deepcopy(t)
        t2 = @inferred add!!(tmp, t′)
        @test t2 ≈ add(t, t′)
        @test t2 === tmp
        t2 = @inferred add!!(deepcopy(t), t′, α)
        @test t2 ≈ add(t, t′, α)
        t2 = @inferred add!!(deepcopy(t), t′, α, β)
        @test t2 ≈ add(t, t′, α, β)

        tmp = deepcopy(t)
        t3 = @inferred add!!(tmp, t′, γ, One())
        @test t3 !== tmp
        @test scalartype(t3) === ComplexF64
        @test t3 ≈ add(tmp, t′, γ, One())
    end

    @testset "inner" begin
        @test norm(t)^2 ≈ inner(t, t)
        @test inner(t, t′) ≈ conj(inner(t′, t))
        α, β = rand(ComplexF64, 2)
        t″ = scale(t, α)
        t‴ = scale(t′, β)
        @test @inferred inner(t″, t‴) ≈ conj(α) * β * inner(t, t′)
    end

    @testset "mixed-storage in-place" begin
        α, β = rand(2)
        @test @inferred scale!(zerovector(t), t′, α) ≈ scale(t′, α)
        @test @inferred axpy!(α, t′, deepcopy(t)) ≈ add(t, t′, α)
        @test @inferred axpby!(α, t′, β, deepcopy(t)) ≈ add(t, t′, α, β)
        @test @inferred mul!(zerovector(t), α, t′) ≈ scale(t′, α)
        @test @inferred dot(t, t′) ≈ inner(t, t′)
    end

    @testset "general linalg" begin
        α, β = rand(ComplexF64, 2)
        @test (α * α) * t ≈ α * (α * t)
        @test norm(α * t) ≈ abs(α) * norm(t)
        @test t + t ≈ 2 * t
        @test t - t ≈ zero(t)
        @test -t ≈ -one(scalartype(t)) * t
        @test inner(β * t′, α * t) ≈ conj(β) * α * conj(inner(t, t′))
        @test inner(t, t′) ≈ conj(inner(t′, t))
    end
end

# regression test for #74: heterogeneous summands give interior zero-length coupled blocks
@testset "mixed storage with interior zero blocks" begin
    S = Vect[U1Irrep]
    P = S(0 => 1, 1 => 1, 2 => 1)
    Vu = SumSpace(S(0 => 1), S(1 => 2), S(-1 => 2))
    W = (Vu ⊗ SumSpace(P)) ← SumSpace(P)

    tsp = SparseBlockTensorMap{TensorMap{Float64, S, 2, 1, Vector{Float64}}}(undef, W)
    for (I, Wi) in zip(CartesianIndices(size(tsp)), BlockTensorKit.eachspace(tsp))
        dim(Wi) == 0 || (tsp[I] = randn(Float64, Wi))
    end
    tdn = BlockTensorMap(tsp)
    @test convert(TensorMap, tdn) ≈ convert(TensorMap, tsp)

    α, β = rand(2)
    ref = add(tdn, tdn, α, β)
    for (y, x) in ((tdn, tsp), (tsp, tdn))
        @test add!(deepcopy(y), x, α, β) ≈ ref
        @test add(y, x, α, β) ≈ ref
        @test y + x ≈ add(tdn, tdn)
        @test norm(y - x) ≈ 0 atol = 1.0e-12
        @test scale!(zerovector(y), x, α) ≈ scale(tdn, α)
        @test axpy!(α, x, deepcopy(y)) ≈ add(tdn, tdn, α)
        @test inner(y, x) ≈ inner(tdn, tdn)
        @test dot(y, x) ≈ inner(tdn, tdn)
    end
end

@testset "sparse VI.add zero shortcuts & VI.inner asymmetric probing" begin
    V1 = SumSpace(ℂ^2, ℂ^1)
    V2 = SumSpace(ℂ^1, ℂ^2, ℂ^1)
    W = V1 ⊗ V2 ← V1 ⊗ V2
    TTc = TensorMap{ComplexF64, ComplexSpace, 2, 2, Vector{ComplexF64}}

    # Partial sparse tensors so untouched blocks in dense tdst must be zeroed (not undef)
    sx = SparseBlockTensorMap{TTc}(undef, W)
    sy = SparseBlockTensorMap{TTc}(undef, W)
    for I in (CartesianIndex(1, 1, 1, 1), CartesianIndex(2, 3, 2, 3))
        sy[I] = randn(ComplexF64, BlockTensorKit.eachspace(sy)[I])
    end
    sx[CartesianIndex(1, 1, 1, 1)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(1, 1, 1, 1)])
    sx[CartesianIndex(1, 2, 1, 2)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(1, 2, 1, 2)])
    sx[CartesianIndex(2, 1, 2, 1)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(2, 1, 2, 1)])
    sx[CartesianIndex(2, 2, 2, 2)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(2, 2, 2, 2)])
    dx = BlockTensorMap(sx)
    dy = BlockTensorMap(sy)

    for (y, x) in ((dy, sx), (sy, dx), (sy, sx), (dy, dx))
        for α in (Zero(), 0.0, 1.5 - 0.25im), β in (Zero(), 0.0, 0.75 + 0.5im)
            (iszero(α) || iszero(β)) || continue
            res = add(y, x, α, β)
            expected = if iszero(β) && iszero(α)
                zerovector(convert(TensorMap, y), typeof(zero(scalartype(y)) * α + zero(scalartype(x)) * β))
            elseif iszero(β)
                scale(convert(TensorMap, x), α)
            else
                scale(convert(TensorMap, y), β)
            end
            res_tm = convert(TensorMap, res)
            @test !any(isnan, res_tm.data)
            @test res_tm ≈ expected
            iszero(norm(expected)) && @test iszero(norm(res_tm))
        end
    end

    # VI.inner asymmetric sparse probing (ComplexF64, nonzero_length(x) > nonzero_length(y), sesquilinear order)
    @test nonzero_length(sx) > nonzero_length(sy)
    ixy = @inferred inner(sx, sy)
    iyx = @inferred inner(sy, sx)
    @test ixy ≈ inner(dx, dy)
    @test iyx ≈ inner(dy, dx)
    @test ixy ≈ conj(iyx)
    @test imag(ixy) != 0

    # Disjoint and empty sparse pairs
    s_disj = SparseBlockTensorMap{TTc}(undef, W)
    s_disj[CartesianIndex(1, 3, 2, 1)] = randn(ComplexF64, BlockTensorKit.eachspace(s_disj)[CartesianIndex(1, 3, 2, 1)])
    @test iszero(@inferred inner(sx, s_disj))
    s_empty = spzeros(ComplexF64, W)
    @test iszero(@inferred inner(sx, s_empty))
    @test iszero(@inferred inner(s_empty, sy))

    # norm overflow scaling via Iterators.map + zero-alloc warm path
    sx_big = scale(sx, 1.0e200)
    dx_big = scale(dx, 1.0e200)
    for p in (1, 2, Inf)
        @test norm(sx_big, p) ≈ norm(convert(TensorMap, sx_big), p)
        @test norm(dx_big, p) ≈ norm(convert(TensorMap, dx_big), p)
    end
    norm(sx, 2)
    norm(dx, 2)
    @test @allocated(norm(sx, 2)) == 0
    @test @allocated(norm(dx, 2)) == 0

    # VI.add!(ty, tx, 0, β) must not densify sparse ty or leak NaNs from tx
    sx_nan = deepcopy(sx)
    for v in nonzero_values(sx_nan)
        fill!(v.data, NaN)
    end
    sy_keys = Set(nonzero_keys(sy))
    for α0 in (Zero(), 0.0)
        for β in (Zero(), 0.0, One(), 1.0, -1, 2.0 + 0.0im)
            ty = deepcopy(sy)
            @test add!(ty, sx_nan, α0, β) === ty
            if iszero(β)
                @test nonzero_length(ty) == 0
                @test iszero(norm(ty))
            else
                @test Set(nonzero_keys(ty)) == sy_keys
                @test convert(TensorMap, ty) ≈ scale(convert(TensorMap, sy), β)
            end
            @test !any(isnan, convert(TensorMap, ty).data)
        end
        # Also test dense tx into sparse ty and NaN in ty with β == 0
        ty_nan = deepcopy(sy)
        for v in nonzero_values(ty_nan)
            fill!(v.data, NaN)
        end
        @test add!(ty_nan, dx, α0, 0.0) === ty_nan
        @test nonzero_length(ty_nan) == 0
        @test !any(isnan, convert(TensorMap, ty_nan).data)

        ty_from_dense = deepcopy(sy)
        @test add!(ty_from_dense, dx, α0, 2.0) === ty_from_dense
        @test Set(nonzero_keys(ty_from_dense)) == sy_keys
        @test convert(TensorMap, ty_from_dense) ≈ scale(convert(TensorMap, sy), 2.0)
    end
end

# Custom sparse AbstractBlockTensorMap without a `.data` field whose `nonzero_values`
# returns an `Iterators.flatten` lacking `HasLength` (mirrors `MPSKit.JordanMPOTensor`).
struct _TestCustomSparseBTM{TT <: TensorMap{Float64, ComplexSpace, 1, 1}, S <: IndexSpace} <:
    AbstractBlockTensorMap{Float64, S, 1, 1}
    space::BlockTensorKit.TensorMapSumSpace{S, 1, 1}
    entries::Dict{CartesianIndex{2}, TT}
    extra::Tuple{CartesianIndex{2}, TT}
    nzval_calls::Base.RefValue{Int}
end
_TestCustomSparseBTM(space, entries, extra) = _TestCustomSparseBTM(space, entries, extra, Ref(0))
Base.eltype(::Type{<:_TestCustomSparseBTM{TT}}) where {TT} = TT
VectorInterface.scalartype(::Type{<:_TestCustomSparseBTM{TT}}) where {TT} = scalartype(TT)
TensorKit.space(t::_TestCustomSparseBTM) = t.space
BlockTensorKit.issparse(::_TestCustomSparseBTM) = true
BlockTensorKit.nonzero_length(t::_TestCustomSparseBTM) = length(t.entries) + 1
BlockTensorKit.nonzero_keys(t::_TestCustomSparseBTM) =
    Iterators.flatten((keys(t.entries), (t.extra[1],)))
function BlockTensorKit.nonzero_values(t::_TestCustomSparseBTM)
    t.nzval_calls[] += 1
    return Iterators.flatten((values(t.entries), (v for v in (t.extra[2],))))
end
BlockTensorKit.nonzero_pairs(t::_TestCustomSparseBTM) =
    Iterators.flatten((pairs(t.entries), (t.extra,)))
function Base.haskey(t::_TestCustomSparseBTM, I::CartesianIndex{2})
    return I == t.extra[1] || haskey(t.entries, I)
end
function Base.getindex(t::_TestCustomSparseBTM, I::CartesianIndex{2})
    I == t.extra[1] && return t.extra[2]
    return t.entries[I]
end
function Base.getindex(t::_TestCustomSparseBTM, i::Int, j::Int)
    return t[CartesianIndex(i, j)]
end
function Base.setindex!(t::_TestCustomSparseBTM, v::AbstractTensorMap, I::CartesianIndex{2})
    I == t.extra[1] ? copy!(t.extra[2], v) : (t.entries[I] = v)
    return t
end

@testset "Custom sparse AbstractBlockTensorMap without .data and Flatten nonzero_values" begin
    Vs = SumSpace(ℂ^2, ℂ^1, ℂ^2)
    W = Vs ← Vs
    TT = TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}
    I11 = CartesianIndex(1, 1)
    I22 = CartesianIndex(2, 2)
    I33 = CartesianIndex(3, 3)
    b11 = TensorMap(randn(2, 2), ℂ^2 ← ℂ^2)
    b22 = TensorMap(randn(1, 1), ℂ^1 ← ℂ^1)
    b33 = TensorMap(randn(2, 2), ℂ^2 ← ℂ^2)
    c1 = _TestCustomSparseBTM(W, Dict(I11 => b11, I22 => b22), (I33, b33))
    c2 = _TestCustomSparseBTM(W, Dict(I11 => copy(b11), I22 => copy(b22)), (I33, copy(b33)))
    c_diff = _TestCustomSparseBTM(W, Dict(I11 => 2 * b11, I22 => b22), (I33, b33))

    sp_ref = SparseBlockTensorMap{TT}(undef, W)
    sp_ref[I11] = copy(b11)
    sp_ref[I22] = copy(b22)
    sp_ref[I33] = copy(b33)
    d_ref = BlockTensorMap(sp_ref)

    @test Base.IteratorSize(nonzero_values(c1)) === Base.SizeUnknown()
    for p in (1, 2, Inf)
        @test norm(c1, p) ≈ norm(sp_ref, p)
    end
    @test c1 == c2
    @test c1 == sp_ref
    @test sp_ref == c1
    @test c1 == d_ref
    @test c1 != c_diff
    @test sp_ref != c_diff
    @test inner(c1, c2) ≈ inner(sp_ref, sp_ref)
    @test inner(c1, sp_ref) ≈ inner(sp_ref, sp_ref)
    @test inner(sp_ref, c1) ≈ inner(sp_ref, sp_ref)
    @test inner(c1, d_ref) ≈ inner(d_ref, d_ref)
    c_dst = _TestCustomSparseBTM(W, Dict(I11 => zero(b11), I22 => zero(b22)), (I33, zero(b33)))
    copy!(c_dst, c1)
    @test c_dst == c1
    c_dst2 = _TestCustomSparseBTM(W, Dict(I11 => zero(b11), I22 => zero(b22)), (I33, zero(b33)))
    copy!(c_dst2, sp_ref)
    @test c_dst2 == sp_ref
    calls_before = c1.nzval_calls[]
    @test BlockTensorKit._contract_cost_dim(c1) == dim(b11) + dim(b22) + dim(b33)
    @test BlockTensorKit._contract_cost_dim(TensorKit.AdjointTensorMap(c1)) == dim(b11) + dim(b22) + dim(b33)
    @test c1.nzval_calls[] == calls_before
    @test BlockTensorKit._contract_cost_dim(sp_ref) == dim(b11) + dim(b22) + dim(b33)
    @test BlockTensorKit._contract_cost_dim(TensorKit.AdjointTensorMap(sp_ref)) == dim(b11) + dim(b22) + dim(b33)
    @test BlockTensorKit._contract_cost_dim(adjoint(sp_ref)) == dim(b11) + dim(b22) + dim(b33)
    @test BlockTensorKit._contract_cost_dim(spzeros(Float64, W)) == 0
    @test BlockTensorKit._contract_cost_dim(d_ref) == dim(d_ref)
    @test BlockTensorKit._contract_cost_dim(TensorKit.AdjointTensorMap(d_ref)) == dim(d_ref)

    # increasemulindex! on SparseBlockTensorMap (missing + existing keys, untyped signature)
    C_inc = spzeros(Float64, W)
    @test BlockTensorKit.increasemulindex!(C_inc, b11, b11, 2.0, One(), I11) === C_inc
    @test C_inc[I11] ≈ 2.0 * (b11 * b11)
    @test BlockTensorKit.increasemulindex!(C_inc, b11, b11, 3.0, 0.5, I11) === C_inc
    @test C_inc[I11] ≈ 4.0 * (b11 * b11)
    @test nonzero_length(C_inc) == 1
end

# Lazy sparse AbstractBlockTensorMap whose iterators materialize fresh TensorMaps on demand
# and count materializations / iterator invocations (mirrors lazy MPSKit.JordanMPOTensor).
struct _TestLazySparseBTM{TT <: TensorMap{Float64, ComplexSpace, 1, 1}, S <: IndexSpace} <:
    AbstractBlockTensorMap{Float64, S, 1, 1}
    space::BlockTensorKit.TensorMapSumSpace{S, 1, 1}
    stored::Dict{CartesianIndex{2}, Matrix{Float64}}
    extra::Vector{Tuple{CartesianIndex{2}, Matrix{Float64}}}
    mat_count::Base.RefValue{Int}
    nzpairs_calls::Base.RefValue{Int}
    nzkeys_calls::Base.RefValue{Int}
    scale::Float64
end
function _TestLazySparseBTM(W, stored, extra; scale = 1.0)
    TT = TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}
    return _TestLazySparseBTM{TT, ComplexSpace}(W, stored, extra, Ref(0), Ref(0), Ref(0), scale)
end
function _reset_lazy_counts!(t::_TestLazySparseBTM)
    t.mat_count[] = 0
    t.nzpairs_calls[] = 0
    t.nzkeys_calls[] = 0
    return t
end
function _materialize_lazy_block(t::_TestLazySparseBTM, I::CartesianIndex{2}, m::Matrix{Float64})
    t.mat_count[] += 1
    return TensorMap(copy(m) .* t.scale, BlockTensorKit.eachspace(t)[I])
end
Base.eltype(::Type{<:_TestLazySparseBTM{TT}}) where {TT} = TT
VectorInterface.scalartype(::Type{<:_TestLazySparseBTM{TT}}) where {TT} = Float64
TensorKit.space(t::_TestLazySparseBTM) = t.space
BlockTensorKit.issparse(::_TestLazySparseBTM) = true
VectorInterface.zerovector!(t::_TestLazySparseBTM) = (empty!(t.stored); empty!(t.extra); t)
BlockTensorKit.nonzero_length(t::_TestLazySparseBTM) = length(t.stored) + length(t.extra)
function BlockTensorKit.nonzero_keys(t::_TestLazySparseBTM)
    t.nzkeys_calls[] += 1
    return Iterators.flatten((keys(t.stored), (first(p) for p in t.extra)))
end
function BlockTensorKit.nonzero_values(t::_TestLazySparseBTM)
    return Iterators.flatten((
        (_materialize_lazy_block(t, I, m) for (I, m) in t.stored),
        (_materialize_lazy_block(t, I, m) for (I, m) in t.extra),
    ))
end
function BlockTensorKit.nonzero_pairs(t::_TestLazySparseBTM)
    t.nzpairs_calls[] += 1
    return Iterators.flatten((
        (I => _materialize_lazy_block(t, I, m) for (I, m) in t.stored),
        (I => _materialize_lazy_block(t, I, m) for (I, m) in t.extra),
    ))
end
function Base.haskey(t::_TestLazySparseBTM, I::CartesianIndex{2})
    return haskey(t.stored, I) || any(p -> first(p) == I, t.extra)
end
function Base.getindex(t::_TestLazySparseBTM, I::CartesianIndex{2})
    haskey(t.stored, I) && return _materialize_lazy_block(t, I, t.stored[I])
    for (J, m) in t.extra
        J == I && return _materialize_lazy_block(t, J, m)
    end
    throw(KeyError(I))
end
Base.getindex(t::_TestLazySparseBTM, i::Int, j::Int) = t[CartesianIndex(i, j)]
function Base.setindex!(t::_TestLazySparseBTM, v::AbstractTensorMap, I::CartesianIndex{2})
    for (idx, (J, _)) in enumerate(t.extra)
        if J == I
            t.extra[idx] = (J, Matrix(convert(Array, v)))
            return t
        end
    end
    t.stored[I] = Matrix(convert(Array, v))
    return t
end

struct _TestLazyHasLenBTM <: AbstractBlockTensorMap{Float64, ComplexSpace, 1, 1}
    inner::_TestLazySparseBTM{TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}, ComplexSpace}
end
Base.eltype(::Type{_TestLazyHasLenBTM}) = TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}
VectorInterface.scalartype(::Type{_TestLazyHasLenBTM}) = Float64
TensorKit.space(t::_TestLazyHasLenBTM) = t.inner.space
BlockTensorKit.issparse(::_TestLazyHasLenBTM) = true
BlockTensorKit.nonzero_length(t::_TestLazyHasLenBTM) = length(t.inner.stored)
BlockTensorKit.nonzero_values(t::_TestLazyHasLenBTM) =
    Iterators.map(kv -> _materialize_lazy_block(t.inner, kv[1], kv[2]), t.inner.stored)

@testset "Lazy sparse AbstractBlockTensorMap avoids redundant materializations" begin
    d = 2
    Vs = SumSpace(ntuple(_ -> ℂ^d, 6)...)
    W = Vs ← Vs
    TT = TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}
    storedA = Dict(
        CartesianIndex(1, 1) => [1.0 2.0; 3.0 4.0],
        CartesianIndex(2, 3) => [0.5 -1.0; 2.0 0.25],
        CartesianIndex(4, 5) => [-1.5 0.5; 0.0 2.0],
    )
    extraA = [(CartesianIndex(6, 6), [2.0 0.0; -1.0 3.0])]
    storedB_disj = Dict(
        CartesianIndex(2, 1) => [1.0 0.0; 0.0 1.0],
        CartesianIndex(4, 2) => [0.0 1.0; 1.0 0.0],
    )
    extraB_disj = [(CartesianIndex(2, 6), [1.0 1.0; -1.0 1.0])]
    storedB_ov = Dict(
        CartesianIndex(1, 1) => [0.0 1.0; -1.0 2.0],
        CartesianIndex(2, 2) => [1.0 0.0; 0.0 1.0],
    )
    extraB_ov = [(CartesianIndex(4, 4), [3.0 0.0; 0.0 -1.0])]

    A = _TestLazySparseBTM(W, storedA, extraA)
    A2 = _TestLazySparseBTM(W, Dict(k => copy(v) for (k, v) in storedA), [(k, copy(v)) for (k, v) in extraA])
    B_disj = _TestLazySparseBTM(W, storedB_disj, extraB_disj)
    B_ov = _TestLazySparseBTM(W, storedB_ov, extraB_ov)

    spA = SparseBlockTensorMap{TT}(undef, W)
    for (I, m) in storedA
        spA[I] = TensorMap(copy(m), BlockTensorKit.eachspace(spA)[I])
    end
    for (I, m) in extraA
        spA[I] = TensorMap(copy(m), BlockTensorKit.eachspace(spA)[I])
    end
    spB_ov = SparseBlockTensorMap{TT}(undef, W)
    for (I, m) in storedB_ov
        spB_ov[I] = TensorMap(copy(m), BlockTensorKit.eachspace(spB_ov)[I])
    end
    for (I, m) in extraB_ov
        spB_ov[I] = TensorMap(copy(m), BlockTensorKit.eachspace(spB_ov)[I])
    end
    dA = BlockTensorMap(spA)

    # 1. _can_flat_mul / _flat_block_mul! early-reject unsupported C before packing A/B
    C_lazy = _TestLazySparseBTM(W, Dict{CartesianIndex{2}, Matrix{Float64}}(), Tuple{CartesianIndex{2}, Matrix{Float64}}[])
    @test !BlockTensorKit._can_flat_mul(C_lazy, A, B_ov, One())
    @test BlockTensorKit._can_flat_mul(spA, A, B_ov, One())
    @test BlockTensorKit._can_flat_mul(dA, A, B_ov, One())

    _reset_lazy_counts!(A)
    _reset_lazy_counts!(B_disj)
    mul!(C_lazy, A, B_disj, 1.0, 0.0)
    @test A.mat_count[] == 0 && A.nzpairs_calls[] == 0
    @test B_disj.mat_count[] == 0 && B_disj.nzpairs_calls[] == 0

    _reset_lazy_counts!(A)
    _reset_lazy_counts!(B_disj)
    BlockTensorKit._flat_block_mul!(C_lazy, A, false, B_disj, false, One())
    @test A.mat_count[] == 0 && A.nzpairs_calls[] == 0
    @test B_disj.mat_count[] == 0 && B_disj.nzpairs_calls[] == 0

    _reset_lazy_counts!(A)
    _reset_lazy_counts!(B_ov)
    mul!(C_lazy, A, B_ov, 1.0, 0.0)
    @test A.mat_count[] == 1 && A.nzpairs_calls[] == 0
    @test B_ov.mat_count[] == 1 && B_ov.nzpairs_calls[] == 0
    @test C_lazy[CartesianIndex(1, 1)] ≈ spA[CartesianIndex(1, 1)] * spB_ov[CartesianIndex(1, 1)]

    # 2. norm streams to scalar norms in a single pass for SizeUnknown and custom HasLength
    @test Base.IteratorSize(nonzero_values(A)) === Base.SizeUnknown()
    for p in (-Inf, -2, 0, 0.5, 1, 2, 3, Inf)
        _reset_lazy_counts!(A)
        @test norm(A, p) ≈ norm(spA, p)
        @test A.mat_count[] == nonzero_length(A)
    end
    A_big = _TestLazySparseBTM(W, storedA, extraA; scale = 1.0e200)
    A_small = _TestLazySparseBTM(W, storedA, extraA; scale = 1.0e-200)
    @test norm(A_big, 2) ≈ norm(scale(spA, 1.0e200), 2)
    @test norm(A_small, 2) ≈ norm(scale(spA, 1.0e-200), 2)
    A_empty = _TestLazySparseBTM(W, Dict{CartesianIndex{2}, Matrix{Float64}}(), Tuple{CartesianIndex{2}, Matrix{Float64}}[])
    @test norm(A_empty, 2) === 0.0
    @test A_empty.mat_count[] == 0

    lhl = _TestLazyHasLenBTM(A)
    @test Base.IteratorSize(nonzero_values(lhl)) isa Base.HasLength
    _reset_lazy_counts!(A)
    @test norm(lhl, 2) ≈ norm([norm(m, 2) for m in values(storedA)], 2)
    @test A.mat_count[] == length(storedA)

    # 3. == avoids rematerializing shared keys in the second sparse pass
    _reset_lazy_counts!(A)
    @test spA == A
    @test A.mat_count[] == nonzero_length(A) && A.nzpairs_calls[] == 0 && A.nzkeys_calls[] == 1

    _reset_lazy_counts!(A)
    @test A == spA
    @test A.mat_count[] == nonzero_length(A) && A.nzpairs_calls[] == 0 && A.nzkeys_calls[] == 1

    _reset_lazy_counts!(A)
    _reset_lazy_counts!(A2)
    @test A == A2
    @test A.mat_count[] == nonzero_length(A) && A.nzpairs_calls[] == 0
    @test A2.mat_count[] == nonzero_length(A2) && A2.nzpairs_calls[] == 0

    A_extra_zero = _TestLazySparseBTM(
        W, storedA, vcat(extraA, [(CartesianIndex(3, 3), zeros(d, d))])
    )
    @test spA == A_extra_zero
    @test A_extra_zero.mat_count[] == nonzero_length(A_extra_zero) && A_extra_zero.nzpairs_calls[] == 0

    A_extra_nz = _TestLazySparseBTM(
        W, storedA, vcat(extraA, [(CartesianIndex(3, 3), [1.0 0.0; 0.0 0.0])])
    )
    @test spA != A_extra_nz
    @test A_extra_nz.mat_count[] == nonzero_length(A_extra_nz) && A_extra_nz.nzpairs_calls[] == 0

    # 4. tr skips off-diagonal blocks on custom lazy sparse subtypes
    _reset_lazy_counts!(A)
    @test tr(A) ≈ tr(spA)
    @test A.mat_count[] == 2 && A.nzpairs_calls[] == 0 && A.nzkeys_calls[] == 1
end
