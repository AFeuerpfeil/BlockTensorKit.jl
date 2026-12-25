# Linear Algebra
# --------------
Base.:(+)(t::AbstractBlockTensorMap, t2::AbstractBlockTensorMap) = add(t, t2)
function Base.:(-)(t::AbstractBlockTensorMap, t2::AbstractBlockTensorMap)
    return add(t, t2, -one(scalartype(t)))
end
Base.:(*)(t::AbstractBlockTensorMap, α::Number) = scale(t, α)
Base.:(*)(α::Number, t::AbstractBlockTensorMap) = scale(t, α)
Base.:(/)(t::AbstractBlockTensorMap, α::Number) = scale(t, inv(α))
Base.:(\)(α::Number, t::AbstractBlockTensorMap) = scale(t, inv(α))

for TA in (:AbstractBlockTensorMap, :(TK.DiagonalTensorMap), :(TK.AdjointTensorMap), :TensorMap),
        TB in (:AbstractBlockTensorMap, :(TK.DiagonalTensorMap), :(TK.AdjointTensorMap), :TensorMap)
    (TA === :AbstractBlockTensorMap || TB === :AbstractBlockTensorMap) || continue
    @eval function TK.compose_dest(A::$TA, B::$TB)
        S = TK.check_spacetype(A, B)
        TC = TO.promote_contract(scalartype(A), scalartype(B), One)
        M = TK.promote_storagetype(TK.similarstoragetype(A, TC), TK.similarstoragetype(B, TC))
        TTC = if issparse(A) && issparse(B)
            sparseblocktensormaptype(S, numout(A), numin(B), M)
        else
            blocktensormaptype(S, numout(A), numin(B), M)
        end
        structure = codomain(A) ← domain(B)
        return TO.tensoralloc(TTC, structure, Val(false))
    end
end

@noinline function _check_mul_spaces(VC, VA, VB)
    compose(VA, VB) == VC ||
        throw(SpaceMismatch(lazy"$VC ≠ $VA * $VB"))
    return nothing
end

# Rank- and adjoint-erased 2D block descriptor for fast CPU + GPU contraction kernels.
# Erases (N₁, N₂, S, AdjointTensorMap) so inner loops and `Base.Sort` compile once per
# `(storage, sector, scalartype)` instead of once per rank/adjoint combination.
const _FlatLeaf = Union{
    TensorMap,
    AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, <:TensorMap},
}

struct _FlatBlock{A, BS}
    data::A
    bs::BS
    adj::Bool
end

@inline function _flat_bs(t::TensorMap)
    if sectortype(t) === Trivial
        return (dim(codomain(t)), dim(domain(t)))
    else
        return TK.blockstructure(space(t))
    end
end

@inline _flatblock(t::TensorMap, adj::Bool = false) =
    _FlatBlock(t.data, _flat_bs(t), adj)
@inline function _flatblock(
        t::AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, <:TensorMap}, adj::Bool = false
    )
    p = parent(t)
    return _FlatBlock(p.data, _flat_bs(p), !adj)
end

@inline function _can_flat_mul(
        C::AbstractBlockTensorMap, A::AbstractBlockTensorMap, B::AbstractBlockTensorMap, α::Number
    )
    TC = scalartype(C)
    return TC <: LinearAlgebra.BlasFloat &&
        scalartype(A) === TC &&
        scalartype(B) === TC &&
        (α isa Real || α isa One || α isa Zero || TC <: Complex) &&
        eltype(C) <: _FlatLeaf &&
        eltype(A) <: _FlatLeaf &&
        eltype(B) <: _FlatLeaf
end

@inline function _matmul_adj!(MC, MA, adjA::Bool, MB, adjB::Bool, α, β)
    if adjA
        if adjB
            mul!(MC, adjoint(MA), adjoint(MB), α, β)
        else
            mul!(MC, adjoint(MA), MB, α, β)
        end
    else
        if adjB
            mul!(MC, MA, adjoint(MB), α, β)
        else
            mul!(MC, MA, MB, α, β)
        end
    end
    return nothing
end

@inline function _sector_gemm!(
        c::_FlatBlock{AC, Tuple{Int, Int}},
        a::_FlatBlock{AA, Tuple{Int, Int}},
        b::_FlatBlock{AB, Tuple{Int, Int}},
        α::TC,
    ) where {AC, AA, AB, TC}
    if c.adj
        return _sector_gemm!(
            _FlatBlock(c.data, c.bs, false),
            _FlatBlock(b.data, b.bs, !b.adj),
            _FlatBlock(a.data, a.bs, !a.adj),
            conj(α),
        )
    end
    (c.bs[1] == 0 || c.bs[2] == 0 || a.bs[1] == 0 || a.bs[2] == 0 || b.bs[1] == 0 || b.bs[2] == 0) &&
        return nothing
    MC = reshape(c.data, c.bs)
    try
        MA = reshape(a.data, a.bs)
        try
            MB = reshape(b.data, b.bs)
            try
                _matmul_adj!(MC, MA, a.adj, MB, b.adj, α, one(TC))
            finally
                TK._release_blockview!(MB)
            end
        finally
            TK._release_blockview!(MA)
        end
    finally
        TK._release_blockview!(MC)
    end
    return nothing
end

function _sector_gemm!(
        c::_FlatBlock{AC, BS},
        a::_FlatBlock{AA, BS},
        b::_FlatBlock{AB, BS},
        α::TC,
    ) where {AC, AA, AB, BS, TC}
    if c.adj
        return _sector_gemm!(
            _FlatBlock(c.data, c.bs, false),
            _FlatBlock(b.data, b.bs, !b.adj),
            _FlatBlock(a.data, a.bs, !a.adj),
            conj(α),
        )
    end
    @static if isdefined(TK, :_dense_block_mul!)
        # Delegate to TensorKit._dense_block_mul! so GPU backends (TensorKitCUDAExt)
        # automatically accelerate symmetric BlockTensorMap / SparseBlockTensorMap GEMMs.
        return TK._dense_block_mul!(
            c.data, c.bs, a.data, a.bs, a.adj, b.data, b.bs, b.adj, α, one(TC)
        )
    else
        pC = pairs(c.bs)
        pA = pairs(a.bs)
        pB = pairs(b.bs)
        nextC = iterate(pC)
        nextA = iterate(pA)
        nextB = iterate(pB)
        β = one(TC)
        @inbounds while !isnothing(nextC) && !isnothing(nextA) && !isnothing(nextB)
            (cC, (szC, rC)), stateC = nextC
            (cA, (szA, rA)), stateA = nextA
            (cB, (szB, rB)), stateB = nextB
            if cA == cC && cB == cC
                MC = TK._make_block_mat(c.data, rC, szC)
                try
                    MA = TK._make_block_mat(a.data, rA, szA)
                    try
                        MB = TK._make_block_mat(b.data, rB, szB)
                        try
                            _matmul_adj!(MC, MA, a.adj, MB, b.adj, α, β)
                        finally
                            TK._release_blockview!(MB)
                        end
                    finally
                        TK._release_blockview!(MA)
                    end
                finally
                    TK._release_blockview!(MC)
                end
                nextA = iterate(pA, stateA)
                nextB = iterate(pB, stateB)
                nextC = iterate(pC, stateC)
            elseif cA < cC
                nextA = iterate(pA, stateA)
            elseif cB < cC
                nextB = iterate(pB, stateB)
            else
                nextC = iterate(pC, stateC)
            end
        end
        return nothing
    end
end

@inline function _mat_dims(t::AbstractBlockTensorMap)
    sz = size(t)
    m = prod(TT.getindices(sz, codomainind(t)); init = 1)
    n = prod(TT.getindices(sz, domainind(t)); init = 1)
    return m, n
end

function _pack_flat_dense(t::BlockTensorMap, adj::Bool = false)
    m, n = _mat_dims(t)
    src = reshape(parent(t), (m, n))
    b11 = _flatblock(src[1, 1], adj)
    FB = typeof(b11)
    if adj
        out = Matrix{FB}(undef, n, m)
        @inbounds for j in 1:n, i in 1:m
            out[j, i] = _flatblock(src[i, j], true)
        end
        return out
    else
        out = Matrix{FB}(undef, m, n)
        @inbounds for j in 1:n, i in 1:m
            out[i, j] = _flatblock(src[i, j], false)
        end
        return out
    end
end

function _pack_flat_entries(t::AbstractBlockTensorMap, contract_codomain::Bool, adj::Bool)
    sz = size(t)
    lin_cod = LinearIndices(TT.getindices(sz, codomainind(t)))
    lin_dom = LinearIndices(TT.getindices(sz, domainind(t)))
    first_pair = first(nonzero_pairs(t))
    FB = typeof(_flatblock(last(first_pair), adj))
    entries = Vector{Tuple{Int, Int, FB}}(undef, nonzero_length(t))
    idx = 0
    @inbounds for (I, v) in nonzero_pairs(t)
        idx += 1
        r = lin_cod[TT.getindices(I.I, codomainind(t))...]
        c = lin_dom[TT.getindices(I.I, domainind(t))...]
        k, o = contract_codomain ? (r, c) : (c, r)
        entries[idx] = (k, o, _flatblock(v, adj))
    end
    return entries
end

@noinline function _flat_dense_mul!(
        flatC::Matrix{_FlatBlock{AC, BS}},
        flatA::Matrix{_FlatBlock{AA, BS}},
        flatB::Matrix{_FlatBlock{AB, BS}},
        α::TC,
    ) where {AC, AA, AB, BS, TC}
    mC, nC = size(flatC)
    K = size(flatA, 2)
    @inbounds for j in 1:nC, k in 1:K
        b = flatB[k, j]
        for i in 1:mC
            _sector_gemm!(flatC[i, j], flatA[i, k], b, α)
        end
    end
    return nothing
end

@noinline function _flat_sparse_to_dense_mul!(
        flatC::Matrix{_FlatBlock{AC, BS}},
        entriesA::Vector{Tuple{Int, Int, _FlatBlock{AA, BS}}},
        entriesB::Vector{Tuple{Int, Int, _FlatBlock{AB, BS}}},
        α::TC,
    ) where {AC, AA, AB, BS, TC}
    sort!(entriesA; by = first)
    sort!(entriesB; by = first)
    nA, nB = length(entriesA), length(entriesB)
    iA = iB = 1
    @inbounds while iA <= nA && iB <= nB
        kA = entriesA[iA][1]
        kB = entriesB[iB][1]
        if kA == kB
            jA = iA
            while jA < nA && entriesA[jA + 1][1] == kA
                jA += 1
            end
            jB = iB
            while jB < nB && entriesB[jB + 1][1] == kB
                jB += 1
            end
            for pB in iB:jB
                _, col, blkB = entriesB[pB]
                for pA in iA:jA
                    _, row, blkA = entriesA[pA]
                    _sector_gemm!(flatC[row, col], blkA, blkB, α)
                end
            end
            iA = jA + 1
            iB = jB + 1
        elseif kA < kB
            iA += 1
        else
            iB += 1
        end
    end
    return nothing
end

@noinline function _flat_sparse_output_lins(
        entriesA::Vector{Tuple{Int, Int, _FlatBlock{AA, BS}}},
        entriesB::Vector{Tuple{Int, Int, _FlatBlock{AB, BS}}},
        mC::Int,
    ) where {AA, AB, BS}
    sort!(entriesA; by = first)
    sort!(entriesB; by = first)
    lins = Set{Int}()
    nA, nB = length(entriesA), length(entriesB)
    iA = iB = 1
    @inbounds while iA <= nA && iB <= nB
        kA = entriesA[iA][1]
        kB = entriesB[iB][1]
        if kA == kB
            jA = iA
            while jA < nA && entriesA[jA + 1][1] == kA
                jA += 1
            end
            jB = iB
            while jB < nB && entriesB[jB + 1][1] == kB
                jB += 1
            end
            for pB in iB:jB
                col = entriesB[pB][2]
                col_off = (col - 1) * mC
                for pA in iA:jA
                    row = entriesA[pA][2]
                    push!(lins, row + col_off)
                end
            end
            iA = jA + 1
            iB = jB + 1
        elseif kA < kB
            iA += 1
        else
            iB += 1
        end
    end
    return lins
end

@noinline function _flat_sparse_to_sparse_mul!(
        flatC::Dict{Int, _FlatBlock{AC, BS}},
        entriesA::Vector{Tuple{Int, Int, _FlatBlock{AA, BS}}},
        entriesB::Vector{Tuple{Int, Int, _FlatBlock{AB, BS}}},
        mC::Int,
        α::TC,
    ) where {AC, AA, AB, BS, TC}
    nA, nB = length(entriesA), length(entriesB)
    iA = iB = 1
    @inbounds while iA <= nA && iB <= nB
        kA = entriesA[iA][1]
        kB = entriesB[iB][1]
        if kA == kB
            jA = iA
            while jA < nA && entriesA[jA + 1][1] == kA
                jA += 1
            end
            jB = iB
            while jB < nB && entriesB[jB + 1][1] == kB
                jB += 1
            end
            for pB in iB:jB
                _, col, blkB = entriesB[pB]
                col_off = (col - 1) * mC
                for pA in iA:jA
                    _, row, blkA = entriesA[pA]
                    _sector_gemm!(flatC[row + col_off], blkA, blkB, α)
                end
            end
            iA = jA + 1
            iB = jB + 1
        elseif kA < kB
            iA += 1
        else
            iB += 1
        end
    end
    return nothing
end

function _flat_block_mul!(
        C::AbstractBlockTensorMap,
        A::AbstractBlockTensorMap, adjA::Bool,
        B::AbstractBlockTensorMap, adjB::Bool,
        α_raw::Number,
    )
    (nonzero_length(A) == 0 || nonzero_length(B) == 0 || length(C) == 0) && return C
    TC = scalartype(C)
    α = α_raw isa One ? one(TC) : (α_raw isa Zero ? zero(TC) : convert(TC, α_raw))
    if C isa BlockTensorMap && A isa BlockTensorMap && B isa BlockTensorMap
        flatC = _pack_flat_dense(C, false)
        flatA = _pack_flat_dense(A, adjA)
        flatB = _pack_flat_dense(B, adjB)
        _flat_dense_mul!(flatC, flatA, flatB, α)
        return C
    end
    entriesA = _pack_flat_entries(A, adjA, adjA)
    entriesB = _pack_flat_entries(B, !adjB, adjB)
    if C isa BlockTensorMap
        flatC = _pack_flat_dense(C, false)
        _flat_sparse_to_dense_mul!(flatC, entriesA, entriesB, α)
        return C
    end
    mC, _ = _mat_dims(C)
    out_lins = _flat_sparse_output_lins(entriesA, entriesB, mC)
    isempty(out_lins) && return C
    cartC = CartesianIndices(size(C))
    first_lin = first(out_lins)
    IC1 = cartC[first_lin]
    cblk1 = if haskey(C, IC1)
        C[IC1]
    else
        b = zerovector!(newblock(C, IC1))
        C[IC1] = b
        b
    end
    fb1 = _flatblock(cblk1, false)
    flatC = Dict{Int, typeof(fb1)}()
    sizehint!(flatC, length(out_lins))
    flatC[first_lin] = fb1
    for lin in out_lins
        lin == first_lin && continue
        IC = cartC[lin]
        cblk = if haskey(C, IC)
            C[IC]
        else
            b = zerovector!(newblock(C, IC))
            C[IC] = b
            b
        end
        flatC[lin] = _flatblock(cblk, false)
    end
    _flat_sparse_to_sparse_mul!(flatC, entriesA, entriesB, mC, α)
    return C
end

struct _SelectKey{P}
    inds::P
end
@inline (f::_SelectKey)(I::CartesianIndex) = CartesianIndex(TT.getindices(I.I, f.inds))

# Generic fallback for `BraidingTensor` / non-`BlasFloat` / mixed scalars / abstract eltypes
@noinline function _generic_block_mul!(
        C::AbstractBlockTensorMap,
        A::AbstractBlockTensorMap, adjA::Bool,
        B::AbstractBlockTensorMap, adjB::Bool,
        α::Number,
    )
    (nonzero_length(A) == 0 || nonzero_length(B) == 0) && return C
    codA = adjA ? domainind(A) : codomainind(A)
    domA = adjA ? codomainind(A) : domainind(A)
    codB = adjB ? domainind(B) : codomainind(B)
    domB = adjB ? codomainind(B) : domainind(B)

    selA = _SelectKey(domA)
    selB = _SelectKey(codB)
    keysA = sort!(vec(collect(nonzero_keys(A))); by = selA)
    keysB = sort!(vec(collect(nonzero_keys(B))); by = selB)

    iA = iB = 1
    @inbounds while iA <= length(keysA) && iB <= length(keysB)
        IAc = selA(keysA[iA])
        IBc = selB(keysB[iB])
        if IAc == IBc
            Ic = IAc
            jA = iA
            while jA < length(keysA) && selA(keysA[jA + 1]) == Ic
                jA += 1
            end
            jB = iB
            while jB < length(keysB) && selB(keysB[jB + 1]) == Ic
                jB += 1
            end
            for kA in iA:jA
                IA = keysA[kA]
                IAo = CartesianIndex(TT.getindices(IA.I, codA))
                vA = adjA ? adjoint(A[IA]) : A[IA]
                for kB in iB:jB
                    IB = keysB[kB]
                    IBo = CartesianIndex(TT.getindices(IB.I, domB))
                    vB = adjB ? adjoint(B[IB]) : B[IB]
                    IC = CartesianIndex(IAo, IBo)
                    increasemulindex!(C, vA, vB, α, One(), IC)
                end
            end
            iA = jA + 1
            iB = jB + 1
        elseif IAc < IBc
            iA += 1
        else
            iB += 1
        end
    end
    return C
end

function _block_mul!(
        C::AbstractBlockTensorMap,
        A::AbstractBlockTensorMap, adjA::Bool,
        B::AbstractBlockTensorMap, adjB::Bool,
        α::Number, β::Number,
    )
    VA = adjA ? adjoint(space(A)) : space(A)
    VB = adjB ? adjoint(space(B)) : space(B)
    _check_mul_spaces(space(C), VA, VB)

    if iszero(β)
        zerovector!(C)
    elseif !isone(β)
        scale!(C, β)
    end
    iszero(α) && return C

    α′ = _norm_alpha(scalartype(C), α)
    if _can_flat_mul(C, A, B, α′)
        return _flat_block_mul!(C, A, adjA, B, adjB, α′)
    end
    return _generic_block_mul!(C, A, adjA, B, adjB, α′)
end

function LinearAlgebra.mul!(
        C::AbstractBlockTensorMap, A::AbstractBlockTensorMap, B::AbstractBlockTensorMap,
        α::Number, β::Number,
    )
    return _block_mul!(C, A, false, B, false, α, β)
end

@noinline function increasemulindex!(
        C::AbstractBlockTensorMap, A::AbstractTensorMap, B::AbstractTensorMap,
        α::Number, β::Number, I,
    )
    return if haskey(C, I)
        C[I] = _mul!!(C[I], A, B, α, β)
    elseif istemp(C)
        C[I] = _mul!!(newblock(C, I), A, B, α, Zero())
    else
        C[I] = _mul!!(nothing, A, B, α, β)
    end
end

_mul!!(::Nothing, A, B, α::Number, β::Number) = scale!!(A * B, α)
_mul!!(C, A, B, α::Number, β::Number) = add!!(C, A * B, α, β)
const _TM_CAN_MUL = Union{
    TensorMap, AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, <:TensorMap}, BraidingTensor,
}
function _mul!!(C::_TM_CAN_MUL, A::_TM_CAN_MUL, B::_TM_CAN_MUL, α::Number, β::Number)
    return mul!(C, A, B, _blasscalar(α), _blasscalar(β))
end

# `LinearAlgebra` cannot handle `One`/`Zero`, which carry the same meaning as `true`/`false`
# TODO: remove once `VectorInterface` implements the full `Number` interface for these
_blasscalar(α::Number) = α
_blasscalar(::One) = true
_blasscalar(::Zero) = false
# TODO: optimize other implementations

# ensure that mixes with AbstractBlockTensorMap and AbstractTensorMap behave as expected:
for (TC, TA, TB) in Iterators.product(
        Iterators.repeated((:AbstractTensorMap, :AbstractBlockTensorMap), 3)...
    )
    (:AbstractBlockTensorMap ∉ (TC, TA, TB) || all(==(:AbstractBlockTensorMap), (TC, TA, TB))) && continue
    @eval @noinline function LinearAlgebra.mul!(
            @nospecialize(C::$TC), @nospecialize(A::$TA), @nospecialize(B::$TB),
            @nospecialize(α::Number), @nospecialize(β::Number),
        )
        A′ = A isa AbstractBlockTensorMap ? A : convert(BlockTensorMap, A)
        B′ = B isa AbstractBlockTensorMap ? B : convert(BlockTensorMap, B)
        if C isa AbstractBlockTensorMap
            return mul!(C, A′, B′, α, β)
        else
            C′ = convert(BlockTensorMap, C)
            C′ = mul!(C′, A′, B′, α, β)
            return only(C′)
        end
    end
end

function LinearAlgebra.norm(tA::AbstractBlockTensorMap, p::Real = 2)
    vals = nonzero_values(tA)
    isempty(vals) && return norm(zero(scalartype(tA)), p)
    return LinearAlgebra.norm(map(Base.Fix2(norm, p), vals), p)
end

function Base.:(==)(t1::AbstractBlockTensorMap, t2::AbstractBlockTensorMap)
    space(t1) == space(t2) || return false
    for I in nonzero_keys(t1)
        v1 = t1[I]
        (haskey(t2, I) ? v1 == t2[I] : iszero(norm(v1))) || return false
    end
    if issparse(t1)
        for I in nonzero_keys(t2)
            haskey(t1, I) || iszero(norm(t2[I])) || return false
        end
    end
    return true
end

function LinearAlgebra.tr(t::AbstractBlockTensorMap)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("Trace of a tensor only exist when domain == codomain"))
    s = zero(scalartype(t)) * zero(TK.dimscalartype(sectortype(t)))
    for I in nonzero_keys(t)
        TT.getindices(I.I, codomainind(t)) == TT.getindices(I.I, domainind(t)) && (s += tr(t[I]))
    end
    return s
end

for f in (:real, :imag)
    @eval function Base.$f(t::AbstractBlockTensorMap)
        if isreal(sectortype(spacetype(t)))
            TT = Base.promote_op($f, eltype(t))
            t′ = similar(t, TT)
            @inbounds for (k, v) in nonzero_pairs(t)
                t′[k] = $f(v)
            end
            return t′
        else
            msg = "`$f` has not been implemented for `BlockTensorMap{$(spacetype(t))}`."
            throw(ArgumentError(msg))
        end
    end
end

function TK.:(⊗)(t1::AbstractBlockTensorMap, t2::AbstractBlockTensorMap)
    (S = spacetype(t1)) === spacetype(t2) ||
        throw(SpaceMismatch("spacetype(t1) ≠ spacetype(t2)"))
    pA = ((codomainind(t1)..., TT.reverse(domainind(t1))...), ())
    pB = ((), (codomainind(t2)..., TT.reverse(domainind(t2))...))
    pAB = (
        (codomainind(t1)..., (codomainind(t2) .+ numind(t1))...),
        (
            TT.reverse(domainind(t1) .+ numout(t1))...,
            TT.reverse(domainind(t2) .+ (numind(t1) + numout(t2)))...,
        ),
    )
    return tensorproduct(t1, pA, false, t2, pB, false, pAB)
end

function LinearAlgebra.isposdef!(t::AbstractBlockTensorMap)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("`isposdef` requires domain and codomain to be the same"))
    InnerProductStyle(spacetype(t)) === EuclideanInnerProduct() || return false
    for c in blocksectors(t)
        b = TK._blockview(t, c)
        try
            isposdef!(b) || return false
        finally
            TK._blockview_releasable(t) && TK._release_blockview!(b)
        end
    end
    return true
end

function LinearAlgebra.lmul!(D::DiagonalTensorMap, t::AbstractBlockTensorMap)
    domain(D) == codomain(t) || throw(SpaceMismatch())
    TK._foreachblock(t, D) do _, (tblock, Dblock)
        tblock′ = lmul!(Dblock, copy_dense!(similar_dense(tblock), tblock))
        tblock === tblock′ || copy_blocks!(tblock, tblock′)
        return nothing
    end
    return t
end

function LinearAlgebra.rmul!(t::AbstractBlockTensorMap, D::DiagonalTensorMap)
    codomain(D) == domain(t) || throw(SpaceMismatch())
    TK._foreachblock(t, D) do _, (tblock, Dblock)
        tblock′ = rmul!(copy_dense!(similar_dense(tblock), tblock), Dblock)
        tblock === tblock′ || copy_blocks!(tblock, tblock′)
        return nothing
    end
    return t
end
