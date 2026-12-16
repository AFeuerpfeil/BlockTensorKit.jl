# TensorOperations
# ----------------

# tensoradd!
# ----------
# `TO.tensoradd!` goes through the blockwise `_braid!` kernel in indexmanipulations.jl
function TO.tensoradd_type(
        TC, A::AbstractBlockTensorMap, ::Index2Tuple{N₁, N₂}, ::Bool
    ) where {N₁, N₂}
    S = spacetype(A)
    M = TK.similarstoragetype(A, TK.promote_permute(TC, sectortype(S)))
    return if issparse(A)
        sparseblocktensormaptype(S, N₁, N₂, M)
    else
        blocktensormaptype(S, N₁, N₂, M)
    end
end
function TO.tensoradd_type(TC, A::AdjointBlockTensorMap, pA::Index2Tuple, conjA::Bool)
    return TO.tensoradd_type(TC, A', adjointtensorindices(A, pA), !conjA)
end

# Avoid constructing `adjoint(A)` (a `BlockTensorMap{AdjointTensorMap}`) solely to query space
function TO.tensoradd_structure(
        A::AbstractBlockTensorMap, pA::Index2Tuple{N₁, N₂}, conjA::Bool
    ) where {N₁, N₂}
    return if !conjA
        TK.select(space(A), pA)
    else
        TK.select(adjoint(space(A)), adjointtensorindices(A, pA))
    end
end

function TO.tensorscalar(t::AbstractBlockTensorMap{T, S, 0, 0}) where {T, S}
    return nonzero_length(t) == 0 ? zero(T) : TO.tensorscalar(only(nonzero_values(t)))
end

# tensoralloc_contract
# --------------------
for TTA in (:AbstractTensorMap, :AbstractBlockTensorMap), TTB in (:AbstractTensorMap, :AbstractBlockTensorMap)
    TTA == TTB == :AbstractTensorMap && continue
    @eval function TO.tensorcontract_type(
            TC,
            A::$TTA, ::Index2Tuple, ::Bool,
            B::$TTB, ::Index2Tuple, ::Bool,
            ::Index2Tuple{N₁, N₂},
        ) where {N₁, N₂}
        S = TK.check_spacetype(A, B)
        TC′ = TK.promote_permute(TC, sectortype(S))
        M = TK.promote_storagetype(TK.similarstoragetype(A, TC′), TK.similarstoragetype(B, TC′))
        return if issparse(A) && issparse(B)
            sparseblocktensormaptype(S, N₁, N₂, M)
        else
            blocktensormaptype(S, N₁, N₂, M)
        end
    end
end

function similarblocktype(::Type{A}, ::Type{TT}) where {A, TT}
    return Core.Compiler.return_type(similar, Tuple{A, Type{TT}, NTuple{numind(TT), Int}})
end

# blocks are stored as the type the allocator hands out, e.g. `PtrArray`-backed temporaries
function allocated_blocktype(::Type{TT}, structure, istemp::Val, allocator) where {TT}
    V = eltype(SumSpaceIndices(structure))
    TT′ = Base.promote_op(TO.tensoralloc, Type{TT}, V, typeof(istemp), typeof(allocator))
    TA = AbstractTensorMap{scalartype(TT), spacetype(TT), numout(TT), numin(TT)}
    return typeintersect(TT′, TA)
end

function TO.tensoralloc(
        ::Type{BT}, structure::TensorMapSumSpace, istemp::Val, allocator = TO.DefaultAllocator()
    ) where {BT <: AbstractBlockTensorMap}
    TT = eltype(BT)
    C = BlockTensorMap{allocated_blocktype(TT, structure, istemp, allocator)}(
        undef_blocks, structure
    )
    map!(V -> TO.tensoralloc(TT, V, istemp, allocator), parent(C), eachspace(C))
    return C
end

# sparse tensors start out empty
function TO.tensoralloc(
        ::Type{BT}, structure::TensorMapSumSpace, istemp::Val, allocator = TO.DefaultAllocator()
    ) where {BT <: SparseBlockTensorMap}
    TT = allocated_blocktype(eltype(BT), structure, istemp, allocator)
    return SparseBlockTensorMap{TT}(
        undef_blocks, structure; istemp = istemp === Val(true)
    )
end

# sparse results allocate the blocks that will be written up front
const BlockOrAdjoint = Union{AbstractBlockTensorMap, AdjointBlockTensorMap}

_tensoralloc(ttype, structure, keys, istemp::Val, allocator) =
    TO.tensoralloc(ttype, structure, istemp, allocator)
function _tensoralloc(
        ttype::Type{<:SparseBlockTensorMap}, structure, keys, istemp::Val, allocator
    )
    C = TO.tensoralloc(ttype, structure, istemp, allocator)
    foreach(I -> haskey(C, I) || (C[I] = newblock(C, I, allocator)), keys)
    return C
end

function contract_keys(A, pA::Index2Tuple, B, pB::Index2Tuple, pAB::Index2Tuple)
    OB = NTuple{length(pB[2]), Int}
    openB = Dict{NTuple{length(pB[1]), Int}, Vector{OB}}()
    for IB in nonzero_keys(B)
        push!(get!(Vector{OB}, openB, TT.getindices(IB.I, pB[1])), TT.getindices(IB.I, pB[2]))
    end
    p = TO.linearize(pAB)
    keys = Set{CartesianIndex{length(p)}}()
    for IA in nonzero_keys(A)
        oA = TT.getindices(IA.I, pA[1])
        for oB in get(openB, TT.getindices(IA.I, pA[2]), ())
            push!(keys, CartesianIndex(TT.getindices((oA..., oB...), p)))
        end
    end
    return keys
end

function TO.tensoralloc_add(
        TC, A::BlockOrAdjoint, pA::Index2Tuple, conjA::Bool,
        istemp::Val = Val(false), allocator = TO.DefaultAllocator()
    )
    ttype = TO.tensoradd_type(TC, A, pA, conjA)
    structure = TO.tensoradd_structure(A, pA, conjA)
    if ttype <: SparseBlockTensorMap
        p = TO.linearize(pA)
        keys = (CartesianIndex(TT.getindices(I.I, p)) for I in nonzero_keys(A))
        return _tensoralloc(ttype, structure, keys, istemp, allocator)
    else
        return TO.tensoralloc(ttype, structure, istemp, allocator)
    end
end

function TO.tensoralloc_contract(
        TC, A::BlockOrAdjoint, pA::Index2Tuple, conjA::Bool,
        B::BlockOrAdjoint, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, istemp::Val = Val(false), allocator = TO.DefaultAllocator()
    )
    ttype = TO.tensorcontract_type(TC, A, pA, conjA, B, pB, conjB, pAB)
    structure = TO.tensorcontract_structure(A, pA, conjA, B, pB, conjB, pAB)
    if ttype <: SparseBlockTensorMap
        keys = contract_keys(A, pA, B, pB, pAB)
        return _tensoralloc(ttype, structure, keys, istemp, allocator)
    else
        return TO.tensoralloc(ttype, structure, istemp, allocator)
    end
end

# Native block tensor contraction keeping `conjA::Bool, conjB::Bool` as runtime flags
# rather than constructing `BlockTensorMap{AdjointTensorMap}` types.
@inline function _isblascontractable(A::AbstractBlockTensorMap, pA::Index2Tuple, conjA::Bool)
    scalartype(A) <: LinearAlgebra.BlasFloat || return false
    return conjA ? (pA[1] === domainind(A) && pA[2] === codomainind(A)) :
        (pA[1] === codomainind(A) && pA[2] === domainind(A))
end

function _block_contract_memcost(dimA, dimB, dimC, C, A, pA, conjA, B, pB, conjB, pAB)
    ipAB = TO.oindABinC(pAB, pA, pB)
    return dimA * (!_isblascontractable(A, pA, conjA) || scalartype(A) !== scalartype(C)) +
        dimB * (!_isblascontractable(B, pB, conjB) || scalartype(B) !== scalartype(C)) +
        dimC * !TO.isblasdestination(C, ipAB)
end

function _block_contraction_twistmasks(A, pA, conjA, B, pB, conjB, copyA, copyB)
    twists = map(i -> isdual(TO.tensorstructure(B, i, conjB)), pB[1])
    notwistA = map(Returns(false), TO.linearize(pA))
    notwistB = map(Returns(false), TO.linearize(pB))
    (BraidingStyle(sectortype(B)) isa Fermionic && any(twists)) || return notwistA, notwistB
    twistA = copyA ⊻ copyB ? copyA : dim(A) < dim(B)
    return twistA ? ((map(Returns(false), pA[1])..., twists...), notwistB) :
        (notwistA, (twists..., map(Returns(false), pB[2])...))
end

function _block_blas_contract!(
        C_orig::AbstractTensorMap, C::AbstractBlockTensorMap,
        A::AbstractBlockTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractBlockTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    bstyle = BraidingStyle(sectortype(C))
    bstyle isa SymmetricBraiding ||
        throw(SectorMismatch("only tensors with symmetric braiding rules can be contracted; try `@planar` instead"))
    TC = scalartype(C)

    copyA = !(_isblascontractable(A, pA, conjA) && scalartype(A) === TC)
    copyB = !(_isblascontractable(B, pB, conjB) && scalartype(B) === TC)

    twistmaskA, twistmaskB = _block_contraction_twistmasks(A, pA, conjA, B, pB, conjB, copyA, copyB)
    copyA |= any(twistmaskA)
    copyB |= any(twistmaskB)

    cp = TO.allocator_checkpoint!(allocator)

    if copyA
        Anew = TO.tensoralloc_add(TC, A, pA, conjA, Val(true), allocator)
        if any(twistmaskA)
            TK._braid!(Anew, A, pA, conjA, allind(A), twistmaskA, One(), Zero(), backend, allocator)
        else
            TO.tensoradd!(Anew, A, pA, conjA, One(), Zero(), backend, allocator)
        end
        adjA = false
        pAnew = (codomainind(Anew), domainind(Anew))
    else
        Anew = A
        adjA = conjA
        pAnew = pA
    end

    if copyB
        Bnew = TO.tensoralloc_add(TC, B, pB, conjB, Val(true), allocator)
        if any(twistmaskB)
            TK._braid!(Bnew, B, pB, conjB, allind(B), twistmaskB, One(), Zero(), backend, allocator)
        else
            TO.tensoradd!(Bnew, B, pB, conjB, One(), Zero(), backend, allocator)
        end
        adjB = false
        pBnew = (codomainind(Bnew), domainind(Bnew))
    else
        Bnew = B
        adjB = conjB
        pBnew = pB
    end

    ipAB = TO.oindABinC(pAB, pAnew, pBnew)
    copyC = (C_orig isa AdjointTensorMap) || !TO.isblasdestination(C, ipAB)

    if copyC
        N₁ = length(pAnew[1])
        pAB_triv = (ntuple(identity, N₁), ntuple(i -> N₁ + i, length(pBnew[2])))
        Cnew = TO.tensoralloc_contract(
            TC, Anew, pAnew, adjA, Bnew, pBnew, adjB, pAB_triv, Val(true), allocator
        )
        _block_mul!(Cnew, Anew, adjA, Bnew, adjB, One(), Zero())
        if C_orig isa AdjointTensorMap
            TO.tensoradd!(C_orig, Cnew, pAB, false, α, β, backend, allocator)
        else
            TO.tensoradd!(C, Cnew, pAB, false, α, β, backend, allocator)
        end
        TO.tensorfree!(Cnew, allocator)
    elseif C isa SparseBlockTensorMap
        if iszero(β)
            zerovector!(C)
            if !iszero(α)
                for I in contract_keys(Anew, pAnew, Bnew, pBnew, pAB)
                    haskey(C, I) || (C[I] = zerovector!(newblock(C, I, allocator)))
                end
            end
            _block_mul!(C, Anew, adjA, Bnew, adjB, α, One())
        else
            if !iszero(α)
                for I in contract_keys(Anew, pAnew, Bnew, pBnew, pAB)
                    haskey(C, I) || (C[I] = zerovector!(newblock(C, I, allocator)))
                end
            end
            _block_mul!(C, Anew, adjA, Bnew, adjB, α, β)
        end
    else
        _block_mul!(C, Anew, adjA, Bnew, adjB, α, β)
    end

    copyA && TO.tensorfree!(Anew, allocator)
    copyB && TO.tensorfree!(Bnew, allocator)
    TO.allocator_reset!(allocator, cp)
    return C_orig
end

function _block_contract!(
        C::AbstractTensorMap,
        A::AbstractTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, α::Number, β::Number,
        backend, allocator
    )
    length(pA[2]) == length(pB[1]) ||
        throw(IndexError("number of contracted indices does not match"))

    if A isa AdjointTensorMap
        A, pA, conjA = parent(A), adjointtensorindices(A, pA), !conjA
    end
    if B isa AdjointTensorMap
        B, pB, conjB = parent(B), adjointtensorindices(B, pB), !conjB
    end

    A′ = A isa AbstractBlockTensorMap ? A : convert(BlockTensorMap, A)
    B′ = B isa AbstractBlockTensorMap ? B : convert(BlockTensorMap, B)
    C′ = C isa AbstractBlockTensorMap ? C :
        (C isa AdjointBlockTensorMap ? parent(C) : convert(BlockTensorMap, C))

    pA′, pB′, pA″, pB″, pAB′ = TK._contract_candidates(pA, pB, pAB)
    dA, dB, dC = dim(A′), dim(B′), dim(C)

    # Note: for `C isa AdjointBlockTensorMap`, `C` is always copied (`copyC = true`) so we
    # evaluate destination cost against `C` itself.
    memcost1 = _block_contract_memcost(dA, dB, dC, C, A′, pA′, conjA, B′, pB′, conjB, pAB)
    memcost2 = _block_contract_memcost(dA, dB, dC, C, A′, pA″, conjA, B′, pB″, conjB, pAB)
    memcost3 = _block_contract_memcost(dB, dA, dC, C, B′, reverse(pB′), conjB, A′, reverse(pA′), conjA, pAB′)
    memcost4 = _block_contract_memcost(dB, dA, dC, C, B′, reverse(pB″), conjB, A′, reverse(pA″), conjA, pAB′)

    return if min(memcost1, memcost2) <= min(memcost3, memcost4)
        if memcost1 <= memcost2
            _block_blas_contract!(C, C′, A′, pA′, conjA, B′, pB′, conjB, pAB, α, β, backend, allocator)
        else
            _block_blas_contract!(C, C′, A′, pA″, conjA, B′, pB″, conjB, pAB, α, β, backend, allocator)
        end
    else
        if memcost3 <= memcost4
            _block_blas_contract!(C, C′, B′, reverse(pB′), conjB, A′, reverse(pA′), conjA, pAB′, α, β, backend, allocator)
        else
            _block_blas_contract!(C, C′, B′, reverse(pB″), conjB, A′, reverse(pA″), conjA, pAB′, α, β, backend, allocator)
        end
    end
end

for (TC, TA, TB) in Iterators.product(
        Iterators.repeated((:AbstractTensorMap, :BlockOrAdjoint), 3)...
    )
    (:BlockOrAdjoint ∉ (TC, TA, TB)) && continue
    @eval function TO.tensorcontract!(
            C::$TC,
            A::$TA, pA::Index2Tuple, conjA::Bool,
            B::$TB, pB::Index2Tuple, conjB::Bool,
            pAB::Index2Tuple, α::Number, β::Number, backend, allocator
        )
        pAB′ = TK._canonicalize(pAB, C)
        @boundscheck TK.spacecheck_contract(C, A, pA, conjA, B, pB, conjB, pAB′)
        return _block_contract!(C, A, pA, conjA, B, pB, conjB, pAB′, α, β, backend, allocator)
    end
    @eval function TK.contract!(
            C::$TC,
            A::$TA, pA::Index2Tuple,
            B::$TB, pB::Index2Tuple,
            pAB::Index2Tuple, α::Number, β::Number, backend, allocator
        )
        return _block_contract!(C, A, pA, false, B, pB, false, pAB, α, β, backend, allocator)
    end
end

# tensorfree!
# -----------
function TO.tensorfree!(t::BlockTensorMap, allocator = TO.DefaultAllocator())
    foreach(Base.Fix2(TO.tensorfree!, allocator), parent(t))
    return nothing
end
function TO.tensorfree!(t::SparseBlockTensorMap, allocator = TO.DefaultAllocator())
    istemp(t) && foreach(Base.Fix2(TO.tensorfree!, allocator), nonzero_values(t))
    return nothing
end

function TK.trace_permute!(
        tdst::AbstractBlockTensorMap,
        tsrc::AbstractBlockTensorMap,
        (p₁, p₂)::Index2Tuple,
        (q₁, q₂)::Index2Tuple,
        α::Number, β::Number,
        backend::AbstractBackend = TO.DefaultBackend(),
    )
    # some input checks
    TK.check_spacetype(tdst, tsrc)
    if !(BraidingStyle(sectortype(tdst)) isa SymmetricBraiding)
        throw(
            SectorMismatch(
                "only tensors with symmetric braiding rules can be contracted; try `@planar` instead",
            ),
        )
    end
    (N₃ = length(q₁)) == length(q₂) ||
        throw(IndexError("number of trace indices does not match"))

    @boundscheck begin
        space(tdst) == TK.select(space(tsrc), (p₁, p₂)) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    tdst = $(codomain(tdst))←$(domain(tdst)), p₁ = $(p₁), p₂ = $(p₂)"))
        all(i -> space(tsrc, q₁[i]) == dual(space(tsrc, q₂[i])), 1:N₃) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    q₁ = $(q₁), q₂ = $(q₂)"))
    end

    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    isone(β) || (iszero(β) ? zerovector!(tdst) : scale!(tdst, β))
    @inbounds for (Isrc, vsrc) in nonzero_pairs(tsrc)
        TT.getindices(Isrc.I, q₁) == TT.getindices(Isrc.I, q₂) || continue
        Idst = CartesianIndex(TT.getindices(Isrc.I, (p₁..., p₂...)))
        _addblock!(tdst, Idst, one(TC)) do c, γ
            TensorKit.trace_permute!(c, vsrc, (p₁, p₂), (q₁, q₂), α′, γ, backend)
        end
    end
    return tdst
end

# TensorKit's `planartrace!` only goes through `trace_permute!` for bosonic sectors, the others
# write into the subblocks of `tdst`, which loses what belongs to blocks a sparse `tdst` doesn't have
function TK.planartrace!(
        tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap,
        (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple,
        α::Number, β::Number, backend, allocator
    )
    TK.check_spacetype(tdst, tsrc)
    (N₃ = length(q₁)) == length(q₂) ||
        throw(IndexError("number of trace indices does not match"))

    @boundscheck begin
        space(tdst) == TK.select(space(tsrc), (p₁, p₂)) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    tdst = $(codomain(tdst))←$(domain(tdst)), p₁ = $(p₁), p₂ = $(p₂)"))
        all(i -> space(tsrc, q₁[i]) == dual(space(tsrc, q₂[i])), 1:N₃) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    q₁ = $(q₁), q₂ = $(q₂)"))
    end

    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    isone(β) || (iszero(β) ? zerovector!(tdst) : scale!(tdst, β))
    @inbounds for (Isrc, vsrc) in nonzero_pairs(tsrc)
        TT.getindices(Isrc.I, q₁) == TT.getindices(Isrc.I, q₂) || continue
        Idst = CartesianIndex(TT.getindices(Isrc.I, (p₁..., p₂...)))
        _addblock!(tdst, Idst, one(TC), allocator) do c, γ
            TK.planartrace!(c, vsrc, (p₁, p₂), (q₁, q₂), α′, γ, backend, allocator)
        end
    end
    return tdst
end

# PlanarOperations
# ----------------

function TK.BraidingTensor(
        V1::SumSpace{S}, V2::SumSpace{S}, adjoint::Bool = false
    ) where {S}
    T = BraidingStyle(sectortype(S)) isa SymmetricBraiding ? Float64 : ComplexF64
    return TK.BraidingTensor{T, S}(V1, V2, adjoint)
end

function TK.BraidingTensor{T, S}(
        V1::SumSpace{S}, V2::SumSpace{S}, adjoint::Bool = false
    ) where {T, S}
    τtype = TK.braidingtensortype(S, T)
    return τtype(V1, V2, adjoint)
end
function TK.BraidingTensor{T, S, A}(
        V1::SumSpace{S}, V2::SumSpace{S}, adjoint::Bool = false
    ) where {T, S, A}
    τtype = BraidingTensor{T, S, A}
    cod, dom = adjoint ? (V1 ⊗ V2, V2 ⊗ V1) : (V2 ⊗ V1, V1 ⊗ V2)
    tdst = SparseBlockTensorMap{τtype}(undef, cod, dom)
    Vs = eachspace(tdst)
    @inbounds for I in CartesianIndices(tdst)
        if I[1] == I[4] && I[2] == I[3]
            V = Vs[I]
            tdst[I] = adjoint ? τtype(V[1], V[2], true) : τtype(V[2], V[1], false)
        end
    end
    return tdst
end

TK.braidingtensortype(::Type{SumSpace{S}}, ::Type{TorA}) where {S <: IndexSpace, TorA} =
    TK.braidingtensortype(S, TorA)

# TODO: remove once proper promotion rules in TensorKit are in place
TK.BraidingTensor{T, S, A}(V1::S, V2::SumSpace{S}, adjoint::Bool = false) where {T, S, A} =
    BraidingTensor{T, S, A}(promote(V1, V2)..., adjoint)
TK.BraidingTensor{T, S, A}(V1::SumSpace{S}, V2::S, adjoint::Bool = false) where {T, S, A} =
    BraidingTensor{T, S, A}(promote(V1, V2)..., adjoint)
