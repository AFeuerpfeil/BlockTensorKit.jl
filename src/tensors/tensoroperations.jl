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
function TO.tensoradd_structure(A::AdjointBlockTensorMap, pA::Index2Tuple, conjA::Bool)
    return TO.tensoradd_structure(parent(A), adjointtensorindices(A, pA), !conjA)
end

# Fallback method kept untyped to avoid Julia 1.13+ MethodTable backedge explosion.
@inline _unwrap_conj(t, p, c) = (t, p, c)
@inline function _unwrap_conj(t::AdjointTensorMap, p::Index2Tuple, c::Bool)
    return (parent(t), adjointtensorindices(t, p), !c)
end

const BlockOrAdjoint = Union{AbstractBlockTensorMap, AdjointBlockTensorMap}

for (TC, TA) in Iterators.product(
        (:AbstractTensorMap, :BlockOrAdjoint),
        (:AbstractTensorMap, :BlockOrAdjoint),
    )
    (:BlockOrAdjoint ∉ (TC, TA)) && continue
    @eval function TO.tensoradd!(
            C::$TC, A::$TA, pA::Index2Tuple, conjA::Bool,
            α::Number, β::Number, backend, allocator
        )
        tdst, tsrc, p, _, conjA′, α′, β′ = TK.unwrap_adjoints(
            C, A, TK._canonicalize(pA, C), nothing, conjA, α, β
        )
        TC′ = scalartype(tdst)
        TK._braid!(
            tdst, tsrc, p, conjA′, allind(tsrc), TK._notwist(tdst),
            _norm_alpha(TC′, α′), _norm_beta(TC′, β′), backend, allocator
        )
        return C
    end
end

function TO.tensorscalar(t::AbstractBlockTensorMap{T, S, 0, 0}) where {T, S}
    return nonzero_length(t) == 0 ? zero(T) : TO.tensorscalar(only(nonzero_values(t)))
end

# tensoralloc_contract
# --------------------
for TTA in (:AbstractTensorMap, :BlockOrAdjoint), TTB in (:AbstractTensorMap, :BlockOrAdjoint)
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

function _free_block_range!(blocks::AbstractArray, hi::Int, lo::Int, allocator)
    hi < lo && return nothing
    first_err = nothing
    for i in hi:-1:lo
        try
            TO.tensorfree!(@inbounds(blocks[i]), allocator)
        catch e
            first_err === nothing && (first_err = e)
        end
    end
    first_err === nothing || throw(first_err)
    return nothing
end

function _free_blocks!(itr, allocator)
    first_err = nothing
    for b in itr
        try
            TO.tensorfree!(b, allocator)
        catch e
            first_err === nothing && (first_err = e)
        end
    end
    first_err === nothing || throw(first_err)
    return nothing
end

# Free already-allocated blocks if a subsequent block allocation throws.
# `_free_block_range!` frees iteratively so large tensors cannot overflow the stack,
# and only overrides the original allocation error if a `tensorfree!` call itself throws.
function TO.tensoralloc(
        ::Type{BT}, structure::TensorMapSumSpace, istemp::Val, allocator = TO.DefaultAllocator()
    ) where {BT <: AbstractBlockTensorMap}
    TT = eltype(BT)
    C = BlockTensorMap{allocated_blocktype(TT, structure, istemp, allocator)}(
        undef_blocks, structure
    )
    if istemp === Val(true)
        blocks = parent(C)
        spaces = eachspace(C)
        cart = CartesianIndices(blocks)
        nalloc = 0
        try
            for i in eachindex(IndexLinear(), blocks)
                @inbounds blocks[i] = TO.tensoralloc(TT, spaces[cart[i]], istemp, allocator)
                nalloc = i
            end
        catch
            _free_block_range!(blocks, nalloc, 1, allocator)
            rethrow()
        end
    else
        map!(V -> TO.tensoralloc(TT, V, istemp, allocator), parent(C), eachspace(C))
    end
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
_tensoralloc(ttype, structure, keys, istemp::Val, allocator) =
    TO.tensoralloc(ttype, structure, istemp, allocator)
function _tensoralloc(
        ttype::Type{<:SparseBlockTensorMap}, structure, keys, istemp::Val, allocator
    )
    C = TO.tensoralloc(ttype, structure, istemp, allocator)
    sizehint!(C.data, length(keys))
    if istemp === Val(true)
        try
            for I in keys
                # `keys` is a `Set` from `contract_keys`, so entries are unique
                _set_newblock!(identity, C, I, allocator)
            end
        catch
            TO.tensorfree!(C, allocator)
            rethrow()
        end
    else
        for I in keys
            C[I] = newblock(C, I, allocator)
        end
    end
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

function _tensoralloc_add(
        TC, A::AbstractBlockTensorMap, pA::Index2Tuple, conjA::Bool,
        istemp::Val, allocator
    )
    ttype = TO.tensoradd_type(TC, A, pA, conjA)
    structure = TO.tensoradd_structure(A, pA, conjA)
    if ttype <: SparseBlockTensorMap
        C = TO.tensoralloc(ttype, structure, istemp, allocator)
        sizehint!(C.data, nonzero_length(A))
        p = TO.linearize(pA)
        if istemp === Val(true)
            try
                for I in nonzero_keys(A)
                    J = CartesianIndex(TT.getindices(I.I, p))
                    # `p` may drop traced legs, so distinct `I` can map to the same `J`.
                    haskey(C, J) || _set_newblock!(identity, C, J, allocator)
                end
            catch
                TO.tensorfree!(C, allocator)
                rethrow()
            end
        else
            for I in nonzero_keys(A)
                J = CartesianIndex(TT.getindices(I.I, p))
                haskey(C, J) || (C[J] = newblock(C, J, allocator))
            end
        end
        return C
    else
        return TO.tensoralloc(ttype, structure, istemp, allocator)
    end
end

function TO.tensoralloc_add(
        TC, A::BlockOrAdjoint, pA::Index2Tuple, conjA::Bool,
        istemp::Val = Val(false), allocator = TO.DefaultAllocator()
    )
    A′, pA′, conjA′ = _unwrap_conj(A, pA, conjA)
    return _tensoralloc_add(TC, A′, pA′, conjA′, istemp, allocator)
end

function _tensoralloc_contract(
        TC, A::AbstractBlockTensorMap, pA::Index2Tuple, conjA::Bool,
        B::AbstractBlockTensorMap, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, istemp::Val, allocator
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

function TO.tensoralloc_contract(
        TC, A::BlockOrAdjoint, pA::Index2Tuple, conjA::Bool,
        B::BlockOrAdjoint, pB::Index2Tuple, conjB::Bool,
        pAB::Index2Tuple, istemp::Val = Val(false), allocator = TO.DefaultAllocator()
    )
    A′, pA′, conjA′ = _unwrap_conj(A, pA, conjA)
    B′, pB′, conjB′ = _unwrap_conj(B, pB, conjB)
    return _tensoralloc_contract(TC, A′, pA′, conjA′, B′, pB′, conjB′, pAB, istemp, allocator)
end

# Native block tensor contraction keeping `conjA::Bool, conjB::Bool` as runtime flags
# rather than constructing `BlockTensorMap{AdjointTensorMap}` types.
# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion on Union tensor types.
@inline function _isblascontractable(A, pA, conjA)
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

@inline function _contract_cost_dim(t)
    t isa AdjointTensorMap && return _contract_cost_dim(parent(t))
    t isa SparseBlockTensorMap && return sum(dim, nonzero_values(t); init = 0)
    issparse(t) && return let spaces = SumSpaceIndices(space(t))
        sum(I -> dim(spaces[I]), nonzero_keys(t); init = 0)
    end
    return dim(t)
end

function _block_contraction_twistmasks(A, pA, conjA, B, pB, conjB, copyA, copyB)
    twists = map(i -> isdual(TO.tensorstructure(B, i, conjB)), pB[1])
    notwistA = map(Returns(false), TO.linearize(pA))
    notwistB = map(Returns(false), TO.linearize(pB))
    (BraidingStyle(sectortype(B)) isa Fermionic && any(twists)) || return notwistA, notwistB
    twistA = copyA ⊻ copyB ? copyA : _contract_cost_dim(A) < _contract_cost_dim(B)
    return twistA ? ((map(Returns(false), pA[1])..., twists...), notwistB) :
        (notwistA, (twists..., map(Returns(false), pB[2])...))
end

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer Unions/Any.
@inline function _block_blas_contract_with_B!(
        C_orig, C, Anew, pAnew, adjA, Bnew, pBnew, adjB, pAB, α, β, backend, allocator, TC
    )
    ipAB = TO.oindABinC(pAB, pAnew, pBnew)
    copyC = (C_orig isa AdjointTensorMap) || !TO.isblasdestination(C, ipAB)

    if copyC
        N₁ = length(pAnew[1])
        pAB_triv = (ntuple(identity, N₁), ntuple(i -> N₁ + i, length(pBnew[2])))
        Cnew_type = TO.tensorcontract_type(
            TC, Anew, pAnew, adjA, Bnew, pBnew, adjB, pAB_triv
        )
        Cnew_structure = TO.tensorcontract_structure(
            Anew, pAnew, adjA, Bnew, pBnew, adjB, pAB_triv
        )
        Cnew = TO.tensoralloc(Cnew_type, Cnew_structure, Val(true), allocator)
        try
            _block_mul!(Cnew, Anew, adjA, Bnew, adjB, One(), Zero(), allocator)
            if C_orig isa AdjointTensorMap
                TO.tensoradd!(C_orig, Cnew, pAB, false, α, β, backend, allocator)
            else
                TO.tensoradd!(C, Cnew, pAB, false, α, β, backend, allocator)
            end
        finally
            TO.tensorfree!(Cnew, allocator)
        end
    else
        _block_mul!(C, Anew, adjA, Bnew, adjB, α, β, allocator)
    end
    return nothing
end

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer Unions/Any.
@inline function _block_blas_contract_with_A!(
        C_orig, C, Anew, pAnew, adjA, B, pB, conjB, pAB, α, β, backend, allocator,
        copyB, twistmaskB, TC
    )
    if copyB
        Bnew = TO.tensoralloc_add(TC, B, pB, conjB, Val(true), allocator)
        try
            if any(twistmaskB)
                TK._braid!(Bnew, B, pB, conjB, allind(B), twistmaskB, One(), Zero(), backend, allocator)
            else
                TO.tensoradd!(Bnew, B, pB, conjB, One(), Zero(), backend, allocator)
            end
            _block_blas_contract_with_B!(
                C_orig, C, Anew, pAnew, adjA,
                Bnew, (codomainind(Bnew), domainind(Bnew)), false,
                pAB, α, β, backend, allocator, TC
            )
        finally
            TO.tensorfree!(Bnew, allocator)
        end
    else
        _block_blas_contract_with_B!(
            C_orig, C, Anew, pAnew, adjA,
            B, pB, conjB,
            pAB, α, β, backend, allocator, TC
        )
    end
    return nothing
end

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer Unions/Any.
function _block_blas_contract!(
        C_orig, C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator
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
    try
        if copyA
            Anew = TO.tensoralloc_add(TC, A, pA, conjA, Val(true), allocator)
            try
                if any(twistmaskA)
                    TK._braid!(Anew, A, pA, conjA, allind(A), twistmaskA, One(), Zero(), backend, allocator)
                else
                    TO.tensoradd!(Anew, A, pA, conjA, One(), Zero(), backend, allocator)
                end
                _block_blas_contract_with_A!(
                    C_orig, C, Anew, (codomainind(Anew), domainind(Anew)), false,
                    B, pB, conjB, pAB, α, β, backend, allocator,
                    copyB, twistmaskB, TC
                )
            finally
                TO.tensorfree!(Anew, allocator)
            end
        else
            _block_blas_contract_with_A!(
                C_orig, C, A, pA, conjA,
                B, pB, conjB, pAB, α, β, backend, allocator,
                copyB, twistmaskB, TC
            )
        end
    finally
        TO.allocator_reset!(allocator, cp)
    end
    return C_orig
end

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer Unions/Any.
function _block_contract!(
        C, A, pA, conjA, B, pB, conjB, pAB, α, β, backend, allocator
    )
    length(pA[2]) == length(pB[1]) ||
        throw(IndexError("number of contracted indices does not match"))

    A, pA, conjA = _unwrap_conj(A, pA, conjA)
    B, pB, conjB = _unwrap_conj(B, pB, conjB)

    A′ = A isa AbstractBlockTensorMap ? A : convert(BlockTensorMap, A)
    B′ = B isa AbstractBlockTensorMap ? B : convert(BlockTensorMap, B)
    C′ = C isa AbstractBlockTensorMap ? C :
        (C isa AdjointBlockTensorMap ? parent(C) : convert(BlockTensorMap, C))

    pA′, pB′, pA″, pB″, pAB′ = TK._contract_candidates(pA, pB, pAB)
    dA, dB, dC = _contract_cost_dim(A′), _contract_cost_dim(B′), _contract_cost_dim(C)
    issparse(C) && nonzero_length(C) == 0 && dA > 0 && dB > 0 && (dC = min(dA, dB))
    TC = scalartype(C)
    αn = _norm_alpha(TC, α)
    βn = _norm_beta(TC, β)

    # Note: for `C isa AdjointBlockTensorMap`, `C` is always copied (`copyC = true`) so we
    # evaluate destination cost against `C` itself.
    memcost1 = _block_contract_memcost(dA, dB, dC, C, A′, pA′, conjA, B′, pB′, conjB, pAB)
    memcost2 = _block_contract_memcost(dA, dB, dC, C, A′, pA″, conjA, B′, pB″, conjB, pAB)
    memcost3 = _block_contract_memcost(dB, dA, dC, C, B′, reverse(pB′), conjB, A′, reverse(pA′), conjA, pAB′)
    memcost4 = _block_contract_memcost(dB, dA, dC, C, B′, reverse(pB″), conjB, A′, reverse(pA″), conjA, pAB′)

    return if min(memcost1, memcost2) <= min(memcost3, memcost4)
        if memcost1 <= memcost2
            _block_blas_contract!(C, C′, A′, pA′, conjA, B′, pB′, conjB, pAB, αn, βn, backend, allocator)
        else
            _block_blas_contract!(C, C′, A′, pA″, conjA, B′, pB″, conjB, pAB, αn, βn, backend, allocator)
        end
    else
        if memcost3 <= memcost4
            _block_blas_contract!(C, C′, B′, reverse(pB′), conjB, A′, reverse(pA′), conjA, pAB′, αn, βn, backend, allocator)
        else
            _block_blas_contract!(C, C′, B′, reverse(pB″), conjB, A′, reverse(pA″), conjA, pAB′, αn, βn, backend, allocator)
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
    blocks = parent(t)
    _free_block_range!(blocks, length(blocks), 1, allocator)
    return nothing
end
function TO.tensorfree!(t::SparseBlockTensorMap, allocator = TO.DefaultAllocator())
    istemp(t) && _free_blocks!(nonzero_values(t), allocator)
    return nothing
end
const _HostArrayTM = Union{
    TensorMap{<:Any, <:Any, <:Any, <:Any, <:Array},
    AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, <:TensorMap{<:Any, <:Any, <:Any, <:Any, <:Array}},
}
# Host `Array`-backed blocks need no explicit free under `DefaultAllocator`;
# GPU/device blocks still go through the iterative loop above.
function TO.tensorfree!(::BlockTensorMap{<:_HostArrayTM}, ::TO.DefaultAllocator)
    return nothing
end
function TO.tensorfree!(::SparseBlockTensorMap{<:_HostArrayTM}, ::TO.DefaultAllocator)
    return nothing
end

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion.
Base.@propagate_inbounds function _set_newblock_val!(f, t, I, allocator)
    b = newblock(t, I, allocator)
    v = try
        v = f(b)
        t[I] = v
        v
    catch
        istemp(t) && TO.tensorfree!(b, allocator)
        rethrow()
    end
    return v
end

Base.@propagate_inbounds function _set_newblock!(f, t, I, allocator)
    _set_newblock_val!(f, t, I, allocator)
    return t
end

function _check_trace_spaces(tdst, tsrc, (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple, conjA::Bool)
    TK.check_spacetype(tdst, tsrc)
    (N₃ = length(q₁)) == length(q₂) ||
        throw(IndexError("number of trace indices does not match"))
    @boundscheck begin
        space(tdst) == TO.tensoradd_structure(tsrc, (p₁, p₂), conjA) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    tdst = $(codomain(tdst))←$(domain(tdst)), p₁ = $(p₁), p₂ = $(p₂), conjA = $(conjA)"))
        all(i -> space(tsrc, q₁[i]) == dual(space(tsrc, q₂[i])), 1:N₃) ||
            throw(SpaceMismatch("trace: tsrc = $(codomain(tsrc))←$(domain(tsrc)),
                    q₁ = $(q₁), q₂ = $(q₂)"))
    end
    return nothing
end

@inline _unwrap_trace_src(t::AbstractTensorMap, p::Index2Tuple, q::Index2Tuple, conjA::Bool) =
    (t, p, q, conjA)
@inline function _unwrap_trace_src(t::AdjointTensorMap, p::Index2Tuple, q::Index2Tuple, conjA::Bool)
    return (parent(t), adjointtensorindices(t, p), adjointtensorindices(t, q), !conjA)
end

@inline function _tensortrace_block!(
        c, vsrc, p::Index2Tuple, q::Index2Tuple, conjA::Bool,
        α::Number, γ::Number, backend, allocator
    )
    vsrc, p, q, conjA = _unwrap_trace_src(vsrc, p, q, conjA)
    if c isa AdjointTensorMap
        cp = parent(c)
        γ′ = γ isa Zero ? Zero() : conj(γ)
        TO.tensortrace!(cp, vsrc, (p[2], p[1]), (q[2], q[1]), !conjA, conj(α), γ′, backend, allocator)
        return c
    end
    return TO.tensortrace!(c, vsrc, p, q, conjA, α, γ, backend, allocator)
end

function _prepare_tensortrace!(
        tdst::AbstractTensorMap, tsrc::AbstractTensorMap,
        p::Index2Tuple, q::Index2Tuple, conjA::Bool, α::Number, β::Number
    )
    if !(BraidingStyle(sectortype(tdst)) isa SymmetricBraiding)
        throw(
            SectorMismatch(
                "only tensors with symmetric braiding rules can be contracted; try `@planar` instead",
            ),
        )
    end
    _check_trace_spaces(tdst, tsrc, p, q, conjA)
    isone(β) || (iszero(β) ? zerovector!(tdst) : scale!(tdst, β))
    return _norm_alpha(scalartype(tdst), α)
end

function _block_tensortrace!(
        tdst::AbstractTensorMap,
        tsrc::AbstractTensorMap,
        (p₁, p₂)::Index2Tuple,
        (q₁, q₂)::Index2Tuple,
        conjA::Bool,
        α′::Number,
        backend, allocator,
    )
    iszero(α′) && return tdst
    TC = scalartype(tdst)
    if tdst isa AbstractBlockTensorMap && tsrc isa AbstractBlockTensorMap
        p_lin = (p₁..., p₂...)
        @inbounds for (Isrc, vsrc) in nonzero_pairs(tsrc)
            TT.getindices(Isrc.I, q₁) == TT.getindices(Isrc.I, q₂) || continue
            Idst = CartesianIndex(TT.getindices(Isrc.I, p_lin))
            if tdst isa SparseBlockTensorMap
                existing = get(tdst.data, Idst, nothing)
                if existing !== nothing
                    w = _tensortrace_block!(
                        existing, vsrc, (p₁, p₂), (q₁, q₂), conjA, α′, one(TC), backend, allocator
                    )
                    w === existing || (tdst.data[Idst] = w)
                    continue
                end
            elseif haskey(tdst, Idst)
                tdst[Idst] = _tensortrace_block!(
                    tdst[Idst], vsrc, (p₁, p₂), (q₁, q₂), conjA, α′, one(TC), backend, allocator
                )
                continue
            end
            _set_newblock!(tdst, Idst, allocator) do c
                _tensortrace_block!(
                    c, vsrc, (p₁, p₂), (q₁, q₂), conjA, α′, Zero(), backend, allocator
                )
            end
        end
    elseif tdst isa AbstractBlockTensorMap
        Idst = first(CartesianIndices(tdst))
        if haskey(tdst, Idst)
            tdst[Idst] = _tensortrace_block!(
                tdst[Idst], tsrc, (p₁, p₂), (q₁, q₂), conjA, α′, one(TC), backend, allocator
            )
        else
            _set_newblock!(tdst, Idst, allocator) do c
                _tensortrace_block!(
                    c, tsrc, (p₁, p₂), (q₁, q₂), conjA, α′, Zero(), backend, allocator
                )
            end
        end
    else
        @inbounds for (Isrc, vsrc) in nonzero_pairs(tsrc)
            TT.getindices(Isrc.I, q₁) == TT.getindices(Isrc.I, q₂) || continue
            _tensortrace_block!(
                tdst, vsrc, (p₁, p₂), (q₁, q₂), conjA, α′, one(TC), backend, allocator
            )
        end
    end
    return tdst
end

for (TC, TA) in Iterators.product(
        (:AbstractTensorMap, :BlockOrAdjoint),
        (:AbstractTensorMap, :BlockOrAdjoint),
    )
    (:BlockOrAdjoint ∉ (TC, TA)) && continue
    @eval function TO.tensortrace!(
            C::$TC, A::$TA, p::Index2Tuple, q::Index2Tuple, conjA::Bool,
            α::Number, β::Number, backend, allocator
        )
        p′ = TK._canonicalize(p, C)
        tdst = C
        if tdst isa AdjointTensorMap
            tdst, p′, q, conjA, α, β = parent(tdst), (p′[2], p′[1]), (q[2], q[1]), !conjA, conj(α), conj(β)
        end
        tsrc, p′, q, conjA = _unwrap_trace_src(A, p′, q, conjA)
        α′ = _prepare_tensortrace!(tdst, tsrc, p′, q, conjA, α, β)
        _block_tensortrace!(tdst, tsrc, p′, q, conjA, α′, backend, allocator)
        return C
    end
end

# Custom-allocator temporaries need the 8-arg form so `allocator` reaches `_block_tensortrace!`.
function TK.trace_permute!(
        tdst::AbstractBlockTensorMap,
        tsrc::AbstractBlockTensorMap,
        (p₁, p₂)::Index2Tuple,
        (q₁, q₂)::Index2Tuple,
        α::Number, β::Number,
        backend = TO.DefaultBackend(),
        allocator = TO.DefaultAllocator(),
    )
    α′ = _prepare_tensortrace!(tdst, tsrc, (p₁, p₂), (q₁, q₂), false, α, β)
    return _block_tensortrace!(tdst, tsrc, (p₁, p₂), (q₁, q₂), false, α′, backend, allocator)
end

# TensorKit's `planartrace!` only goes through `trace_permute!` for bosonic sectors, the others
# write into the subblocks of `tdst`, which loses what belongs to blocks a sparse `tdst` doesn't have
function TK.planartrace!(
        tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap,
        (p₁, p₂)::Index2Tuple, (q₁, q₂)::Index2Tuple,
        α::Number, β::Number, backend, allocator
    )
    _check_trace_spaces(tdst, tsrc, (p₁, p₂), (q₁, q₂), false)

    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    isone(β) || (iszero(β) ? zerovector!(tdst) : scale!(tdst, β))
    iszero(α′) && return tdst
    p_lin = (p₁..., p₂...)
    @inbounds for (Isrc, vsrc) in nonzero_pairs(tsrc)
        TT.getindices(Isrc.I, q₁) == TT.getindices(Isrc.I, q₂) || continue
        Idst = CartesianIndex(TT.getindices(Isrc.I, p_lin))
        if tdst isa SparseBlockTensorMap
            existing = get(tdst.data, Idst, nothing)
            if existing !== nothing
                w = TK.planartrace!(
                    existing, vsrc, (p₁, p₂), (q₁, q₂), α′, one(TC), backend, allocator
                )
                w === existing || (tdst.data[Idst] = w)
                continue
            end
        elseif haskey(tdst, Idst)
            tdst[Idst] = TK.planartrace!(
                tdst[Idst], vsrc, (p₁, p₂), (q₁, q₂), α′, one(TC), backend, allocator
            )
            continue
        end
        _set_newblock!(tdst, Idst, allocator) do c
            TK.planartrace!(c, vsrc, (p₁, p₂), (q₁, q₂), α′, Zero(), backend, allocator)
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
    sz1, sz2, sz3, sz4 = size(tdst)
    n1, n2 = min(sz1, sz4), min(sz2, sz3)
    sizehint!(tdst.data, n1 * n2)
    @inbounds for j in 1:n2, i in 1:n1
        I = CartesianIndex(i, j, j, i)
        V = Vs[I]
        tdst[I] = adjoint ? τtype(V[1], V[2], true) : τtype(V[2], V[1], false)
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
