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

# Untyped to avoid Julia 1.13+ MethodTable backedge explosion on abstract/Union types.
@inline function _flat_bs(t)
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

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer `α::Any`
# or 3-arg Unions of BlockTensorMap / SparseBlockTensorMap / JordanMPOTensor.
@inline function _can_flat_mul(C, A, B, α)::Bool
    (C isa BlockTensorMap || C isa SparseBlockTensorMap) || return false
    TC = scalartype(C)
    return TC <: LinearAlgebra.BlasFloat &&
        scalartype(A) === TC &&
        scalartype(B) === TC &&
        (α isa Real || α isa One || α isa Zero || TC <: Complex) &&
        eltype(C) <: _FlatLeaf &&
        eltype(A) <: _FlatLeaf &&
        eltype(B) <: _FlatLeaf
end

# Single-method signature avoids uncovered MethodTable backedges in Julia 1.13+
# when callers infer abstract `_FlatBlock` / `α` types during pkgimage loading.
@inline function _sector_gemm!(c, a, b, α)
    if c.adj
        return _sector_gemm!(
            _FlatBlock(c.data, c.bs, false),
            _FlatBlock(b.data, b.bs, !b.adj),
            _FlatBlock(a.data, a.bs, !a.adj),
            conj(α),
        )
    end
    if c.bs isa Tuple{Int, Int}
        (c.bs[1] == 0 || c.bs[2] == 0 || a.bs[1] == 0 || a.bs[2] == 0 || b.bs[1] == 0 || b.bs[2] == 0) &&
            return nothing
        MC = reshape(c.data, c.bs)
        try
            MA = reshape(a.data, a.bs)
            try
                MB = reshape(b.data, b.bs)
                try
                    _matmul_adj!(MC, MA, a.adj, MB, b.adj, α, one(α))
                finally
                    _tk_release_blockview!(MB)
                end
            finally
                _tk_release_blockview!(MA)
            end
        finally
            _tk_release_blockview!(MC)
        end
        return nothing
    end
    return _tk_dense_block_mul!(
        c.data, c.bs, a.data, a.bs, a.adj, b.data, b.bs, b.adj, α, one(α)
    )
end

# Untyped to avoid Julia 1.13+ MethodTable backedge explosion on abstract/Union tensor types.
@inline function _mat_dims(t)
    sz = size(t)
    m = prod(TT.getindices(sz, codomainind(t)); init = 1)
    n = prod(TT.getindices(sz, domainind(t)); init = 1)
    return m, n
end

# Untyped to avoid Julia 1.13+ MethodTable backedge explosion on abstract/Union tensor types.
function _pack_flat_dense(t, adj = false)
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

# Untyped to avoid Julia 1.13+ MethodTable backedge explosion on abstract/Union tensor types.
function _pack_flat_entries(t, contract_codomain, adj)
    sz = size(t)
    cod = codomainind(t)
    dom = domainind(t)
    lin_cod = LinearIndices(TT.getindices(sz, cod))
    lin_dom = LinearIndices(TT.getindices(sz, dom))
    nps = nonzero_pairs(t)
    it = iterate(nps)
    isnothing(it) && throw(ArgumentError("collection must be non-empty"))
    (I1, v1), state = it
    fb1 = _flatblock(v1, adj)
    entries = Vector{Tuple{Int, Int, typeof(fb1)}}(undef, nonzero_length(t))
    @inbounds begin
        r1 = lin_cod[TT.getindices(I1.I, cod)...]
        c1 = lin_dom[TT.getindices(I1.I, dom)...]
        k1, o1 = contract_codomain ? (r1, c1) : (c1, r1)
        entries[1] = (k1, o1, fb1)
        idx = 1
        it = iterate(nps, state)
        while it !== nothing
            (I, v), state = it
            idx += 1
            r = lin_cod[TT.getindices(I.I, cod)...]
            c = lin_dom[TT.getindices(I.I, dom)...]
            k, o = contract_codomain ? (r, c) : (c, r)
            entries[idx] = (k, o, _flatblock(v, adj))
            it = iterate(nps, state)
        end
    end
    return entries
end

# Untyped to avoid Julia 1.13+ MethodTable backedge explosion when callers infer abstract `_FlatBlock`/`α`.
@noinline function _flat_dense_mul!(flatC, flatA, flatB, α)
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

# Untyped to avoid Julia 1.13+ MethodTable backedge explosion when callers infer abstract `_FlatBlock`/`α`.
@noinline function _flat_sparse_to_dense_mul!(flatC, entriesA, entriesB, α)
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

# Untyped to avoid Julia 1.13+ MethodTable backedge explosion when callers infer abstract `_FlatBlock`/`α`.
@noinline function _flat_sparse_to_sparse_mul!(C, entriesA, entriesB, mC, α, allocator)
    sort!(entriesA; by = first)
    sort!(entriesB; by = first)
    cartC = CartesianIndices(size(C))
    flatC = nothing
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
                    lin = row + col_off
                    if flatC === nothing
                        IC = cartC[lin]
                        cblk = get(C.data, IC, nothing)
                        cblk === nothing && (cblk = _set_newblock_val!(zerovector!, C, IC, allocator))
                        fb = _flatblock(cblk, false)
                        flatC = Dict{Int, typeof(fb)}()
                        flatC[lin] = fb
                    else
                        fb = get(flatC, lin, nothing)
                        if fb === nothing
                            IC = cartC[lin]
                            cblk = get(C.data, IC, nothing)
                            cblk === nothing && (cblk = _set_newblock_val!(zerovector!, C, IC, allocator))
                            fb = _flatblock(cblk, false)
                            flatC[lin] = fb
                        end
                    end
                    _sector_gemm!(fb, blkA, blkB, α)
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

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer `α::Any`
# or 3-arg Unions of BlockTensorMap / SparseBlockTensorMap / JordanMPOTensor.
function _flat_block_mul!(C, A, adjA, B, adjB, α_raw, allocator = nothing)
    (nonzero_length(A) == 0 || nonzero_length(B) == 0 || length(C) == 0) && return C
    TC = scalartype(C)
    α = α_raw isa One ? one(TC) : (α_raw isa Zero ? zero(TC) : convert(TC, α_raw))
    if C isa BlockTensorMap && A isa BlockTensorMap && B isa BlockTensorMap
        if length(C) == 1 && length(A) == 1 && length(B) == 1
            _sector_gemm!(
                _flatblock(@inbounds(parent(C)[1]), false),
                _flatblock(@inbounds(parent(A)[1]), adjA),
                _flatblock(@inbounds(parent(B)[1]), adjB),
                α,
            )
            return C
        end
        flatC = _pack_flat_dense(C, false)
        flatA = _pack_flat_dense(A, adjA)
        flatB = _pack_flat_dense(B, adjB)
        _flat_dense_mul!(flatC, flatA, flatB, α)
        return C
    end
    if !(C isa BlockTensorMap || C isa SparseBlockTensorMap)
        return _generic_block_mul!(C, A, adjA, B, adjB, α, allocator)
    end
    entriesA = _pack_flat_entries(A, adjA, adjA)
    entriesB = _pack_flat_entries(B, !adjB, adjB)
    if C isa BlockTensorMap
        flatC = _pack_flat_dense(C, false)
        _flat_sparse_to_dense_mul!(flatC, entriesA, entriesB, α)
        return C
    end
    mC, _ = _mat_dims(C)
    _flat_sparse_to_sparse_mul!(C, entriesA, entriesB, mC, α, allocator)
    return C
end

struct _SelectKey{P}
    inds::P
end
@inline (f::_SelectKey)(I::CartesianIndex) = CartesianIndex(TT.getindices(I.I, f.inds))

# Generic fallback for `BraidingTensor` / non-`BlasFloat` / mixed scalars / abstract eltypes.
# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer `α::Any` or Unions.
@noinline function _generic_block_mul!(C, A, adjA, B, adjB, α, allocator = nothing)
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
                    increasemulindex!(C, vA, vB, α, One(), IC, allocator)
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

# Keep internal dispatch helpers untyped so Julia 1.13+ pkgimage loading does not
# record uncovered MethodTable backedges with 3-arg Unions of BlockTensorMap/
# SparseBlockTensorMap/JordanMPOTensor when callers infer `α::Any` (quadratic scan in
# `_typename_add_backedge` / `jl_types_equal`). Public `mul!` remains typed below.
function _block_mul!(C, A, adjA, B, adjB, α, β, allocator = nothing)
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
        return _flat_block_mul!(C, A, adjA, B, adjB, α′, allocator)
    end
    return _generic_block_mul!(C, A, adjA, B, adjB, α′, allocator)
end

function LinearAlgebra.mul!(
        C::AbstractBlockTensorMap, A::AbstractBlockTensorMap, B::AbstractBlockTensorMap,
        α::Number, β::Number,
    )
    return _block_mul!(C, A, false, B, false, α, β)
end

# Untyped arguments avoid Julia 1.13+ MethodTable backedge explosion when callers infer `α::Any` or Unions.
@noinline function increasemulindex!(C, A, B, α, β, I, allocator = nothing)
    if C isa SparseBlockTensorMap
        existing = get(C.data, I, nothing)
        if existing !== nothing
            w = _mul!!(existing, A, B, α, β)
            w === existing || (C.data[I] = w)
            return C
        end
    elseif haskey(C, I)
        C[I] = _mul!!(C[I], A, B, α, β)
        return C
    end
    if istemp(C)
        _set_newblock!(C, I, allocator) do b
            _mul!!(b, A, B, α, Zero())
        end
    else
        C[I] = _mul!!(nothing, A, B, α, β)
    end
    return C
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
    if (tA isa SparseBlockTensorMap || !issparse(tA)) &&
            Base.IteratorSize(vals) isa Union{Base.HasLength, Base.HasShape}
        isempty(vals) && return norm(zero(scalartype(tA)), p)
        return LinearAlgebra.norm(Iterators.map(Base.Fix2(norm, p), vals), p)
    end
    z = norm(zero(scalartype(tA)), p)
    it = iterate(vals)
    isnothing(it) && return z
    norms = typeof(z)[]
    sizehint!(norms, nonzero_length(tA))
    while it !== nothing
        v, state = it
        push!(norms, norm(v, p))
        it = iterate(vals, state)
    end
    return LinearAlgebra.norm(norms, p)
end

Base.@propagate_inbounds @inline function _eq_block(v1, t2, I)
    if t2 isa SparseBlockTensorMap
        v2 = get(t2.data, I, nothing)
        return v2 === nothing ? iszero(norm(v1)) : v1 == v2
    elseif issparse(t2)
        return haskey(t2, I) ? v1 == t2[I] : iszero(norm(v1))
    else
        return v1 == t2[I]
    end
end

function Base.:(==)(t1::AbstractBlockTensorMap, t2::AbstractBlockTensorMap)
    space(t1) == space(t2) || return false
    if t1 isa SparseBlockTensorMap || !issparse(t1)
        @inbounds for (I, v1) in nonzero_pairs(t1)
            _eq_block(v1, t2, I) || return false
        end
    else
        @inbounds for I in nonzero_keys(t1)
            _eq_block(t1[I], t2, I) || return false
        end
    end
    if issparse(t1)
        if t2 isa SparseBlockTensorMap || !issparse(t2)
            @inbounds for (I, v2) in nonzero_pairs(t2)
                haskey(t1, I) || iszero(norm(v2)) || return false
            end
        else
            @inbounds for I in nonzero_keys(t2)
                haskey(t1, I) || iszero(norm(t2[I])) || return false
            end
        end
    end
    return true
end

function LinearAlgebra.tr(t::AbstractBlockTensorMap)
    domain(t) == codomain(t) ||
        throw(SpaceMismatch("Trace of a tensor only exist when domain == codomain"))
    s = zero(scalartype(t)) * zero(TK.dimscalartype(sectortype(t)))
    cod, dom = codomainind(t), domainind(t)
    if t isa SparseBlockTensorMap || !issparse(t)
        @inbounds for (I, v) in nonzero_pairs(t)
            TT.getindices(I.I, cod) == TT.getindices(I.I, dom) && (s += tr(v))
        end
    else
        @inbounds for I in nonzero_keys(t)
            TT.getindices(I.I, cod) == TT.getindices(I.I, dom) && (s += tr(t[I]))
        end
    end
    return s
end

for f in (:real, :imag)
    @eval function Base.$f(t::AbstractBlockTensorMap)
        if isreal(sectortype(spacetype(t)))
            TT = Base.promote_op($f, eltype(t))
            t′ = similar(t, TT)
            t′ isa SparseBlockTensorMap && sizehint!(t′.data, nonzero_length(t))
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
        b = _tk_blockview(t, c)
        try
            isposdef!(b) || return false
        finally
            _release_blockview_for!(t, b)
        end
    end
    return true
end

function LinearAlgebra.lmul!(D::DiagonalTensorMap, t::AbstractBlockTensorMap)
    domain(D) == codomain(t) || throw(SpaceMismatch())
    _tk_foreachblock(t, D) do _, (tblock, Dblock)
        rowaxis = axes(tblock, 1)
        d = Dblock.diag
        dbase = d isa SubArray ? parent(d) : d
        for bi in blockaxes(tblock, 1)
            s = rowaxis[bi]
            isempty(s) && continue
            dv = view(d, Int(first(s)):Int(last(s)))
            try
                Dbi = Diagonal(dv)
                for bj in blockaxes(tblock, 2)
                    a = view(tblock, bi, bj)
                    isempty(a) && continue
                    lmul!(Dbi, a)
                end
            finally
                dv !== d && _release_subview!(dv, dbase)
            end
        end
        return nothing
    end
    return t
end

function LinearAlgebra.rmul!(t::AbstractBlockTensorMap, D::DiagonalTensorMap)
    codomain(D) == domain(t) || throw(SpaceMismatch())
    _tk_foreachblock(t, D) do _, (tblock, Dblock)
        colaxis = axes(tblock, 2)
        d = Dblock.diag
        dbase = d isa SubArray ? parent(d) : d
        for bj in blockaxes(tblock, 2)
            s = colaxis[bj]
            isempty(s) && continue
            dv = view(d, Int(first(s)):Int(last(s)))
            try
                Dbj = Diagonal(dv)
                for bi in blockaxes(tblock, 1)
                    a = view(tblock, bi, bj)
                    isempty(a) && continue
                    rmul!(a, Dbj)
                end
            finally
                dv !== d && _release_subview!(dv, dbase)
            end
        end
        return nothing
    end
    return t
end
