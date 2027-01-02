# AbstractTensorMap Interface
# ---------------------------
# TODO: do we really want this:
# note: this goes along with the specializations of Base.similar above...
function TensorKit.tensormaptype(
        ::Type{SumSpace{S}}, N₁::Int, N₂::Int, TorA::Type
    ) where {S}
    return blocktensormaptype(S, N₁, N₂, TorA)
end

eachspace(t::AbstractBlockTensorMap) = SumSpaceIndices(space(t))

@inline function Base.setindex!(
        t::AbstractBlockTensorMap, v::AbstractBlockArray, f₁::FusionTree, f₂::FusionTree
    )
    for I in eachindex(t)
        b = view(v, Block(I.I))
        isempty(b) && continue
        x = issparse(t) ? getindex!(t, I) : t[I]
        x[f₁, f₂] = b
    end
    return t
end
@inline function Base.setindex!(
        t::AbstractBlockTensorMap, v::AbstractArray, f₁::FusionTree, f₂::FusionTree
    )
    spaces = (codomain(t)..., domain(t)...)
    uncoupleds = (f₁.uncoupled..., f₂.uncoupled...)
    bsz = map(spaces, uncoupleds) do V, uncoupled
        return dim.(V, Ref(uncoupled))
    end
    v′ = BlockedArray(v, bsz...)
    return setindex!(t, v′, f₁, f₂)
end

# Blocks and subblocks
# --------------------
mapentries(f, t::AbstractBlockTensorMap) =
    issparse(t) ? Dict(I => f(x) for (I, x) in nonzero_pairs(t)) : map(f, parent(t))

blockcache(x) = x
blockcache(x::AbstractTensorMap) = (b = TK.blocks(x); b isa TK.BlockIterator{<:AbstractTensorMap} ? b : x)
getblock(x, c::Sector) = block(x, c)
@inline getblock(b::TK.BlockIterator{<:AbstractTensorMap}, c::Sector) = _tk_getblock(b, c)

subblockcache(x) = sectortype(x) === Trivial ? x : TK.subblocks(x)
getsubblock(x, f) = subblock(x, f)
getsubblock(s::TK.SubblockIterator, f) = s[f]

TensorKit.blocks(t::AbstractBlockTensorMap) =
    TK.BlockIterator(t, (blocksectors(t), mapentries(blockcache, t)))
TensorKit.block(t::AbstractBlockTensorMap, c::Sector) = _block(t, parent(t), c)

TensorKit.subblocks(t::AbstractBlockTensorMap) =
    TK.SubblockIterator(t, (TK.fusiontrees(t), mapentries(subblockcache, t)))
TensorKit.subblock(t::AbstractBlockTensorMap, f::Tuple{FusionTree, FusionTree}) = _subblock(t, parent(t), f)

Base.length(iter::TK.BlockIterator{<:AbstractBlockTensorMap}) = length(first(iter.structure))
Base.isdone(iter::TK.BlockIterator{<:AbstractBlockTensorMap}, state...) =
    Base.isdone(first(iter.structure), state...)
function Base.iterate(iter::TK.BlockIterator{<:AbstractBlockTensorMap}, state...)
    next = iterate(first(iter.structure), state...)
    isnothing(next) && return next
    c, newstate = next
    return c => iter[c], newstate
end
Base.getindex(iter::TK.BlockIterator{<:AbstractBlockTensorMap}, c::Sector) =
    _block(iter.t, last(iter.structure), c)

Base.length(iter::TK.SubblockIterator{<:AbstractBlockTensorMap}) = length(first(iter.structure))
Base.isdone(iter::TK.SubblockIterator{<:AbstractBlockTensorMap}, i::Int = 1) = i > length(iter)
function Base.iterate(iter::TK.SubblockIterator{<:AbstractBlockTensorMap}, i::Int = 1)
    i > length(iter) && return nothing
    f = TK.gettokenvalue(first(iter.structure), i)
    return f => iter[f], i + 1
end
Base.getindex(iter::TK.SubblockIterator{<:AbstractBlockTensorMap}, i::Int) =
    iter[TK.gettokenvalue(first(iter.structure), i)]
Base.getindex(iter::TK.SubblockIterator{<:AbstractBlockTensorMap}, f::Tuple{FusionTree, FusionTree}) =
    _subblock(iter.t, last(iter.structure), f)

@inline function _lookup_entry(entries::Dict, I)
    return get(entries, I, nothing)
end
@inline function _lookup_entry(entries::SparseTensorArray, I)
    return get(entries.data, I, nothing)
end
@inline function _lookup_entry(entries, I)
    return haskey(entries, I) ? entries[I] : nothing
end

function _block(t::AbstractBlockTensorMap, entries, c::Sector)
    sectortype(t) == typeof(c) || throw(SectorMismatch())
    rowdims = _blockdims(codomain(t), c)
    coldims = _blockdims(domain(t), c)
    allblocks = Matrix{_blockeltype(typeof(t))}(undef, length(rowdims), length(coldims))
    for (k, I) in enumerate(eachindex(IndexCartesian(), t))
        allblocks[k] = if issparse(t)
            entry = _lookup_entry(entries, I)
            if entry !== nothing
                getblock(entry, c)
            else
                i, j = Tuple(CartesianIndices(allblocks)[k])
                zeroblock(eltype(t), rowdims[i], coldims[j])
            end
        else
            getblock(entries[I], c)
        end
    end
    return mortar(allblocks, rowdims, coldims)
end

function _subblock(t::AbstractBlockTensorMap, entries, (f₁, f₂)::Tuple{FusionTree, FusionTree})
    sectortype(t) === sectortype(f₁) === sectortype(f₂) ||
        throw(SectorMismatch("Not a valid sectortype for this tensor"))
    numout(t) == length(f₁) && numin(t) == length(f₂) ||
        throw(DimensionMismatch("Invalid number of fusiontree legs for this tensor"))
    W = eachspace(t)
    subblocks = map(eachindex(IndexCartesian(), t)) do I
        V = W[I]
        sz = (dims(codomain(V), f₁.uncoupled)..., dims(domain(V), f₂.uncoupled)...)
        if prod(sz) == 0
            return sreshape(StridedView(zerovector!(similar(storagetype(t), prod(sz)))), sz)
        elseif issparse(t)
            entry = _lookup_entry(entries, I)
            if entry === nothing
                return sreshape(StridedView(zerovector!(similar(storagetype(t), prod(sz)))), sz)
            end
            return getsubblock(entry, (f₁, f₂))
        else
            return getsubblock(entries[I], (f₁, f₂))
        end
    end
    return mortar(subblocks)
end

function _blockdims(P::ProductSumSpace{S, N}, c::Sector) where {S, N}
    return vec(
        map(CartesianIndices(map(length, P.spaces))) do I
            return blockdim(ProductSpace{S, N}(map(getindex, P.spaces, Tuple(I))), c)
        end
    )
end

zeroblock(::Type{TT}, d₁::Int, d₂::Int) where {TT <: AbstractTensorMap} =
    zerovector!(similar(storagetype(TT), d₁, d₂))::TK.blocktype(TT)
function zeroblock(::Type{TT}, d₁::Int, d₂::Int) where {TT <: TensorMap}
    data = zerovector!(similar(storagetype(TT), d₁ * d₂))
    return reshape(view(data, 1:(d₁ * d₂)), (d₁, d₂))::TK.blocktype(TT)
end
zeroblock(::Type{<:AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, TT}}, d₁::Int, d₂::Int) where {TT} =
    zeroblock(TT, d₂, d₁)'

_zeroblockview(::Type{TT}, d₁::Int, d₂::Int) where {TT <: AbstractTensorMap} =
    zeroblock(TT, d₁, d₂)
function _zeroblockview(::Type{TT}, d₁::Int, d₂::Int) where {TT <: TensorMap}
    data = zerovector!(similar(storagetype(TT), d₁ * d₂))
    try
        return _tk_make_block_mat(data, 1:(d₁ * d₂), (d₁, d₂))::TK.blocktype(TT)
    finally
        _tk_release_blockview!(data)
    end
end
_zeroblockview(::Type{<:AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, TT}}, d₁::Int, d₂::Int) where {TT} =
    _zeroblockview(TT, d₂, d₁)'

@inline _blockview_releasable_eltype(::Type) = false
@inline _blockview_releasable_eltype(::Type{<:TensorMap{<:Any, <:Any, <:Any, <:Any, A}}) where {A} =
    _tk_storage_type_releasable(A)
@inline _blockview_releasable_eltype(::Type{<:DiagonalTensorMap{<:Any, <:Any, A}}) where {A} =
    _tk_storage_type_releasable(A)
@inline _blockview_releasable_eltype(::Type{<:TK.SectorVector{<:Any, <:Any, A}}) where {A} =
    _tk_storage_type_releasable(A)
@inline _blockview_releasable_eltype(
    ::Type{<:AdjointTensorMap{<:Any, <:Any, <:Any, <:Any, TT}}
) where {TT} = _blockview_releasable_eltype(TT)
@inline _blockview_releasable_eltype(::Type{T}) where {T <: AbstractBlockTensorMap} =
    isconcretetype(T) ? _blockview_releasable_eltype(eltype(T)) : false

@inline _tk_storage_type_releasable(::Type) = false

@inline _leaf_releasable(v::TensorMap) = _tk_has_releasable_storage(v.data)
@inline _leaf_releasable(v::DiagonalTensorMap) = _tk_has_releasable_storage(v.data)
@inline _leaf_releasable(v::TK.SectorVector) = _tk_has_releasable_storage(v.data)
@inline _leaf_releasable(v::AdjointTensorMap) = _leaf_releasable(parent(v))
@inline _leaf_releasable(v::AbstractBlockTensorMap) = _tk_blockview_releasable(v)
@inline _leaf_releasable(v) = _tk_blockview_releasable(v)

function _release_blockview_for!(t::AbstractBlockTensorMap, b::BlockMatrix)
    if _blockview_releasable_eltype(eltype(t))
        _tk_release_blockview!(b)
        return nothing
    end
    entries = parent(t)
    blks = b.blocks
    for (k, I) in enumerate(eachindex(IndexCartesian(), t))
        if issparse(t)
            entry = _lookup_entry(entries, I)
            entry !== nothing ? _release_blockview_for!(entry, blks[k]) : _tk_release_blockview!(blks[k])
        else
            _release_blockview_for!(entries[I], blks[k])
        end
    end
    return nothing
end

function _blockview_impl(t::AbstractBlockTensorMap, c::Sector)
    sectortype(t) == typeof(c) || throw(SectorMismatch())
    rowdims = _blockdims(codomain(t), c)
    coldims = _blockdims(domain(t), c)
    entries = parent(t)
    allblocks = Matrix{_blockeltype(typeof(t))}(undef, length(rowdims), length(coldims))
    inds = eachindex(IndexCartesian(), t)
    cart_blocks = CartesianIndices(allblocks)
    nfilled = 0
    try
        for (k, I) in enumerate(inds)
            allblocks[k] = if issparse(t)
                entry = _lookup_entry(entries, I)
                if entry !== nothing
                    _tk_blockview(entry, c)
                else
                    i, j = Tuple(cart_blocks[k])
                    _zeroblockview(eltype(t), rowdims[i], coldims[j])
                end
            else
                _tk_blockview(entries[I], c)
            end
            nfilled = k
        end
    catch
        for k in nfilled:-1:1
            I = inds[k]
            if issparse(t)
                entry = _lookup_entry(entries, I)
                entry !== nothing ? _release_blockview_for!(entry, allblocks[k]) : _tk_release_blockview!(allblocks[k])
            else
                _release_blockview_for!(entries[I], allblocks[k])
            end
        end
        rethrow()
    end
    return mortar(allblocks, rowdims, coldims)
end

@static if isdefined(TK, :blockview_releasable)
    @inline function TK.blockview_releasable(t::AbstractBlockTensorMap)
        _blockview_releasable_eltype(eltype(t)) && return true
        return any(_leaf_releasable, nonzero_values(t))
    end
elseif isdefined(TK, :_blockview_releasable)
    @inline function TK._blockview_releasable(t::AbstractBlockTensorMap)
        _blockview_releasable_eltype(eltype(t)) && return true
        return any(_leaf_releasable, nonzero_values(t))
    end
end

@static if isdefined(TK, :release_blockview!)
    function TK.release_blockview!(b::BlockMatrix)
        for blk in b.blocks
            _tk_release_blockview!(blk)
        end
        return nothing
    end
elseif isdefined(TK, :_release_blockview!)
    function TK._release_blockview!(b::BlockMatrix)
        for blk in b.blocks
            _tk_release_blockview!(blk)
        end
        return nothing
    end
end

@static if isdefined(TK, :blockview)
    TK.blockview(t::AbstractBlockTensorMap, c::Sector) = _blockview_impl(t, c)
elseif isdefined(TK, :_blockview)
    TK._blockview(t::AbstractBlockTensorMap, c::Sector) = _blockview_impl(t, c)
end

@static if isdefined(TK, :foreachblockview)
    function TK.foreachblockview(
            f, t::AbstractBlockTensorMap, ts::Vararg{Any, N}; scheduler = nothing
        ) where {N}
        tensors = (t, ts...)
        allsectors = union(map(blocksectors, tensors)...)
        for c in allsectors
            _with_tk_blockviews(f, c, (), t, ts...)
        end
        return nothing
    end
    function TK.foreachblockview(f, t::AbstractBlockTensorMap; scheduler = nothing)
        for c in blocksectors(t)
            b = _tk_blockview(t, c)
            try
                f(c, (b,))
            finally
                _release_blockview_for!(t, b)
            end
        end
        return nothing
    end
elseif isdefined(TK, :_foreachblock)
    function TK._foreachblock(
            f, t::AbstractBlockTensorMap, ts::Vararg{Any, N}; scheduler = nothing
        ) where {N}
        tensors = (t, ts...)
        allsectors = union(map(blocksectors, tensors)...)
        for c in allsectors
            _with_tk_blockviews(f, c, (), t, ts...)
        end
        return nothing
    end
    function TK._foreachblock(f, t::AbstractBlockTensorMap; scheduler = nothing)
        for c in blocksectors(t)
            b = _tk_blockview(t, c)
            try
                f(c, (b,))
            finally
                _release_blockview_for!(t, b)
            end
        end
        return nothing
    end
end

# TODO: this might get fixed once new tensormap is implemented
TensorKit.blocksectors(t::AbstractBlockTensorMap) = blocksectors(space(t))
TensorKit.hasblock(t::AbstractBlockTensorMap, c::Sector) = c in blocksectors(t)

Base.@assume_effects :foldable function _blockeltype(::Type{TT}) where {TT <: AbstractBlockTensorMap}
    T = scalartype(TT)
    B = TK.blocktype(eltype(TT))
    return B <: AbstractMatrix{T} ? B : AbstractMatrix{T} # safeguard against type-instability
end
function TensorKit.blocktype(::Type{TT}) where {TT <: AbstractBlockTensorMap}
    BS = NTuple{2, BlockedOneTo{Int, Vector{Int}}}
    return BlockMatrix{scalartype(TT), Matrix{_blockeltype(TT)}, BS}
end

function TensorKit.foreachblock(f, t::AbstractBlockTensorMap, ts...; scheduler = nothing)
    tensors = (t, ts...)
    iters = map(blockcache, tensors)
    foreach(union(blocksectors.(tensors)...)) do c
        return f(c, map(Base.Fix2(getblock, c), iters))
    end
    return nothing
end

TK.storagetype(::Type{TT}) where {TT <: AbstractBlockTensorMap} = storagetype(eltype(TT))
