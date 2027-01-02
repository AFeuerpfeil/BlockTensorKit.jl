# permute!, braid!, tensoradd!, permute_twist!
# --------------------------------------------
# these all unwrap adjoints and then call `_braid!`

# `t'` itself isn't an `AdjointTensorMap`, but its blocks are, so
# unwrap just `tsrc` due to `twistmask` referring to the legs of `tdst`
@propagate_inbounds function _braid_block!(
        tdst, tsrc, p, conjsrc, levels, twistmask, α, β, backend, allocator
    )
    tsrc′, p′, levels′, conjsrc′ = TK._unwrap_source(tsrc, p, levels, conjsrc)
    return TK._braid!(tdst, tsrc′, p′, conjsrc′, levels′, twistmask, α, β, backend, allocator)
end
@propagate_inbounds function _braid_block!(
        tdst::AdjointTensorMap, tsrc, p, conjsrc, levels, twistmask, α, β, backend, allocator
    )
    tsrc′, p′, levels′, conjsrc′ = TK._unwrap_source(tsrc, p, levels, conjsrc)
    if !any(twistmask)
        tdst′, p″, conjsrc″, α′, β′ = TK._unwrap_destination(tdst, p′, conjsrc′, α, β)
        TK._braid!(tdst′, tsrc′, p″, conjsrc″, levels′, twistmask, α′, β′, backend, allocator)
        return tdst
    end
    return TK._braid!(tdst, tsrc′, p′, conjsrc′, levels′, twistmask, α, β, backend, allocator)
end

@propagate_inbounds function _braid_dense!(
        tdst::BlockTensorMap, tsrc::BlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        levels::IndexTuple, twistmask::Tuple{Vararg{Bool}}, α, β, backend, allocator
    )
    dstdata = parent(tdst)
    srcdata = parent(tsrc)
    p_lin = (p[1]..., p[2]...)
    @inbounds for I in CartesianIndices(srcdata)
        I′ = CartesianIndex(TT.getindices(I.I, p_lin))
        dstdata[I′] = _braid_block!(
            dstdata[I′], srcdata[I], p, conjsrc, levels, twistmask, α, β, backend, allocator
        )
    end
    return tdst
end

@propagate_inbounds function TK._braid!(
        tdst::BlockTensorMap, tsrc::BlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        levels::IndexTuple, twistmask::Tuple{Vararg{Bool}}, α, β, backend, allocator
    )
    @boundscheck TK.spacecheck_transform(TK.permute, space(tdst), space(tsrc), p, conjsrc)
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    if iszero(β′)
        return _braid_dense!(tdst, tsrc, p, conjsrc, levels, twistmask, α′, Zero(), backend, allocator)
    else
        return _braid_dense!(tdst, tsrc, p, conjsrc, levels, twistmask, α′, β′, backend, allocator)
    end
end
@propagate_inbounds function _braid_sparse!(
        tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        levels::IndexTuple, twistmask::Tuple{Vararg{Bool}}, α′, β′, backend, allocator
    )
    p_lin = (p[1]..., p[2]...)
    γ = iszero(β′) ? Zero() : β′
    @inbounds for (I, v) in nonzero_pairs(tsrc)
        I′ = CartesianIndex(TT.getindices(I.I, p_lin))
        if tdst isa SparseBlockTensorMap
            existing = get(tdst.data, I′, nothing)
            if existing !== nothing
                w = _braid_block!(
                    existing, v, p, conjsrc, levels, twistmask, α′, γ, backend, allocator
                )
                w === existing || (tdst.data[I′] = w)
                continue
            end
        elseif haskey(tdst, I′)
            tdst[I′] = _braid_block!(
                tdst[I′], v, p, conjsrc, levels, twistmask, α′, γ, backend, allocator
            )
            continue
        end
        _set_newblock!(tdst, I′, allocator) do b
            # `@inbounds` doesn't reach into this closure
            @inbounds _braid_block!(b, v, p, conjsrc, levels, twistmask, α′, Zero(), backend, allocator)
        end
    end
    return tdst
end
@propagate_inbounds function TK._braid!(
        tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        levels::IndexTuple, twistmask::Tuple{Vararg{Bool}}, α, β, backend, allocator
    )
    @boundscheck TK.spacecheck_transform(TK.permute, space(tdst), space(tsrc), p, conjsrc)
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    p_lin = (p[1]..., p[2]...)
    _scale_untouched!(tdst, tsrc, β′, p_lin)
    if iszero(β′)
        return _braid_sparse!(tdst, tsrc, p, conjsrc, levels, twistmask, α′, Zero(), backend, allocator)
    else
        return _braid_sparse!(tdst, tsrc, p, conjsrc, levels, twistmask, α′, β′, backend, allocator)
    end
end
# a block tensor holding a single block is interchangeable with that block
@propagate_inbounds function TK._braid!(
        tdst::TensorMap, tsrc::AbstractBlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        levels::IndexTuple, twistmask::Tuple{Vararg{Bool}}, α, β, backend, allocator
    )
    if issparse(tsrc) && nonzero_length(tsrc) == 0
        iszero(β) ? zerovector!(tdst) : (isone(β) ? tdst : scale!(tdst, β))
        return tdst
    end
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    vsrc = issparse(tsrc) ? only(nonzero_values(tsrc)) : only(tsrc)
    if iszero(β′)
        return _braid_block!(tdst, vsrc, p, conjsrc, levels, twistmask, α′, Zero(), backend, allocator)
    else
        return _braid_block!(tdst, vsrc, p, conjsrc, levels, twistmask, α′, β′, backend, allocator)
    end
end
@propagate_inbounds function TK._braid!(
        tdst::AbstractBlockTensorMap, tsrc::TensorMap, p::Index2Tuple, conjsrc::Bool,
        levels::IndexTuple, twistmask::Tuple{Vararg{Bool}}, α, β, backend, allocator
    )
    @boundscheck TK.spacecheck_transform(TK.permute, space(tdst), space(tsrc), p, conjsrc)
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    if tdst isa BlockTensorMap
        if iszero(β′)
            _braid_block!(only(tdst), tsrc, p, conjsrc, levels, twistmask, α′, Zero(), backend, allocator)
        else
            _braid_block!(only(tdst), tsrc, p, conjsrc, levels, twistmask, α′, β′, backend, allocator)
        end
    else
        I1 = first(CartesianIndices(tdst))
        if haskey(tdst, I1)
            γ = iszero(β′) ? Zero() : β′
            tdst[I1] = _braid_block!(tdst[I1], tsrc, p, conjsrc, levels, twistmask, α′, γ, backend, allocator)
        else
            _set_newblock!(tdst, I1, allocator) do b
                _braid_block!(b, tsrc, p, conjsrc, levels, twistmask, α′, Zero(), backend, allocator)
            end
        end
    end
    return tdst
end

# transpose!
# ----------
# this unwraps adjoints and then calls `_transpose!`

@propagate_inbounds function _transpose_block!(tdst, tsrc, p, conjsrc, α, β, backend, allocator)
    tsrc′, p′, _, conjsrc′ = TK._unwrap_source(tsrc, p, nothing, conjsrc)
    return TK._transpose!(tdst, tsrc′, p′, conjsrc′, α, β, backend, allocator)
end
# no `twistmask` here, so the blocks of a `tdst'` can be unwrapped too, returning the block itself
@propagate_inbounds function _transpose_block!(
        tdst::AdjointTensorMap, tsrc, p, conjsrc, α, β, backend, allocator
    )
    tdst′, p′, conjsrc′, α′, β′ = TK._unwrap_destination(tdst, p, conjsrc, α, β)
    _transpose_block!(tdst′, tsrc, p′, conjsrc′, α′, β′, backend, allocator)
    return tdst
end

@propagate_inbounds function _transpose_dense!(
        tdst::BlockTensorMap, tsrc::BlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        α, β, backend, allocator
    )
    dstdata = parent(tdst)
    srcdata = parent(tsrc)
    p_lin = (p[1]..., p[2]...)
    @inbounds for I in CartesianIndices(srcdata)
        I′ = CartesianIndex(TT.getindices(I.I, p_lin))
        dstdata[I′] = _transpose_block!(dstdata[I′], srcdata[I], p, conjsrc, α, β, backend, allocator)
    end
    return tdst
end

@propagate_inbounds function TK._transpose!(
        tdst::BlockTensorMap, tsrc::BlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        α, β, backend, allocator
    )
    @boundscheck TK.spacecheck_transform(TK.permute, space(tdst), space(tsrc), p, conjsrc)
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    if iszero(β′)
        return _transpose_dense!(tdst, tsrc, p, conjsrc, α′, Zero(), backend, allocator)
    else
        return _transpose_dense!(tdst, tsrc, p, conjsrc, α′, β′, backend, allocator)
    end
end
@propagate_inbounds function TK._transpose!(
        tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        α, β, backend, allocator
    )
    @boundscheck TK.spacecheck_transform(TK.permute, space(tdst), space(tsrc), p, conjsrc)
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    p_lin = (p[1]..., p[2]...)
    _scale_untouched!(tdst, tsrc, β′, p_lin)
    if iszero(β′)
        @inbounds for (I, v) in nonzero_pairs(tsrc)
            I′ = CartesianIndex(TT.getindices(I.I, p_lin))
            _addblock!(tdst, I′, Zero(), allocator) do c, γ
                # `@inbounds` doesn't reach into this closure
                @inbounds _transpose_block!(c, v, p, conjsrc, α′, γ, backend, allocator)
            end
        end
    else
        @inbounds for (I, v) in nonzero_pairs(tsrc)
            I′ = CartesianIndex(TT.getindices(I.I, p_lin))
            _addblock!(tdst, I′, β′, allocator) do c, γ
                # `@inbounds` doesn't reach into this closure
                @inbounds _transpose_block!(c, v, p, conjsrc, α′, γ, backend, allocator)
            end
        end
    end
    return tdst
end
# a block tensor holding a single block is interchangeable with that block
@propagate_inbounds function TK._transpose!(
        tdst::TensorMap, tsrc::AbstractBlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        α, β, backend, allocator
    )
    if issparse(tsrc) && nonzero_length(tsrc) == 0
        iszero(β) ? zerovector!(tdst) : (isone(β) ? tdst : scale!(tdst, β))
        return tdst
    end
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    vsrc = issparse(tsrc) ? only(nonzero_values(tsrc)) : only(tsrc)
    if iszero(β′)
        return _transpose_block!(tdst, vsrc, p, conjsrc, α′, Zero(), backend, allocator)
    else
        return _transpose_block!(tdst, vsrc, p, conjsrc, α′, β′, backend, allocator)
    end
end
@propagate_inbounds function TK._transpose!(
        tdst::BlockTensorMap, tsrc::TensorMap, p::Index2Tuple, conjsrc::Bool,
        α, β, backend, allocator
    )
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    if iszero(β′)
        TK._transpose!(only(tdst), tsrc, p, conjsrc, α′, Zero(), backend, allocator)
    else
        TK._transpose!(only(tdst), tsrc, p, conjsrc, α′, β′, backend, allocator)
    end
    return tdst
end

Base.@constprop :aggressive function TK.insertleftunit(
        t::AbstractBlockTensorMap, i::Int = numind(t) + 1; kwargs...
    )
    W = TK.insertleftunit(space(t), i; kwargs...)
    tdst = similar(t, W)
    for (I, v) in nonzero_pairs(t)
        I′ = CartesianIndex(TT.insertafter(I.I, i - 1, (1,)))
        tdst[I′] = TK.insertleftunit(v, i; kwargs...)
    end
    return tdst
end

Base.@constprop :aggressive function TK.insertrightunit(
        t::AbstractBlockTensorMap, i::Int = numind(t) + 1; kwargs...
    )
    W = TK.insertrightunit(space(t), i; kwargs...)
    tdst = similar(t, W)
    for (I, v) in nonzero_pairs(t)
        I′ = CartesianIndex(TT.insertafter(I.I, i, (1,)))
        tdst[I′] = TK.insertrightunit(v, i; kwargs...)
    end
    return tdst
end

Base.@constprop :aggressive function TK.removeunit(
        t::AbstractBlockTensorMap, i::Int; kwargs...
    )
    W = TK.removeunit(space(t), i)
    tdst = similar(t, W)
    for (I, v) in nonzero_pairs(t)
        I′ = CartesianIndex(TT.deleteat(I.I, i))
        tdst[I′] = TK.removeunit(v, i)
    end
    return tdst
end

# twist!, twist
# -------------
# the in-place `twist!(t, inds)` twists each block in place
function TK.twist!(t::AbstractBlockTensorMap, is; inv::Bool = false)
    foreach(x -> twist!(x, is; inv), nonzero_values(t))
    return t
end

# `twist` and `twist!(tdst, tsrc, inds, α, β)` unwrap adjoints and then call `_twist!`

# unwrap just `tsrc`, see `_braid_block!`
# unlike in `_braid!`, `twistmask` refers to the legs of `tsrc`, so it's relabeled along with it
@propagate_inbounds function _twist_block!(
        tdst, tsrc, p, conjsrc, twistmask, inv, α, β, backend, allocator
    )
    tsrc′, p′, twistmask′, conjsrc′ = TK._unwrap_source(tsrc, p, twistmask, conjsrc)
    return TK._twist!(tdst, tsrc′, p′, conjsrc′, twistmask′, inv, α, β, backend, allocator)
end

@propagate_inbounds function _twist_dense!(
        tdst::BlockTensorMap, tsrc::BlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        twistmask::Tuple{Vararg{Bool}}, inv::Bool, α, β, backend, allocator
    )
    dstdata = parent(tdst)
    srcdata = parent(tsrc)
    p_lin = (p[1]..., p[2]...)
    @inbounds for I in CartesianIndices(srcdata)
        I′ = CartesianIndex(TT.getindices(I.I, p_lin))
        dstdata[I′] = _twist_block!(
            dstdata[I′], srcdata[I], p, conjsrc, twistmask, inv, α, β, backend, allocator
        )
    end
    return tdst
end

@propagate_inbounds function TK._twist!(
        tdst::BlockTensorMap, tsrc::BlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        twistmask::Tuple{Vararg{Bool}}, inv::Bool, α, β, backend, allocator
    )
    @boundscheck TK.spacecheck_transform(TK.permute, space(tdst), space(tsrc), p, conjsrc)
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    if iszero(β′)
        return _twist_dense!(tdst, tsrc, p, conjsrc, twistmask, inv, α′, Zero(), backend, allocator)
    else
        return _twist_dense!(tdst, tsrc, p, conjsrc, twistmask, inv, α′, β′, backend, allocator)
    end
end
@propagate_inbounds function TK._twist!(
        tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, p::Index2Tuple, conjsrc::Bool,
        twistmask::Tuple{Vararg{Bool}}, inv::Bool, α, β, backend, allocator
    )
    @boundscheck TK.spacecheck_transform(TK.permute, space(tdst), space(tsrc), p, conjsrc)
    TC = scalartype(tdst)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    p_lin = (p[1]..., p[2]...)
    _scale_untouched!(tdst, tsrc, β′, p_lin)
    if iszero(β′)
        @inbounds for (I, v) in nonzero_pairs(tsrc)
            I′ = CartesianIndex(TT.getindices(I.I, p_lin))
            _addblock!(tdst, I′, Zero(), allocator) do c, γ
                _twist_block!(c, v, p, conjsrc, twistmask, inv, α′, γ, backend, allocator)
            end
        end
    else
        @inbounds for (I, v) in nonzero_pairs(tsrc)
            I′ = CartesianIndex(TT.getindices(I.I, p_lin))
            _addblock!(tdst, I′, β′, allocator) do c, γ
                _twist_block!(c, v, p, conjsrc, twistmask, inv, α′, γ, backend, allocator)
            end
        end
    end
    return tdst
end
