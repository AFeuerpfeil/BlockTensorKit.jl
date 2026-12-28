# Compatibility shims for optional fork-only TensorKit internals.
# When running against the TensorKit fork, every helper forwards directly to TensorKit's
# internal hook (preserving GPU scoped blockview release, grouped GEMMs, and scalar
# normalization). When running against upstream/registry TensorKit, each helper falls back
# to the public upstream API or a no-op so BlockTensorKit loads and passes tests cleanly.

@static if isdefined(TK, :release_blockview!)
    @inline _tk_release_blockview!(b) = TK.release_blockview!(b)
elseif isdefined(TK, :_release_blockview!)
    @inline _tk_release_blockview!(b) = TK._release_blockview!(b)
else
    @inline _tk_release_blockview!(::Any) = nothing
end

@static if isdefined(TK, :_has_releasable_storage)
    @inline _tk_has_releasable_storage(data) = TK._has_releasable_storage(data)
else
    @inline _tk_has_releasable_storage(::Any) = false
end

@static if isdefined(TK, :blockview_releasable)
    @inline _tk_blockview_releasable(t) = TK.blockview_releasable(t)
elseif isdefined(TK, :_blockview_releasable)
    @inline _tk_blockview_releasable(t) = TK._blockview_releasable(t)
else
    @inline _tk_blockview_releasable(::Any) = false
end

@static if isdefined(TK, :_make_block_mat)
    @inline _tk_make_block_mat(data, r, sz) = TK._make_block_mat(data, r, sz)
else
    @inline _tk_make_block_mat(data::AbstractVector, r::UnitRange{Int}, sz::Dims{2}) =
        reshape(view(data, r), sz)
end

@static if isdefined(TK, :blockview)
    @inline _tk_blockview(t, c::Sector) = TK.blockview(t, c)
elseif isdefined(TK, :_blockview)
    @inline _tk_blockview(t, c::Sector) = TK._blockview(t, c)
else
    @inline _tk_blockview(t, c::Sector) = block(t, c)
end

@inline function _release_blockview_for!(t, b)
    _tk_blockview_releasable(t) && _tk_release_blockview!(b)
    return nothing
end
@inline function _release_blockview_for!(t::AdjointTensorMap, b::LinearAlgebra.Adjoint)
    return _release_blockview_for!(parent(t), parent(b))
end

@inline function _release_subview!(v, base)
    if v isa SubArray
        p = parent(v)
        p !== base && _tk_release_blockview!(p)
    elseif v !== base
        _tk_release_blockview!(v)
    end
    return nothing
end

@inline _with_tk_blockviews(f, c, acc::Tuple) = f(c, acc)
@inline function _with_tk_blockviews(f, c, acc::Tuple, t, rest...)
    b = _tk_blockview(t, c)
    try
        return _with_tk_blockviews(f, c, (acc..., b), rest...)
    finally
        _release_blockview_for!(t, b)
    end
end

@static if isdefined(TK, :foreachblockview)
    @inline _tk_foreachblock(f, ts...; scheduler = nothing) =
        TK.foreachblockview(f, ts...; scheduler = scheduler)
elseif isdefined(TK, :_foreachblock)
    @inline _tk_foreachblock(f, ts...; scheduler = nothing) =
        TK._foreachblock(f, ts...; scheduler = scheduler)
else
    @inline _tk_foreachblock(f, ts...; scheduler = nothing) =
        TK.foreachblock(f, ts...; scheduler = scheduler)
end

# Untyped `adjA`, `adjB` avoid Julia 1.13+ MethodTable backedge explosion when callers infer abstract types.
@inline function _matmul_adj!(MC, MA, adjA, MB, adjB, α, β)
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

function _tk_dense_block_mul_fallback!(
        dataC, bsC, dataA, bsA, adjA::Bool, dataB, bsB, adjB::Bool, α, β
    )
    pC = pairs(bsC)
    pA = pairs(bsA)
    pB = pairs(bsB)
    nextC = iterate(pC)
    nextA = iterate(pA)
    nextB = iterate(pB)
    @inbounds while !isnothing(nextC)
        (cC, (szC, rC)), stateC = nextC
        if !isnothing(nextA) && !isnothing(nextB)
            (cA, (szA, rA)), stateA = nextA
            (cB, (szB, rB)), stateB = nextB
            if cA == cC && cB == cC
                MC = _tk_make_block_mat(dataC, rC, szC)
                try
                    MA = _tk_make_block_mat(dataA, rA, szA)
                    try
                        MB = _tk_make_block_mat(dataB, rB, szB)
                        try
                            _matmul_adj!(MC, MA, adjA, MB, adjB, α, β)
                        finally
                            _tk_release_blockview!(MB)
                        end
                    finally
                        _tk_release_blockview!(MA)
                    end
                finally
                    _tk_release_blockview!(MC)
                end
                nextA = iterate(pA, stateA)
                nextB = iterate(pB, stateB)
                nextC = iterate(pC, stateC)
            elseif cA < cC
                nextA = iterate(pA, stateA)
            elseif cB < cC
                nextB = iterate(pB, stateB)
            else
                if !isone(β)
                    MC = _tk_make_block_mat(dataC, rC, szC)
                    try
                        iszero(β) ? fill!(MC, zero(eltype(MC))) : rmul!(MC, β)
                    finally
                        _tk_release_blockview!(MC)
                    end
                end
                nextC = iterate(pC, stateC)
            end
        else
            if !isone(β)
                MC = _tk_make_block_mat(dataC, rC, szC)
                try
                    iszero(β) ? fill!(MC, zero(eltype(MC))) : rmul!(MC, β)
                finally
                    _tk_release_blockview!(MC)
                end
            else
                break
            end
            nextC = iterate(pC, stateC)
        end
    end
    return nothing
end

@static if isdefined(TK, :_dense_block_mul!)
    @inline function _tk_dense_block_mul!(
            dataC, bsC, dataA, bsA, adjA::Bool, dataB, bsB, adjB::Bool, α, β
        )
        return TK._dense_block_mul!(
            dataC, bsC, dataA, bsA, adjA, dataB, bsB, adjB, α, β
        )
    end
else
    @inline function _tk_dense_block_mul!(
            dataC, bsC, dataA, bsA, adjA::Bool, dataB, bsB, adjB::Bool, α, β
        )
        return _tk_dense_block_mul_fallback!(
            dataC, bsC, dataA, bsA, adjA, dataB, bsB, adjB, α, β
        )
    end
end

# Untyped `T`, `α` avoid Julia 1.13+ MethodTable backedge explosion when callers infer abstract `scalartype(C)`.
@static if isdefined(TK, :_normalize_scalar)
    @inline _tk_normalize_scalar(T, α) = TK._normalize_scalar(T, α)
else
    @inline _tk_normalize_scalar(T, α::Union{One, Zero}) = α
    @inline _tk_normalize_scalar(T, α) =
        promote_type(T, typeof(α)) === T ? convert(T, α) : α
end

# Fork TensorKit implements `Dictionaries.gettoken` on `BlockIterator` (under `AbstractBlockIterator`),
# whereas registry TensorKit v0.17.x does not and defines `iter[c]` directly on `BlockIterator{<:AbstractTensorMap}`.
@static if isdefined(TK, :AbstractBlockIterator)
    @inline function _tk_getblock(b::TK.BlockIterator{<:AbstractTensorMap}, c::Sector)
        found, token = TK.Dictionaries.gettoken(b, c)
        return found ? TK.Dictionaries.gettokenvalue(b, token) : block(b.t, c)
    end
else
    @inline _tk_getblock(b::TK.BlockIterator{<:AbstractTensorMap}, c::Sector) = b[c]
end
