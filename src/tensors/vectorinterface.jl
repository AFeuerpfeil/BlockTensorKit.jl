# zerovector
# ----------
VI.zerovector!(t::AbstractBlockTensorMap) = (zerovector!(parent(t)); t)
# blocks of temporaries belong to an allocator, and are kept until `tensorfree!`
function VI.zerovector!(t::SparseBlockTensorMap)
    istemp(t) ? foreach(zerovector!, nonzero_values(t)) : empty!(t.data)
    return t
end

# scale
# -----
function VI.scale!(t::AbstractBlockTensorMap, α::Number)
    foreach(Base.Fix2(scale!, α), nonzero_values(t))
    return t
end

VI.scale!(ty::AbstractBlockTensorMap, tx::AbstractBlockTensorMap, α::Number) =
    add!(ty, tx, α, Zero())

# add
# ---
function VI.add(ty::AbstractBlockTensorMap, tx::AbstractBlockTensorMap, α::Number, β::Number)
    S = TK.check_spacetype(ty, tx)
    space(ty) == space(tx) || throw(SpaceMismatch("$(space(ty)) ≠ $(space(tx))"))

    # result type defaults to TensorMap if the types don't match to avoid assymmetric
    # implementation via zerovector(ty, T) vs zerovector(tx, T)
    # This would give issues for example with DiagonalTensorMap + TensorMap
    T = VectorInterface.promote_add(ty, tx, α, β)
    tdst = if typeof(ty) === typeof(tx)
        similar(ty, T)
    else
        M = TK.promote_storagetype(TK.similarstoragetype(ty, T), TK.similarstoragetype(tx, T))
        if issparse(ty) && issparse(tx)
            sparseblocktensormaptype(S, numout(ty), numin(ty), M)(undef, space(ty))
        else
            blocktensormaptype(S, numout(ty), numin(ty), M)(undef, space(ty))
        end
    end

    # skip the full pass over the operand whose coefficient vanishes
    iszero(β) && return scale!(tdst, tx, α)
    iszero(α) && return scale!(tdst, ty, β)
    return add!(scale!(tdst, ty, β), tx, α)
end

function VI.add!(ty::AbstractBlockTensorMap, tx::AbstractBlockTensorMap, α::Number, β::Number)
    space(ty) == space(tx) || throw(SpaceMismatch("$(space(ty)) ≠ $(space(tx))"))
    TC = scalartype(ty)
    α′ = _norm_alpha(TC, α)
    β′ = _norm_beta(TC, β)
    if iszero(α′)
        iszero(β′) ? zerovector!(ty) : (isone(β′) || scale!(ty, β′))
        return ty
    end
    _scale_untouched!(ty, tx, β′)
    if iszero(β′)
        for (I, v) in nonzero_pairs(tx)
            _addblock!((y, γ) -> add!!(y, v, α′, γ), ty, I, Zero())
        end
    else
        for (I, v) in nonzero_pairs(tx)
            _addblock!((y, γ) -> add!!(y, v, α′, γ), ty, I, β′)
        end
    end
    return ty
end

# scalar normalization to prevent specialization explosion on Bool/Int/Float
# while preserving `One()`/`Zero()` fast paths and wider scalar precision
# (e.g. Float64 on Float32/Int tensors). Keep untyped so callers with abstract
# `scalartype(C)` do not emit uncovered MethodTable backedges on Julia 1.13+.
@inline _norm_alpha(T, α) = _tk_normalize_scalar(T, α)
@inline _norm_beta(T, β) = _tk_normalize_scalar(T, β)

# blockwise updates
# -----------------
@inline function _addblock!(
        f, t::AbstractBlockTensorMap, I::CartesianIndex, β::Number = one(scalartype(t)), allocator = nothing
    )
    if t isa SparseBlockTensorMap
        existing = get(t.data, I, nothing)
        if existing !== nothing
            w = iszero(β) ? f(existing, Zero()) : f(existing, β)
            w === existing || (t.data[I] = w)
            return t
        end
    elseif haskey(t, I)
        t[I] = iszero(β) ? f(t[I], Zero()) : f(t[I], β)
        return t
    end
    _set_newblock!(b -> f(b, Zero()), t, I, allocator)
    return t
end

function _scale_untouched!(
        t::AbstractBlockTensorMap, tsrc::AbstractTensorMap, β::Number, p::IndexTuple = ntuple(identity, numind(t))
    )
    (issparse(tsrc) && !isone(β)) || return t
    q = TT.invperm(p)
    istouched(I) = haskey(tsrc, CartesianIndex(TT.getindices(I.I, q)))
    if issparse(t) && iszero(β) && !istemp(t)
        filter!(istouched ∘ first, parent(t))
    else
        for (I, v) in nonzero_pairs(t)
            istouched(I) || (iszero(β) ? zerovector!(v) : scale!(v, β))
        end
    end
    return t
end

# inner
# -----
function VI.inner(x::AbstractBlockTensorMap, y::AbstractBlockTensorMap)
    space(x) == space(y) || throw(SpaceMismatch("$(space(x)) ≠ $(space(y))"))
    T = VI.promote_inner(x, y)
    s = zero(T)
    # only entries that are nonzero in both contribute: probe the larger with the smaller
    if issparse(x) && issparse(y)
        if nonzero_length(x) <= nonzero_length(y)
            if y isa SparseBlockTensorMap
                for (I, v) in nonzero_pairs(x)
                    w = get(y.data, I, nothing)
                    w === nothing || (s += inner(v, w))
                end
            else
                for (I, v) in nonzero_pairs(x)
                    haskey(y, I) && (s += inner(v, y[I]))
                end
            end
        else
            if x isa SparseBlockTensorMap
                for (I, w) in nonzero_pairs(y)
                    v = get(x.data, I, nothing)
                    v === nothing || (s += inner(v, w))
                end
            else
                for (I, w) in nonzero_pairs(y)
                    haskey(x, I) && (s += inner(x[I], w))
                end
            end
        end
        return s
    end
    if issparse(y)
        @inbounds for (I, w) in nonzero_pairs(y)
            s += inner(x[I], w)
        end
    else
        @inbounds for (I, v) in nonzero_pairs(x)
            s += inner(v, y[I])
        end
    end
    return s
end
