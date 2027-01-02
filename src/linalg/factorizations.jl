using MatrixAlgebraKit
using MatrixAlgebraKit: AbstractAlgorithm, YALAPACK.BlasMat, Algorithm
import MatrixAlgebraKit as MAK

# Type piracy for defining the MAK rules on BlockArrays!
# -----------------------------------------------------
for f in
    [
        :svd_compact, :svd_full, :svd_vals,
        :qr_compact, :qr_full, :qr_null,
        :lq_compact, :lq_full, :lq_null,
        :eig_full, :eig_vals, :eigh_full, :eigh_vals,
        :left_polar, :right_polar,
        :project_hermitian, :project_antihermitian, :project_isometric,
    ]
    f! = Symbol(f, :!)
    @eval MAK.default_algorithm(::typeof($f!), ::Type{T}; kwargs...) where {T <: AbstractBlockTensorMap} =
        MAK.default_algorithm($f!, eltype(T); kwargs...)
end

# Untyped helpers avoid Julia 1.13+ MethodTable backedges while deduplicating wrapped releases.
@inline function _unwrap_release_target(b)
    b isa Union{LinearAlgebra.Adjoint, LinearAlgebra.Transpose} &&
        return _unwrap_release_target(parent(b))
    b isa LinearAlgebra.Diagonal && return _unwrap_release_target(b.diag)
    b isa SubArray && return _unwrap_release_target(parent(b))
    return b
end

@inline _is_in_tuple(t, ::Tuple{}) = false
@inline _is_in_tuple(t, prev::Tuple) = t === first(prev) || _is_in_tuple(t, Base.tail(prev))

@inline _release_factor_tuple!(::Tuple{}, prev) = nothing
@inline function _release_factor_tuple!(bs::Tuple, prev)
    t = _unwrap_release_target(first(bs))
    _is_in_tuple(t, prev) || _tk_release_blockview!(t)
    return _release_factor_tuple!(Base.tail(bs), (prev..., t))
end

@inline _copy_blocks_tuple!(::Tuple{}, ::Tuple{}) = nothing
@inline function _copy_blocks_tuple!(outs::Tuple, targets::Tuple)
    b′ = first(outs)
    b = first(targets)
    b === b′ || copy_blocks!(b, b′)
    return _copy_blocks_tuple!(Base.tail(outs), Base.tail(targets))
end

@noinline function _copy_and_release_factors!(outs, targets, dense, keep)
    try
        _copy_blocks_tuple!(outs, targets)
    finally
        prev = isempty(keep) ? (_unwrap_release_target(dense),) :
            (_unwrap_release_target(dense), only(keep))
        _release_factor_tuple!(outs, prev)
    end
    return nothing
end

@noinline function _with_dense_factorization(
        op, tblock, targets, alg, ::Val{inplace},
    ) where {inplace}
    dense = similar_dense(tblock)
    try
        if inplace
            Nblock = only(targets)
            Nblock′ = op(copy_dense!(dense, tblock), Nblock, alg)
            Nblock === Nblock′ || _copy_and_release_factors!(
                (Nblock′,), targets, dense, (_unwrap_release_target(Nblock),),
            )
        else
            outs = op(copy_dense!(dense, tblock), alg)
            _copy_and_release_factors!(outs isa Tuple ? outs : (outs,), targets, dense, ())
        end
    finally
        dense !== tblock && _tk_release_blockview!(dense)
    end
    return nothing
end

for f! in (
        :qr_compact!, :qr_full!, :lq_compact!, :lq_full!,
        :eig_full!, :eigh_full!, :svd_compact!, :svd_full!,
        :left_polar!, :right_polar!,
    )
    @eval function MAK.$f!(t::AbstractBlockTensorMap, F, alg::AbstractAlgorithm)
        _tk_foreachblock(t, F...) do _, (tblock, Fblocks...)
            _with_dense_factorization(MAK.$f!, tblock, Fblocks, alg, Val(false))
        end
        return F
    end
end

# Handle these separately because single output instead of tuple
for f! in (
        :qr_null!, :lq_null!,
        :project_hermitian!, :project_antihermitian!, :project_isometric!,
    )
    @eval function MAK.$f!(t::AbstractBlockTensorMap, N, alg::AbstractAlgorithm)
        _tk_foreachblock(t, N) do _, (tblock, Nblock)
            _with_dense_factorization(MAK.$f!, tblock, (Nblock,), alg, Val(false))
        end
        return N
    end
end

# Eigen/singular values write directly into the preallocated SectorVector block
for f! in (:svd_vals!, :eig_vals!, :eigh_vals!)
    @eval function MAK.$f!(t::AbstractBlockTensorMap, N, alg::AbstractAlgorithm)
        _tk_foreachblock(t, N) do _, (tblock, Nblock)
            _with_dense_factorization(MAK.$f!, tblock, (Nblock,), alg, Val(true))
        end
        return N
    end
end

# Default algorithm
# -----------------
# Needed for disambiguation
for f in [
        :lq_full, :lq_compact, :lq_null,
        :qr_full, :qr_compact, :qr_null,
        :schur_full, :schur_vals,
        :eig_full, :eig_vals, :eig_trunc, :eig_trunc_no_error,
        :eigh_full, :eigh_vals, :eigh_trunc, :eigh_trunc_no_error,
        :svd_full, :svd_compact, :svd_trunc, :svd_trunc_no_error, :svd_vals,
        :left_polar, :right_polar,
        :left_orth, :right_orth, :left_null, :right_null,
        :project_hermitian, :project_antihermitian, :project_isometric,
    ]
    f! = Symbol(f, :!)
    @eval MAK.$f!(t::AbstractBlockTensorMap, alg::DefaultAlgorithm) =
        MAK.$f!(t, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
    @eval MAK.$f!(t::AbstractBlockTensorMap, out, alg::DefaultAlgorithm) =
        MAK.$f!(t, out, MAK.select_algorithm(MAK.$f!, t, nothing; alg.kwargs...))
end

# specializations until fixes in base packages:
# - `similar(::MulAdd{<:AbstractBlockLayout,...})` hardcodes `Array` blocks, so `A' * A` on
#   non-CPU blocks mixes host and device storage (JuliaArrays/BlockArrays.jl#215).
# - `MAK.diagview` silently does not alias into a `BlockMatrix`, so subtracting the identity there is a no-op.
# Densifying sidesteps both, and preserves the storage type of the blocks.
function MAK.is_left_isometric(A::BlockMatrix; kwargs...)
    dense = similar_dense(A)
    try
        return MAK.is_left_isometric(copy_dense!(dense, A); kwargs...)
    finally
        dense !== A && _tk_release_blockview!(dense)
    end
end
function MAK.is_right_isometric(A::BlockMatrix; kwargs...)
    dense = similar_dense(A)
    try
        return MAK.is_right_isometric(copy_dense!(dense, A); kwargs...)
    finally
        dense !== A && _tk_release_blockview!(dense)
    end
end

# Make sure sparse blocktensormaps have dense outputs
function MAK.initialize_output(::typeof(qr_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = ⊕(fuse(codomain(t)))
    Q = dense_similar(t, codomain(t) ← V_Q)
    R = dense_similar(t, V_Q ← domain(t))
    return Q, R
end
function MAK.initialize_output(::typeof(qr_compact!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    Q = dense_similar(t, codomain(t) ← V_Q)
    R = dense_similar(t, V_Q ← domain(t))
    return Q, R
end
function MAK.initialize_output(::typeof(qr_null!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    V_N = ⊖(fuse(codomain(t)), V_Q)
    N = dense_similar(t, codomain(t) ← V_N)
    return N
end

function MAK.initialize_output(::typeof(lq_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = ⊕(fuse(domain(t)))
    L = dense_similar(t, codomain(t) ← V_Q)
    Q = dense_similar(t, V_Q ← domain(t))
    return L, Q
end
function MAK.initialize_output(::typeof(lq_compact!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    L = dense_similar(t, codomain(t) ← V_Q)
    Q = dense_similar(t, V_Q ← domain(t))
    return L, Q
end
function MAK.initialize_output(::typeof(lq_null!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_Q = infimum(fuse(codomain(t)), fuse(domain(t)))
    V_N = ⊖(fuse(domain(t)), V_Q)
    N = dense_similar(t, V_N ← domain(t))
    return N
end

function MAK.initialize_output(::typeof(left_polar!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    W = dense_similar(t, space(t))
    P = dense_similar(t, domain(t) ← domain(t))
    return W, P
end

function MAK.initialize_output(::typeof(right_polar!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    P = dense_similar(t, codomain(t) ← codomain(t))
    Wᴴ = dense_similar(t, space(t))
    return P, Wᴴ
end

function MAK.initialize_output(::typeof(eigh_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_D = ⊕(fuse(domain(t)))
    T = real(scalartype(t))
    D = TK.similar_diagonal(t, T, V_D)
    V = dense_similar(t, codomain(t) ← V_D)
    return D, V
end

function MAK.initialize_output(::typeof(eig_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_D = ⊕(fuse(domain(t)))
    Tc = complex(scalartype(t))
    D = TK.similar_diagonal(t, Tc, V_D)
    V = dense_similar(t, Tc, codomain(t) ← V_D)
    return D, V
end

function MAK.initialize_output(::typeof(svd_full!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_cod = ⊕(fuse(codomain(t)))
    V_dom = ⊕(fuse(domain(t)))
    U = dense_similar(t, codomain(t) ← V_cod)
    S = similar(t, real(scalartype(t)), V_cod ← V_dom)
    Vᴴ = dense_similar(t, V_dom ← domain(t))
    return U, S, Vᴴ
end
function MAK.initialize_output(::typeof(svd_compact!), t::AbstractBlockTensorMap, ::AbstractAlgorithm)
    V_cod = V_dom = infimum(fuse(codomain(t)), fuse(domain(t)))
    U = dense_similar(t, codomain(t) ← V_cod)
    S = TK.similar_diagonal(t, real(scalartype(t)), V_cod)
    Vᴴ = dense_similar(t, V_dom ← domain(t))
    return U, S, Vᴴ
end

# Disambiguate Diagonal implementations
# -------------------------------------
# these shouldn't ever happen as blocktensors aren't diagonal
for f! in (
        :eig_full!, :eig_vals!, :eigh_full!, :eigh_vals!,
        :lq_compact!, :lq_full!, :qr_compact!, :qr_full!,
        :svd_full!, :svd_compact!, :svd_vals!,
    )
    @eval MAK.initialize_output(::typeof($f!), t::AbstractBlockTensorMap, ::DiagonalAlgorithm) =
        error("Blocktensors are incompatible with diagonal algorithm")
    @eval MAK.$f!(::AbstractBlockTensorMap, x, ::DiagonalAlgorithm) =
        error("Blocktensors are incompatible with diagonal algorithm")
end

@inline _normalize_trunc_inds(n::Int, ::Colon) = 1:n
@inline _normalize_trunc_inds(::Int, I::AbstractVector{Bool}) = findall(I)
@inline _normalize_trunc_inds(::Int, I) = I

function _partition_block_inds(sel::AbstractUnitRange{Int}, r::AbstractUnitRange{Int})
    lo = max(first(sel), first(r))
    hi = min(last(sel), last(r))
    lo > hi && return (1:0, 1:0)
    off_d = first(sel) - 1
    off_s = first(r) - 1
    return ((lo - off_d):(hi - off_d), (lo - off_s):(hi - off_s))
end
function _partition_block_inds(sel, r::AbstractUnitRange{Int})
    pos = findall(in(r), sel)
    isempty(pos) && return (pos, pos)
    return (pos, sel[pos] .- (first(r) - 1))
end

@inline function _copy_trunc_subblock!(dst_dense, r_dst, c_dst, a, r_src, c_src)
    abase = a isa SubArray ? parent(a) : a
    dst_base = dst_dense isa SubArray ? parent(dst_dense) : dst_dense
    sv = view(a, r_src, c_src)
    try
        dv = view(dst_dense, r_dst, c_dst)
        try
            dv .= sv
        finally
            _release_subview!(dv, dst_base)
        end
    finally
        _release_subview!(sv, abase)
    end
    return nothing
end

function _truncate_copy!(
        tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, inds, ::Val{cod}
    ) where {cod}
    for c in blocksectors(tdst)
        I = get(inds, c, nothing)
        @assert !isnothing(I)
        dst_block = _tk_blockview(tdst, c)
        try
            src_block = _tk_blockview(tsrc, c)
            try
                dst_dense = similar_dense(dst_block)
                try
                    if src_block isa AbstractBlockMatrix
                        sel = _normalize_trunc_inds(size(src_block, cod ? 1 : 2), I)
                        rowaxis, colaxis = axes(src_block)
                        if cod
                            for bi in blockaxes(src_block, 1)
                                dst_idx, src_idx = _partition_block_inds(sel, rowaxis[bi])
                                isempty(dst_idx) && continue
                                for bj in blockaxes(src_block, 2)
                                    a = view(src_block, bi, bj)
                                    isempty(a) && continue
                                    _copy_trunc_subblock!(
                                        dst_dense, dst_idx, colaxis[bj], a, src_idx, :
                                    )
                                end
                            end
                        else
                            for bj in blockaxes(src_block, 2)
                                dst_idx, src_idx = _partition_block_inds(sel, colaxis[bj])
                                isempty(dst_idx) && continue
                                for bi in blockaxes(src_block, 1)
                                    a = view(src_block, bi, bj)
                                    isempty(a) && continue
                                    _copy_trunc_subblock!(
                                        dst_dense, rowaxis[bi], dst_idx, a, :, src_idx
                                    )
                                end
                            end
                        end
                    else
                        src_base = src_block isa SubArray ? parent(src_block) : src_block
                        v = cod ? view(src_block, I, :) : view(src_block, :, I)
                        try
                            dst_dense .= v
                        finally
                            _release_subview!(v, src_base)
                        end
                    end
                    # deal with the case where the output is not in-place
                    dst_dense === dst_block || copy_blocks!(dst_block, dst_dense)
                finally
                    dst_dense !== dst_block && _tk_release_blockview!(dst_dense)
                end
            finally
                _release_blockview_for!(tsrc, src_block)
            end
        finally
            _release_blockview_for!(tdst, dst_block)
        end
    end
    return tdst
end

function TensorKit.Factorizations.truncate_domain!(tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, inds)
    return _truncate_copy!(tdst, tsrc, inds, Val(false))
end
function TensorKit.Factorizations.truncate_codomain!(tdst::AbstractBlockTensorMap, tsrc::AbstractBlockTensorMap, inds)
    return _truncate_copy!(tdst, tsrc, inds, Val(true))
end
