similar_dense(::Type{Vector{T}}, sz::Dims{N}) where {T, N} = Array{T, N}(undef, sz)
similar_dense(::Type{TA}, sz) where {T, N, P, TA <: Base.SubArray{T, N, P}} = similar_dense(P, sz)
similar_dense(::Type{TA}, sz) where {T, N, P, TA <: Base.ReshapedArray{T, N, P}} = similar_dense(P, sz)
similar_dense(::Type{TA}, sz) where {T, N, TA <: AbstractArray{T, N}} = TA(undef, sz)
function similar_dense(A::BlockMatrix{T, R}) where {T, R}
    Adense = similar_dense(eltype(R), size(A))
    return Adense
end

function copy_dense!(Adense, A::AbstractBlockMatrix)
    rowaxis, colaxis = axes(A)
    for bj in blockaxes(A, 2), bi in blockaxes(A, 1)
        a = view(A, bi, bj)
        isempty(a) && continue
        v = view(Adense, rowaxis[bi], colaxis[bj])
        try
            copy!(v, a)
        finally
            if v isa SubArray
                p = parent(v)
                p !== Adense && TK._release_blockview!(p)
            elseif v !== Adense
                TK._release_blockview!(v)
            end
        end
    end
    return Adense
end
copy_dense!(Adense, A) = copy!(Adense, A)

function copy_blocks!(A::BlockMatrix, Adense)
    rowaxis, colaxis = axes(A)
    for bj in blockaxes(A, 2), bi in blockaxes(A, 1)
        a = view(A, bi, bj)
        isempty(a) && continue
        v = view(Adense, rowaxis[bi], colaxis[bj])
        try
            copy!(a, v)
        finally
            if v isa SubArray
                p = parent(v)
                p !== Adense && TK._release_blockview!(p)
            elseif v !== Adense
                TK._release_blockview!(v)
            end
        end
    end
    return A
end
copy_blocks!(A, Adense) = copyto!(A, Adense)

function MAK.zero!(A::BlockMatrix)
    for bj in blockaxes(A, 2), bi in blockaxes(A, 1)
        a = view(A, bi, bj)
        MAK.zero!(a)
    end
    return A
end

function MAK.one!(A::BlockMatrix)
    rowaxis, colaxis = axes(A)
    for bj in blockaxes(A, 2), bi in blockaxes(A, 1)
        a = view(A, bi, bj)
        MAK.zero!(a)
        isempty(a) && continue
        k = first(rowaxis[bi]) - first(colaxis[bj])
        v = view(a, MAK.diagind(a, k))
        try
            v .= one(eltype(a))
        finally
            if v isa SubArray
                p = parent(v)
                p !== a && TK._release_blockview!(p)
            elseif v !== a
                TK._release_blockview!(v)
            end
        end
    end
    return A
end
