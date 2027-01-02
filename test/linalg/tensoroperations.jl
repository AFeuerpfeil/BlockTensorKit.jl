using Test, TestExtras
using BlockTensorKit
using TensorKit
using TensorOperations
using Random
using LinearAlgebra: norm, mul!

##
Vtr = (
    SumSpace(ℂ^2, ℂ^1),
    SumSpace(ℂ^1, ℂ^2, ℂ^1)',
    SumSpace(ℂ^2, ℂ^3),
    SumSpace(ℂ^2, ℂ^2, ℂ^2),
    SumSpace(ℂ^1, ℂ^2, ℂ^3)',
)
W = Vtr[1] ⊗ Vtr[2] ⊗ Vtr[3] ← Vtr[4] ⊗ Vtr[5]
@testset "tensorcopy" begin
    for T in (Float32, ComplexF32), Asparse in (false, true)
        A = Asparse ? randn(T, W) : sprand(T, W, 0.5)
        B = convert(TensorMap, A)
        @tensor C1[4, 5, 1, 3, 2] := A[1, 2, 3, 4, 5]
        @tensor C2[4, 5, 1, 3, 2] := B[1, 2, 3, 4, 5]
        @test convert(TensorMap, C1) ≈ C2
    end
end
##

@testset "tensoradd" begin
    for T in (Float32, ComplexF32), Asparse in (false, true), Bsparse in (false, true)
        A = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        B = !Bsparse ? randn(T, W) : sprand(T, W, 0.5)
        α = randn(T)
        @tensor C1[a, b, c, d, e] := A[a, b, c, d, e] + α * B[a, b, c, d, e]
        @tensor C2[a, b, c, d, e] :=
            convert(TensorMap, A)[a, b, c, d, e] + α * convert(TensorMap, B)[a, b, c, d, e]
        @test convert(TensorMap, C1) ≈ C2

        D = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        E = TensorOperations.tensoralloc_add(T, D, ((3, 2, 1, 5, 4), ()), true, Val(false))
        if Bsparse
            E = sparse(E)
        end
        E = Random.randn!(E)
        @tensor F1[a, b, c, d, e] := E[a, b, c, d, e] + α * conj(D[c, b, a, e, d])

        @tensor F2[a, b, c, d, e] :=
            convert(TensorMap, E)[a, b, c, d, e] +
            α * conj(convert(TensorMap, D)[c, b, a, e, d])
        @test convert(TensorMap, F1) ≈ F2
    end
end
##

# `TO.tensoradd!` is called directly here rather than through `@tensor`, so that the blockwise
# implementations stay covered independently of how TensorKit routes its index manipulations.
@testset "tensoradd! entry point" begin
    for T in (Float32, ComplexF32), Asparse in (false, true), p in (((3, 2, 1, 5, 4), ()), ((4, 5), (1, 3, 2))),
            conjA in (false, true)
        A = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        C = TensorOperations.tensoralloc_add(T, A, p, conjA, Val(false))
        Cref = TensorOperations.tensoralloc_add(T, convert(TensorMap, A), p, conjA, Val(false))
        TensorOperations.tensoradd!(
            C, A, p, conjA, one(T), zero(T),
            TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
        )
        TensorOperations.tensoradd!(
            Cref, convert(TensorMap, A), p, conjA, one(T), zero(T),
            TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
        )
        @test convert(TensorMap, C) ≈ Cref
        @test norm(C) ≈ norm(A)
    end
end
##

# The planar entry points are reached through `transpose!`, `trace_permute!` and `contract!`
# rather than through methods defined here, so they are pinned separately: a change in how
# TensorKit routes them would otherwise go unnoticed until it reached users.
@testset "planar entry points" begin
    for T in (Float32, ComplexF32), Asparse in (false, true)
        A = !Asparse ? randn(T, W) : sprand(T, W, 0.5)
        Ad = convert(TensorMap, A)
        # `(p₁..., reverse(p₂)...)` must be a cyclic rotation of (1, 2, 3, 5, 4) for this `W`
        for p in (((1, 2, 3), (4, 5)), ((1, 2), (4, 5, 3)), ((2, 3, 5), (1, 4)), ((3, 5, 4), (2, 1)))
            C = TensorOperations.tensoralloc_add(T, A, p, false, Val(false))
            Cd = TensorOperations.tensoralloc_add(T, Ad, p, false, Val(false))
            TensorKit.planaradd!(C, A, p, one(T), zero(T))
            TensorKit.planaradd!(Cd, Ad, p, one(T), zero(T))
            @test convert(TensorMap, C) ≈ Cd
            @test norm(C) ≈ norm(A)
        end

        # the planar order of a 2 <- 2 tensor is (1, 2, 4, 3), so legs 2 and 4 are the
        # cyclically adjacent pair that can be traced
        WB = W[1] ⊗ W[2] ← W[3] ⊗ W[2]
        B = !Asparse ? randn(T, WB) : sprand(T, WB, 0.7)
        @planar C1[a; b] := B[a c; b c]
        @planar C2[a; b] := convert(TensorMap, B)[a c; b c]
        @test convert(TensorMap, C1) ≈ C2

        WA, WB = W[1] ← W[3], W[3] ← W[2]'
        D = !Asparse ? randn(T, WA) : sprand(T, WA, 0.7)
        E = !Asparse ? randn(T, WB) : sprand(T, WB, 0.7)
        @planar F1[a; b] := D[a; c] * E[c; b]
        @planar F2[a; b] := convert(TensorMap, D)[a; c] * convert(TensorMap, E)[c; b]
        @test convert(TensorMap, F1) ≈ F2
    end
end

# for non-bosonic sectors `planartrace!` doesn't go through `trace_permute!`
@testset "planartrace! (fermionic, B sparse = $Bsparse, C sparse = $Csparse)" for Bsparse in (false, true),
        Csparse in (false, true)
    F = Vect[FermionParity]
    V1, V2, V3 = F(0 => 1, 1 => 1) ⊞ F(0 => 2), F(1 => 1) ⊞ F(0 => 1, 1 => 2), F(0 => 2, 1 => 1) ⊞ F(1 => 1)
    T = ComplexF64
    B = Bsparse ? sprand(T, V1 ⊗ V2 ← V3 ⊗ V2, 0.6) : randn(T, V1 ⊗ V2 ← V3 ⊗ V2)
    Bd = convert(TensorMap, B)
    @planar C1[a; b] := B[a c; b c]
    @planar C2[a; b] := Bd[a c; b c]
    @test convert(TensorMap, C1) ≈ C2
    for β in (zero(T), one(T), randn(T))
        α = randn(T)
        C = Csparse ? sprand(T, V1 ← V3, 0.5) : randn(T, V1 ← V3)
        Cd = TensorKit.planartrace!(convert(TensorMap, C), Bd, ((1,), (3,)), ((2,), (4,)), α, β)
        @test TensorKit.planartrace!(C, B, ((1,), (3,)), ((2,), (4,)), α, β) === C
        @test convert(TensorMap, C) ≈ Cd
    end
end

##

@testset "tensortrace" begin
    for T in (Float32, ComplexF32)
        A = randn(T, W[1] ⊗ W[2] ← W[2] ⊗ W[3])
        B = convert(TensorMap, A)
        @tensor C1[a, b] := A[a, c, c, b]
        @tensor C2[a, b] := B[a, c, c, b]
        @test convert(TensorMap, C1) ≈ C2

        A2 = randn(T, W[1] ⊗ W[2] ⊗ W[3] ← W[1] ⊗ W[2] ⊗ W[4] ⊗ W[3])
        B2 = convert(TensorMap, A2)
        @tensor D1[e, a, d] := A2[a, b, c, d, b, e, c]
        @tensor D2[e, a, d] := B2[a, b, c, d, b, e, c]
        @test convert(TensorMap, D1) ≈ D2
    end
end

##

@testset "tensorcontract" begin
    for T in (Float64, ComplexF64), Asparse in (false, true), Bsparse in (false, true)
        WA = W[1] ⊗ W[2] ⊗ W[3] ← W[1] ⊗ W[4]
        WB = W[3]' ⊗ W[5] ← W[2] ⊗ W[1]
        A = Asparse ? sprand(T, WA, 0.5) : rand(T, WA)
        B = Bsparse ? sprand(T, WB, 0.5) : rand(T, WB)
        @tensor C1[a, g, e, d, f] := A[a, b, c, d, e] * B[c, f, b, g]
        @tensor C2[a, g, e, d, f] :=
            convert(TensorMap, A)[a, b, c, d, e] * convert(TensorMap, B)[c, f, b, g]
        @test convert(TensorMap, C1) ≈ C2

        D = if Asparse
            sprand(real(T), W[1] ⊗ W[1] ← W[1], 0.5)
        else
            randn(real(T), W[1] ⊗ W[1] ← W[1])
        end
        E = Bsparse ? sprand(T, W[1] ⊗ W[1] ← W[1], 0.5) : randn(T, W[1] ⊗ W[1] ← W[1])
        @tensor F1[a, b, c, d, e, f] := D[a, b, c] * conj(E[d, e, f])
        @tensor F2[a, b, c, d, e, f] :=
            convert(TensorMap, D)[a, b, c] * conj(convert(TensorMap, E)[d, e, f])
        @test convert(TensorMap, F1) ≈ F2
    end
end

# testing `permute_twist!` in `blas_contract!` since contracted z is in A's codomain
# tested for a selfdual ℝ^d and fermionic space where permutes also twist
@testset "tensorcontract with permuted operands ($(spacetype(a)))" for (a, b, c) in (
        (SumSpace(ℝ^2, ℝ^1), SumSpace(ℝ^1, ℝ^2, ℝ^1), SumSpace(ℝ^2, ℝ^3)),
        (
            SumSpace(Vect[FermionParity](0 => 1, 1 => 1), Vect[FermionParity](0 => 2)),
            SumSpace(Vect[FermionParity](1 => 2), Vect[FermionParity](0 => 1, 1 => 1)),
            SumSpace(Vect[FermionParity](0 => 1), Vect[FermionParity](1 => 1)),
        ),
    )
    for Asparse in (false, true), Bsparse in (false, true)
        A = Asparse ? sprand(Float64, a ⊗ b ← c, 0.5) : randn(Float64, a ⊗ b ← c)
        B = Bsparse ? sprand(Float64, c ⊗ b' ← a, 0.5) : randn(Float64, c ⊗ b' ← a)
        @tensor C1[x; y] := A[x z; w] * B[w z; y]
        @tensor C2[x; y] := convert(TensorMap, A)[x z; w] * convert(TensorMap, B)[w z; y]
        @test convert(TensorMap, C1) ≈ C2
    end
end

##

# temporaries are `PtrArray`s, such that converting them into other storage is detected
struct TrackingAllocator
    live::Set{UInt} # temporaries that were handed out and not freed yet
    foreign::Base.RefValue{Int} # freed arrays that were not handed out as temporaries
end
TrackingAllocator() = TrackingAllocator(Set{UInt}(), Ref(0))
function TensorOperations.tensoralloc(
        ::Type{A}, structure, ::Val{istemp}, allocator::TrackingAllocator
    ) where {A <: AbstractArray, istemp}
    istemp || return TensorOperations.tensoralloc(A, structure, Val(false))
    x = fill!(
        TensorOperations.tensoralloc(A, structure, Val(true), TensorOperations.ManualAllocator()),
        NaN
    )
    push!(allocator.live, objectid(x))
    return x
end
function TensorOperations.tensorfree!(x::AbstractArray, allocator::TrackingAllocator)
    if objectid(x) in allocator.live
        delete!(allocator.live, objectid(x))
        TensorOperations.tensorfree!(x, TensorOperations.ManualAllocator())
    else
        allocator.foreign[] += 1
    end
    return nothing
end
function check_allocator(f)
    allocator = TrackingAllocator()
    @test f(allocator) ≈ f(TensorOperations.DefaultAllocator())
    @test allocator.foreign[] == 0
    return @test isempty(allocator.live)
end

@testset "allocator only frees what it allocated ($(sectortype(a)))" for (a, b, c) in (
        (SumSpace(ℂ^2, ℂ^1), SumSpace(ℂ^1, ℂ^2, ℂ^1), SumSpace(ℂ^2, ℂ^3)),
        (
            SumSpace(Vect[FermionParity](0 => 1, 1 => 1), Vect[FermionParity](0 => 2)),
            SumSpace(Vect[FermionParity](1 => 2), Vect[FermionParity](0 => 1, 1 => 1)),
            SumSpace(Vect[FermionParity](0 => 1), Vect[FermionParity](1 => 1)),
        ),
    )
    A = sprand(Float64, a ⊗ b ← c, 0.4)
    B = sprand(Float64, c ⊗ b' ← a, 0.4)
    D = sprand(Float64, a ← b, 0.4)
    E = sprand(Float64, a ← b, 0.4)
    X = sprand(Float64, a ⊗ b ← a ⊗ b, 0.5)

    check_allocator() do al
        return @tensor allocator = al R[x; q] := A[x z; w] * B[w z; y] * D[y; q]
    end
    check_allocator() do al # temporary receiving blocks outside of its initial pattern
        return @tensor allocator = al R[x; q] := A[x z; w] * B[w z; y] * (D[y; q] + 2 * E[y; q])
    end
    check_allocator() do al # several blocks of `X` are traced into the same output block
        return @tensor allocator = al R[x; q] := X[x z; y z] * D[y; q]
    end
    check_allocator() do al
        return @planar allocator = al R[x; q] := A[x z; w] * B[w z; y] * D[y; q]
    end
    Y = sprand(Float64, a ⊗ b ← a ⊗ b, 1.0)
    T = TensorOperations.tensoralloc(typeof(Y), a ⊗ b ← a ⊗ b, Val(true))
    @test_throws ArgumentError TensorKit.one!(T) # blocks of temporaries require an allocator
    @test_throws ArgumentError mul!(T, Y, Y')

    for f! in (TensorKit.one!, TensorKit.isomorphism!, TensorKit.isometry!)
        check_allocator() do al # blocks of a temporary off the diagonal are kept
            T = TensorOperations.tensoralloc_add(Float64, Y, ((1, 2), (3, 4)), false, Val(true), al)
            TensorOperations.tensoradd!(
                T, Y, ((1, 2), (3, 4)), false, 1, 0, TensorOperations.DefaultBackend(), al
            )
            n = norm(f!(T))
            TensorOperations.tensorfree!(T, al)
            return n
        end
    end

    # permuted and BLAS-compatible destinations, without and with blocks outside of the product
    @tensor C1[x y; p q] := A[x q; w] * B[w p; y]
    @tensor C2[x q; p y] := A[x q; w] * B[w p; y]
    for C in (spzeros(Float64, space(C1)), sprand(Float64, space(C1), 1.0))
        check_allocator() do al
            C′ = copy(C)
            return @tensor allocator = al C′[x y; p q] += A[x q; w] * B[w p; y]
        end
    end
    for C in (spzeros(Float64, space(C2)), sprand(Float64, space(C2), 1.0))
        check_allocator() do al
            C′ = copy(C)
            return @tensor allocator = al C′[x q; p y] += A[x q; w] * B[w p; y]
        end
    end
end

struct InjectedAllocError <: Exception
    n::Int
end
struct InjectedFreeError <: Exception end
struct NumberedFreeError <: Exception
    n::Int
end

mutable struct ThrowEveryFreeAllocator{Inner}
    inner::Inner
    frees::Int
end
TensorOperations.tensoralloc(::Type{A}, s, t::Val, a::ThrowEveryFreeAllocator) where {A <: AbstractArray} =
    TensorOperations.tensoralloc(A, s, t, a.inner)
function TensorOperations.tensorfree!(buf::AbstractArray, a::ThrowEveryFreeAllocator)
    a.frees += 1
    TensorOperations.tensorfree!(buf, a.inner)
    throw(NumberedFreeError(a.frees))
end

mutable struct CountingAllocator
    allocs::Int
    frees::Int
end
function TensorOperations.tensoralloc(
        ::Type{A}, structure, istemp::Val{true}, alloc::CountingAllocator
    ) where {A <: AbstractArray}
    alloc.allocs += 1
    return TensorOperations.tensoralloc(A, structure, istemp, TensorOperations.DefaultAllocator())
end
function TensorOperations.tensorfree!(::AbstractArray, alloc::CountingAllocator)
    alloc.frees += 1
    return nothing
end

mutable struct StrictTrackingAllocator{Inner}
    inner::Inner
    allocs::Int
    frees::Int
    live::IdSet{Any}
    double_frees::Int
    checkpoints::Int
    resets::Int
    fail_on::Int
end
function StrictTrackingAllocator(inner = TensorOperations.BufferAllocator(); fail_on::Int = 0)
    return StrictTrackingAllocator{typeof(inner)}(
        inner, 0, 0, IdSet{Any}(), 0, 0, 0, fail_on
    )
end
function _reset_counts!(a::StrictTrackingAllocator; fail_on::Int = 0)
    a.allocs = 0
    a.frees = 0
    empty!(a.live)
    a.double_frees = 0
    a.checkpoints = 0
    a.resets = 0
    a.fail_on = fail_on
    return a
end
function _is_balanced(a::StrictTrackingAllocator)
    return a.allocs == a.frees && isempty(a.live) && a.double_frees == 0 &&
        a.checkpoints == a.resets
end
function TensorOperations.tensoralloc(
        ::Type{A}, structure, istemp::Val{true}, alloc::StrictTrackingAllocator
    ) where {A <: AbstractArray}
    if alloc.fail_on > 0 && alloc.allocs + 1 == alloc.fail_on
        throw(InjectedAllocError(alloc.allocs + 1))
    end
    buf = TensorOperations.tensoralloc(A, structure, istemp, alloc.inner)
    alloc.allocs += 1
    push!(alloc.live, buf)
    return buf
end
function TensorOperations.tensoralloc(
        ::Type{A}, structure, istemp::Val{false}, alloc::StrictTrackingAllocator
    ) where {A <: AbstractArray}
    return TensorOperations.tensoralloc(A, structure, istemp, alloc.inner)
end
function TensorOperations.tensorfree!(buf::AbstractArray, alloc::StrictTrackingAllocator)
    alloc.frees += 1
    if buf in alloc.live
        delete!(alloc.live, buf)
    else
        alloc.double_frees += 1
    end
    return TensorOperations.tensorfree!(buf, alloc.inner)
end
function TensorOperations.allocator_checkpoint!(alloc::StrictTrackingAllocator)
    alloc.checkpoints += 1
    return TensorOperations.allocator_checkpoint!(alloc.inner)
end
function TensorOperations.allocator_reset!(alloc::StrictTrackingAllocator, cp)
    alloc.resets += 1
    return TensorOperations.allocator_reset!(alloc.inner, cp)
end

struct ThrowOnFirstFreeAllocator{T}
    inner::T
    armed::Base.RefValue{Bool}
end
TensorOperations.tensoralloc(::Type{A}, s, t::Val{true}, a::ThrowOnFirstFreeAllocator) where {A <: AbstractArray} =
    TensorOperations.tensoralloc(A, s, t, a.inner)
TensorOperations.tensoralloc(::Type{A}, s, t::Val{false}, a::ThrowOnFirstFreeAllocator) where {A <: AbstractArray} =
    TensorOperations.tensoralloc(A, s, t, a.inner)
TensorOperations.allocator_checkpoint!(a::ThrowOnFirstFreeAllocator) =
    TensorOperations.allocator_checkpoint!(a.inner)
TensorOperations.allocator_reset!(a::ThrowOnFirstFreeAllocator, cp) =
    TensorOperations.allocator_reset!(a.inner, cp)
function TensorOperations.tensorfree!(buf::AbstractArray, a::ThrowOnFirstFreeAllocator)
    TensorOperations.tensorfree!(buf, a.inner)
    if a.armed[]
        a.armed[] = false
        throw(InjectedFreeError())
    end
    return nothing
end

function _check_balanced_and_exception_safe(f; min_allocs::Int = 1)
    buf = TensorOperations.BufferAllocator()
    alloc = StrictTrackingAllocator(buf)
    f(alloc)
    total = alloc.allocs
    @test total >= min_allocs
    @test _is_balanced(alloc)
    @test isempty(buf)

    for k in 1:total
        _reset_counts!(alloc; fail_on = k)
        threw = false
        try
            f(alloc)
        catch e
            if e isa InjectedAllocError
                threw = e.n == k
            else
                rethrow()
            end
        end
        @test threw
        @test alloc.allocs == k - 1
        @test _is_balanced(alloc)
        @test isempty(buf)
    end
    return total
end

@testset "StrictTrackingAllocator: exception safety, nested finally, Block & Sparse" begin
    V1 = SumSpace(ℂ^2, ℂ^1)
    V2 = SumSpace(ℂ^1, ℂ^2)
    V3 = SumSpace(ℂ^2, ℂ^1)
    V4 = SumSpace(ℂ^1, ℂ^2)
    V5 = SumSpace(ℂ^2, ℂ^1)

    for sparse in (false, true)
        mk(s) = sparse ? sprand(Float64, s, 1.0) : randn(Float64, s)

        # copyA = true, copyB = true, copyC = true
        A = mk(V1 ⊗ V3 ⊗ V2)
        B = mk(V4 ⊗ V3' ⊗ V5)
        @tensor Cref[a e; b d] := A[a c b] * B[d c e]
        C = similar(Cref)
        pA, pB, pAB = ((1, 3), (2,)), ((2,), (1, 3)), ((1, 4), (2, 3))
        _check_balanced_and_exception_safe(; min_allocs = 3) do alloc
            zerovector!(C)
            TensorOperations.tensorcontract!(
                C, A, pA, false, B, pB, false, pAB,
                1.0, 0.0, TensorOperations.DefaultBackend(), alloc
            )
            @test convert(TensorMap, C) ≈ convert(TensorMap, Cref)
        end

        # Operation-level exception (unknown backend after Anew/Bnew alloc)
        buf = TensorOperations.BufferAllocator()
        alloc = StrictTrackingAllocator(buf)
        @test_throws ArgumentError TensorOperations.tensorcontract!(
            C, A, pA, false, B, pB, false, pAB,
            1.0, 0.0, TensorOperations.NoBackend(), alloc
        )
        @test alloc.allocs >= 1
        @test _is_balanced(alloc)
        @test isempty(buf)

        # ThrowOnFirstFreeAllocator: remaining frees and allocator_reset! still execute
        buf2 = TensorOperations.BufferAllocator()
        ta = ThrowOnFirstFreeAllocator(StrictTrackingAllocator(buf2), Ref(true))
        @test_throws InjectedFreeError TensorOperations.tensorcontract!(
            C, A, pA, false, B, pB, false, pAB,
            1.0, 0.0, TensorOperations.DefaultBackend(), ta
        )
        @test ta.inner.allocs >= 3
        @test _is_balanced(ta.inner)
        @test isempty(buf2)

        # Direct ThrowOnFirstFree on tensoralloc(SparseBlockTensorMap) via tensoralloc_contract rollback
        buf5 = TensorOperations.BufferAllocator()
        ta5 = ThrowOnFirstFreeAllocator(StrictTrackingAllocator(buf5, fail_on = 3), Ref(true))
        if sparse
            cp5 = TensorOperations.allocator_checkpoint!(ta5)
            try
                @test_throws InjectedFreeError TensorOperations.tensoralloc_contract(
                    Float64, A, pA, false, B, pB, false, pAB, Val(true), ta5
                )
            finally
                TensorOperations.allocator_reset!(ta5, cp5)
            end
            @test ta5.inner.allocs == 2
            @test _is_balanced(ta5.inner)
            @test isempty(buf5)
        end

        # Mixed copy flags: copyA = false, copyB = true, copyC = false & copyC = true
        Am = mk(V1 ⊗ V2 ← V3)
        Bm = mk(V4 ⊗ V3 ⊗ V5)
        @tensor Cm0ref[a b; d e] := Am[a b; c] * Bm[d c e]
        Cm0 = similar(Cm0ref)
        _check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            zerovector!(Cm0)
            TensorOperations.tensorcontract!(
                Cm0, Am, ((1, 2), (3,)), false, Bm, ((2,), (1, 3)), false, ((1, 2), (3, 4)),
                1.0, 0.0, TensorOperations.DefaultBackend(), alloc
            )
            @test convert(TensorMap, Cm0) ≈ convert(TensorMap, Cm0ref)
        end
        @tensor Cm1ref[a e; b d] := Am[a b; c] * Bm[d c e]
        Cm1 = similar(Cm1ref)
        _check_balanced_and_exception_safe(; min_allocs = 2) do alloc
            zerovector!(Cm1)
            TensorOperations.tensorcontract!(
                Cm1, Am, ((1, 2), (3,)), false, Bm, ((2,), (1, 3)), false, ((1, 4), (2, 3)),
                1.0, 0.0, TensorOperations.DefaultBackend(), alloc
            )
            @test convert(TensorMap, Cm1) ≈ convert(TensorMap, Cm1ref)
        end

        # copyA = true, copyB = false, copyC = false
        Am2 = mk(V1 ⊗ V3 ⊗ V2)
        Bm2 = mk(V3' ← V4 ⊗ V5)
        @tensor Cm2ref[a b; d e] := Am2[a c b] * Bm2[c; d e]
        Cm2 = similar(Cm2ref)
        _check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            zerovector!(Cm2)
            TensorOperations.tensorcontract!(
                Cm2, Am2, ((1, 3), (2,)), false, Bm2, ((1,), (2, 3)), false, ((1, 2), (3, 4)),
                1.0, 0.0, TensorOperations.DefaultBackend(), alloc
            )
            @test convert(TensorMap, Cm2) ≈ convert(TensorMap, Cm2ref)
        end
    end

    # Fermionic twist path (forces copyA/copyB via twistmask)
    Vf1 = SumSpace(Vect[FermionParity](0 => 1, 1 => 1), Vect[FermionParity](0 => 1))
    Vf2 = SumSpace(Vect[FermionParity](1 => 1), Vect[FermionParity](0 => 1, 1 => 1))
    Vf3 = SumSpace(Vect[FermionParity](0 => 1), Vect[FermionParity](1 => 1))
    for sparse in (false, true)
        mkf(s) = sparse ? sprand(Float64, s, 1.0) : randn(Float64, s)
        Af = mkf(Vf1 ⊗ Vf2 ← Vf3)
        Bf = mkf(Vf3 ⊗ Vf2' ← Vf1)
        @tensor Cfref[x; y] := Af[x z; w] * Bf[w z; y]
        Cf = similar(Cfref)
        _check_balanced_and_exception_safe(; min_allocs = 1) do alloc
            zerovector!(Cf)
            TensorOperations.tensorcontract!(
                Cf, Af, ((1,), (3, 2)), false, Bf, ((1, 2), (3,)), false, ((1,), (2,)),
                1.0, 0.0, TensorOperations.DefaultBackend(), alloc
            )
            @test convert(TensorMap, Cf) ≈ convert(TensorMap, Cfref)
        end
    end

    # Direct ThrowOnFirstFree on tensoralloc(BlockTensorMap, ..., Val(true)) rollback
    buf3 = TensorOperations.BufferAllocator()
    ta3 = ThrowOnFirstFreeAllocator(StrictTrackingAllocator(buf3, fail_on = 3), Ref(true))
    BT = blocktensormaptype(typeof(V1), 1, 1, Matrix{Float64})
    cp3 = TensorOperations.allocator_checkpoint!(ta3)
    try
        @test_throws InjectedFreeError TensorOperations.tensoralloc(BT, V1 ← V2, Val(true), ta3)
    finally
        TensorOperations.allocator_reset!(ta3, cp3)
    end
    @test ta3.inner.allocs == 2
    @test _is_balanced(ta3.inner)
    @test isempty(buf3)

    # Direct ThrowOnFirstFree on SparseBlockTensorMap tensoralloc_add rollback
    buf4 = TensorOperations.BufferAllocator()
    S = sprand(Float64, V1 ⊗ V2 ← V3, 1.0)
    ta4 = ThrowOnFirstFreeAllocator(StrictTrackingAllocator(buf4, fail_on = 3), Ref(true))
    cp4 = TensorOperations.allocator_checkpoint!(ta4)
    try
        @test_throws InjectedFreeError TensorOperations.tensoralloc_add(
            Float64, S, ((1, 2), (3,)), false, Val(true), ta4
        )
    finally
        TensorOperations.allocator_reset!(ta4, cp4)
    end
    @test ta4.inner.allocs == 2
    @test _is_balanced(ta4.inner)
    @test isempty(buf4)

    # Multiple throwing frees still free all remaining blocks and rethrow the first error
    tef_dense = ThrowEveryFreeAllocator(TensorOperations.DefaultAllocator(), 0)
    T_multi = TensorOperations.tensoralloc(BT, V1 ← V2, Val(true), tef_dense)
    nblocks_dense = length(parent(T_multi))
    @test nblocks_dense >= 3
    err_dense = try
        TensorOperations.tensorfree!(T_multi, tef_dense)
        nothing
    catch e
        e
    end
    @test err_dense == NumberedFreeError(1)
    @test tef_dense.frees == nblocks_dense

    tef_sparse = ThrowEveryFreeAllocator(TensorOperations.DefaultAllocator(), 0)
    S_multi = TensorOperations.tensoralloc_add(Float64, S, ((1, 2), (3,)), false, Val(true), tef_sparse)
    nblocks_sparse = BlockTensorKit.nonzero_length(S_multi)
    @test nblocks_sparse >= 3
    err_sparse = try
        TensorOperations.tensorfree!(S_multi, tef_sparse)
        nothing
    catch e
        e
    end
    @test err_sparse == NumberedFreeError(1)
    @test tef_sparse.frees == nblocks_sparse

    # Large temporary (>50k blocks): iterative free avoids StackOverflowError
    V16 = SumSpace(ntuple(_ -> ℂ^1, 16)...)
    Wbig = V16 ⊗ V16 ← V16 ⊗ V16
    BTbig = blocktensormaptype(typeof(V16), 2, 2, Vector{Float64})
    Tbig_def = TensorOperations.tensoralloc(BTbig, Wbig, Val(true), TensorOperations.DefaultAllocator())
    @test length(parent(Tbig_def)) == 65_536
    @test TensorOperations.tensorfree!(Tbig_def, TensorOperations.DefaultAllocator()) === nothing

    counter = CountingAllocator(0, 0)
    Tbig_cnt = TensorOperations.tensoralloc(BTbig, Wbig, Val(true), counter)
    @test counter.allocs == 65_536
    @test TensorOperations.tensorfree!(Tbig_cnt, counter) === nothing
    @test counter.frees == 65_536

    # Also test sparse >50k-block free via iterative _free_blocks!
    Sbig_cnt = CountingAllocator(0, 0)
    Sbig = TensorOperations.tensoralloc(
        sparseblocktensormaptype(typeof(V16), 2, 2, Vector{Float64}), Wbig, Val(true), Sbig_cnt
    )
    for I in CartesianIndices(Sbig)
        Sbig[I] = BlockTensorKit.newblock(Sbig, I, Sbig_cnt)
    end
    @test BlockTensorKit.nonzero_length(Sbig) == 65_536
    @test Sbig_cnt.allocs == 65_536
    @test TensorOperations.tensorfree!(Sbig, Sbig_cnt) === nothing
    @test Sbig_cnt.frees == 65_536
end

@testset "Minimal specialization: flat mul!, zero-copy adjoint, mixed, GPU, dim & compose" begin
    using Adapt
    using BlockArrays: mortar
    using JLArrays
    using VectorInterface: One, Zero

    # Decision 2 invariant: adjoint stays AbstractBlockTensorMap
    V1 = SumSpace(ℂ^2, ℂ^1)
    V2 = SumSpace(ℂ^1, ℂ^2)'
    V3 = SumSpace(ℂ^2, ℂ^2)
    t_dense = randn(ComplexF64, V1 ⊗ V2 ← V3)
    @test t_dense' isa AbstractBlockTensorMap
    t_sparse = sprand(ComplexF64, V1 ⊗ V2 ← V3, 0.6)
    @test t_sparse' isa AbstractBlockTensorMap

    # Zero-copy adjoint contractions across Trivial, U1Irrep, SU2Irrep, and FermionParity
    Vu = Vect[U1Irrep](0 => 1, 1 => 2) ⊞ Vect[U1Irrep](-1 => 1, 0 => 1)
    Vs = Vect[SU2Irrep](0 => 1, 1 // 2 => 1) ⊞ Vect[SU2Irrep](1 // 2 => 1, 1 => 1)
    Vf = Vect[FermionParity](0 => 1, 1 => 1) ⊞ Vect[FermionParity](0 => 2, 1 => 1)

    for (name, Va, Vb, Vc) in (
            ("Trivial", V1, V2, V3),
            ("U1Irrep", Vu, Vu', Vu),
            ("SU2Irrep", Vs, Vs', Vs),
            ("FermionParity", Vf, Vf', Vf),
        )
        @testset "zero-copy adjoint & flat mul! ($name)" begin
            for Asparse in (false, true), Bsparse in (false, true), Csparse in (false, true)
                WA = Va ⊗ Vb ← Vc
                WB = Va ⊗ Vb ← Va
                WC = Vc ← Va
                A = Asparse ? sprand(ComplexF64, WA, 0.6) : randn(ComplexF64, WA)
                B = Bsparse ? sprand(ComplexF64, WB, 0.6) : randn(ComplexF64, WB)
                Ad, Bd = convert(TensorMap, A), convert(TensorMap, B)

                # Zero-copy conjA (pA == (domainind(A), codomainind(A)))
                @tensor C1[a; b] := conj(A[x, y, a]) * B[x, y, b]
                @tensor C2[a; b] := conj(Ad[x, y, a]) * Bd[x, y, b]
                @test convert(TensorMap, C1) ≈ C2

                # Zero-copy conjB (pB == (domainind(B), codomainind(B)))
                @tensor D1[a; b] := A[x, y, a] * conj(B[x, y, b])
                @tensor D2[a; b] := Ad[x, y, a] * conj(Bd[x, y, b])
                @test convert(TensorMap, D1) ≈ D2

                # Both conjA and conjB
                WA2 = Vc ← Va ⊗ Vb
                A2 = Asparse ? sprand(ComplexF64, WA2, 0.6) : randn(ComplexF64, WA2)
                A2d = convert(TensorMap, A2)
                @tensor E1[a; b] := conj(A2[a, x, y]) * conj(B[x, y, b])
                @tensor E2[a; b] := conj(A2d[a, x, y]) * conj(Bd[x, y, b])
                @test convert(TensorMap, E1) ≈ E2

                # Direct mul! with AdjointTensorMap leaves in C, A, B + NaN safety + α=0
                C = Csparse ? sprand(ComplexF64, WC, 0.5) : randn(ComplexF64, WC)
                Cd = convert(TensorMap, C)
                α, β = randn(ComplexF64), randn(ComplexF64)
                mul!(C, A', B, α, β)
                mul!(Cd, Ad', Bd, α, β)
                @test convert(TensorMap, C) ≈ Cd

                # NaN safety with β = 0.0 and β = Zero()
                C_nan = Csparse ? sprand(ComplexF64, WC, 0.5) : randn(ComplexF64, WC)
                scale!(C_nan, NaN)
                mul!(C_nan, A', B, One(), 0.0)
                @test convert(TensorMap, C_nan) ≈ Ad' * Bd

                # Adjoint destination C' (BlockTensorMap{AdjointTensorMap})
                if !Csparse
                    Cadj = randn(ComplexF64, WC')
                    Cadjd = convert(TensorMap, Cadj)
                    mul!(Cadj', A', B, α, β)
                    mul!(Cadjd', Ad', Bd, α, β)
                    @test convert(TensorMap, Cadj) ≈ Cadjd
                end
            end

            # dim(BlockTensorMap) & dim(TensorMapSumSpace) match TensorMap
            W = Va ⊗ Vb ← Vc
            t = randn(ComplexF64, W)
            @test dim(t) == dim(W) == dim(convert(TensorMap, t))
            ts = sprand(ComplexF64, W, 0.5)
            @test dim(ts) == dim(W) == dim(convert(TensorMap, ts))
        end
    end

    # Mixed TensorMap / AbstractBlockTensorMap contraction + scoped compose
    @testset "mixed TensorMap & BlockTensorMap + scoped compose" begin
        Wp1 = ℂ^2 ⊗ ℂ^3 ← ℂ^2
        Ws1 = SumSpace(ℂ^2) ⊗ SumSpace(ℂ^3) ← SumSpace(ℂ^2, ℂ^1)
        Ws2 = SumSpace(ℂ^2, ℂ^1) ← SumSpace(ℂ^2)
        Wp2 = ℂ^2 ← ℂ^4
        @test TensorKit.compose(Ws1, Ws2) == (SumSpace(ℂ^2) ⊗ SumSpace(ℂ^3) ← SumSpace(ℂ^2))
        @test TensorKit.compose(Ws2, Wp2) == (SumSpace(ℂ^2, ℂ^1) ← SumSpace(ℂ^4))
        @test TensorKit.compose(Wp1, Ws2') == (SumSpace(ℂ^2) ⊗ SumSpace(ℂ^3) ← SumSpace(ℂ^2, ℂ^1))

        A_tm = randn(ComplexF64, Wp1)
        B_blk = randn(ComplexF64, SumSpace(ℂ^2) ← SumSpace(ℂ^2, ℂ^1))
        @tensor C_mix[a, b; c] := A_tm[a, b, k] * B_blk[k, c]
        @tensor C_ref[a, b; c] := A_tm[a, b, k] * convert(TensorMap, B_blk)[k, c]
        @test convert(TensorMap, C_mix) ≈ C_ref

        # AdjointBlockTensorMap destination in tensorcontract!
        D_dst = randn(ComplexF64, (SumSpace(ℂ^2, ℂ^1) ← SumSpace(ℂ^2) ⊗ SumSpace(ℂ^3)))
        D_ref = convert(TensorMap, D_dst)
        C_adj_dst = TensorKit.AdjointTensorMap(D_dst)
        C_adj_ref = TensorKit.AdjointTensorMap(D_ref)
        α, β = randn(ComplexF64), randn(ComplexF64)
        TensorOperations.tensorcontract!(
            C_adj_dst, A_tm, ((1, 2), (3,)), false, B_blk, ((1,), (2,)), false,
            ((1, 2), (3,)), α, β, TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
        )
        TensorOperations.tensorcontract!(
            C_adj_ref, A_tm, ((1, 2), (3,)), false, convert(TensorMap, B_blk), ((1,), (2,)), false,
            ((1, 2), (3,)), α, β, TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
        )
        @test convert(TensorMap, D_dst) ≈ D_ref
    end

    # Non-BlasFloat / mixed scalar fallback
    @testset "generic fallback (mixed Float32/Float64)" begin
        A32 = randn(Float32, V1 ← V2)
        B64 = randn(Float64, V2 ← V3)
        C64 = randn(Float64, V1 ← V3)
        Cd = convert(TensorMap, C64)
        mul!(C64, A32, B64, 2.0, 0.5)
        mul!(Cd, convert(TensorMap, A32), convert(TensorMap, B64), 2.0, 0.5)
        @test convert(TensorMap, C64) ≈ Cd
    end

    # GPU (JLArrays) flat mul! + zero-copy adjoint contraction + BlockMatrix copyto! (scalar indexing disallowed)
    @testset "JLArrays GPU-safe flat mul! and tensorcontract!" begin
        JLArrays.allowscalar(false)
        M1 = JLMatrix(zeros(ComplexF64, 2, 3))
        M2 = JLMatrix(zeros(ComplexF64, 2, 2))
        M3 = JLMatrix(zeros(ComplexF64, 1, 3))
        M4 = JLMatrix(zeros(ComplexF64, 1, 2))
        BM = mortar(reshape([M1, M3, M2, M4], 2, 2))
        src_jm = JLMatrix(reshape(ComplexF64.(1:15), 3, 5))
        copyto!(BM, src_jm)
        @test Array(mortar(Array.(BM.blocks))) == Array(src_jm)

        for (Va, Vb, Vc) in ((V1, V2, V3), (Vu, Vu', Vu))
            A_cpu = randn(ComplexF64, Va ⊗ Vb ← Vc)
            B_cpu = randn(ComplexF64, Va ⊗ Vb ← Va)
            A_gpu = adapt(JLVector{ComplexF64}, A_cpu)
            B_gpu = adapt(JLVector{ComplexF64}, B_cpu)
            C_gpu = adapt(JLVector{ComplexF64}, zeros(ComplexF64, Vc ← Va))
            mul!(C_gpu, A_gpu', B_gpu, 1.5 + 0.25im, 0.0)
            @test adapt(Vector{ComplexF64}, C_gpu) ≈ (1.5 + 0.25im) * (A_cpu' * B_cpu)

            @tensor D_gpu[a; b] := conj(A_gpu[x, y, a]) * B_gpu[x, y, b]
            @tensor D_cpu[a; b] := conj(A_cpu[x, y, a]) * B_cpu[x, y, b]
            @test adapt(Vector{ComplexF64}, D_gpu) ≈ D_cpu
        end
    end

    @testset "tensoradd! and tensortrace! with AdjointBlockTensorMap, conjA, and mixed TensorMap" begin
        for (name, Va, Vb, Vc) in (
                ("Trivial", V1, V2, V3),
                ("U1Irrep", Vu, Vu', Vu),
                ("FermionParity", Vf, Vf', Vf),
            )
            for Asparse in (false, true), Csparse in (false, true)
                WA = Va ⊗ Vb ← Vc
                p = ((3, 1), (2,))
                A = Asparse ? sprand(ComplexF64, WA, 0.6) : randn(ComplexF64, WA)
                Ad = convert(TensorMap, A)
                Aadj = TensorKit.AdjointTensorMap(A)
                Aadjd = TensorKit.AdjointTensorMap(Ad)

                # TO.tensoradd! with conjA=true and AdjointBlockTensorMap src/dst
                for conjA in (false, true)
                    C1 = TensorOperations.tensoralloc_add(ComplexF64, Aadj, p, conjA, Val(false))
                    C1 = Csparse ? sparse(C1) : BlockTensorMap(C1)
                    randn!(C1)
                    C1_ref = convert(TensorMap, C1)
                    α, β = randn(ComplexF64), randn(ComplexF64)
                    TensorOperations.tensoradd!(
                        C1, Aadj, p, conjA, α, β,
                        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                    )
                    TensorOperations.tensoradd!(
                        C1_ref, Aadjd, p, conjA, α, β,
                        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                    )
                    @test convert(TensorMap, C1) ≈ C1_ref

                    # AdjointBlockTensorMap & SparseBlockTensorMap{AdjointTensorMap} destinations
                    W_D = TensorOperations.tensoradd_structure(A, p, conjA)'
                    D_dst = Csparse ? sprand(ComplexF64, W_D, 0.5) : randn(ComplexF64, W_D)
                    D_ref = convert(TensorMap, D_dst)
                    TensorOperations.tensoradd!(
                        TensorKit.AdjointTensorMap(D_dst), A, p, conjA, α, β,
                        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                    )
                    TensorOperations.tensoradd!(
                        TensorKit.AdjointTensorMap(D_ref), Ad, p, conjA, α, β,
                        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                    )
                    @test convert(TensorMap, D_dst) ≈ D_ref

                    if Csparse
                        for D_sp_adj in (spzeros(ComplexF64, W_D)', sprand(ComplexF64, W_D, 0.5)')
                            D_sp_ref = convert(TensorMap, D_sp_adj)
                            TensorOperations.tensoradd!(
                                D_sp_adj, A, p, conjA, α, β,
                                TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                            )
                            TensorOperations.tensoradd!(
                                D_sp_ref, Ad, p, conjA, α, β,
                                TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                            )
                            @test convert(TensorMap, D_sp_adj) ≈ D_sp_ref
                        end
                    end
                end

                # TO.tensortrace! with conjA=true, AdjointBlockTensorMap, and BlockTensorMap{AdjointTensorMap}
                Wtr = Va ⊗ Vb ← Vc ⊗ Vb
                Atr = Asparse ? sprand(ComplexF64, Wtr, 0.6) : randn(ComplexF64, Wtr)
                Atr_d = convert(TensorMap, Atr)
                pt, qt = ((1,), (3,)), ((2,), (4,))
                for conjA in (false, true)
                    for src in (Atr, TensorKit.AdjointTensorMap(Atr), Atr')
                        src_d = src === Atr ? Atr_d : (src isa TensorKit.AdjointTensorMap ? TensorKit.AdjointTensorMap(Atr_d) : Atr_d')
                        Wout = TensorOperations.tensoradd_structure(src, pt, conjA)
                        C_tr = Csparse ? sprand(ComplexF64, Wout, 0.5) : randn(ComplexF64, Wout)
                        C_tr_d = convert(TensorMap, C_tr)
                        α, β = randn(ComplexF64), randn(ComplexF64)
                        TensorOperations.tensortrace!(
                            C_tr, src, pt, qt, conjA, α, β,
                            TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                        )
                        TensorOperations.tensortrace!(
                            C_tr_d, src_d, pt, qt, conjA, α, β,
                            TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                        )
                        @test convert(TensorMap, C_tr) ≈ C_tr_d
                    end

                    # AdjointBlockTensorMap & SparseBlockTensorMap{AdjointTensorMap} destinations in tensortrace!
                    Wout = TensorOperations.tensoradd_structure(Atr, pt, conjA)
                    D_tr = Csparse ? sprand(ComplexF64, Wout', 0.5) : randn(ComplexF64, Wout')
                    D_tr_d = convert(TensorMap, D_tr)
                    α, β = randn(ComplexF64), randn(ComplexF64)
                    TensorOperations.tensortrace!(
                        TensorKit.AdjointTensorMap(D_tr), Atr, pt, qt, conjA, α, β,
                        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                    )
                    TensorOperations.tensortrace!(
                        TensorKit.AdjointTensorMap(D_tr_d), Atr_d, pt, qt, conjA, α, β,
                        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                    )
                    @test convert(TensorMap, D_tr) ≈ D_tr_d

                    if Csparse
                        for D_tr_sp_adj in (spzeros(ComplexF64, Wout')', sprand(ComplexF64, Wout', 0.5)')
                            D_tr_sp_ref = convert(TensorMap, D_tr_sp_adj)
                            TensorOperations.tensortrace!(
                                D_tr_sp_adj, Atr, pt, qt, conjA, α, β,
                                TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                            )
                            TensorOperations.tensortrace!(
                                D_tr_sp_ref, Atr_d, pt, qt, conjA, α, β,
                                TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                            )
                            @test convert(TensorMap, D_tr_sp_adj) ≈ D_tr_sp_ref
                        end
                    end
                end

                # NaN safety in tensortrace! with β = Zero() and β = 0.0
                Wout = TensorOperations.tensoradd_structure(Atr, pt, true)
                C_nan = Csparse ? sprand(ComplexF64, Wout, 0.5) : randn(ComplexF64, Wout)
                scale!(C_nan, NaN)
                TensorOperations.tensortrace!(
                    C_nan, Atr, pt, qt, true, One(), Zero(),
                    TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                )
                @test convert(TensorMap, C_nan) ≈
                    TensorOperations.tensortrace!(
                        zerovector(convert(TensorMap, C_nan)), Atr_d, pt, qt, true, One(), Zero(),
                        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
                    )
            end
        end

        # Mixed TensorMap (ProductSpace) and SparseBlockTensorMap (SumSpace) in tensoradd! & tensortrace!
        Wp = ℂ^2 ← ℂ^3
        A_tm = randn(ComplexF64, Wp)
        C_sp = spzeros(ComplexF64, SumSpace(ℂ^2) ← SumSpace(ℂ^3))
        TensorOperations.tensoradd!(
            C_sp, A_tm, ((1,), (2,)), false, 1.5, Zero(),
            TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
        )
        @test convert(TensorMap, C_sp) ≈ 1.5 * A_tm

        Wtr_mix = ℂ^2 ⊗ SumSpace(ℂ^2, ℂ^1) ← ℂ^3 ⊗ SumSpace(ℂ^2, ℂ^1)
        A_mix = sprand(ComplexF64, Wtr_mix, 0.7)
        for conjA_mix in (false, true)
            W_mix_out = conjA_mix ? ((ℂ^2)' ← (ℂ^3)') : (ℂ^2 ← ℂ^3)
            C_tm = randn(ComplexF64, W_mix_out)
            C_tm_ref = copy(C_tm)
            TensorOperations.tensortrace!(
                C_tm, A_mix, ((1,), (3,)), ((2,), (4,)), conjA_mix, 1.2 + 0.3im, 0.4,
                TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
            )
            TensorOperations.tensortrace!(
                C_tm_ref, convert(TensorMap, A_mix), ((1,), (3,)), ((2,), (4,)), conjA_mix, 1.2 + 0.3im, 0.4,
                TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator()
            )
            @test C_tm ≈ C_tm_ref
        end

        # BraidingTensor multiplication via _generic_block_mul!
        τ = BraidingTensor(V1, V1)
        B_bt = sprand(ComplexF64, space(τ), 0.7)
        C_bt = similar(B_bt)
        mul!(C_bt, τ, B_bt, 1.0, Zero())
        @test convert(TensorMap, C_bt) ≈ convert(TensorMap, τ) * convert(TensorMap, B_bt)

        # Regression: lossless scalar normalization on mixed/non-BlasFloat mul! + Float32 flat BLAS
        A_64 = BlockTensorMap(fill(TensorMap(fill(1.0e25, 2, 2), ℂ^2 ← ℂ^2), 1, 1), SumSpace(ℂ^2) ← SumSpace(ℂ^2))
        B_64 = BlockTensorMap(fill(TensorMap(fill(1.0e25, 2, 2), ℂ^2 ← ℂ^2), 1, 1), SumSpace(ℂ^2) ← SumSpace(ℂ^2))
        C_32 = zeros(Float32, SumSpace(ℂ^2) ← SumSpace(ℂ^2))
        mul!(C_32, A_64, B_64, 1.0e-50, 0.0)
        @test convert(TensorMap, C_32) ≈ TensorMap(fill(2.0f0, 2, 2), ℂ^2 ← ℂ^2)

        A_int = BlockTensorMap(fill(TensorMap(fill(2, 2, 2), ℂ^2 ← ℂ^2), 1, 1), SumSpace(ℂ^2) ← SumSpace(ℂ^2))
        B_int = BlockTensorMap(fill(TensorMap(fill(1, 2, 2), ℂ^2 ← ℂ^2), 1, 1), SumSpace(ℂ^2) ← SumSpace(ℂ^2))
        C_int = zeros(Int, SumSpace(ℂ^2) ← SumSpace(ℂ^2))
        mul!(C_int, A_int, B_int, 0.5, 0)
        @test convert(TensorMap, C_int) == TensorMap(fill(2, 2, 2), ℂ^2 ← ℂ^2)

        # Float32 homogeneous flat mul! with Float64 scalars hits fast Float32 path cleanly
        A_32 = randn(Float32, V1 ← V2)
        B_32 = randn(Float32, V2 ← V3)
        C_32h = randn(Float32, V1 ← V3)
        C_32h_ref = convert(TensorMap, C_32h)
        mul!(C_32h, A_32, B_32, 2.0, 0.5)
        mul!(C_32h_ref, convert(TensorMap, A_32), convert(TensorMap, B_32), 2.0, 0.5)
        @test convert(TensorMap, C_32h) ≈ C_32h_ref
    end

    @testset "symmetric mul! adjoint combinations & unmatched sectors" begin
        Vu_cod = Vect[U1Irrep](-1 => 1, 0 => 2, 1 => 1, 2 => 1) ⊞ Vect[U1Irrep](0 => 1, 2 => 1)
        Vu_mid = Vect[U1Irrep](0 => 2, 1 => 1) ⊞ Vect[U1Irrep](-1 => 1, 1 => 2)
        Vu_dom = Vect[U1Irrep](-1 => 1, 0 => 1, 1 => 2, 2 => 1) ⊞ Vect[U1Irrep](0 => 2, 2 => 1)
        Vs_cod = Vect[SU2Irrep](0 => 1, 1 // 2 => 1, 1 => 1) ⊞ Vect[SU2Irrep](1 // 2 => 1, 3 // 2 => 1)
        Vs_mid = Vect[SU2Irrep](0 => 1, 1 // 2 => 2) ⊞ Vect[SU2Irrep](1 // 2 => 1)
        Vs_dom = Vect[SU2Irrep](0 => 2, 1 // 2 => 1, 3 // 2 => 1) ⊞ Vect[SU2Irrep](1 => 1, 3 // 2 => 1)
        Vf_cod = Vect[FermionParity](0 => 2, 1 => 1) ⊞ Vect[FermionParity](0 => 1, 1 => 2)
        Vf_mid = Vect[FermionParity](0 => 1, 1 => 1) ⊞ Vect[FermionParity](0 => 2)
        Vf_dom = Vect[FermionParity](0 => 1, 1 => 2) ⊞ Vect[FermionParity](1 => 2)

        for (Vcod, Vmid, Vdom) in (
                (Vu_cod, Vu_mid, Vu_dom),
                (Vs_cod, Vs_mid, Vs_dom),
                (Vf_cod, Vf_mid, Vf_dom),
            )
            for Asparse in (false, true), Bsparse in (false, true)
                A = Asparse ? sprand(ComplexF64, Vcod ← Vmid, 0.7) : randn(ComplexF64, Vcod ← Vmid)
                B = Bsparse ? sprand(ComplexF64, Vmid ← Vdom, 0.7) : randn(ComplexF64, Vmid ← Vdom)
                Aa = Asparse ? sprand(ComplexF64, Vmid ← Vcod, 0.7) : randn(ComplexF64, Vmid ← Vcod)
                Ba = Bsparse ? sprand(ComplexF64, Vdom ← Vmid, 0.7) : randn(ComplexF64, Vdom ← Vmid)
                Ad, Bd = convert(TensorMap, A), convert(TensorMap, B)
                Aad, Bad = convert(TensorMap, Aa), convert(TensorMap, Ba)

                for (opA, opAd, opB, opBd) in (
                        (A, Ad, B, Bd),
                        (Aa', Aad', B, Bd),
                        (A, Ad, Ba', Bad'),
                        (Aa', Aad', Ba', Bad'),
                    )
                    α = randn(ComplexF64)
                    # β = one keeps unmatched sectors in C untouched
                    C0 = randn(ComplexF64, Vcod ← Vdom)
                    C0d = convert(TensorMap, C0)
                    mul!(C0, opA, opB, α, one(ComplexF64))
                    mul!(C0d, opAd, opBd, α, one(ComplexF64))
                    @test convert(TensorMap, C0) ≈ C0d

                    # Adjoint destination C' with β = one
                    Cadj = randn(ComplexF64, Vdom ← Vcod)
                    Cadjd = convert(TensorMap, Cadj)
                    mul!(Cadj', opA, opB, α, one(ComplexF64))
                    mul!(Cadjd', opAd, opBd, α, one(ComplexF64))
                    @test convert(TensorMap, Cadj) ≈ Cadjd
                end
            end
        end
    end

    @testset "A12 fallback _tk_dense_block_mul_fallback! & B9 fast paths" begin
        # B9c: _norm_alpha / _norm_beta preserve One() and Zero() and wider scalars
        @test BlockTensorKit._norm_alpha(Float64, One()) === One()
        @test BlockTensorKit._norm_alpha(Float64, Zero()) === Zero()
        @test BlockTensorKit._norm_beta(Float64, One()) === One()
        @test BlockTensorKit._norm_beta(Float64, Zero()) === Zero()
        @test BlockTensorKit._norm_alpha(Float32, 2.0) === 2.0
        @test BlockTensorKit._norm_alpha(Float64, 2) === 2.0
        @test BlockTensorKit._norm_alpha(ComplexF64, 2.0) === 2.0 + 0.0im

        # A12: _tk_dense_block_mul_fallback! matches TensorMap mul! including unmatched sectors & β=0 NaN
        Vc = U1Space(-1 => 2, 0 => 3, 2 => 1)
        Vm = U1Space(0 => 2, 1 => 2)
        Vd = U1Space(-1 => 1, 0 => 2, 2 => 2)
        tA = randn(ComplexF64, Vc ← Vm)
        tB = randn(ComplexF64, Vm ← Vd)
        tAa = randn(ComplexF64, Vm ← Vc)
        tBa = randn(ComplexF64, Vd ← Vm)
        α = 1.5 - 0.25im
        for (adjA, srcA, refA) in ((false, tA, tA), (true, tAa, tAa')),
                (adjB, srcB, refB) in ((false, tB, tB), (true, tBa, tBa')),
                β in (0.0 + 0.0im, 1.0 + 0.0im, 0.5 - 0.2im)
            tC = randn(ComplexF64, Vc ← Vd)
            tCref = copy(tC)
            if iszero(β)
                fill!(tC.data, NaN + NaN * im)
                zerovector!(tCref)
                mul!(tCref, refA, refB, α, One())
            else
                mul!(tCref, refA, refB, α, β)
            end
            BlockTensorKit._tk_dense_block_mul_fallback!(
                tC.data, TensorKit.blockstructure(space(tC)),
                srcA.data, TensorKit.blockstructure(space(srcA)), adjA,
                srcB.data, TensorKit.blockstructure(space(srcB)), adjB,
                α, β,
            )
            @test tC ≈ tCref
        end

        # B9a: 1x1 dense BlockTensorMap mul! fast path (Trivial, U1, rank-3, adjoints)
        for V in (SumSpace(ℂ^4), SumSpace(U1Space(-1 => 2, 0 => 3, 1 => 1)))
            A1 = randn(ComplexF64, V ← V)
            B1 = randn(ComplexF64, V ← V)
            C1 = randn(ComplexF64, V ← V)
            C1r = convert(TensorMap, C1)
            for (oA, rA) in ((A1, convert(TensorMap, A1)), (A1', convert(TensorMap, A1)')),
                    (oB, rB) in ((B1, convert(TensorMap, B1)), (B1', convert(TensorMap, B1)'))
                mul!(C1, oA, oB, One(), Zero())
                mul!(C1r, rA, rB, One(), Zero())
                @test convert(TensorMap, C1) ≈ C1r
                mul!(C1, oA, oB, 0.7 - 0.3im, One())
                mul!(C1r, rA, rB, 0.7 - 0.3im, One())
                @test convert(TensorMap, C1) ≈ C1r
            end
            # Rank-3 1-block tensor (shape (1,1,1))
            A3 = randn(ComplexF64, V ⊗ V ← V)
            C3 = randn(ComplexF64, V ⊗ V ← V)
            C3r = convert(TensorMap, C3)
            mul!(C3, A3, B1, One(), Zero())
            mul!(C3r, convert(TensorMap, A3), convert(TensorMap, B1), One(), Zero())
            @test convert(TensorMap, C3) ≈ C3r
        end

        # B9b: sparse tensorcontract! without duplicated contract_keys pre-pass (incl. istemp=true)
        Vs = SumSpace(U1Space(0 => 2, 1 => 1), U1Space(0 => 1, 1 => 2), U1Space(-1 => 1, 0 => 1))
        As = sprand(ComplexF64, Vs ← Vs, 0.5)
        Bs = sprand(ComplexF64, Vs ← Vs, 0.5)
        Ad, Bd = convert(TensorMap, As), convert(TensorMap, Bs)
        for β in (Zero(), One(), 0.5)
            Cs = iszero(β) ? spzeros(ComplexF64, Vs ← Vs) : sprand(ComplexF64, Vs ← Vs, 0.5)
            Cref = convert(TensorMap, Cs)
            TensorOperations.tensorcontract!(
                Cs, As, ((1,), (2,)), false, Bs, ((1,), (2,)), false, ((1,), (2,)),
                One(), β, TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator(),
            )
            TensorOperations.tensorcontract!(
                Cref, Ad, ((1,), (2,)), false, Bd, ((1,), (2,)), false, ((1,), (2,)),
                One(), β, TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator(),
            )
            @test convert(TensorMap, Cs) ≈ Cref
        end
        # Temporary SparseBlockTensorMap destination (empty, istemp=true) with allocator forwarding
        alloc = TensorOperations.DefaultAllocator()
        Ctmp = TensorOperations.tensoralloc(typeof(As), space(As), Val(true), alloc)
        try
            TensorOperations.tensorcontract!(
                Ctmp, As, ((1,), (2,)), false, Bs, ((1,), (2,)), false, ((1,), (2,)),
                One(), Zero(), TensorOperations.DefaultBackend(), alloc,
            )
            @test convert(TensorMap, Ctmp) ≈ Ad * Bd
        finally
            TensorOperations.tensorfree!(Ctmp, alloc)
        end
    end

    @testset "AF-3, AF-9, AF-12: sparse copyC allocator, planartrace! zero alpha, newblock leak guard" begin
        using VectorInterface
        backend = TensorOperations.DefaultBackend()

        # AF-3: copyC = true with sparse A, B (non-BLAS pAB and adjoint C) + allocator forwarding
        Vs = SumSpace(U1Space(0 => 2, 1 => 1), U1Space(0 => 1, 1 => 2), U1Space(-1 => 1, 0 => 1))
        As = sprand(ComplexF64, Vs ← Vs, 0.5)
        Bs = sprand(ComplexF64, Vs ← Vs, 0.5)
        Ad, Bd = convert(TensorMap, As), convert(TensorMap, Bs)
        for (pAB, use_adjC) in ((((2,), (1,)), false), (((1,), (2,)), true)),
                β in (Zero(), One(), 0.5)
            Wdst = TensorOperations.tensorcontract_structure(
                As, ((1,), (2,)), false, Bs, ((1,), (2,)), false, pAB
            )
            Cs = iszero(β) ? spzeros(ComplexF64, Wdst) : sprand(ComplexF64, Wdst, 0.5)
            Cref = convert(TensorMap, Cs)
            alloc = TrackingAllocator()
            Cdst = use_adjC ? TensorKit.AdjointTensorMap(Cs) : Cs
            Cref_dst = use_adjC ? TensorKit.AdjointTensorMap(Cref) : Cref
            TensorOperations.tensorcontract!(
                Cdst, As, ((1,), (2,)), false, Bs, ((1,), (2,)), false, pAB,
                One(), β, backend, alloc,
            )
            TensorOperations.tensorcontract!(
                Cref_dst, Ad, ((1,), (2,)), false, Bd, ((1,), (2,)), false, pAB,
                One(), β, backend, TensorOperations.DefaultAllocator(),
            )
            @test convert(TensorMap, Cs) ≈ Cref
            @test alloc.foreign[] == 0
            @test isempty(alloc.live)
        end
        # Rank-3 x rank-3 -> rank-4 forces copyC = true for all 4 contraction candidates
        # (including on non-BlasFloat BigFloat generic _block_mul!)
        V2r = SumSpace(ℝ^2, ℝ^2)
        A3 = sprand(Float64, V2r ⊗ V2r ← V2r, 0.6)
        B3 = sprand(Float64, V2r ← V2r ⊗ V2r, 0.6)
        A3[CartesianIndex(1, 1, 1)] = randn(Float64, ℝ^2 ⊗ ℝ^2 ← ℝ^2)
        A3[CartesianIndex(2, 2, 2)] = randn(Float64, ℝ^2 ⊗ ℝ^2 ← ℝ^2)
        B3[CartesianIndex(1, 1, 1)] = randn(Float64, ℝ^2 ← ℝ^2 ⊗ ℝ^2)
        B3[CartesianIndex(2, 2, 2)] = randn(Float64, ℝ^2 ← ℝ^2 ⊗ ℝ^2)
        C4 = spzeros(Float64, V2r ⊗ V2r ← V2r ⊗ V2r)
        C4ref = convert(TensorMap, C4)
        alloc4 = TrackingAllocator()
        TensorOperations.tensorcontract!(
            C4, A3, ((1, 2), (3,)), false, B3, ((1,), (2, 3)), false, ((1, 3), (2, 4)),
            One(), Zero(), backend, alloc4,
        )
        TensorOperations.tensorcontract!(
            C4ref, convert(TensorMap, A3), ((1, 2), (3,)), false,
            convert(TensorMap, B3), ((1,), (2, 3)), false, ((1, 3), (2, 4)),
            One(), Zero(), backend, TensorOperations.DefaultAllocator(),
        )
        @test convert(TensorMap, C4) ≈ C4ref
        @test alloc4.foreign[] == 0 && isempty(alloc4.live)
        # StrictTrackingAllocator on copyA = false, copyB = false, copyC = true reaches _flat_block_mul!
        _check_balanced_and_exception_safe(; min_allocs = 1) do al
            zerovector!(C4)
            TensorOperations.tensorcontract!(
                C4, A3, ((1, 2), (3,)), false, B3, ((1,), (2, 3)), false, ((1, 3), (2, 4)),
                One(), Zero(), backend, al,
            )
            @test convert(TensorMap, C4) ≈ C4ref
        end
        # Disjoint sparse A, B with copyC = true leaves sparse Cnew empty and frees nothing
        V2 = SumSpace(ℂ^2, ℂ^2)
        TT2 = TensorMap{Float64, ComplexSpace, 1, 1, Vector{Float64}}
        TT2r = TensorMap{Float64, CartesianSpace, 1, 1, Vector{Float64}}
        Adisj = SparseBlockTensorMap{TT2r}(undef, V2r ← V2r)
        Bdisj = SparseBlockTensorMap{TT2r}(undef, V2r ← V2r)
        Cdisj = SparseBlockTensorMap{TT2r}(undef, V2r ← V2r)
        Adisj[CartesianIndex(1, 1)] = randn(Float64, ℝ^2 ← ℝ^2)
        Bdisj[CartesianIndex(2, 2)] = randn(Float64, ℝ^2 ← ℝ^2)
        cnt_disj = CountingAllocator(0, 0)
        TensorOperations.tensorcontract!(
            Cdisj, Adisj, ((1,), (2,)), false, Bdisj, ((1,), (2,)), false, ((2,), (1,)),
            One(), Zero(), backend, cnt_disj,
        )
        @test nonzero_length(Cdisj) == 0
        @test cnt_disj.allocs == cnt_disj.frees == 0

        # Non-BlasFloat generic _block_mul! path with copyC = true forced via interleaved rank-4 pAB
        TT3big = TensorMap{BigFloat, CartesianSpace, 2, 1, Vector{BigFloat}}
        TT3big_r = TensorMap{BigFloat, CartesianSpace, 1, 2, Vector{BigFloat}}
        TT4big = TensorMap{BigFloat, CartesianSpace, 2, 2, Vector{BigFloat}}
        A3big = SparseBlockTensorMap{TT3big}(undef, V2r ⊗ V2r ← V2r)
        B3big = SparseBlockTensorMap{TT3big_r}(undef, V2r ← V2r ⊗ V2r)
        C4big = SparseBlockTensorMap{TT4big}(undef, V2r ⊗ V2r ← V2r ⊗ V2r)
        A3big[CartesianIndex(1, 1, 1)] = TensorMap(BigFloat[1 2; 3 4; 5 6; 7 8], ℝ^2 ⊗ ℝ^2 ← ℝ^2)
        A3big[CartesianIndex(2, 2, 2)] = TensorMap(BigFloat[2 1; 4 3; 6 5; 8 7], ℝ^2 ⊗ ℝ^2 ← ℝ^2)
        B3big[CartesianIndex(1, 1, 2)] = TensorMap(BigFloat[1 0 2 1; 0 1 1 2], ℝ^2 ← ℝ^2 ⊗ ℝ^2)
        B3big[CartesianIndex(2, 2, 1)] = TensorMap(BigFloat[2 1 0 1; 1 2 1 0], ℝ^2 ← ℝ^2 ⊗ ℝ^2)
        C4big_ref = convert(TensorMap, C4big)
        alloc_big = StrictTrackingAllocator(TensorOperations.DefaultAllocator())
        TensorOperations.tensorcontract!(
            C4big, A3big, ((1, 2), (3,)), false, B3big, ((1,), (2, 3)), false, ((1, 3), (2, 4)),
            One(), Zero(), backend, alloc_big,
        )
        TensorOperations.tensorcontract!(
            C4big_ref, convert(TensorMap, A3big), ((1, 2), (3,)), false,
            convert(TensorMap, B3big), ((1,), (2, 3)), false, ((1, 3), (2, 4)),
            One(), Zero(), backend, TensorOperations.DefaultAllocator(),
        )
        @test convert(TensorMap, C4big) ≈ C4big_ref
        @test alloc_big.allocs >= 6 # 2 Anew + 2 Bnew + 2 Cnew temporary blocks
        @test _is_balanced(alloc_big)

        # Throw inside _flat_block_mul! (zerovector! after newblock) on copyC = true sparse BlasFloat A/B
        struct _ThrowZeroVec{T, V <: DenseVector{T}} <: DenseVector{T}
            data::V
            count::Base.RefValue{Int}
            fail_on::Int
        end
        Base.size(v::_ThrowZeroVec) = size(v.data)
        Base.IndexStyle(::Type{<:_ThrowZeroVec}) = IndexLinear()
        Base.getindex(v::_ThrowZeroVec, i::Int) = v.data[i]
        Base.setindex!(v::_ThrowZeroVec, x, i::Int) = (v.data[i] = x)
        Base.strides(v::_ThrowZeroVec) = strides(v.data)
        Base.elsize(::Type{<:_ThrowZeroVec{T, V}}) where {T, V} = Base.elsize(V)
        Base.pointer(v::_ThrowZeroVec) = pointer(v.data)
        function VectorInterface.zerovector!(v::_ThrowZeroVec)
            v.count[] += 1
            v.count[] == v.fail_on && throw(ErrorException("zerovector boom"))
            VectorInterface.zerovector!(v.data)
            return v
        end
        struct _ThrowZeroTrackingAllocator
            inner::TrackingAllocator
            count::Base.RefValue{Int}
            fail_on::Int
        end
        function TensorOperations.tensoralloc(
                ::Type{A}, structure, ::Val{true}, alloc::_ThrowZeroTrackingAllocator
            ) where {A <: AbstractArray}
            buf = TensorOperations.tensoralloc(A, structure, Val(true), alloc.inner)
            return _ThrowZeroVec(buf, alloc.count, alloc.fail_on)
        end
        function TensorOperations.tensoralloc(
                ::Type{A}, structure, ::Val{false}, alloc::_ThrowZeroTrackingAllocator
            ) where {A <: AbstractArray}
            return TensorOperations.tensoralloc(A, structure, Val(false), alloc.inner)
        end
        function TensorOperations.tensorfree!(v::_ThrowZeroVec, alloc::_ThrowZeroTrackingAllocator)
            return TensorOperations.tensorfree!(v.data, alloc.inner)
        end

        A2_sp = SparseBlockTensorMap{TT2r}(undef, V2r ← V2r)
        B2_sp = SparseBlockTensorMap{TT2r}(undef, V2r ← V2r)
        A2_sp[CartesianIndex(1, 1)] = randn(Float64, ℝ^2 ← ℝ^2)
        A2_sp[CartesianIndex(2, 2)] = randn(Float64, ℝ^2 ← ℝ^2)
        B2_sp[CartesianIndex(1, 1)] = randn(Float64, ℝ^2 ← ℝ^2)
        B2_sp[CartesianIndex(2, 2)] = randn(Float64, ℝ^2 ← ℝ^2)
        for fail_on in (1, 2)
            tz_inner = TrackingAllocator()
            tz_alloc = _ThrowZeroTrackingAllocator(tz_inner, Ref(0), fail_on)
            C2_adj = TensorKit.AdjointTensorMap(spzeros(Float64, V2r ← V2r))
            @test_throws ErrorException("zerovector boom") TensorOperations.tensorcontract!(
                C2_adj, A2_sp, ((1,), (2,)), false, B2_sp, ((1,), (2,)), false, ((1,), (2,)),
                One(), Zero(), backend, tz_alloc,
            )
            @test isempty(tz_inner.live) && tz_inner.foreign[] == 0
        end

        # Direct _block_mul! on empty temporary SparseBlockTensorMap requires allocator
        A1 = SparseBlockTensorMap{TT2}(undef, V2 ← V2)
        B1 = SparseBlockTensorMap{TT2}(undef, V2 ← V2)
        A1[CartesianIndex(1, 1)] = randn(Float64, ℂ^2 ← ℂ^2)
        B1[CartesianIndex(1, 1)] = randn(Float64, ℂ^2 ← ℂ^2)
        alloc_tmp = TrackingAllocator()
        Cempty = TensorOperations.tensoralloc(typeof(A1), V2 ← V2, Val(true), alloc_tmp)
        @test nonzero_length(Cempty) == 0
        @test_throws ArgumentError BlockTensorKit._block_mul!(
            Cempty, A1, false, B1, false, One(), Zero()
        )
        try
            BlockTensorKit._block_mul!(
                Cempty, A1, false, B1, false, One(), Zero(), alloc_tmp
            )
            @test nonzero_length(Cempty) == 1
            I11 = CartesianIndex(1, 1)
            @test collect(Cempty[I11].data) ≈ (A1[I11] * B1[I11]).data
        finally
            TensorOperations.tensorfree!(Cempty, alloc_tmp)
        end
        @test isempty(alloc_tmp.live) && alloc_tmp.foreign[] == 0

        # AF-9: TK.planartrace! early return when iszero(α′)
        F = Vect[FermionParity]
        Vf1, Vf2 = F(0 => 1, 1 => 1) ⊞ F(0 => 2), F(1 => 1) ⊞ F(0 => 1, 1 => 2)
        Bf = sprand(ComplexF64, Vf1 ⊗ Vf2 ← Vf1 ⊗ Vf2, 1.0)
        for v in nonzero_values(Bf)
            fill!(v.data, NaN + NaN * im)
        end
        for Csparse in (false, true), α in (0.0 + 0.0im, Zero()), β in (0.0 + 0.0im, 1.0 + 0.0im, 2.5 - 0.5im)
            Cf = Csparse ? sprand(ComplexF64, Vf1 ← Vf1, 0.5) : randn(ComplexF64, Vf1 ← Vf1)
            Cf_orig = copy(convert(TensorMap, Cf))
            nnz_before = nonzero_length(Cf)
            cnt_pt = CountingAllocator(0, 0)
            @test TensorKit.planartrace!(
                Cf, Bf, ((1,), (3,)), ((2,), (4,)), α, β, backend, cnt_pt
            ) === Cf
            expected = iszero(β) ? zerovector!(copy(Cf_orig)) : scale!(copy(Cf_orig), β)
            @test convert(TensorMap, Cf) == expected
            if Csparse
                @test nonzero_length(Cf) == (iszero(β) ? 0 : nnz_before)
            end
            @test cnt_pt.allocs == 0 && cnt_pt.frees == 0

            # NaN-filled Cf with β == 0.0 + 0.0im clears NaNs
            if iszero(β)
                Cf_nan = Csparse ? sprand(ComplexF64, Vf1 ← Vf1, 0.5) : randn(ComplexF64, Vf1 ← Vf1)
                for v in nonzero_values(Cf_nan)
                    fill!(v.data, NaN + NaN * im)
                end
                @test TensorKit.planartrace!(
                    Cf_nan, Bf, ((1,), (3,)), ((2,), (4,)), α, β, backend, cnt_pt
                ) === Cf_nan
                @test !any(isnan, convert(TensorMap, Cf_nan).data)
                @test iszero(norm(Cf_nan))
            end
        end
        # istemp = true sparse destination keeps blocks (zeroed in place when β == 0) before tensorfree!
        for β in (0.0 + 0.0im, 2.5 - 0.5im)
            alloc_pt = TrackingAllocator()
            Sf_type = sparseblocktensormaptype(typeof(Vf1), 1, 1, Vector{ComplexF64})
            Cf_tmp = TensorOperations.tensoralloc(Sf_type, Vf1 ← Vf1, Val(true), alloc_pt)
            try
                I11_pt = CartesianIndex(1, 1)
                BlockTensorKit._set_newblock!(zerovector!, Cf_tmp, I11_pt, alloc_pt)
                iszero(β) ? fill!(Cf_tmp[I11_pt].data, NaN + NaN * im) : randn!(Cf_tmp[I11_pt].data)
                orig_val = iszero(β) ? zero(ComplexF64) : copy(Cf_tmp[I11_pt].data)
                n_live = length(alloc_pt.live)
                @test TensorKit.planartrace!(
                    Cf_tmp, Bf, ((1,), (3,)), ((2,), (4,)), Zero(), β, backend, alloc_pt
                ) === Cf_tmp
                @test nonzero_length(Cf_tmp) == 1
                @test length(alloc_pt.live) == n_live
                if iszero(β)
                    @test !any(isnan, Cf_tmp[I11_pt].data)
                    @test iszero(Cf_tmp[I11_pt].data)
                else
                    @test Cf_tmp[I11_pt].data ≈ β * orig_val
                end
            finally
                TensorOperations.tensorfree!(Cf_tmp, alloc_pt)
            end
            @test isempty(alloc_pt.live) && alloc_pt.foreign[] == 0
        end
        # SpaceMismatch and IndexError still raised when α == 0
        @test_throws SpaceMismatch TensorKit.planartrace!(
            spzeros(ComplexF64, Vf2 ← Vf2), Bf, ((1,), (3,)), ((2,), (4,)), Zero(), Zero(),
            backend, TensorOperations.DefaultAllocator(),
        )
        @test_throws IndexError TensorKit.planartrace!(
            spzeros(ComplexF64, Vf1 ← Vf1), Bf, ((1,), (3,)), ((2,), ()), Zero(), Zero(),
            backend, TensorOperations.DefaultAllocator(),
        )

        # AF-12: _set_newblock! and _addblock! free temporary block if f throws
        alloc_lk = TrackingAllocator()
        Stmp = TensorOperations.tensoralloc(typeof(A1), V2 ← V2, Val(true), alloc_lk)
        I11 = CartesianIndex(1, 1)
        @test_throws ErrorException("boom") BlockTensorKit._set_newblock!(
            _ -> error("boom"), Stmp, I11, alloc_lk
        )
        @test !haskey(Stmp, I11)
        @test isempty(alloc_lk.live) && alloc_lk.foreign[] == 0

        @test_throws ErrorException("boom2") BlockTensorKit._addblock!(
            (_, _) -> error("boom2"), Stmp, I11, One(), alloc_lk
        )
        @test !haskey(Stmp, I11)
        @test isempty(alloc_lk.live) && alloc_lk.foreign[] == 0

        # Non-temp sparse block must NOT be freed via allocator when f throws
        Snontmp = SparseBlockTensorMap{TT2}(undef, V2 ← V2)
        @test_throws ErrorException("boom3") BlockTensorKit._set_newblock!(
            _ -> error("boom3"), Snontmp, I11, alloc_lk
        )
        @test !haskey(Snontmp, I11)
        @test alloc_lk.foreign[] == 0

        # Success path inserts block and subsequent tensorfree! releases it
        BlockTensorKit._set_newblock!(zerovector!, Stmp, I11, alloc_lk)
        @test haskey(Stmp, I11) && length(alloc_lk.live) == 1
        TensorOperations.tensorfree!(Stmp, alloc_lk)
        @test isempty(alloc_lk.live) && alloc_lk.foreign[] == 0

        # U7: no-op tensorfree! for host Array-backed BlockTensorMap / SparseBlockTensorMap
        @test TensorOperations.tensorfree!(BlockTensorMap(A1)) === nothing
        @test TensorOperations.tensorfree!(A1) === nothing
    end

    @testset "trace_permute! entry point (7-arg, 8-arg, TrackingAllocator, istemp)" begin
        backend = TensorOperations.DefaultBackend()
        def_alloc = TensorOperations.DefaultAllocator()
        V1c, V2c, V3c, V4c = SumSpace(ℂ^2, ℂ^1), SumSpace(ℂ^1, ℂ^2), SumSpace(ℂ^2, ℂ^3), SumSpace(ℂ^1, ℂ^2)
        V1u = SumSpace(U1Space(0 => 2, 1 => 1), U1Space(-1 => 1, 0 => 1))
        V2u = SumSpace(U1Space(0 => 1, 1 => 2), U1Space(-1 => 2, 1 => 1))
        V3u = SumSpace(U1Space(0 => 1, -1 => 1), U1Space(1 => 1))
        V4u = SumSpace(U1Space(0 => 1, 1 => 1), U1Space(-1 => 1, 0 => 2))
        p = ((4,), (1,))
        q = ((2, 3), (5, 6))

        for (V1, V2, V3, V4) in ((V1c, V2c, V3c, V4c), (V1u, V2u, V3u, V4u)),
                T in (Float64, ComplexF64),
                Asparse in (false, true),
                Csparse in (false, true)
            Wsrc = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V2 ⊗ V3
            A = Asparse ? sprand(T, Wsrc, 0.7) : randn(T, Wsrc)
            # Ensure at least one traceable block is present for sparse inputs
            if Asparse && nonzero_length(A) == 0
                I1 = first(CartesianIndices(A))
                A[I1] = randn(T, eachspace(A)[I1])
            end
            Ad = convert(TensorMap, A)
            Wdst = TensorOperations.tensoradd_structure(A, p, false)

            for (α, β) in ((one(T), zero(T)), (randn(T), randn(T)))
                Cinit = Csparse ? sprand(T, Wdst, 0.5) : randn(T, Wdst)
                C7 = copy(Cinit)
                C8 = copy(Cinit)
                Cref_blk = copy(Cinit)
                Cref_dense = convert(TensorMap, Cinit)

                if α == one(T) && β == zero(T) && !Asparse && !Csparse
                    @test parentmodule(
                        which(
                            TensorKit.trace_permute!,
                            (
                                typeof(C7), typeof(A), typeof(p), typeof(q),
                                typeof(α), typeof(β), typeof(backend),
                            ),
                        ),
                    ) === BlockTensorKit
                    @test parentmodule(
                        which(
                            TensorKit.trace_permute!,
                            (
                                typeof(C8), typeof(A), typeof(p), typeof(q),
                                typeof(α), typeof(β), typeof(backend), typeof(def_alloc),
                            ),
                        ),
                    ) === BlockTensorKit
                end

                @test TensorKit.trace_permute!(C7, A, p, q, α, β, backend) === C7
                @test TensorKit.trace_permute!(C8, A, p, q, α, β, backend, def_alloc) === C8
                TensorOperations.tensortrace!(Cref_blk, A, p, q, false, α, β, backend, def_alloc)
                TensorOperations.tensortrace!(Cref_dense, Ad, p, q, false, α, β, backend, def_alloc)

                @test convert(TensorMap, C7) ≈ Cref_dense
                @test convert(TensorMap, C8) ≈ Cref_dense
                @test convert(TensorMap, C7) ≈ convert(TensorMap, Cref_blk)

                # Non-temp 8-arg call with StrictTrackingAllocator remains balanced
                buf_nt = TensorOperations.BufferAllocator()
                salloc_nt = StrictTrackingAllocator(buf_nt)
                Cnt = copy(Cinit)
                @test TensorKit.trace_permute!(Cnt, A, p, q, α, β, backend, salloc_nt) === Cnt
                @test convert(TensorMap, Cnt) ≈ Cref_dense
                @test _is_balanced(salloc_nt)
                @test isempty(buf_nt)
            end
        end

        # Temporary SparseBlockTensorMap destination (`istemp == true`):
        # Temporaries must be passed the actual allocator they were created with:
        # `DefaultAllocator()` works for `DefaultAllocator`-backed temporaries (7-arg & 8-arg),
        # while custom-allocator temporaries require the 8-arg form with that allocator.
        for (V1, V2, V3, V4) in ((V1c, V2c, V3c, V4c), (V1u, V2u, V3u, V4u)),
                T in (Float64, ComplexF64)
            Wsrc = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V2 ⊗ V3
            A = sprand(T, Wsrc, 0.8)
            I1 = first(CartesianIndices(A))
            haskey(A, I1) || (A[I1] = randn(T, eachspace(A)[I1]))
            Ad = convert(TensorMap, A)
            Wdst = TensorOperations.tensoradd_structure(A, p, false)
            Cs_tpl = spzeros(T, Wdst)
            α = randn(T)
            Cref = TensorOperations.tensortrace!(
                convert(TensorMap, Cs_tpl), Ad, p, q, false, α, zero(T), backend, def_alloc,
            )

            # DefaultAllocator-backed temporary: 7-arg (defaults to DefaultAllocator()) and 8-arg
            Ctmp_def7 = TensorOperations.tensoralloc(typeof(Cs_tpl), Wdst, Val(true), def_alloc)
            try
                @test TensorKit.trace_permute!(Ctmp_def7, A, p, q, α, zero(T), backend) === Ctmp_def7
                @test convert(TensorMap, Ctmp_def7) ≈ Cref
            finally
                TensorOperations.tensorfree!(Ctmp_def7, def_alloc)
            end

            Ctmp_def8 = TensorOperations.tensoralloc(typeof(Cs_tpl), Wdst, Val(true), def_alloc)
            try
                @test TensorKit.trace_permute!(
                    Ctmp_def8, A, p, q, α, zero(T), backend, def_alloc,
                ) === Ctmp_def8
                @test convert(TensorMap, Ctmp_def8) ≈ Cref
            finally
                TensorOperations.tensorfree!(Ctmp_def8, def_alloc)
            end

            # TrackingAllocator-backed temporary: 8-arg call uses allocator and frees cleanly
            trk = TrackingAllocator()
            Ctmp_trk = TensorOperations.tensoralloc(typeof(Cs_tpl), Wdst, Val(true), trk)
            try
                @test TensorKit.trace_permute!(Ctmp_trk, A, p, q, α, zero(T), backend, trk) === Ctmp_trk
                @test !isempty(trk.live)
                @test convert(typeof(Cref), Ctmp_trk) ≈ Cref
            finally
                TensorOperations.tensorfree!(Ctmp_trk, trk)
            end
            @test isempty(trk.live)
            @test trk.foreign[] == 0

            # StrictTrackingAllocator-backed temporary: asserts exact alloc/free balance
            salloc = StrictTrackingAllocator(TensorOperations.ManualAllocator())
            Ctmp_strict = TensorOperations.tensoralloc(typeof(Cs_tpl), Wdst, Val(true), salloc)
            try
                @test TensorKit.trace_permute!(
                    Ctmp_strict, A, p, q, α, zero(T), backend, salloc,
                ) === Ctmp_strict
                @test salloc.allocs > 0
                @test salloc.allocs == length(salloc.live)
                @test convert(typeof(Cref), Ctmp_strict) ≈ Cref
            finally
                TensorOperations.tensorfree!(Ctmp_strict, salloc)
            end
            @test _is_balanced(salloc)
        end
    end
end

@testset "copy! on temporary SparseBlockTensorMap (istemp guard & allocator balance)" begin
    V = SumSpace(ℂ^2, ℂ^1)
    W = V ← V
    tsrc = spzeros(Float64, W)
    tsrc[1, 1] = randn(Float64, eachspace(tsrc)[1, 1])
    tsrc[2, 2] = randn(Float64, eachspace(tsrc)[2, 2])

    # Empty temporary cannot insert missing blocks without an allocator; tensorfree! stays clean
    buf1 = TensorOperations.BufferAllocator()
    salloc1 = StrictTrackingAllocator(buf1)
    tdst1 = TensorOperations.tensoralloc(typeof(tsrc), W, Val(true), salloc1)
    try
        @test_throws ArgumentError copy!(tdst1, tsrc)
        @test isempty(nonzero_keys(tdst1))
    finally
        TensorOperations.tensorfree!(tdst1, salloc1)
    end
    @test _is_balanced(salloc1)
    @test isempty(buf1)

    # Partial temporary throws on first missing key without inserting untracked blocks
    buf2 = TensorOperations.BufferAllocator()
    salloc2 = StrictTrackingAllocator(buf2)
    cp2 = TensorOperations.allocator_checkpoint!(salloc2)
    tdst2 = TensorOperations.tensoralloc(typeof(tsrc), W, Val(true), salloc2)
    try
        BlockTensorKit._set_newblock!(zerovector!, tdst2, CartesianIndex(1, 1), salloc2)
        @test_throws ArgumentError copy!(tdst2, tsrc)
        @test Set(nonzero_keys(tdst2)) == Set((CartesianIndex(1, 1),))
    finally
        TensorOperations.tensorfree!(tdst2, salloc2)
        TensorOperations.allocator_reset!(salloc2, cp2)
    end
    @test _is_balanced(salloc2)
    @test isempty(buf2)

    # Temporary that already owns all tsrc keys (plus an extra key) copies in-place cleanly
    buf3 = TensorOperations.BufferAllocator()
    salloc3 = StrictTrackingAllocator(buf3)
    cp3 = TensorOperations.allocator_checkpoint!(salloc3)
    tdst3 = TensorOperations.tensoralloc(typeof(tsrc), W, Val(true), salloc3)
    try
        for I in (CartesianIndex(1, 1), CartesianIndex(2, 2), CartesianIndex(1, 2))
            BlockTensorKit._set_newblock!(zerovector!, tdst3, I, salloc3)
        end
        @test copy!(tdst3, tsrc) === tdst3
        @test tdst3[1, 1] == tsrc[1, 1]
        @test tdst3[2, 2] == tsrc[2, 2]
        @test iszero(norm(tdst3[1, 2]))
        @test nonzero_length(tdst3) == 3
    finally
        TensorOperations.tensorfree!(tdst3, salloc3)
        TensorOperations.allocator_reset!(salloc3, cp3)
    end
    @test _is_balanced(salloc3)
    @test isempty(buf3)
end

@testset "_block_contract! empty sparse C cost proxy avoids unnecessary copyC" begin
    # Verify that _block_contract! chooses a valid contraction plan and produces the exact result
    # when C is an empty SparseBlockTensorMap (where raw _contract_cost_dim(C) == 0).
    Vu = Vect[U1Irrep](0 => 2, 1 => 1) ⊞ Vect[U1Irrep](0 => 1, -1 => 2)
    A = sprand(MersenneTwister(11), Float64, Vu ⊗ Vu ← Vu, 0.8)
    B = spzeros(Float64, Vu ⊗ Vu ← Vu)
    for (I, _) in nonzero_pairs(A)
        B[I] = randn(MersenneTwister(100 + LinearIndices(A)[I]), Float64, eachspace(B)[I])
    end
    pA, pB, pAB = ((1, 2), (3,)), ((3,), (1, 2)), ((3, 4), (1, 2))
    W_C = TensorOperations.tensorcontract_structure(A, pA, false, B, pB, true, pAB)
    C = spzeros(Float64, W_C)
    @test nonzero_length(C) == 0
    @test BlockTensorKit._contract_cost_dim(A) > 0 && BlockTensorKit._contract_cost_dim(B) > 0
    Cref = TensorOperations.tensorcontract!(
        convert(TensorMap, spzeros(Float64, W_C)),
        convert(TensorMap, A), pA, false,
        convert(TensorMap, B), pB, true,
        pAB, 1.0, 0.0,
        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator(),
    )
    buf = TensorOperations.BufferAllocator()
    salloc = StrictTrackingAllocator(buf)
    @test TensorOperations.tensorcontract!(
        C, A, pA, false, B, pB, true, pAB, 1.0, 0.0,
        TensorOperations.DefaultBackend(), salloc,
    ) === C
    @test convert(TensorMap, C) ≈ Cref
    @test _is_balanced(salloc)
    @test isempty(buf)

    # Specifically verify the cost heuristic with dC = min(dA, dB) when C is empty:
    # Vs has self-conjugate charge multiplicities so dim(eachspace(A2)[I]) == dim(eachspace(B3)[I]) identically.
    # A2: (Vs ⊗ Vs) ← Vs, pA = ((1, 2), (3,)), conjA = false (BLAS-contractable in order 1 only)
    # B3: (Vs ⊗ Vs) ← Vs', pB = ((3,), (1, 2)), conjB = false (BLAS-contractable in order 3 only)
    # pAB = ((3, 4), (1, 2)) -> copyC = true in order 1, copyC = false in order 3.
    # With dA == dB:
    #   dC = 0              => memcost1 = dB == dA = memcost3 (tie picks order 1: copyB + copyC).
    #   dC = min(dA, dB)>0  => memcost3 = dA < dB + dC = memcost1 (picks order 3: copyA only).
    Vs = Vect[U1Irrep](0 => 2, 1 => 1, -1 => 1) ⊞ Vect[U1Irrep](0 => 1, 1 => 2, -1 => 2)
    A2 = sprand(MersenneTwister(11), Float64, Vs ⊗ Vs ← Vs, 0.8)
    B3 = spzeros(Float64, Vs ⊗ Vs ← Vs')
    for (I, _) in nonzero_pairs(A2)
        B3[I] = randn(MersenneTwister(100 + LinearIndices(A2)[I]), Float64, eachspace(B3)[I])
    end
    pA_n = ((1, 2), (3,))
    pB_n = ((3,), (1, 2))
    pAB_n = ((3, 4), (1, 2))
    W_Cn = TensorOperations.tensorcontract_structure(A2, pA_n, false, B3, pB_n, false, pAB_n)
    Cn = spzeros(Float64, W_Cn)
    Cref_n = TensorOperations.tensorcontract!(
        convert(TensorMap, spzeros(Float64, W_Cn)),
        convert(TensorMap, A2), pA_n, false,
        convert(TensorMap, B3), pB_n, false,
        pAB_n, 1.0, 0.0,
        TensorOperations.DefaultBackend(), TensorOperations.DefaultAllocator(),
    )
    dA, dB = BlockTensorKit._contract_cost_dim(A2), BlockTensorKit._contract_cost_dim(B3)
    @test dA == dB && dA > 0
    dC = min(dA, dB)
    pA′, pB′, _, _, pAB′ = TensorKit._contract_candidates(pA_n, pB_n, pAB_n)
    mc1_zero = BlockTensorKit._block_contract_memcost(dA, dB, 0, Cn, A2, pA′, false, B3, pB′, false, pAB_n)
    mc3_zero = BlockTensorKit._block_contract_memcost(dB, dA, 0, Cn, B3, reverse(pB′), false, A2, reverse(pA′), false, pAB′)
    mc1_proxy = BlockTensorKit._block_contract_memcost(dA, dB, dC, Cn, A2, pA′, false, B3, pB′, false, pAB_n)
    mc3_proxy = BlockTensorKit._block_contract_memcost(dB, dA, dC, Cn, B3, reverse(pB′), false, A2, reverse(pA′), false, pAB′)
    @test mc1_zero == mc3_zero
    @test mc3_proxy < mc1_proxy
    buf_n = TensorOperations.BufferAllocator()
    salloc_n = StrictTrackingAllocator(buf_n)
    @test TensorOperations.tensorcontract!(
        Cn, A2, pA_n, false, B3, pB_n, false, pAB_n, 1.0, 0.0,
        TensorOperations.DefaultBackend(), salloc_n,
    ) === Cn
    @test convert(TensorMap, Cn) ≈ Cref_n
    @test salloc_n.allocs == nonzero_length(A2)
    @test _is_balanced(salloc_n)
    @test isempty(buf_n)
end
