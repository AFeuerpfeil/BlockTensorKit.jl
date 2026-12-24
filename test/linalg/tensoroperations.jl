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

@testset "Minimal specialization: flat mul!, zero-copy adjoint, mixed, GPU, dim & compose" begin
    using Adapt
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

    # GPU (JLArrays) flat mul! + zero-copy adjoint contraction (scalar indexing disallowed)
    @testset "JLArrays GPU-safe flat mul! and tensorcontract!" begin
        JLArrays.allowscalar(false)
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
end
