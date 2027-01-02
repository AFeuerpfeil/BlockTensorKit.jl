using Test
using TensorKit
using BlockTensorKit
using BlockTensorKit: sprand
using VectorInterface

Vtr = (
    SumSpace(ℂ^2, ℂ^1),
    SumSpace(ℂ^4)',
    SumSpace(ℂ^2, ℂ^2, ℂ^1),
    SumSpace(ℂ^2, ℂ^2, ℂ^2),
    SumSpace(ℂ^2, ℂ^2, ℂ^3)',
)

V = Vtr

storagename(sparse) = sparse ? "SparseBlockTensorMap" : "BlockTensorMap"
makestorage(sparse, W) = sparse ? sprand(Float64, W, 0.5) : rand(W)

@testset "VectorInterface $(storagename(sparse_y)) ← $(storagename(sparse_x))" for (
        sparse_y, sparse_x,
    ) in (
        (false, false), (true, true), (false, true), (true, false),
    )
    W = *(V[1:3]...) ← *(V[4], V[5])
    t = makestorage(sparse_y, W)
    t′ = makestorage(sparse_x, W)

    @testset "scalartype" begin
        @test Float64 === @inferred scalartype(t)
    end

    @testset "zerovector" begin
        tmp = deepcopy(t)
        t1 = @inferred zerovector(tmp)
        t2 = @inferred zerovector!(tmp)
        t3 = @inferred zerovector!!(tmp)

        @test norm(t1) == norm(t2) == norm(t3) == 0
        @test t1 !== tmp
        @test t2 === t3 === tmp

        t4 = @inferred zerovector(t, ComplexF64)
        @test t4 !== t
        @test scalartype(t4) === ComplexF64
        @test iszero(norm(t4))

        t5 = @inferred zerovector!!(tmp, Float64)
        t6 = @inferred zerovector!!(tmp, ComplexF64)
        @test t5 === tmp
        @test t6 !== tmp
    end

    @testset "scale" begin
        α = randn()
        β = randn()

        t1 = @inferred scale(t, α)
        @test norm(t1) ≈ abs(α) * norm(t)
        @test t1 !== t
        @test scale(t, α * β) ≈ scale(scale(t, α), β)

        t2 = @inferred scale!!(t1, inv(α))
        @test t2 === t1
        @test t2 ≈ t

        t3 = @inferred scale!(t1, α)
        @test t3 === t1
        @test t1 ≈ scale(t, α)

        γ = randn(ComplexF64)
        t4 = zerovector(t)
        t5 = @inferred scale!!(t4, t, γ)
        @test t5 !== t
        @test t5 !== t4
        @test scalartype(t5) == typeof(γ)
        @test norm(t5) ≈ norm(t) * abs(γ)

        t6 = zerovector(t, ComplexF64)
        t7 = zerovector(t6)
        t8 = @inferred scale!(t6, t, γ)
        t9 = @inferred scale!!(t7, t, γ)
        @test t6 === t8
        @test t7 === t9
        @test t8 == t9 == t5
    end

    @testset "add" begin
        α, β = rand(2)
        γ, δ = rand(ComplexF64, 2)

        t3 = @inferred add(t, t′)
        @test t3 == add(t′, t)

        @test add(t, t) ≈ scale(t, 2)
        @test @inferred add(t, t, α) ≈ scale(t, (1 + α))
        @test @inferred add(t, t, α, β) ≈ scale(t, (α + β))
        @test add(t, t′, α, β) ≈ add(scale(t, β), scale(t′, α))
        @test @inferred add(t, t′, γ, δ) ≈ @inferred add(scale(t, δ), scale(t′, γ))

        tmp = deepcopy(t)
        t2 = @inferred add!(tmp, t′)
        @test t2 ≈ add(t, t′)
        @test t2 === tmp
        t2 = @inferred add!(deepcopy(t), t′, α)
        @test t2 ≈ add(t, t′, α)
        t2 = @inferred add!(deepcopy(t), t′, α, β)
        @test t2 ≈ add(t, t′, α, β)

        tmp = deepcopy(t)
        t2 = @inferred add!!(tmp, t′)
        @test t2 ≈ add(t, t′)
        @test t2 === tmp
        t2 = @inferred add!!(deepcopy(t), t′, α)
        @test t2 ≈ add(t, t′, α)
        t2 = @inferred add!!(deepcopy(t), t′, α, β)
        @test t2 ≈ add(t, t′, α, β)

        tmp = deepcopy(t)
        t3 = @inferred add!!(tmp, t′, γ, One())
        @test t3 !== tmp
        @test scalartype(t3) === ComplexF64
        @test t3 ≈ add(tmp, t′, γ, One())
    end

    @testset "inner" begin
        @test norm(t)^2 ≈ inner(t, t)
        @test inner(t, t′) ≈ conj(inner(t′, t))
        α, β = rand(ComplexF64, 2)
        t″ = scale(t, α)
        t‴ = scale(t′, β)
        @test @inferred inner(t″, t‴) ≈ conj(α) * β * inner(t, t′)
    end

    @testset "mixed-storage in-place" begin
        α, β = rand(2)
        @test @inferred scale!(zerovector(t), t′, α) ≈ scale(t′, α)
        @test @inferred axpy!(α, t′, deepcopy(t)) ≈ add(t, t′, α)
        @test @inferred axpby!(α, t′, β, deepcopy(t)) ≈ add(t, t′, α, β)
        @test @inferred mul!(zerovector(t), α, t′) ≈ scale(t′, α)
        @test @inferred dot(t, t′) ≈ inner(t, t′)
    end

    @testset "general linalg" begin
        α, β = rand(ComplexF64, 2)
        @test (α * α) * t ≈ α * (α * t)
        @test norm(α * t) ≈ abs(α) * norm(t)
        @test t + t ≈ 2 * t
        @test t - t ≈ zero(t)
        @test -t ≈ -one(scalartype(t)) * t
        @test inner(β * t′, α * t) ≈ conj(β) * α * conj(inner(t, t′))
        @test inner(t, t′) ≈ conj(inner(t′, t))
    end
end

# regression test for #74: heterogeneous summands give interior zero-length coupled blocks
@testset "mixed storage with interior zero blocks" begin
    S = Vect[U1Irrep]
    P = S(0 => 1, 1 => 1, 2 => 1)
    Vu = SumSpace(S(0 => 1), S(1 => 2), S(-1 => 2))
    W = (Vu ⊗ SumSpace(P)) ← SumSpace(P)

    tsp = SparseBlockTensorMap{TensorMap{Float64, S, 2, 1, Vector{Float64}}}(undef, W)
    for (I, Wi) in zip(CartesianIndices(size(tsp)), BlockTensorKit.eachspace(tsp))
        dim(Wi) == 0 || (tsp[I] = randn(Float64, Wi))
    end
    tdn = BlockTensorMap(tsp)
    @test convert(TensorMap, tdn) ≈ convert(TensorMap, tsp)

    α, β = rand(2)
    ref = add(tdn, tdn, α, β)
    for (y, x) in ((tdn, tsp), (tsp, tdn))
        @test add!(deepcopy(y), x, α, β) ≈ ref
        @test add(y, x, α, β) ≈ ref
        @test y + x ≈ add(tdn, tdn)
        @test norm(y - x) ≈ 0 atol = 1.0e-12
        @test scale!(zerovector(y), x, α) ≈ scale(tdn, α)
        @test axpy!(α, x, deepcopy(y)) ≈ add(tdn, tdn, α)
        @test inner(y, x) ≈ inner(tdn, tdn)
        @test dot(y, x) ≈ inner(tdn, tdn)
    end
end

@testset "sparse VI.add zero shortcuts & VI.inner asymmetric probing" begin
    V1 = SumSpace(ℂ^2, ℂ^1)
    V2 = SumSpace(ℂ^1, ℂ^2, ℂ^1)
    W = V1 ⊗ V2 ← V1 ⊗ V2
    TTc = TensorMap{ComplexF64, ComplexSpace, 2, 2, Vector{ComplexF64}}

    # Partial sparse tensors so untouched blocks in dense tdst must be zeroed (not undef)
    sx = SparseBlockTensorMap{TTc}(undef, W)
    sy = SparseBlockTensorMap{TTc}(undef, W)
    for I in (CartesianIndex(1, 1, 1, 1), CartesianIndex(2, 3, 2, 3))
        sy[I] = randn(ComplexF64, BlockTensorKit.eachspace(sy)[I])
    end
    sx[CartesianIndex(1, 1, 1, 1)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(1, 1, 1, 1)])
    sx[CartesianIndex(1, 2, 1, 2)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(1, 2, 1, 2)])
    sx[CartesianIndex(2, 1, 2, 1)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(2, 1, 2, 1)])
    sx[CartesianIndex(2, 2, 2, 2)] = randn(ComplexF64, BlockTensorKit.eachspace(sx)[CartesianIndex(2, 2, 2, 2)])
    dx = BlockTensorMap(sx)
    dy = BlockTensorMap(sy)

    for (y, x) in ((dy, sx), (sy, dx), (sy, sx), (dy, dx))
        for α in (Zero(), 0.0, 1.5 - 0.25im), β in (Zero(), 0.0, 0.75 + 0.5im)
            (iszero(α) || iszero(β)) || continue
            res = add(y, x, α, β)
            expected = if iszero(β) && iszero(α)
                zerovector(convert(TensorMap, y), typeof(zero(scalartype(y)) * α + zero(scalartype(x)) * β))
            elseif iszero(β)
                scale(convert(TensorMap, x), α)
            else
                scale(convert(TensorMap, y), β)
            end
            res_tm = convert(TensorMap, res)
            @test !any(isnan, res_tm.data)
            @test res_tm ≈ expected
            iszero(norm(expected)) && @test iszero(norm(res_tm))
        end
    end

    # VI.inner asymmetric sparse probing (ComplexF64, nonzero_length(x) > nonzero_length(y), sesquilinear order)
    @test nonzero_length(sx) > nonzero_length(sy)
    ixy = @inferred inner(sx, sy)
    iyx = @inferred inner(sy, sx)
    @test ixy ≈ inner(dx, dy)
    @test iyx ≈ inner(dy, dx)
    @test ixy ≈ conj(iyx)
    @test imag(ixy) != 0

    # Disjoint and empty sparse pairs
    s_disj = SparseBlockTensorMap{TTc}(undef, W)
    s_disj[CartesianIndex(1, 3, 2, 1)] = randn(ComplexF64, BlockTensorKit.eachspace(s_disj)[CartesianIndex(1, 3, 2, 1)])
    @test iszero(@inferred inner(sx, s_disj))
    s_empty = spzeros(ComplexF64, W)
    @test iszero(@inferred inner(sx, s_empty))
    @test iszero(@inferred inner(s_empty, sy))

    # norm overflow scaling via Iterators.map + zero-alloc warm path
    sx_big = scale(sx, 1.0e200)
    dx_big = scale(dx, 1.0e200)
    for p in (1, 2, Inf)
        @test norm(sx_big, p) ≈ norm(convert(TensorMap, sx_big), p)
        @test norm(dx_big, p) ≈ norm(convert(TensorMap, dx_big), p)
    end
end
