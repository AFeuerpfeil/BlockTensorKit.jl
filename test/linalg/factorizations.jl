using Test
using TestExtras
using TensorKit
using BlockTensorKit
using Random
using Combinatorics
using LinearAlgebra
using Adapt
using JLArrays

Vtr = (
    SumSpace(ℂ^3),
    SumSpace(ℂ^2, ℂ^2)',
    SumSpace(ℂ^2, ℂ^2, ℂ^1),
    SumSpace(ℂ^2, ℂ^2, ℂ^2),
    SumSpace(ℂ^2, ℂ^3, ℂ^1, ℂ^1)',
)

for V in (Vtr,)
    V1, V2, V3, V4, V5 = V
    @assert V3 * V4 * V2 ≿ V1' * V5' # necessary for leftorth tests
    @assert V3 * V4 ≾ V1' * V2' * V5' # necessary for rightorth tests
end

spacelist = (Vtr,)
eltypes = (Float64, ComplexF64)

for V in spacelist
    I = sectortype(first(V))
    Istr = TensorKit.type_repr(I)
    println("---------------------------------------")
    println("Factorizations with symmetry: $Istr")
    println("---------------------------------------")
    @timedtestset "Factorizations with symmetry: $Istr" verbose = true begin
        V1, V2, V3, V4, V5 = V
        W = V1 ⊗ V2

        @testset "QR decomposition" begin
            for T in eltypes,
                    t in (
                        rand(T, W, W), rand(T, W, W)', rand(T, W, V1), rand(T, V1, W)',
                    )

                Q, R = @constinferred qr_full(t)
                @test Q * R ≈ t
                @test isunitary(Q)

                Q, R = @constinferred qr_compact(t)
                @test Q * R ≈ t
                @test isisometric(Q)

                Q, R = @constinferred left_orth(t; alg = :qr)
                @test Q * R ≈ t
                @test isisometric(Q)

                N = @constinferred qr_null(t)
                @test isisometric(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))

                N = @constinferred left_null(t; alg = :qr)
                @test isisometric(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))
            end

            # empty tensor
            for T in eltypes
                t = rand(T, V1 ⊗ V2, zero(V1))

                Q, R = @constinferred qr_full(t)
                @test Q * R ≈ t
                @test isunitary(Q)
                @test dim(R) == dim(t) == 0

                Q, R = @constinferred qr_compact(t)
                @test Q * R ≈ t
                @test isisometric(Q)
                @test dim(Q) == dim(R) == dim(t)

                Q, R = @constinferred left_orth(t; alg = :qr)
                @test Q * R ≈ t
                @test isisometric(Q)
                @test dim(Q) == dim(R) == dim(t)

                N = @constinferred qr_null(t)
                @test isunitary(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))
            end
        end

        @testset "LQ decomposition" begin
            for T in eltypes,
                    t in (
                        rand(T, W, W), rand(T, W, W)', rand(T, W, V1), rand(T, V1, W)',
                    )

                L, Q = @constinferred lq_full(t)
                @test L * Q ≈ t
                @test isunitary(Q)

                L, Q = @constinferred lq_compact(t)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)

                L, Q = @constinferred right_orth(t; alg = :lq)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)

                Nᴴ = @constinferred lq_null(t)
                @test isisometric(Nᴴ; side = :right)
                @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))
            end

            for T in eltypes
                # empty tensor
                t = rand(T, zero(V1), V1 ⊗ V2)

                L, Q = @constinferred lq_full(t)
                @test L * Q ≈ t
                @test isunitary(Q)
                @test dim(L) == dim(t) == 0

                L, Q = @constinferred lq_compact(t)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)
                @test dim(Q) == dim(L) == dim(t)

                L, Q = @constinferred right_orth(t; alg = :lq)
                @test L * Q ≈ t
                @test isisometric(Q; side = :right)
                @test dim(Q) == dim(L) == dim(t)

                Nᴴ = @constinferred lq_null(t)
                @test isunitary(Nᴴ)
                @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))
            end
        end

        @testset "Polar decomposition" begin
            for T in eltypes,
                    t in (
                        rand(T, W, W), rand(T, W, W)', rand(T, W, V1), rand(T, V1, W)',
                    )

                @assert domain(t) ≾ codomain(t)
                w, p = @constinferred left_polar(t)
                @test w * p ≈ t
                @test isisometric(w)
                # @test isposdef(p)

                w, p = @constinferred left_orth(t; alg = :polar)
                @test w * p ≈ t
                @test isisometric(w)
            end

            for T in eltypes,
                    t in (rand(T, W, W), rand(T, W, W)', rand(T, V1, W), rand(T, W, V1)')

                @assert codomain(t) ≾ domain(t)
                p, wᴴ = @constinferred right_polar(t)
                @test p * wᴴ ≈ t
                @test isisometric(wᴴ; side = :right)
                # @test isposdef(p)

                p, wᴴ = @constinferred right_orth(t; alg = :polar)
                @test p * wᴴ ≈ t
                @test isisometric(wᴴ; side = :right)
            end
        end

        @testset "SVD" begin
            for T in eltypes,
                    t in (
                        rand(T, W, W), rand(T, W, W)',
                        rand(T, W, V1), rand(T, V1, W),
                        rand(T, W, V1)', rand(T, V1, W)',
                    )

                u, s, vᴴ = @constinferred svd_full(t)
                @test u * s * vᴴ ≈ t
                @test isunitary(u)
                @test isunitary(vᴴ)

                u, s, vᴴ = @constinferred svd_compact(t)
                @test u * s * vᴴ ≈ t
                @test isisometric(u)
                # @test isposdef(s)
                @test isisometric(vᴴ; side = :right)

                s′ = LinearAlgebra.diag(s)
                for (c, b) in pairs(LinearAlgebra.svdvals(t))
                    @test b ≈ s′[c]
                end

                v, c = @constinferred left_orth(t; alg = :svd)
                @test v * c ≈ t
                @test isisometric(v)

                N = @constinferred left_null(t; alg = :svd)
                @test isisometric(N)
                @test norm(N' * t) ≈ 0 atol = 100 * eps(norm(t))

                Nᴴ = @constinferred right_null(t; alg = :svd)
                @test isisometric(Nᴴ; side = :right)
                @test norm(t * Nᴴ') ≈ 0 atol = 100 * eps(norm(t))
            end

            # empty tensor
            for T in eltypes, t in (rand(T, W, zero(V1)), rand(T, zero(V1), W))
                U, S, Vᴴ = @constinferred svd_full(t)
                @test U * S * Vᴴ ≈ t
                @test isunitary(U)
                @test isunitary(Vᴴ)

                U, S, Vᴴ = @constinferred svd_compact(t)
                @test U * S * Vᴴ ≈ t
                @test dim(U) == dim(S) == dim(Vᴴ) == dim(t) == 0
            end
        end

        @testset "truncated SVD" begin
            for T in eltypes,
                    t in (
                        randn(T, W, W), randn(T, W, W)',
                        randn(T, W, V1), randn(T, V1, W),
                        randn(T, W, V1)', randn(T, V1, W)',
                    )

                @constinferred normalize!(t)

                U, S, Vᴴ = @constinferred svd_trunc(t; trunc = notrunc())
                @test U * S * Vᴴ ≈ t
                @test isisometric(U)
                @test isisometric(Vᴴ; side = :right)

                trunc = truncrank(dim(domain(S)) ÷ 2)
                U1, S1, Vᴴ1 = @constinferred svd_trunc(t; trunc)
                @test t * Vᴴ1' ≈ U1 * S1
                @test isisometric(U1)
                @test isisometric(Vᴴ1; side = :right)
                @test dim(domain(S1)) <= trunc.howmany

                λ = minimum(minimum, values(LinearAlgebra.diag(S1)))
                trunc = trunctol(; atol = λ - 10eps(λ))
                U2, S2, Vᴴ2 = @constinferred svd_trunc(t; trunc)
                @test t * Vᴴ2' ≈ U2 * S2
                @test isisometric(U2)
                @test isisometric(Vᴴ2; side = :right)
                @test minimum(minimum, values(LinearAlgebra.diag(S1))) >= λ
                @test U2 ≈ U1
                @test S2 ≈ S1
                @test Vᴴ2 ≈ Vᴴ1

                trunc = truncspace(space(S2, 1))
                U3, S3, Vᴴ3 = @constinferred svd_trunc(t; trunc)
                @test t * Vᴴ3' ≈ U3 * S3
                @test isisometric(U3)
                @test isisometric(Vᴴ3; side = :right)
                @test space(S3, 1) ≾ space(S2, 1)

                trunc = truncerror(; atol = 0.5)
                U4, S4, Vᴴ4 = @constinferred svd_trunc(t; trunc)
                @test t * Vᴴ4' ≈ U4 * S4
                @test isisometric(U4)
                @test isisometric(Vᴴ4; side = :right)
                @test norm(t - U4 * S4 * Vᴴ4) <= 0.5
            end
        end

        @testset "Eigenvalue decomposition" begin
            for T in eltypes,
                    t in (
                        rand(T, V1, V1), rand(T, W, W), rand(T, W, W)',
                    )

                d, v = @constinferred eig_full(t)
                @test t * v ≈ v * d

                d′ = LinearAlgebra.diag(d)
                for (c, b) in pairs(LinearAlgebra.eigvals(t))
                    @test sort(b; by = abs) ≈ sort(d′[c]; by = abs)
                end

                # vdv = v' * v
                # vdv = (vdv + vdv') / 2
                # @test @constinferred isposdef(vdv)
                # t isa DiagonalTensorMap || @test !isposdef(t) # unlikely for non-hermitian map

                d, v = @constinferred eig_trunc(t; trunc = truncrank(dim(domain(t)) ÷ 2))
                @test t * v ≈ v * d
                @test dim(domain(d)) ≤ dim(domain(t)) ÷ 2

                t2 = (t + t')
                D, V = eigen(t2)
                @test isisometric(V)
                D̃, Ṽ = @constinferred eigh_full(t2)
                @test D ≈ D̃
                @test V ≈ Ṽ
                # λ = minimum(
                #     minimum(real(LinearAlgebra.diag(b)))
                #         for (c, b) in blocks(D)
                # )
                # @test cond(Ṽ) ≈ one(real(T))
                # @test isposdef(t2) == isposdef(λ)
                # @test isposdef(t2 - λ * one(t2) + 0.1 * one(t2))
                # @test !isposdef(t2 - λ * one(t2) - 0.1 * one(t2))

                d, v = @constinferred eigh_full(t2)
                @test t2 * v ≈ v * d
                @test isunitary(v)

                # λ = minimum(minimum(real(LinearAlgebra.diag(b))) for (c, b) in blocks(d))
                # @test cond(v) ≈ one(real(T))
                # @test isposdef(t2) == isposdef(λ)
                # @test isposdef(t2 - λ * one(t2) + 0.1 * one(t2))
                # @test !isposdef(t2 - λ * one(t2) - 0.1 * one(t2))

                d, v = @constinferred eigh_trunc(t2; trunc = truncrank(dim(domain(t2)) ÷ 2))
                @test t2 * v ≈ v * d
                @test dim(domain(d)) ≤ dim(domain(t2)) ÷ 2
            end
        end

        # TODO: currently not supported
        # @testset "Condition number and rank" begin
        #     for T in eltypes,
        #             t in (
        #                 rand(T, W, W), rand(T, W, W)',
        #                 rand(T, W, V1), rand(T, V1, W),
        #                 rand(T, W, V1)', rand(T, V1, W)',
        #             )
        #
        #         d1, d2 = dim(codomain(t)), dim(domain(t))
        #         @test rank(t) == min(d1, d2)
        #         M = left_null(t)
        #         @test @constinferred(rank(M)) + rank(t) == d1
        #         Mᴴ = right_null(t)
        #         @test rank(Mᴴ) + rank(t) == d2
        #     end
        #     for T in eltypes
        #         u = unitary(T, V1 ⊗ V2, V1 ⊗ V2)
        #         @test @constinferred(cond(u)) ≈ one(real(T))
        #         @test @constinferred(rank(u)) == dim(V1 ⊗ V2)
        #
        #         t = rand(T, zero(V1), W)
        #         @test rank(t) == 0
        #         t2 = rand(T, zero(V1) * zero(V2), zero(V1) * zero(V2))
        #         @test rank(t2) == 0
        #         @test cond(t2) == 0.0
        #     end
        #     for T in eltypes, t in (rand(T, W, W), rand(T, W, W)')
        #         t += t'
        #         vals = @constinferred LinearAlgebra.eigvals(t)
        #         λmax = maximum(s -> maximum(abs, s), values(vals))
        #         λmin = minimum(s -> minimum(abs, s), values(vals))
        #         @test cond(t) ≈ λmax / λmin
        #     end
        # end
    end
end

# @testset "Tensors with symmetry: $(TensorKit.type_repr(sectortype(first(V))))" verbose = true failfast=true for V in
#   spacelist
# I = sectortype(first(V))
# V1, V2, V3, V4, V5 = V
# W = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
# W_empty = V1 ⊗ V2 ← eltype(V1)()
#
# const leftorth_algs = (
#     TensorKit.QR(),
#     TensorKit.QRpos(),
#     TensorKit.QL(),
#     TensorKit.QLpos(),
#     TensorKit.Polar(),
#     TensorKit.SVD(),
#     TensorKit.SDD(),
# )
#
# @testset "leftorth with $alg" for alg in leftorth_algs
#     for T in (Float32, ComplexF64), isadjoint in (false, true)
#         t = isadjoint ? rand(T, W)' : rand(T, W)
#         Q, R = @inferred leftorth(t, ((3, 4, 2), (1, 5)); alg)
#         QdQ = Q' * Q
#         @test QdQ ≈ one(QdQ)
#         @test Q * R ≈ permute(t, ((3, 4, 2), (1, 5)))
#         if alg isa Polar
#             @test isposdef(R)
#             @test domain(R) == codomain(R) == space(t, 1)' ⊗ space(t, 5)'
#         end
#
#         t_empty = isadjoint ? rand(T, W_empty')' : rand(T, W_empty)
#         Q, R = @constinferred leftorth(t_empty; alg)
#         @test Q == t_empty
#         @test dim(Q) == dim(R) == 0
#     end
# end
#
# const leftnull_algs = (TensorKit.QR(), TensorKit.SVD(), TensorKit.SDD())
# @testset "leftnull with $alg" for alg in leftnull_algs
#     for T in (Float32, ComplexF64), isadjoint in (false, true)
#         t = isadjoint ? rand(T, W)' : rand(T, W)
#         N = @constinferred leftnull(t, ((3, 4, 2), (1, 5)); alg = alg)
#         NdN = N' * N
#         @test NdN ≈ one(NdN)
#         @test norm(N' * permute(t, ((3, 4, 2), (1, 5)))) < 100 * eps(norm(t))
#
#         t_empty = isadjoint ? rand(T, W_empty')' : rand(T, W_empty)
#         N = @constinferred leftnull(t_empty; alg = alg)
#         @test N' * N ≈ id(domain(N))
#         @test N * N' ≈ id(codomain(N))
#     end
# end
#
# const rightorth_algs = (
#     TensorKit.RQ(),
#     TensorKit.RQpos(),
#     TensorKit.LQ(),
#     TensorKit.LQpos(),
#     TensorKit.Polar(),
#     TensorKit.SVD(),
#     TensorKit.SDD(),
# )
# @testset "rightorth with $alg" for alg in rightorth_algs
#     for T in (Float32, ComplexF64), isadjoint in (false, true)
#         t = isadjoint ? rand(T, W)' : rand(T, W)
#         L, Q = @constinferred rightorth(t, ((3, 4), (2, 1, 5)); alg = alg)
#         QQd = Q * Q'
#         @test QQd ≈ one(QQd)
#         @test L * Q ≈ permute(t, ((3, 4), (2, 1, 5)))
#         if alg isa Polar
#             @test isposdef(L)
#             @test domain(L) == codomain(L) == space(t, 3) ⊗ space(t, 4)
#         end
#
#         t_empty = isadjoint ? rand(T, W_empty)' : rand(T, W_empty')
#         L, Q = @constinferred rightorth(t_empty; alg = alg)
#         @test Q == t_empty
#         @test dim(Q) == dim(L) == 0
#     end
# end
#
# const rightnull_algs = (TensorKit.LQ(), TensorKit.SVD(), TensorKit.SDD())
# @testset "rightnull with $alg" for alg in rightnull_algs
#     for T in (Float32, ComplexF64), isadjoint in (false, true)
#         t = isadjoint ? rand(T, W)' : rand(T, W)
#         M = @constinferred rightnull(t, ((3, 4), (2, 1, 5)); alg = alg)
#         MMd = M * M'
#         @test MMd ≈ one(MMd)
#         @test norm(permute(t, ((3, 4), (2, 1, 5))) * M') < 100 * eps(norm(t))
#
#         t_empty = isadjoint ? rand(T, W_empty)' : rand(T, W_empty')
#         M = @constinferred rightnull(t_empty; alg)
#         @test M * M' ≈ id(codomain(M))
#         @test M' * M ≈ id(domain(M))
#     end
# end
#
# const svd_algs = (TensorKit.SVD(), TensorKit.SDD())
# @testset "tsvd with $alg" for alg in svd_algs
#     for T in (Float32, ComplexF64), isadjoint in (false, true)
#         t = isadjoint ? rand(T, W)' : rand(T, W)
#         U, S, V = @constinferred tsvd(t, ((3, 4, 2), (1, 5)); alg)
#         UdU = U' * U
#         @test UdU ≈ one(UdU)
#         VVd = V * V'
#         @test VVd ≈ one(VVd)
#         @test U * S * V ≈ permute(t, ((3, 4, 2), (1, 5)))
#
#         t_empty = isadjoint ? rand(T, W_empty')' : rand(T, W_empty)
#         U, S, V = @inferred tsvd(t_empty; alg = alg)
#         @test U == t_empty
#         @test dim(U) == dim(S) == dim(V)
#     end
# end

#         t = Tensor(rand, T, V1 ⊗ V1' ⊗ V2 ⊗ V2')
#         @testset "eig and isposdef" begin
#             D, V = eigen(t, (1, 3), (2, 4))
#             D̃, Ṽ = @constinferred eig(t, (1, 3), (2, 4))
#             @test D ≈ D̃
#             @test V ≈ Ṽ
#             VdV = V' * V
#             VdV = (VdV + VdV') / 2
#             @test isposdef(VdV)
#             t2 = permute(t, (1, 3), (2, 4))
#             @test t2 * V ≈ V * D
#             @test !isposdef(t2) # unlikely for non-hermitian map
#             t2 = (t2 + t2')
#             D, V = eigen(t2)
#             VdV = V' * V
#             @test VdV ≈ one(VdV)
#             D̃, Ṽ = @constinferred eigh(t2)
#             @test D ≈ D̃
#             @test V ≈ Ṽ
#             λ = minimum(minimum(real(LinearAlgebra.diag(b))) for (c, b) in blocks(D))
#             @test isposdef(t2) == isposdef(λ)
#             @test isposdef(t2 - λ * one(t2) + 0.1 * one(t2))
#             @test !isposdef(t2 - λ * one(t2) - 0.1 * one(t2))
#         end
#     end
# end
# @timedtestset "Tensor truncation" begin
#     for T in (Float32, ComplexF64)
#         for p in (1, 2, 3, Inf)
#             # Test both a normal tensor and an adjoint one.
#             ts = (TensorMap(randn, T, V1 ⊗ V2 ⊗ V3, V4 ⊗ V5),
#                   TensorMap(randn, T, V4 ⊗ V5, V1 ⊗ V2 ⊗ V3)')
#             for t in ts
#                 U₀, S₀, V₀, = tsvd(t)
#                 t = rmul!(t, 1 / norm(S₀, p))
#                 U, S, V, ϵ = @constinferred tsvd(t; trunc=truncerr(5e-1), p=p)
#                 # @show p, ϵ
#                 # @show domain(S)
#                 # @test min(space(S,1), space(S₀,1)) != space(S₀,1)
#                 U′, S′, V′, ϵ′ = tsvd(t; trunc=truncerr(nextfloat(ϵ)), p=p)
#                 @test (U, S, V, ϵ) == (U′, S′, V′, ϵ′)
#                 U′, S′, V′, ϵ′ = tsvd(t; trunc=truncdim(ceil(Int, dim(domain(S)))), p=p)
#                 @test (U, S, V, ϵ) == (U′, S′, V′, ϵ′)
#                 U′, S′, V′, ϵ′ = tsvd(t; trunc=truncspace(space(S, 1)), p=p)
#                 @test (U, S, V, ϵ) == (U′, S′, V′, ϵ′)
#                 # results with truncationcutoff cannot be compared because they don't take degeneracy into account, and thus truncate differently
#                 U, S, V, ϵ = tsvd(t; trunc=truncbelow(1 / dim(domain(S₀))), p=p)
#                 # @show p, ϵ
#                 # @show domain(S)
#                 # @test min(space(S,1), space(S₀,1)) != space(S₀,1)
#                 U′, S′, V′, ϵ′ = tsvd(t; trunc=truncspace(space(S, 1)), p=p)
#                 @test (U, S, V, ϵ) == (U′, S′, V′, ϵ′)
#             end
#         end
#     end
# end

@testset "In-place write-back into block storage" begin
    V1 = SumSpace(ℂ^2, ℂ^2)
    V2 = SumSpace(ℂ^3, ℂ^1)
    D = DiagonalTensorMap(rand(dim(V1)), V1)
    D′ = DiagonalTensorMap(D.data, ℂ^4)
    t = rand(V1 ← V1 ⊗ V2)
    t0 = TensorMap(t)
    @test TensorMap(lmul!(D, t)) ≈ D′ * t0
    t = rand(V1 ⊗ V2 ← V1)
    t0 = TensorMap(t)
    @test TensorMap(rmul!(t, D)) ≈ t0 * D′

    t = rand(V1 ← V1 ⊗ V2)
    b = block(t, first(blocksectors(t)))
    d = BlockTensorKit.copy_dense!(BlockTensorKit.similar_dense(b), b) .* 2
    BlockTensorKit.copy_blocks!(b, d)
    @test BlockTensorKit.copy_dense!(BlockTensorKit.similar_dense(b), b) == d

    tg = adapt(JLVector{Float64}, t)
    c = first(blocksectors(t))
    BlockTensorKit.copy_blocks!(block(t, c), d .* 3)
    BlockTensorKit.copy_blocks!(block(tg, c), JLArray(d .* 3))
    @test adapt(Vector{Float64}, tg) ≈ t

    # U1Space multi-sector, ComplexF64, sparse, adjoint-leaf, mixed real/complex, empty-sector-block, and JLVector
    Vu1 = SumSpace(U1Space(-1 => 2, 0 => 3, 1 => 2), U1Space(0 => 2, 1 => 1))
    Vu2 = SumSpace(U1Space(-1 => 1, 0 => 2), U1Space(0 => 1, 1 => 2, 2 => 1))
    Vu1_flat = U1Space(-1 => 2, 0 => 5, 1 => 3)
    for T in (Float64, ComplexF64)
        Du = DiagonalTensorMap(randn(T, reduceddim(Vu1)), Vu1)
        Du_dense = DiagonalTensorMap(copy(Du.data), Vu1_flat)
        for tl in (randn(T, Vu1 ← Vu2), sprand(T, Vu1 ← Vu2, 0.5), randn(T, Vu2 ← Vu1)')
            tl0 = TensorMap(tl)
            res = lmul!(Du, tl)
            @test res === tl
            @test TensorMap(res) ≈ Du_dense * tl0
        end
        for tr in (randn(T, Vu2 ← Vu1), sprand(T, Vu2 ← Vu1, 0.5), randn(T, Vu1 ← Vu2)')
            tr0 = TensorMap(tr)
            res = rmul!(tr, Du)
            @test res === tr
            @test TensorMap(res) ≈ tr0 * Du_dense
        end
    end
    Du_r = DiagonalTensorMap(randn(Float64, reduceddim(Vu1)), Vu1)
    Du_r_dense = DiagonalTensorMap(copy(Du_r.data), Vu1_flat)
    tc = randn(ComplexF64, Vu1 ← Vu2)
    tc0 = TensorMap(tc)
    @test TensorMap(lmul!(Du_r, tc)) ≈ Du_r_dense * tc0
    tcr = randn(ComplexF64, Vu2 ← Vu1)
    tcr0 = TensorMap(tcr)
    @test TensorMap(rmul!(tcr, Du_r)) ≈ tcr0 * Du_r_dense

    # JLVector (GPUArrays) in-place diagonal scaling without scalar indexing
    prev_scalar_tls = get(task_local_storage(), :ScalarIndexing, nothing)
    prev_scalar_req = JLArrays.GPUArraysCore.requested_scalar_indexing[]
    JLArrays.allowscalar(false)
    try
        Du_j = adapt(JLVector{Float64}, Du_r)
        for tl_cpu in (randn(Float64, Vu1 ← Vu2), sprand(Float64, Vu1 ← Vu2, 0.5), randn(Float64, Vu2 ← Vu1)')
            tl_j = adapt(JLVector{Float64}, tl_cpu)
            tl_j_ref = lmul!(Du_r, adapt(Vector{Float64}, tl_j))
            @test adapt(Vector{Float64}, lmul!(Du_j, tl_j)) ≈ tl_j_ref
        end
        for tr_cpu in (randn(Float64, Vu2 ← Vu1), sprand(Float64, Vu2 ← Vu1, 0.5), randn(Float64, Vu1 ← Vu2)')
            tr_j = adapt(JLVector{Float64}, tr_cpu)
            tr_j_ref = rmul!(adapt(Vector{Float64}, tr_j), Du_r)
            @test adapt(Vector{Float64}, rmul!(tr_j, Du_j)) ≈ tr_j_ref
        end
    finally
        if prev_scalar_tls === nothing
            delete!(task_local_storage(), :ScalarIndexing)
        else
            task_local_storage(:ScalarIndexing, prev_scalar_tls)
        end
        JLArrays.GPUArraysCore.requested_scalar_indexing[] = prev_scalar_req
    end
end

struct _TestNonReleasableTM{T, S <: IndexSpace, I <: Sector, M <: AbstractMatrix{T}} <: AbstractTensorMap{T, S, 1, 1}
    V::TensorMapSpace{S, 1, 1}
    blks::TensorKit.SectorDict{I, M}
end
TensorKit.space(t::_TestNonReleasableTM) = t.V
TensorKit.block(t::_TestNonReleasableTM, c::Sector) = t.blks[c]
TensorKit.blocksectors(t::_TestNonReleasableTM) = keys(t.blks)
TensorKit.storagetype(::Type{_TestNonReleasableTM{T, S, I, M}}) where {T, S, I, M} = Vector{T}

struct _TestTrackedMat{T} <: AbstractMatrix{T}
    data::Matrix{T}
    freed::Base.RefValue{Int}
    label::Symbol
end
Base.size(A::_TestTrackedMat) = size(A.data)
Base.getindex(A::_TestTrackedMat, i::Int) = A.data[i]
Base.getindex(A::_TestTrackedMat, I::Vararg{Int, 2}) = A.data[I...]
Base.setindex!(A::_TestTrackedMat, v, i::Int) = (A.data[i] = v)
Base.setindex!(A::_TestTrackedMat, v, I::Vararg{Int, 2}) = (A.data[I...] = v)

struct _TestTrackedVec{T} <: AbstractVector{T}
    data::Vector{T}
    freed::Base.RefValue{Int}
end
Base.size(v::_TestTrackedVec) = size(v.data)
Base.getindex(v::_TestTrackedVec, i::Int) = v.data[i]
Base.setindex!(v::_TestTrackedVec, x, i::Int) = (v.data[i] = x)

struct _TestReleasableTM{T, S <: IndexSpace, I <: Sector} <: AbstractTensorMap{T, S, 1, 1}
    V::TensorMapSpace{S, 1, 1}
    blks::TensorKit.SectorDict{I, Matrix{T}}
    freed::Base.RefValue{Int}
end
TensorKit.space(t::_TestReleasableTM) = t.V
TensorKit.block(t::_TestReleasableTM, c::Sector) = _TestTrackedMat(copy(t.blks[c]), t.freed, :rel)
TensorKit.blocksectors(t::_TestReleasableTM) = keys(t.blks)
TensorKit.storagetype(::Type{_TestReleasableTM{T, S, I}}) where {T, S, I} = _TestTrackedVec{T}

const _HAS_TK_BLOCKVIEW = isdefined(TensorKit, :_blockview_releasable) &&
    isdefined(TensorKit, :_release_blockview!) &&
    isdefined(TensorKit, :_blockview) &&
    isdefined(TensorKit, :_foreachblock)

@static if _HAS_TK_BLOCKVIEW
    TensorKit._blockview_releasable(::_TestReleasableTM) = true
    TensorKit._blockview(t::_TestReleasableTM, c::Sector) = block(t, c)
    function TensorKit._release_blockview!(A::_TestTrackedMat)
        A.freed[] += 1
        return nothing
    end
end
@static if isdefined(TensorKit, :_has_releasable_storage)
    TensorKit._has_releasable_storage(::_TestTrackedVec) = true
end

# Tracked storage for verifying truncate_domain!/truncate_codomain! release temps & subviews
struct _TestTruncVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_TestTruncVec) = size(v.data)
Base.getindex(v::_TestTruncVec, i::Int) = v.data[i]
Base.setindex!(v::_TestTruncVec, x, i::Int) = (v.data[i] = x)
Base.similar(::_TestTruncVec{T}, ::Type{S}, dims::Dims{1}) where {T, S} = _TestTruncVec(Vector{S}(undef, dims))

struct _TestTruncMat{T} <: AbstractMatrix{T}
    data::Matrix{T}
    tag::Symbol
end
Base.size(A::_TestTruncMat) = size(A.data)
Base.getindex(A::_TestTruncMat, i::Int) = A.data[i]
Base.getindex(A::_TestTruncMat, I::Vararg{Int, 2}) = A.data[I...]
Base.setindex!(A::_TestTruncMat, v, i::Int) = (A.data[i] = v)
Base.setindex!(A::_TestTruncMat, v, I::Vararg{Int, 2}) = (A.data[I...] = v)
function Base.view(A::_TestTruncMat{T}, r, c) where {T}
    # Return a SubArray whose parent is a freshly derived _TestTruncMat (simulating GPU derived view)
    derived = _TestTruncMat(A.data, :derived_parent)
    return invoke(Base.view, Tuple{AbstractMatrix{T}, Any, Any}, derived, r, c)
end
function Base.view(A::_TestTruncMat{T}, r::AbstractUnitRange, c::AbstractUnitRange) where {T}
    derived = _TestTruncMat(A.data, :derived_parent)
    return SubArray(derived, (r, c))
end
Base.BroadcastStyle(::Type{<:_TestTruncMat}) = Broadcast.ArrayStyle{_TestTruncMat}()
function Base.similar(bc::Broadcast.Broadcasted{Broadcast.ArrayStyle{_TestTruncMat}}, ::Type{ElType}) where {ElType}
    return _TestTruncMat(Array{ElType}(undef, axes(bc)), :bcast)
end

const _TRUNC_FREED = Ref(0)
const _TRUNC_DERIVED_FREED = Ref(0)
struct _TestTruncTM{T, S <: IndexSpace, I <: Sector} <: AbstractTensorMap{T, S, 1, 1}
    V::TensorMapSpace{S, 1, 1}
    blks::TensorKit.SectorDict{I, Matrix{T}}
end
TensorKit.space(t::_TestTruncTM) = t.V
TensorKit.block(t::_TestTruncTM, c::Sector) = _TestTruncMat(t.blks[c], :blk)
TensorKit.blocksectors(t::_TestTruncTM) = keys(t.blks)
TensorKit.blocktype(::Type{_TestTruncTM{T, S, I}}) where {T, S, I} = _TestTruncMat{T}
TensorKit.storagetype(::Type{_TestTruncTM{T, S, I}}) where {T, S, I} = _TestTruncVec{T}
BlockTensorKit.similar_dense(::Type{_TestTruncMat{T}}, sz::Dims{2}) where {T} =
    _TestTruncMat(Matrix{T}(undef, sz), :dense_tmp)
@static if _HAS_TK_BLOCKVIEW
    function TensorKit._release_blockview!(A::_TestTruncMat)
        if A.tag === :dense_tmp
            _TRUNC_FREED[] += 1
        elseif A.tag === :derived_parent
            _TRUNC_DERIVED_FREED[] += 1
        end
        return nothing
    end
end

@testset "Internal blockview protocol" begin
    Vu = SumSpace(U1Space(0 => 3, 1 => 2), U1Space(0 => 2, 1 => 1))
    td = randn(ComplexF64, Vu ← Vu)
    ts = spzeros(ComplexF64, Vu ← Vu)
    ts[1, 1] = randn(ComplexF64, eachspace(ts)[1, 1])

    for t in (td, ts, adapt(JLVector{ComplexF64}, td), adapt(JLVector{ComplexF64}, ts))
        seen = Sector[]
        BlockTensorKit._tk_foreachblock(t) do c, (b,)
            push!(seen, c)
            @test Array.(b.blocks) == Array.(block(t, c).blocks)
            return nothing
        end
        @test Set(seen) == Set(blocksectors(t))
    end

    if _HAS_TK_BLOCKVIEW
        @test !TensorKit._blockview_releasable(td)
        @test !TensorKit._blockview_releasable(td')
        @test !TensorKit._blockview_releasable(ts)
        @test !TensorKit._blockview_releasable(ts')
        for t in (adapt(JLVector{ComplexF64}, td), adapt(JLVector{ComplexF64}, ts))
            @test TensorKit._blockview_releasable(t)
        end
    else
        @test !BlockTensorKit._tk_blockview_releasable(td)
        @test !BlockTensorKit._tk_blockview_releasable(ts)
    end

    # Non-releasable custom inner AbstractTensorMap stays non-releasable
    Vc = U1Space(0 => 2, 1 => 2)
    b0 = randn(ComplexF64, 2, 2)
    b1 = randn(ComplexF64, 2, 2)
    w = _TestNonReleasableTM(Vc ← Vc, TensorKit.SectorDict(U1Irrep(0) => b0, U1Irrep(1) => b1))
    Vs = SumSpace(Vc)
    bt_nr = BlockTensorMap(fill(w, 1, 1), Vs ← Vs)
    @test !BlockTensorKit._tk_blockview_releasable(bt_nr)
    BlockTensorKit._tk_foreachblock(bt_nr) do c, (blk,)
        @test blk.blocks[1, 1] === (c == U1Irrep(0) ? b0 : b1)
        return nothing
    end

    # A14: heterogeneous BlockTensorMap{AbstractTensorMap} decides per leaf
    if _HAS_TK_BLOCKVIEW
        rel_freed = Ref(0)
        nr_freed = Ref(0)
        t_rel = _TestReleasableTM(Vc ← Vc, TensorKit.SectorDict(U1Irrep(0) => copy(b0), U1Irrep(1) => copy(b1)), rel_freed)
        nr_mat0 = _TestTrackedMat(copy(b0), nr_freed, :nr)
        nr_mat1 = _TestTrackedMat(copy(b1), nr_freed, :nr)
        t_nr_tracked = _TestNonReleasableTM(Vc ← Vc, TensorKit.SectorDict(U1Irrep(0) => nr_mat0, U1Irrep(1) => nr_mat1))
        V2h = SumSpace(Vc, Vc)
        entries_mixed = Matrix{AbstractTensorMap{ComplexF64, U1Space, 1, 1}}(undef, 1, 2)
        entries_mixed[1, 1] = t_rel
        entries_mixed[1, 2] = t_nr_tracked
        bt_mixed = BlockTensorMap(entries_mixed, Vs ← V2h)
        @test TensorKit._blockview_releasable(bt_mixed)
        TensorKit._foreachblock(bt_mixed) do c, (blk,)
            @test size(blk) == (2, 4)
            return nothing
        end
        @test rel_freed[] == 2
        @test nr_freed[] == 0

        # Heterogeneous with CPU TensorMap (non-releasable storage) + non-releasable leaf
        tm_cpu = randn(ComplexF64, Vc ← Vc)
        entries_cpu = Matrix{AbstractTensorMap{ComplexF64, U1Space, 1, 1}}(undef, 1, 2)
        entries_cpu[1, 1] = tm_cpu
        entries_cpu[1, 2] = w
        bt_cpu_mixed = BlockTensorMap(entries_cpu, Vs ← V2h)
        @test !TensorKit._blockview_releasable(bt_cpu_mixed)

        # A13: truncate_domain! / truncate_codomain! copy block-by-block without allocating
        # a full `src_dense` buffer, while releasing `dst_dense` and every derived subview parent
        Vsrc = U1Space(0 => 4, 1 => 3)
        Vdst = U1Space(0 => 2, 1 => 2)
        tsrc_dom = BlockTensorMap(
            fill(_TestTruncTM(Vdst ← Vsrc, TensorKit.SectorDict(U1Irrep(0) => randn(ComplexF64, 2, 4), U1Irrep(1) => randn(ComplexF64, 2, 3))), 1, 1),
            SumSpace(Vdst) ← SumSpace(Vsrc),
        )
        tdst_dom = BlockTensorMap(
            fill(_TestTruncTM(Vdst ← Vdst, TensorKit.SectorDict(U1Irrep(0) => zeros(ComplexF64, 2, 2), U1Irrep(1) => zeros(ComplexF64, 2, 2))), 1, 1),
            SumSpace(Vdst) ← SumSpace(Vdst),
        )
        inds = TensorKit.SectorDict(U1Irrep(0) => 1:2, U1Irrep(1) => 2:3)
        _TRUNC_FREED[] = 0
        _TRUNC_DERIVED_FREED[] = 0
        TensorKit.Factorizations.truncate_domain!(tdst_dom, tsrc_dom, inds)
        @test _TRUNC_FREED[] == 2 # 2 sectors * dst_dense only (no src_dense alloc)
        @test _TRUNC_DERIVED_FREED[] == 2 * (1 + 1 + 1) # src subview + dst_dense subview + copy_blocks!

        tsrc_cod = BlockTensorMap(
            fill(_TestTruncTM(Vsrc ← Vdst, TensorKit.SectorDict(U1Irrep(0) => randn(ComplexF64, 4, 2), U1Irrep(1) => randn(ComplexF64, 3, 2))), 1, 1),
            SumSpace(Vsrc) ← SumSpace(Vdst),
        )
        tdst_cod = BlockTensorMap(
            fill(_TestTruncTM(Vdst ← Vdst, TensorKit.SectorDict(U1Irrep(0) => zeros(ComplexF64, 2, 2), U1Irrep(1) => zeros(ComplexF64, 2, 2))), 1, 1),
            SumSpace(Vdst) ← SumSpace(Vdst),
        )
        _TRUNC_FREED[] = 0
        _TRUNC_DERIVED_FREED[] = 0
        TensorKit.Factorizations.truncate_codomain!(tdst_cod, tsrc_cod, inds)
        @test _TRUNC_FREED[] == 2 # 2 sectors * dst_dense only (no src_dense alloc)
        @test _TRUNC_DERIVED_FREED[] == 2 * (1 + 1 + 1)

        # SubArray subblock over a live tracked parent must NOT release that parent
        sub_parent_freed = Ref(0)
        sub_parent = _TestTrackedMat(randn(ComplexF64, 4, 4), sub_parent_freed, :live_parent)
        a_sub = view(sub_parent, 1:2, 1:2)
        dst_buf = _TestTruncMat(zeros(ComplexF64, 2, 2), :dense_tmp)
        dst_sub_parent_freed = Ref(0)
        dst_sub_parent = _TestTrackedMat(zeros(ComplexF64, 2, 2), dst_sub_parent_freed, :live_dst)
        dst_sub = view(dst_sub_parent, 1:2, 1:2)
        BlockTensorKit._copy_trunc_subblock!(dst_buf, 1:2, 1:2, a_sub, 1:2, 1:2)
        @test sub_parent_freed[] == 0
        @test dst_buf.data ≈ sub_parent.data[1:2, 1:2]
        BlockTensorKit._copy_trunc_subblock!(dst_sub, 1:2, 1:2, a_sub, 1:2, 1:2)
        @test sub_parent_freed[] == 0
        @test dst_sub_parent_freed[] == 0
        @test dst_sub_parent.data ≈ sub_parent.data[1:2, 1:2]

        # JLArrays allowscalar(false) for truncate_domain! / truncate_codomain! across index types
        prev_scalar_tls_t = get(task_local_storage(), :ScalarIndexing, nothing)
        prev_scalar_req_t = JLArrays.GPUArraysCore.requested_scalar_indexing[]
        JLArrays.allowscalar(false)
        try
            Vtu = SumSpace(U1Space(0 => 3, 1 => 2), U1Space(0 => 2, 1 => 1))
            for mk in (
                    n -> 1:2,
                    n -> [n, 1],
                    n -> BitVector([i <= 2 for i in 1:n]),
                    n -> Bool[i <= 2 for i in 1:n],
                    n -> 1:2:n,
                    n -> Colon(),
                )
                for s_cpu in (randn(ComplexF64, Vtu ← Vtu), randn(ComplexF64, Vtu ← Vtu)')
                    s_j = adapt(JLVector{ComplexF64}, s_cpu)
                    tinds = TensorKit.SectorDict(
                        c => mk(blockdim(fuse(domain(s_cpu)), c)) for c in blocksectors(s_cpu)
                    )
                    Vtr = U1Space(
                        c => (
                            tinds[c] isa Colon ? blockdim(fuse(domain(s_cpu)), c) :
                                (tinds[c] isa AbstractVector{Bool} ? count(tinds[c]) : length(tinds[c]))
                        ) for c in blocksectors(s_cpu)
                    )
                    dst_dom_j = adapt(JLVector{ComplexF64}, zeros(ComplexF64, codomain(s_cpu) ← SumSpace(Vtr)))
                    dst_dom_cpu = zeros(ComplexF64, codomain(s_cpu) ← SumSpace(Vtr))
                    TensorKit.Factorizations.truncate_domain!(dst_dom_j, s_j, tinds)
                    TensorKit.Factorizations.truncate_domain!(dst_dom_cpu, s_cpu, tinds)
                    @test TensorMap(adapt(Vector{ComplexF64}, dst_dom_j)) ≈ TensorMap(dst_dom_cpu)

                    dst_cod_j = adapt(JLVector{ComplexF64}, zeros(ComplexF64, SumSpace(Vtr) ← domain(s_cpu)))
                    dst_cod_cpu = zeros(ComplexF64, SumSpace(Vtr) ← domain(s_cpu))
                    TensorKit.Factorizations.truncate_codomain!(dst_cod_j, s_j, tinds)
                    TensorKit.Factorizations.truncate_codomain!(dst_cod_cpu, s_cpu, tinds)
                    @test TensorMap(adapt(Vector{ComplexF64}, dst_cod_j)) ≈ TensorMap(dst_cod_cpu)
                end
            end
        finally
            if prev_scalar_tls_t === nothing
                delete!(task_local_storage(), :ScalarIndexing)
            else
                task_local_storage(:ScalarIndexing, prev_scalar_tls_t)
            end
            JLArrays.GPUArraysCore.requested_scalar_indexing[] = prev_scalar_req_t
        end
    end

    # Mismatched sector supports in truncate_domain! / truncate_codomain!
    Vcod = SumSpace(U1Space(0 => 3, 1 => 2), U1Space(0 => 2, 1 => 1))
    Vdom = SumSpace(U1Space(0 => 2), U1Space(0 => 1))
    A = randn(ComplexF64, Vcod ← Vdom)
    N = left_null(A; alg = :svd, trunc = notrunc())
    @test isisometric(N)
    @test norm(N' * A) ≈ 0 atol = 100 * eps(norm(A))

    B = randn(ComplexF64, Vdom ← Vcod)
    Nᴴ = right_null(B; alg = :svd, trunc = notrunc())
    @test isisometric(Nᴴ; side = :right)
    @test norm(B * Nᴴ') ≈ 0 atol = 100 * eps(norm(B))

    # isposdef! blockview loop (both true and early-return false paths; BlockArrays._block_chol! supports Real)
    td_real = randn(Float64, Vu ← Vu)
    Hpd = td_real' * td_real + one(td_real)
    @test isposdef!(copy(Hpd))
    @test !isposdef!(copy(-one(td_real)))
end

@testset "Factorizations with U1Space symmetry" begin
    Vu1 = SumSpace(U1Space(-1 => 2, 0 => 3, 1 => 2), U1Space(0 => 2, 1 => 1))
    Vu2 = SumSpace(U1Space(-1 => 1, 0 => 2, 1 => 2), U1Space(0 => 1, 1 => 2))
    for T in (Float64, ComplexF64)
        for t in (randn(T, Vu1 ← Vu2), randn(T, Vu1 ← Vu1), sprand(T, Vu1 ← Vu2, 0.7))
            Q, R = qr_compact(t)
            @test Q * R ≈ t
            @test isisometric(Q)

            Q, R = qr_full(t)
            @test Q * R ≈ t
            @test isunitary(Q)

            L, Q = lq_compact(t)
            @test L * Q ≈ t
            @test isisometric(Q; side = :right)

            U, S, Vᴴ = svd_compact(t)
            @test U * S * Vᴴ ≈ t
            @test isisometric(U)
            @test isisometric(Vᴴ; side = :right)

            Ut, St, Vᴴt, ϵ = svd_trunc(t; trunc = truncrank(3))
            @test norm(Ut * St * Vᴴt - t) ≈ ϵ atol = 100 * eps(norm(t))
            @test isisometric(Ut)
            @test isisometric(Vᴴt; side = :right)

            Nl = left_null(t)
            @test isisometric(Nl)
            @test norm(Nl' * t) ≈ 0 atol = 100 * eps(norm(t))

            Nr = right_null(t)
            @test isisometric(Nr; side = :right)
            @test norm(t * Nr') ≈ 0 atol = 100 * eps(norm(t))
        end

        A = randn(T, Vu1 ← Vu1)
        H = A' * A
        D, V = eigh_full(H)
        @test H * V ≈ V * D
        @test isunitary(V)

        Dc, Vc = eig_full(A)
        @test A * Vc ≈ Vc * Dc

        # *_vals! write directly into preallocated SectorVector
        for t in (randn(T, Vu1 ← Vu2), sprand(T, Vu1 ← Vu2, 0.7))
            sv = svd_vals(t)
            sv_ref = svd_vals(TensorMap(t))
            @test all(c -> sv[c] ≈ sv_ref[c], blocksectors(t))
        end
        ev = eigh_vals(H)
        ev_ref = eigh_vals(TensorMap(H))
        @test all(c -> sort(ev[c]) ≈ sort(ev_ref[c]), blocksectors(H))
        gv = eig_vals(A)
        gv_ref = eig_vals(TensorMap(A))
        @test all(
            c -> sort(gv[c]; by = x -> (real(x), imag(x))) ≈
                sort(gv_ref[c]; by = x -> (real(x), imag(x))),
            blocksectors(A),
        )
    end
end

@static if _HAS_TK_BLOCKVIEW
    const _MAK = BlockTensorKit.MAK
    struct _TestFactAlg <: _MAK.AbstractAlgorithm end
    struct _TestFactAllocAlg <: _MAK.AbstractAlgorithm end
    struct _TestFactViewAlg <: _MAK.AbstractAlgorithm end
    struct _TestFactThrowAlg <: _MAK.AbstractAlgorithm end

    function _MAK.qr_compact!(A::_TestTruncMat{T}, ::_TestFactAlg) where {T}
        out2 = _TestTruncMat(copy(A.data), :dense_tmp)
        return (A, out2) # first output aliases `dense`
    end
    function _MAK.qr_compact!(A::_TestTruncMat, ::_TestFactThrowAlg)
        throw(ErrorException("fact boom"))
    end
    function _MAK.project_hermitian!(A::_TestTruncMat, ::_TestFactAlg)
        return A # returns `dense` directly
    end
    function _MAK.project_isometric!(A::_TestTruncMat, ::_TestFactAlg)
        return _TestTruncMat(copy(A.data), :dense_tmp) # returns distinct buffer
    end
    function _MAK.svd_vals!(A::_TestTruncMat, out::AbstractVector, ::_TestFactAlg)
        copyto!(out, view(A.data, 1:length(out)))
        return out # in-place into preallocated SectorVector block
    end
    function _MAK.svd_vals!(A::_TestTruncMat, out::AbstractVector, ::_TestFactViewAlg)
        copyto!(out, view(A.data, 1:length(out)))
        return view(out, :) # wrapped alias of Nblock (Nblock′ !== Nblock)
    end
    const _VALS_ALLOC_FREED = Ref(0)
    function _MAK.svd_vals!(A::_TestTruncMat{T}, out::AbstractVector, ::_TestFactAllocAlg) where {T}
        return _TestTrackedVec(copy(A.data[1:length(out)]), _VALS_ALLOC_FREED) # distinct output
    end
    function TensorKit._release_blockview!(v::_TestTrackedVec)
        v.freed[] += 1
        return nothing
    end
    function _MAK.is_left_isometric(A::_TestTruncMat; kwargs...)
        return true
    end
    function _MAK.is_right_isometric(A::_TestTruncMat; kwargs...)
        return true
    end

    # Tracked DenseVectors for verifying DiagonalTensorMap lmul!/rmul! view release
    struct _TestTrackedDenseVec{T} <: DenseVector{T}
        data::Vector{T}
        freed::Base.RefValue{Int}
    end
    Base.size(v::_TestTrackedDenseVec) = size(v.data)
    Base.getindex(v::_TestTrackedDenseVec, i::Int) = v.data[i]
    Base.setindex!(v::_TestTrackedDenseVec, x, i::Int) = (v.data[i] = x)
    function TensorKit._release_blockview!(v::_TestTrackedDenseVec)
        v.freed[] += 1
        return nothing
    end
    @static if isdefined(TensorKit, :_has_releasable_storage)
        TensorKit._has_releasable_storage(::_TestTrackedDenseVec) = true
    end

    struct _TestDerivedVec{T} <: DenseVector{T}
        data::Vector{T}
        freed::Base.RefValue{Int}
        derived_freed::Base.RefValue{Int}
        live::IdSet{Any}
        double_frees::Base.RefValue{Int}
        is_derived::Bool
    end
    Base.size(v::_TestDerivedVec) = size(v.data)
    Base.getindex(v::_TestDerivedVec, i::Int) = v.data[i]
    Base.setindex!(v::_TestDerivedVec, x, i::Int) = (v.data[i] = x)
    function Base.view(v::_TestDerivedVec{T}, r::UnitRange{Int}) where {T}
        dv = _TestDerivedVec{T}(
            collect(view(v.data, r)), v.derived_freed, v.derived_freed, v.live, v.double_frees, true
        )
        push!(v.live, dv)
        return dv
    end
    function TensorKit._release_blockview!(v::_TestDerivedVec)
        v.freed[] += 1
        if v.is_derived
            if v in v.live
                delete!(v.live, v)
            else
                v.double_frees[] += 1
            end
        end
        return nothing
    end
    @static if isdefined(TensorKit, :_has_releasable_storage)
        TensorKit._has_releasable_storage(::_TestDerivedVec) = true
    end

    @testset "Factorization temp release and double-free guard" begin
        f_d = Ref(0)
        f_1 = Ref(0)
        f_2 = Ref(0)
        f_vd = Ref(0)
        f_v = Ref(0)
        md = _TestTrackedMat(zeros(2, 2), f_d, :d)
        m1 = _TestTrackedMat(zeros(2, 2), f_1, :m1)
        m2 = _TestTrackedMat(zeros(2, 2), f_2, :m2)
        vd = _TestTrackedVec(zeros(2), f_vd)
        vv = _TestTrackedVec(zeros(2), f_v)
        BlockTensorKit._release_factor_tuple!((m1, m2), (md,))
        @test (f_d[], f_1[], f_2[]) == (0, 1, 1)
        BlockTensorKit._release_factor_tuple!(
            (md, m1', transpose(md), SubArray(m2, (:, :)), SubArray(m1', (:, :)), m1, Diagonal(vd), Diagonal(view(vv, 1:2))),
            (md,),
        )
        @test (f_d[], f_1[], f_2[], f_vd[], f_v[]) == (0, 2, 2, 1, 1)
        BlockTensorKit._release_factor_tuple!((m1, m1, vd, Diagonal(vd)), (md,))
        @test (f_1[], f_vd[]) == (3, 2)

        Vc = U1Space(0 => 2, 1 => 2)
        Vs = SumSpace(Vc)
        tm = _TestTruncTM(
            Vc ← Vc,
            TensorKit.SectorDict(U1Irrep(0) => randn(2, 2), U1Irrep(1) => randn(2, 2)),
        )
        bt = BlockTensorMap(fill(tm, 1, 1), Vs ← Vs)

        # is_left_isometric / is_right_isometric release dense temp
        blk = block(bt, U1Irrep(0))
        _TRUNC_FREED[] = 0
        @test _MAK.is_left_isometric(blk)
        @test _TRUNC_FREED[] == 1
        _TRUNC_FREED[] = 0
        @test _MAK.is_right_isometric(blk)
        @test _TRUNC_FREED[] == 1

        # Tuple factorization with one output aliasing `dense` and one distinct
        Q = BlockTensorMap(
            fill(_TestTruncTM(Vc ← Vc, TensorKit.SectorDict(U1Irrep(0) => zeros(2, 2), U1Irrep(1) => zeros(2, 2))), 1, 1),
            Vs ← Vs,
        )
        R = BlockTensorMap(
            fill(_TestTruncTM(Vc ← Vc, TensorKit.SectorDict(U1Irrep(0) => zeros(2, 2), U1Irrep(1) => zeros(2, 2))), 1, 1),
            Vs ← Vs,
        )
        _TRUNC_FREED[] = 0
        _MAK.qr_compact!(bt, (Q, R), _TestFactAlg())
        @test _TRUNC_FREED[] == 4 # 2 sectors * (dense + out2), no double-free of dense

        # Exception inside factorization releases `dense` once
        _TRUNC_FREED[] = 0
        @test_throws ErrorException("fact boom") _MAK.qr_compact!(bt, (Q, R), _TestFactThrowAlg())
        @test _TRUNC_FREED[] == 1

        # Single output returning `dense` directly vs distinct buffer
        _TRUNC_FREED[] = 0
        _MAK.project_hermitian!(bt, Q, _TestFactAlg())
        @test _TRUNC_FREED[] == 2 # 2 sectors * dense only
        _TRUNC_FREED[] = 0
        _MAK.project_isometric!(bt, Q, _TestFactAlg())
        @test _TRUNC_FREED[] == 4 # 2 sectors * (dense + distinct out)

        # *_vals! direct in-place write vs wrapped alias vs distinct fallback
        S_freed = Ref(0)
        sv_in = TensorKit.SectorVector{Float64, U1Irrep, _TestTrackedVec{Float64}}(
            _TestTrackedVec(zeros(4), S_freed),
            TensorKit.diagonalblockstructure(Vc ← Vc),
        )
        _TRUNC_FREED[] = 0
        _VALS_ALLOC_FREED[] = 0
        _MAK.svd_vals!(bt, sv_in, _TestFactAlg())
        @test _TRUNC_FREED[] == 2 # dense released per sector
        @test _VALS_ALLOC_FREED[] == 0 # no extra output allocated/released
        @test S_freed[] == 0 # caller's SectorVector storage untouched
        @test all(c -> sv_in[c] == bt[1, 1].blks[c][1:2], blocksectors(bt))

        _TRUNC_FREED[] = 0
        _MAK.svd_vals!(bt, sv_in, _TestFactViewAlg())
        @test _TRUNC_FREED[] == 2
        @test S_freed[] == 0 # wrapped SubArray(Nblock, :) unwrapped to Nblock -> not freed

        _TRUNC_FREED[] = 0
        _VALS_ALLOC_FREED[] = 0
        _MAK.svd_vals!(bt, sv_in, _TestFactAllocAlg())
        @test _TRUNC_FREED[] == 2
        @test _VALS_ALLOC_FREED[] == 2 # distinct output released per sector
        @test S_freed[] == 0

        # lmul!/rmul! do not free base SubArray parent and do free derived diagonal slices once
        V2d = SumSpace(U1Space(0 => 2, 1 => 1), U1Space(0 => 1, 1 => 2))
        base_freed = Ref(0)
        raw_d = randn(Float64, reduceddim(V2d))
        D_sub = DiagonalTensorMap(_TestTrackedDenseVec(copy(raw_d), base_freed), V2d)
        tl = randn(Float64, V2d ← V2d)
        lmul!(D_sub, tl)
        rmul!(tl, D_sub)
        @test base_freed[] == 0

        der_base_freed = Ref(0)
        der_freed = Ref(0)
        der_live = IdSet{Any}()
        der_double_frees = Ref(0)
        D_der = DiagonalTensorMap(
            _TestDerivedVec(copy(raw_d), der_base_freed, der_freed, der_live, der_double_frees, false), V2d
        )
        tl2 = randn(Float64, V2d ← V2d)
        lmul!(D_der, tl2)
        @test der_base_freed[] == 0
        @test isempty(der_live) && der_double_frees[] == 0
        @test der_freed[] == 6 # 2 sectors * (1 sector view + 2 block rows)
        der_freed[] = 0
        rmul!(tl2, D_der)
        @test der_base_freed[] == 0
        @test isempty(der_live) && der_double_frees[] == 0
        @test der_freed[] == 6
    end
end
