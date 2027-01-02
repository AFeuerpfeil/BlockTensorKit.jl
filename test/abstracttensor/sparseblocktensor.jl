using Test, TestExtras
using TensorKit
using BlockTensorKit
using Random
using Combinatorics
using Adapt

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
scalartypes = (Float64, ComplexF64)
V = first(spacelist)
# @testset "Tensors with symmetry: $(TensorKit.type_repr(sectortype(first(V))))" verbose = true failfast=true for V in
#   spacelist
I = sectortype(first(V))
V1, V2, V3, V4, V5 = V

@testset "Basic tensor properties" begin
    W = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
    for T in scalartypes
        t = @inferred sparse(zeros(T, W))
        @test t isa SparseBlockTensorMap
        @test @inferred(hash(t)) == hash(deepcopy(t))
        @test scalartype(t) == T
        @test iszero(norm(t))
        @test W == @inferred codomain(t)
        @test one(W) == @inferred domain(t)
        @test (W ← one(W)) == @inferred space(t)
    end
end

@testset "Constructors" begin
    W1 = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5
    W2 = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
    W3 = (codomain(W1), domain(W1))
    W4 = V1

    @testset "sprand($T)" for T in scalartypes
        t1 = @inferred sprand(T, W1, 0.5)
        @test space(t1) == W1
        t2 = @inferred sprand(T, W2, 0.5)
        @test codomain(t2) == W2 && domain(t2) == one(W2)
        t3 = @inferred sprand(T, W3..., 0.5)
        @test codomain(t3) == W3[1] && domain(t3) == W3[2]
        t4 = @inferred sprand(T, W4, 0.5)
        @test codomain(t4) == ProductSpace(W4) && domain(t4) == one(W4)
        @test norm(t1) ≠ 0
        @test norm(t2) ≠ 0
        @test norm(t3) ≠ 0

        s1 = sprand(MersenneTwister(1234), T, W1, 0.5)
        s2 = sprand(MersenneTwister(1234), T, W1, 0.5)
        @test s1 == s2
        @test Set(nonzero_keys(s1)) == Set(nonzero_keys(s2))
    end

    @testset "spzeros($T)" for T in scalartypes
        t1 = @inferred spzeros(T, W1)
        @test space(t1) == W1
        t2 = @inferred spzeros(T, W2)
        @test codomain(t2) == W2 && domain(t2) == one(W2)
        t3 = @inferred spzeros(T, W3...)
        @test codomain(t3) == W3[1] && domain(t3) == W3[2]
        t4 = @inferred spzeros(T, W4)
        @test codomain(t4) == ProductSpace(W4) && domain(t4) == one(W4)
        @test norm(t1) == norm(t2) == norm(t3) == norm(t4) == 0
    end
end

@testset "TensorMap conversion" begin
    W = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5
    for T in scalartypes
        t1 = sprand(T, W, 0.5)
        t2 = sprand(T, W, 0.5)
        t1′ = @inferred convert(TensorMap, t1)
        t2′ = @inferred convert(TensorMap, t2)
        @test norm(t1) ≈ norm(t1′)
        @test norm(t2) ≈ norm(t2′)
        @test inner(t1, t2) ≈ inner(t1′, t2′)
        t1″ = @inferred SparseBlockTensorMap(t1′, W)
        t2″ = @inferred SparseBlockTensorMap(t2′, W)
        @test t1 ≈ t1″
        @test t2 ≈ t2″
    end
end

@testset "TensorMap conversion: sectors and empty blocks" begin
    Vs = (
        Vect[U1Irrep](0 => 2, 1 => 1) ⊞ Vect[U1Irrep](-1 => 1, 2 => 1) ⊞ Vect[U1Irrep](1 => 2),
        Vect[SU2Irrep](0 => 1, 1 // 2 => 2) ⊞ Vect[SU2Irrep](1 => 1) ⊞ Vect[SU2Irrep](1 // 2 => 1, 3 // 2 => 1),
        ℂ^0 ⊞ ℂ^2 ⊞ ℂ^3,
    )
    for V in Vs, W in (V ⊗ V' ← V ⊗ V, V ⊗ V ⊗ V' ← one(V)), T in scalartypes
        t = sprand(T, W, 0.5)
        t′ = @constinferred TensorMap(t)
        @test norm(t) ≈ norm(t′)
        t″ = SparseBlockTensorMap(t′, W)
        @test t″ ≈ t
        @test all(I -> dim(eachspace(t)[I]) > 0, nonzero_keys(t″))
        @test TensorMap(BlockTensorMap(t)) ≈ t′
    end
end

@testset "Adapt" begin
    W = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5
    t1 = sprand(Float32, W, 0.5)
    for T in (Float64, ComplexF64)
        t2 = @testinferred adapt(Vector{T}, t1)
        @test t2 isa SparseBlockTensorMap
        @test scalartype(t2) == T
        @test storagetype(t2) == Vector{T}
        @test space(t1) == space(t2)
        @test norm(t1) ≈ norm(t2)
    end
end


@testset "Basic linear algebra" begin
    W = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5
    for T in (Float32, ComplexF64)
        t = rand(T, W)
        @test scalartype(t) == T
        @test space(t) == W
        @test space(t') == W'
        @test dim(t) == dim(space(t))
        @test codomain(t) == codomain(W)
        @test domain(t) == domain(W)
        @test isa(@constinferred(norm(t)), real(T))
        @test norm(t)^2 ≈ dot(t, t)
        α = rand(T)
        @test norm(α * t) ≈ abs(α) * norm(t)
        @test norm(t + t, 2) ≈ 2 * norm(t, 2)
        @test norm(t + t, 1) ≈ 2 * norm(t, 1)
        @test norm(t + t, Inf) ≈ 2 * norm(t, Inf)
        p = 3 * rand(Float64)
        @test norm(t + t, p) ≈ 2 * norm(t, p)
        @test norm(t) ≈ norm(t')

        t2 = rand(T, W)
        β = rand(T)
        @test @constinferred(dot(β * t2, α * t)) ≈ conj(β) * α * conj(dot(t, t2))
        @test dot(t2, t) ≈ conj(dot(t, t2))
        @test dot(t2, t) ≈ conj(dot(t2', t'))
        @test dot(t2, t) ≈ dot(t', t2')

        i1 = @constinferred(isomorphism(storagetype(t), V1 ⊗ V2, V2 ⊗ V1))
        i2 = @constinferred(isomorphism(storagetype(t), V2 ⊗ V1, V1 ⊗ V2))
        @test i1 * i2 == @constinferred(id(storagetype(t), V1 ⊗ V2))
        @test i2 * i1 == @constinferred(id(storagetype(t), V2 ⊗ V1))

        w = @constinferred(isometry(storagetype(t), V1 ⊗ (unitspace(V1) ⊞ unitspace(V1)), V1))
        @test dim(w) == 2 * dim(V1 ← V1)
        @test w' * w == id(storagetype(t), V1)
        @test w * w' == (w * w')^2
    end
end

@testset "norm, ==, tr: test via conversion" begin
    W = V1 ⊗ V2 ← V1 ⊗ V2
    for T in (Float64, ComplexF64)
        t = sprand(T, W, 0.5)
        t[1] = randn(T, space(t[1]))
        t′ = convert(TensorMap, t)
        for p in (1, 2, 3, Inf)
            @test norm(t, p) ≈ norm(t′, p)
        end
        @test tr(t) ≈ tr(t′)
        @test t == copy(t)
        ts, td = SparseBlockTensorMap(t), BlockTensorMap(t)
        @test t == ts == td
        @test td == ts
        @test td != 2 * ts
        @test ts != 2 * td
        @test norm(ts, 1) ≈ norm(td, 1)
        @test t != 2 * t
        t2 = copy(t)
        t2[1] = zero(t2[1]) + t2[1]
        @test t2 == t
        @test (t2 + t) != t
        @test t != rand(T, V1 ⊗ V2 ← V1)
        @test iszero(norm(spzeros(T, W)))
        @test spzeros(T, W) == zero(t)
        @test iszero(tr(spzeros(T, W)))
    end
end

@testset "Basic linear algebra: test via conversion" begin
    W = V1 ⊗ V2 ⊗ V3 ← V4 ⊗ V5
    for T in (Float32, ComplexF64)
        t = rand(T, W)
        t2 = rand(T, W)
        @test norm(t, 2) ≈ norm(convert(TensorMap, t), 2)
        @test dot(t2, t) ≈ dot(convert(TensorMap, t2), convert(TensorMap, t))
        α = rand(T)
        @test convert(TensorMap, α * t) ≈ α * convert(TensorMap, t)
        @test convert(TensorMap, t + t) ≈ 2 * convert(TensorMap, t)
    end
end

@testset "Real and imaginary parts" begin
    W = V1 ⊗ V2
    for T in (Float64, ComplexF64, ComplexF32)
        t = randn(T, W, W)
        @test real(convert(TensorMap, t)) == convert(TensorMap, @constinferred real(t))
        @test imag(convert(TensorMap, t)) == convert(TensorMap, @constinferred imag(t))
        t′ = @inferred complex(real(t), imag(t))
        @test t ≈ t′ ≈ real(t) + im * imag(t)
    end
end

@testset "Permutations: test via conversion" begin
    W = V1 ⊗ V2 ⊗ V3 ⊗ V4 ⊗ V5
    t = rand(ComplexF64, W)
    a = convert(TensorMap, t)
    for k in 0:5
        for p in permutations(1:5)
            p1 = ntuple(n -> p[n], k)
            p2 = ntuple(n -> p[k + n], 5 - k)
            t2 = permute(t, (p1, p2); copy = true)
            a2 = convert(TensorMap, t2)
            @test a2 ≈ permute(a, (p1, p2); copy = true)
            @test convert(TensorMap, transpose(t2)) ≈ transpose(a2)
        end
    end
end

@testset "Full trace: test self-consistency" begin
    t = rand(ComplexF64, V1 ⊗ V2' ⊗ V2 ⊗ V1')
    t2 = permute(t, ((1, 2), (4, 3)))
    s = @constinferred tr(t2)
    @test conj(s) ≈ tr(t2')
    if !isdual(V1)
        t2 = twist!(t2, 1)
    end
    if isdual(V2)
        t2 = twist!(t2, 2)
    end
    ss = tr(t2)
    @tensor s2 = t[a, b, b, a]
    @tensor t3[a, b] := t[a, c, c, b]
    @tensor s3 = t3[a, a]
    @test ss ≈ s2
    @test ss ≈ s3
end

@testset "Partial trace: test self-consistency" begin
    t = rand(ComplexF64, V1 ⊗ V2' ⊗ V3 ⊗ V2 ⊗ V1' ⊗ V3')
    @tensor t2[a, b] := t[c, d, b, d, c, a]
    @tensor t4[a, b, c, d] := t[d, e, b, e, c, a]
    @tensor t5[a, b] := t4[a, b, c, c]
    @test t2 ≈ t5
end

@testset "Trace: test via conversion" begin
    t = rand(ComplexF64, V1 ⊗ V2' ⊗ V3 ⊗ V2 ⊗ V1' ⊗ V3')
    @tensor t2[a, b] := t[c, d, b, d, c, a]
    @tensor t3[a, b] := convert(TensorMap, t)[c, d, b, d, c, a]
    @test t3 ≈ convert(TensorMap, t2)
end

@testset "Trace and contraction" begin
    t1 = rand(ComplexF64, V1 ⊗ V2 ⊗ V3)
    t2 = rand(ComplexF64, V2' ⊗ V4 ⊗ V1')
    t3 = t1 ⊗ t2
    @tensor ta[a, b] := t1[x, y, a] * t2[y, b, x]
    @tensor tb[a, b] := t3[x, y, a, y, b, x]
    @test ta ≈ tb
end

@testset "Tensor contraction: test via conversion" begin
    A1 = randn(ComplexF64, V1' * V2', V3')
    A2 = randn(ComplexF64, V3 * V4, V5)
    rhoL = randn(ComplexF64, V1, V1)
    rhoR = randn(ComplexF64, V5, V5)' # test adjoint tensor
    H = randn(ComplexF64, V2 * V4, V2 * V4)

    @tensor HrA12[a, s1, s2, c] :=
        rhoL[a, a'] * conj(A1[a', t1, b]) * A2[b, t2, c'] * rhoR[c', c] * H[s1, s2, t1, t2]

    @tensor HrA12array[a, s1, s2, c] :=
        convert(TensorMap, rhoL)[a, a'] *
        conj(convert(TensorMap, A1)[a', t1, b]) *
        convert(TensorMap, A2)[b, t2, c'] *
        convert(TensorMap, rhoR)[c', c] *
        convert(TensorMap, H)[s1, s2, t1, t2]

    @test HrA12array ≈ convert(TensorMap, HrA12)
end

@testset "sparse block access" begin
    Vu = Vect[U1Irrep](0 => 2, 1 => 2, -1 => 2) ⊞ Vect[U1Irrep](0 => 3, 1 => 1) ⊞ Vect[U1Irrep](0 => 1, 2 => 1)
    for W in (Vu ⊗ Vu ← Vu, Vu ⊗ Vu' ← Vu ⊗ Vu)
        for t in (sprand(W, 0.3), spzeros(W))
            td = BlockTensorMap(t)
            @test length(TensorKit.blocks(t)) == length(blocksectors(t))
            for (c, b) in TensorKit.blocks(t)
                @test b isa TensorKit.blocktype(t)
                @test @constinferred(block(t, c)) == b == block(td, c)
                @test size.(b.blocks) == size.(block(td, c).blocks)
            end
            TensorKit.foreachblock(t, td) do c, (b, bd)
                @test b == bd
            end
            for (f₁, f₂) in fusiontrees(t)
                @test t[f₁, f₂] == td[f₁, f₂]
            end
            sbs = TensorKit.subblocks(t)
            @test length(sbs) == length(fusiontrees(t))
            for (i, (f, b)) in enumerate(sbs)
                @test b == sbs[i] == TensorKit.subblock(td, f)
            end
            @test t == td
        end
    end
end

@testset "in-place fillers store only the entries they fill" begin
    Vu = Vect[U1Irrep](0 => 2, 1 => 2, -1 => 2) ⊞ Vect[U1Irrep](0 => 3, 1 => 1) ⊞ Vect[U1Irrep](0 => 1, 2 => 1)
    filled(t) = Set(I for (I, v) in nonzero_pairs(t) if !iszero(norm(v)))
    nonempty(t) = Set(I for (I, V) in pairs(eachspace(t)) if dim(V) > 0)
    for W in (Vu ⊗ Vu ← Vu ⊗ Vu, Vu ⊗ Vu ← Vu)
        fillers = (t -> fill!(t, 2.0), TensorKit.isometry!)
        codomain(W) == domain(W) && (fillers = (fillers..., TensorKit.one!, TensorKit.isomorphism!))
        for f! in fillers
            t = f!(sprand(W, 0.3))
            td = f!(BlockTensorMap(spzeros(W)))
            @test t == td
            @test Set(nonzero_keys(t)) == filled(td)
        end
        @test nonzero_length(fill!(sprand(W, 0.3), 0)) == 0
        for f! in (rand!, randn!, randexp!, randisometry!)
            t = f!(spzeros(W))
            @test Set(nonzero_keys(t)) == nonempty(t)
        end
    end
    t = randisometry!(spzeros(Vu ⊗ Vu ← Vu))
    @test t' * t ≈ id(domain(t))

    # diagonalentries & storeentries! on empty-sector, 0-leg, and rectangular spaces
    function diagonalentries_ref(t)
        entries = Set{CartesianIndex{ndims(t)}}()
        cod, dom = codomain(t), domain(t)
        cod_carts = CartesianIndices(map(k -> size(t, k), codomainind(t)))
        dom_carts = CartesianIndices(map(k -> size(t, k), domainind(t)))
        row_offs = Vector{Int}(undef, length(cod_carts) + 1)
        col_offs = Vector{Int}(undef, length(dom_carts) + 1)
        for c in blocksectors(t)
            BlockTensorKit._blockoffsets!(row_offs, cod, cod_carts, c)
            BlockTensorKit._blockoffsets!(col_offs, dom, dom_carts, c)
            for (j, Jdom) in enumerate(dom_carts), (i, Icod) in enumerate(cod_carts)
                r0, r1 = row_offs[i], row_offs[i + 1]
                c0, c1 = col_offs[j], col_offs[j + 1]
                max(r0, c0) < min(r1, c1) && push!(entries, CartesianIndex(Icod, Jdom))
            end
        end
        return entries
    end
    Vzero = SumSpace(ℂ^0, ℂ^2, ℂ^0, ℂ^1)
    Vuz = Vect[U1Irrep](0 => 0) ⊞ Vect[U1Irrep](0 => 2, 1 => 1) ⊞ Vect[U1Irrep](1 => 0, -1 => 1) ⊞ Vect[U1Irrep](0 => 1, 1 => 2)
    for Wdiag in (
            Vzero ⊗ Vzero ← Vzero ⊗ Vzero, Vzero ← one(Vzero), one(Vzero) ← Vzero,
            Vu ⊗ Vu ← Vu, Vuz ⊗ Vuz ← Vuz, Vuz ← Vuz ⊗ Vuz,
        )
        ts = spzeros(Float64, Wdiag)
        diag_inds = BlockTensorKit.diagonalentries(ts)
        @test diag_inds == diagonalentries_ref(ts)
        @test all(I -> dim(eachspace(ts)[I]) > 0, diag_inds)
        @test BlockTensorKit.storeentries!(spzeros(Float64, Wdiag), diag_inds) isa SparseBlockTensorMap
        @test Set(nonzero_keys(BlockTensorKit.storeentries!(spzeros(Float64, Wdiag), in(diag_inds)))) == diag_inds
        @test Set(nonzero_keys(BlockTensorKit.storeentries!(spzeros(Float64, Wdiag), in(Set{Any}(diag_inds))))) == diag_inds
        @test isempty(nonzero_keys(BlockTensorKit.storeentries!(spzeros(Float64, Wdiag), in(BitSet([1])))))
        if codomain(Wdiag) ≿ domain(Wdiag)
            @test Set(nonzero_keys(TensorKit.isometry!(spzeros(Float64, Wdiag)))) == diag_inds
        end
        if codomain(Wdiag) == domain(Wdiag)
            @test TensorKit.one!(spzeros(Float64, Wdiag)) == BlockTensorMap(TensorKit.one!(BlockTensorMap(spzeros(Float64, Wdiag))))
        end
    end
end

@testset "dropzeros! and droptol!" begin
    Vh = SumSpace(ℂ^2, ℂ^2, ℂ^2)
    W = Vh ← Vh
    ts = spzeros(Float64, W)
    ts[1, 1] = zeros(Float64, ℂ^2 ← ℂ^2)
    ts[2, 2] = TensorMap(fill(1.0e-12, 2, 2), ℂ^2 ← ℂ^2)
    ts[3, 3] = TensorMap(fill(1.0, 2, 2), ℂ^2 ← ℂ^2)
    td = BlockTensorMap(ts)

    ts_z = copy(ts)
    @test dropzeros!(ts_z) === ts_z
    @test Set(nonzero_keys(ts_z)) == Set((CartesianIndex(2, 2), CartesianIndex(3, 3)))

    ts_t = copy(ts)
    @test droptol!(ts_t, 1.0e-8) === ts_t
    @test Set(nonzero_keys(ts_t)) == Set((CartesianIndex(3, 3),))

    # BlockTensorMap: dropzeros! is a no-op; droptol! zeroes blocks in place
    td_z = copy(td)
    @test dropzeros!(td_z) === td_z
    @test td_z == td

    td_t = copy(td)
    @test droptol!(td_t, 1.0e-8) === td_t
    @test iszero(norm(td_t[1, 1])) && iszero(norm(td_t[2, 2]))
    @test td_t[3, 3] == td[3, 3]

    # Empty/zero-dim block _copy_subblocks! parity and _sumspace_offsets
    Vz = SumSpace(ℂ^0, ℂ^2, ℂ^0, ℂ^1)
    Wz = Vz ← Vz
    tm_z = randn(Float64, oplus(Vz) ← oplus(Vz))
    sp_z = SparseBlockTensorMap(tm_z, Wz)
    @test convert(TensorMap, sp_z) ≈ tm_z
    @test all(I -> dim(eachspace(sp_z)[I]) > 0, nonzero_keys(sp_z))
    offs = BlockTensorKit._sumspace_offsets(Vz)
    @test offs[Trivial()] == [0, 0, 2, 2, 3]
end

@testset "copy! on SparseBlockTensorMap preserves extra keys" begin
    Vh = SumSpace(ℂ^2, ℂ^2)
    W = Vh ← Vh
    tsrc = spzeros(ComplexF64, W)
    tsrc[1, 1] = randn(ComplexF64, eachspace(tsrc)[1, 1])
    tsrc[2, 2] = randn(ComplexF64, eachspace(tsrc)[2, 2])

    # copy into empty sparse tensor
    tdst_empty = spzeros(ComplexF64, W)
    @test copy!(tdst_empty, tsrc) === tdst_empty
    @test tdst_empty == tsrc
    @test tdst_empty[1, 1] !== tsrc[1, 1]

    # copy into sparse tensor with an extra key and an overlapping key
    extra_blk = randn(ComplexF64, eachspace(tsrc)[1, 2])
    overlap_blk = randn(ComplexF64, eachspace(tsrc)[1, 1])
    tdst = spzeros(ComplexF64, W)
    tdst[1, 1] = overlap_blk
    tdst[1, 2] = extra_blk
    copy!(tdst, tsrc)
    @test tdst[1, 1] == tsrc[1, 1]
    @test tdst[1, 1] === overlap_blk
    @test tdst[2, 2] == tsrc[2, 2]
    @test tdst[2, 2] !== tsrc[2, 2]
    @test tdst[1, 2] === extra_blk
    @test nonzero_length(tdst) == 3

    # copy from dense BlockTensorMap into sparse tensor
    td_src = randn(ComplexF64, W)
    tdst_from_dense = spzeros(ComplexF64, W)
    copy!(tdst_from_dense, td_src)
    @test tdst_from_dense == td_src
    @test nonzero_length(tdst_from_dense) == length(td_src)
    @test tdst_from_dense[1, 1] !== td_src[1, 1]
end

@testset "sparse adjoint, real, imag preserve sparsity pattern" begin
    Vh = SumSpace(ℂ^2, ℂ^1)
    W = Vh ⊗ Vh ← Vh
    ts = sprand(MersenneTwister(42), ComplexF64, W, 0.6)
    td = BlockTensorMap(ts)
    ta = adjoint(ts)
    @test ta isa SparseBlockTensorMap
    @test nonzero_length(ta) == nonzero_length(ts)
    @test convert(TensorMap, ta) ≈ adjoint(convert(TensorMap, ts))

    tr = real(ts)
    ti = imag(ts)
    @test tr isa SparseBlockTensorMap && ti isa SparseBlockTensorMap
    @test Set(nonzero_keys(tr)) == Set(nonzero_keys(ts))
    @test Set(nonzero_keys(ti)) == Set(nonzero_keys(ts))
    @test convert(TensorMap, tr) ≈ real(convert(TensorMap, td))
    @test convert(TensorMap, ti) ≈ imag(convert(TensorMap, td))
end
