using Test
using BlockTensorKit

@testset "Untyped internal helpers avoid Julia 1.13+ MethodTable backedges" begin
    untyped_single_method_helpers = (
        BlockTensorKit._matmul_adj!,
        BlockTensorKit._flat_bs,
        BlockTensorKit._can_flat_mul,
        BlockTensorKit._sector_gemm!,
        BlockTensorKit._mat_dims,
        BlockTensorKit._pack_flat_dense,
        BlockTensorKit._pack_flat_entries,
        BlockTensorKit._flat_dense_mul!,
        BlockTensorKit._flat_sparse_to_dense_mul!,
        BlockTensorKit._flat_sparse_output_lins,
        BlockTensorKit._flat_sparse_to_sparse_mul!,
        BlockTensorKit._flat_block_mul!,
        BlockTensorKit._generic_block_mul!,
        BlockTensorKit._block_mul!,
        BlockTensorKit.increasemulindex!,
        BlockTensorKit._isblascontractable,
        BlockTensorKit._block_blas_contract_with_B!,
        BlockTensorKit._block_blas_contract_with_A!,
        BlockTensorKit._block_blas_contract!,
        BlockTensorKit._block_contract!,
        BlockTensorKit._norm_alpha,
        BlockTensorKit._norm_beta,
        BlockTensorKit._set_newblock!,
        BlockTensorKit._set_newblock_val!,
        BlockTensorKit._unwrap_release_target,
    )

    for f in untyped_single_method_helpers
        ms = collect(methods(f))
        @test !isempty(ms)
        for m in ms
            sig = Base.unwrap_unionall(m.sig)
            @test all(T -> T === Any, sig.parameters[2:end])
        end
    end

    # Single-method guard for _sector_gemm! (merged in 6f32355)
    @test length(methods(BlockTensorKit._sector_gemm!)) == 1

    # Multi-method helpers must retain an untyped catch-all method covering all arg types
    for f in (BlockTensorKit._unwrap_conj, BlockTensorKit._tk_normalize_scalar)
        ms = collect(methods(f))
        @test any(ms) do m
            sig = Base.unwrap_unionall(m.sig)
            all(T -> T === Any, sig.parameters[2:end])
        end
    end
end
