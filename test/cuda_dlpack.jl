using Test, Random, Statistics, Tenferro, NNlib, DifferentiationInterface
using Tenferro: AutoTenferro
const DI = DifferentiationInterface

# These tests need CUDA.jl in the active environment in addition to a CUDA device
# and the runtime libraries (they are opt-in). Load Tenferro before CUDA.jl so
# Tenferro preloads the system driver.
const CUDA_DLPACK_TESTS =
    get(ENV, "TENFERRO_TEST_CUDA", "0") == "1" &&
    Tenferro.cuda_device_count() > 0 &&
    Base.find_package("CUDA") !== nothing

if !CUDA_DLPACK_TESTS
    @info "CUDA DLPack tests skipped (set TENFERRO_TEST_CUDA=1 with CUDA.jl installed)"
else
    using CUDA

    function runtime_stats()
        out = zeros(UInt64, 4)
        Tenferro.RustCall.result_to_exception(Tenferro.RustCrate.cuda_runtime_stats(out))
        return (; allocations=out[1], live=out[2], foreign_live=out[3], launches=out[4])
    end
    owner_count() = lock(Tenferro._BORROWED_LOCK) do
        length(Tenferro._BORROWED_OWNERS)
    end

    function lifetime_probe()
        ctx = Tenferro.EagerContext()
        arr = CUDA.ones(Float32, 3, 2)
        w = WeakRef(arr)
        t = Tenferro.EagerTensor(ctx, arr)
        alive = w.value !== nothing && Array(t) == ones(Float32, 3, 2)
        Tenferro.close(ctx)
        Tenferro.synchronize_borrowed!()
        return w, alive
    end

    @testset "CUDA DLPack import" begin
        r = Xoshiro(13)
        Tenferro.set_device!(:cuda)
        CUDA.device!(0)

        # A contiguous CuArray becomes a read-only borrowed leaf: values download,
        # no device allocation or D2D copy happens, and the Julia owner is rooted
        # until the tenferro value is gone and the runtime synchronizes.
        Tenferro.reset_transfer_stats!()
        a = cu(reshape(Float32.(1:6), 2, 3))
        ctx = Tenferro.EagerContext()
        s0 = runtime_stats()
        t = Tenferro.EagerTensor(ctx, a)
        s1 = runtime_stats()
        @test Array(t) == Array(a)
        @test Tenferro.transfer_stats().borrowed_inputs == 1
        @test Tenferro.transfer_stats().device_inputs == 0
        @test Tenferro.transfer_stats().host_fallbacks == 0
        @test s1.allocations == s0.allocations
        @test s1.launches == s0.launches
        @test s1.foreign_live == s0.foreign_live + 1
        @test owner_count() == 1
        Tenferro.synchronize_borrowed!()
        @test owner_count() == 1
        Tenferro.close(ctx)
        Tenferro.synchronize_borrowed!()
        @test owner_count() == 0

        # Supported scalar types and an interior contiguous view.
        for arr in (
            cu(Float64[1.0 2.0; 3.0 4.0]),
            cu(ComplexF32[1+2im 3-1im; 5+0im 7+4im]),
            cu(Int32[1 2; 3 4]),
            cu(Int64[1 2; 3 4]),
        )
            Tenferro.reset_transfer_stats!()
            ctx = Tenferro.EagerContext()
            t = Tenferro.EagerTensor(ctx, arr)
            @test Array(t) == Array(arr)
            @test Tenferro.transfer_stats().borrowed_inputs == 1
            Tenferro.close(ctx)
            Tenferro.synchronize_borrowed!()
        end
        base = cu(reshape(Float32.(1:16), 4, 4))
        v = view(base, :, 2:3)
        Tenferro.reset_transfer_stats!()
        ctx = Tenferro.EagerContext()
        tv = Tenferro.EagerTensor(ctx, v)
        @test Array(tv) == Array(v)
        @test Tenferro.transfer_stats().borrowed_inputs == 1
        Tenferro.close(ctx)
        Tenferro.synchronize_borrowed!()

        # Non-contiguous views still materialize correctly through the host path.
        nc = view(base, 1:2:4, :)
        Tenferro.reset_transfer_stats!()
        ctx = Tenferro.EagerContext()
        tn = Tenferro.EagerTensor(ctx, nc)
        @test Array(tn) == Array(nc)
        @test Tenferro.transfer_stats().borrowed_inputs == 0
        Tenferro.close(ctx)
        Tenferro.synchronize_borrowed!()

        # value_and_gradient on CuArray parameters and captured CuArray constants.
        Tenferro.reset_transfer_stats!()
        ps0 = (; W=randn(r, Float32, 4, 3), b=randn(r, Float32, 4))
        ps = (; W=cu(ps0.W), b=cu(ps0.b))
        x0 = randn(r, Float32, 3, 2)
        y0 = Float32[1 0; 0 1; 0 0; 0 0]
        x = cu(x0)
        y = cu(y0)
        loss(p) = Tenferro.logitcrossentropy(Tenferro.dense(relu, p.W, x, p.b), y; agg=mean)
        l_gpu, g_gpu = DI.value_and_gradient(loss, AutoTenferro(), ps)
        stats = Tenferro.transfer_stats()
        @test stats.borrowed_inputs == 4
        @test stats.device_inputs == 0
        @test stats.host_fallbacks == 0
        @test stats.device_gradients == 2
        @test g_gpu.W isa CuArray && g_gpu.b isa CuArray
        # The gradient call synchronizes and releases borrowed owners before returning.
        @test owner_count() == 0
        # The parameter arrays are writable in place right away.
        ps.W .= 0f0
        @test all(iszero, Array(ps.W))
        Tenferro.set_device!(:cpu)
        l_cpu, g_cpu = DI.value_and_gradient(loss, AutoTenferro(), ps0)
        @test l_gpu ≈ l_cpu rtol = 1e-4
        @test Array(g_gpu.W) ≈ g_cpu.W rtol = 1e-4
        @test Array(g_gpu.b) ≈ g_cpu.b rtol = 1e-4
        Tenferro.set_device!(:cuda)

        # The Julia owner roots the array until release; an unsynchronized CUDA.jl
        # kernel is ordered before tenferro's reads.
        w, alive = lifetime_probe()
        @test alive
        @test owner_count() == 0
        GC.gc(); GC.gc()
        @test w.value === nothing
        xp = CUDA.ones(Float32, 8, 32)
        xp2 = xp .* 2f0 .+ 1f0
        ctx = Tenferro.EagerContext()
        tp = Tenferro.EagerTensor(ctx, xp2)
        @test Array(tp) ≈ fill(3f0, 8, 32)
        Tenferro.close(ctx)
        Tenferro.synchronize_borrowed!()

        # The array can be written in place again after release.
        a2 = cu(fill(2f0, 2, 2))
        ctx = Tenferro.EagerContext()
        t2 = Tenferro.EagerTensor(ctx, a2)
        @test Array(t2) == fill(2f0, 2, 2)
        Tenferro.close(ctx)
        Tenferro.synchronize_borrowed!()
        a2 .= 7f0
        ctx = Tenferro.EagerContext()
        t3 = Tenferro.EagerTensor(ctx, a2)
        @test Array(t3) == fill(7f0, 2, 2)
        Tenferro.close(ctx)
        Tenferro.synchronize_borrowed!()
        @test owner_count() == 0

        # A CuArray on another device is refused and falls back to the host.
        if length(CUDA.devices()) > 1
            a1 = CUDA.device!(1) do
                CUDA.ones(Float32, 2, 2) .* 3f0
            end
            CUDA.device!(0)
            Tenferro.set_device!(:cuda, 0)
            Tenferro.reset_transfer_stats!()
            ctx = Tenferro.EagerContext()
            t1 = Tenferro.EagerTensor(ctx, a1)
            @test Array(t1) == fill(3f0, 2, 2)
            @test Tenferro.transfer_stats().borrowed_inputs == 0
            @test Tenferro.transfer_stats().host_fallbacks == 1
            Tenferro.close(ctx)
            Tenferro.synchronize_borrowed!()
        end
    end
end
