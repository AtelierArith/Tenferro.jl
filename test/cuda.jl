using Test, Random, Statistics, Tenferro, NNlib, SpecialFunctions
using DifferentiationInterface
using Tenferro: AutoTenferro, AutoTenferroTraced

# These tests need an NVIDIA driver, the CUDA runtime libraries and cuTENSOR on
# LD_LIBRARY_PATH (or the TENFERRO_*_PATH variables), so CI runs them only on a
# GPU lane. Set TENFERRO_TEST_CUDA=1 to opt in locally.
const CUDA_TESTS = get(ENV, "TENFERRO_TEST_CUDA", "0") == "1" && Tenferro.cuda_device_count() > 0

if !CUDA_TESTS
    @info "CUDA tests skipped (set TENFERRO_TEST_CUDA=1 on a CUDA host)"
else
    @testset "CUDA backend" begin
        Tenferro.set_device!(:cpu)
        r = Xoshiro(11)

        # Elementwise gradient: host arrays go in, host gradients come out.
        x = randn(r, Float32, 4, 3)
        f(a) = sum(abs2, a)
        g_cpu = gradient(f, AutoTenferro(), x)
        paths = Tenferro.setup_cuda!()
        @test paths.cublas !== nothing
        @test paths.cutensor !== nothing
        Tenferro.set_device!(:cuda)
        @test Tenferro.device() === :cuda
        g_gpu = gradient(f, AutoTenferro(), x)
        @test g_gpu ≈ g_cpu rtol = 1e-5

        # Compare CUDA's native activations and composed ReLU against CPU results.
        for act in (NNlib.sigmoid, NNlib.swish, NNlib.softplus, NNlib.gelu_erf, NNlib.gelu_tanh, NNlib.relu)
            actloss(a) = sum(act.(a))
            Tenferro.set_device!(:cpu)
            value_cpu, grad_cpu = value_and_gradient(actloss, AutoTenferro(), x)
            Tenferro.set_device!(:cuda)
            value_gpu, grad_gpu = value_and_gradient(actloss, AutoTenferro(), x)
            @test value_gpu ≈ value_cpu rtol = 1e-5
            @test grad_gpu ≈ grad_cpu rtol = 1e-5
        end
        @test Tenferro.trim_cuda_pool!() === nothing

        # Fused dense + logit cross-entropy use their generic compositions on CUDA.
        W = randn(r, Float32, 5, 4)
        b = randn(r, Float32, 5)
        y = randn(r, Float32, 5, 3)
        ps = (; W, b)
        loss(p) = Tenferro.logitcrossentropy(Tenferro.dense(relu, p.W, x, p.b), y; agg=mean)
        l_gpu, g_gpu = value_and_gradient(loss, AutoTenferro(), ps)
        Tenferro.set_device!(:cpu)
        l_cpu, g_cpu = value_and_gradient(loss, AutoTenferro(), ps)
        @test l_gpu ≈ l_cpu rtol = 1e-4
        @test g_gpu.W ≈ g_cpu.W rtol = 1e-4
        @test g_gpu.b ≈ g_cpu.b rtol = 1e-4

        # Convolution and pooling go through the generic window composition on CUDA.
        xc = randn(r, Float32, 10, 10, 1, 4)
        w = randn(r, Float32, 3, 3, 1, 2)
        convloss(k) = sum(maxpool(relu.(conv(xc, k; pad=1)), (2, 2)))
        Tenferro.set_device!(:cuda)
        gw_gpu = gradient(convloss, AutoTenferro(), w)
        Tenferro.set_device!(:cpu)
        gw_cpu = gradient(convloss, AutoTenferro(), w)
        @test gw_gpu ≈ gw_cpu rtol = 1e-4

        # The traced graph backend is CPU-only for now.
        Tenferro.set_device!(:cuda)
        @test_throws ArgumentError gradient(f, AutoTenferroTraced(), x)
        Tenferro.set_device!(:cpu)
    end
end
