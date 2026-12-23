module Tenferro

using RustCall
using Statistics
using LinearAlgebra
using GPUArraysCore: AbstractGPUArray
import Libdl
import Artifacts
import LazyArtifacts
import ADTypes
using ADTypes: AbstractADType
import DifferentiationInterface

public stopgrad, constant, context, DifferentiableElement, num_threads, set_num_threads, dense, logitcrossentropy,
    device, set_device!, setup_cuda!, cuda_available, cuda_device_count, trim_cuda_pool!,
    synchronize_borrowed!, transfer_stats, reset_transfer_stats!, copy_to_device!

export TypedTensor, AutoTenferro, EagerContext, EagerTensor, EagerScalar, AutoTenferroTraced, TracedContext, TracedTensor

@rust_crate joinpath(@__DIR__, "..", "deps", "rust") submodule="RustCrate"

include("ffi.jl")
include("types.jl")
include("operators.jl")
include("interface.jl")
include("nnops.jl")
include("arrayops.jl")
include("autodiff.jl")

# The native dense kernels multiply with Julia's BLAS through libblastrampoline's ILP64
# `sgemm`/`dgemm`; `on = false` switches them to tenferro-rs's built-in GEMM (faer).
# Returns whether BLAS was in use before.
function _use_blas_gemm(on::Bool)
    sgemm = on ? UInt(cglobal((LinearAlgebra.BLAS.@blasfunc(sgemm_), LinearAlgebra.BLAS.libblastrampoline))) : UInt(0)
    dgemm = on ? UInt(cglobal((LinearAlgebra.BLAS.@blasfunc(dgemm_), LinearAlgebra.BLAS.libblastrampoline))) : UInt(0)
    return RustCrate.set_blas_gemm(sgemm, dgemm) != 0
end

function __init__()
    _use_blas_gemm(true)
    _preload_cuda_driver()
    if any(m -> nameof(m) === :CUDA, values(Base.loaded_modules)) && cuda_device_count() == 0
        @warn "CUDA.jl loaded its forward-compatible driver before Tenferro, and the " *
              "CUDA device probe fails. Add CUDA_Driver_jll as a direct dependency and " *
              "disable the bundled driver once:\n" *
              "    Pkg.add(\"CUDA_Driver_jll\")\n" *
              "    Pkg.set_preferences!(\"CUDA_Driver_jll\", \"compat\" => false)\n" *
              "then restart Julia. Loading Tenferro/TenferroLux before CUDA.jl also works." maxlog = 1
    end
    # Read TENFERRO_DEVICE once, so an invalid value fails at load time. The native
    # window/dense/xent kernels are CPU-only; CUDA uses their generic compositions.
    code = _device_code()
    _NATIVE_KERNELS[] = code < 0
    # An explicit TENFERRO_DEVICE (including `cpu`) wins over GPU-array detection.
    _DEVICE_EXPLICIT[] = haskey(ENV, "TENFERRO_DEVICE")
    # `TENFERRO_DEVICE=cuda` never goes through `set_device!`; configure the loader here.
    code < 0 || setup_cuda!()
    return nothing
end

end
