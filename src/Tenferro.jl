module Tenferro

using RustCall
using Statistics
using LinearAlgebra
import ADTypes
using ADTypes: AbstractADType
import DifferentiationInterface

public stopgrad, constant, context, DifferentiableElement, num_threads, set_num_threads, dense, logitcrossentropy,
    device, set_device!, cuda_available, cuda_device_count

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
    # Read TENFERRO_DEVICE once, so an invalid value fails at load time. The native
    # window/dense/xent kernels are CPU-only; CUDA uses their generic compositions.
    _NATIVE_KERNELS[] = _device_code() < 0
    return nothing
end

end
