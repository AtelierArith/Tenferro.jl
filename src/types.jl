"""
    AutoTenferro()

DifferentiationInterface backend for first-order gradients of scalar-valued
functions built from supported tenferro operations on CPU arrays of Float32, Float64, ComplexF32, or ComplexF64.
Supports tensor elementwise operations, reductions, shape operations and selected
linear-algebra operations; gradients of scalar outputs, pullbacks and pushforwards
for arrays or tuples of arrays.
Differentiation uses tenferro-rs JVPs and VJPs, independent of ChainRules rules.
"""
struct AutoTenferro <: AbstractADType end

"""
    EagerTensor(ctx::EagerContext, data::AbstractArray{T})

An eager tenferro-rs tensor. Construction copies `data` into the given context.
Tensors used in the same operation must belong to the same context.
"""
struct EagerTensor{T,N,G}
    graph::G
    id::Int64
    dims::NTuple{N,Int}
end

"""Owns an eager execution context shared by its tensors."""
struct EagerContext{G}
    graph::G
end
EagerContext() = EagerContext(_RustState(RustCrate.EagerGraph()))
Base.close(ctx::EagerContext) = _close_state(ctx.graph)

"""
    Tenferro.DifferentiableElement

Element types that tenferro-rs can differentiate: `Union{Float32,Float64,ComplexF32,ComplexF64}`.
Arrays with these element types are the differentiable inputs of [`AutoTenferro`](@ref) and
[`AutoTenferroTraced`](@ref); tensors of other element types (`Int32`, `Int64`, `Bool`) are
constants.
"""
const DifferentiableElement = Union{Float32,Float64,ComplexF32,ComplexF64}
const TensorElement = Union{DifferentiableElement,Int32,Int64,Bool}

function EagerTensor(ctx::EagerContext, x::AbstractArray{T,N}) where {T<:TensorElement,N}
    id = RustCall.result_to_exception(_rust_call(ctx.graph, RustCrate.input_array, _bytes(x), _dims(x), _typed_kind(T)))
    id >= 0 || error("tenferro-rs could not create the input tensor")
    return EagerTensor{T,N,typeof(ctx.graph)}(ctx.graph, id, size(x))
end

# A contiguous GPU array is borrowed read-only through DLPack when possible (zero copy),
# otherwise copied straight to the device (D2D); anything else falls back to the host copy of
# the generic method.
function EagerTensor(ctx::EagerContext, x::AbstractGPUArray{T,N}) where {T<:TensorElement,N}
    if device() === :cuda && _is_contiguous_array(x)
        buffer = _device_buffer(x)
        if buffer !== nothing
            ptr = UInt64(buffer[1])
            dims = _dims(x)
            kind = _typed_kind(T)
            if T !== Bool
                id = _try_borrow_device(ctx.graph, RustCrate.input_device_dlpack, ptr, dims, x, kind)
                if id >= 0
                    _BORROWED_INPUTS[] += 1
                    return EagerTensor{T,N,typeof(ctx.graph)}(ctx.graph, id, size(x))
                end
            end
            id = try
                RustCall.result_to_exception(
                    _rust_call(ctx.graph, RustCrate.input_device_array, ptr, dims, kind)
                )
            catch
                -1
            end
            if id >= 0
                _D2D_INPUTS[] += 1
                return EagerTensor{T,N,typeof(ctx.graph)}(ctx.graph, id, size(x))
            end
        end
    end
    _HOST_FALLBACKS[] += 1
    return EagerTensor(ctx, Array(x))
end

"""
    EagerScalar{T}

A rank-0 eager result, such as the value of `sum(x)` or `x[i]` for an [`EagerTensor`](@ref).
It takes part in arithmetic with tensors and numbers like a scalar; `s[]` returns its value
as a `T`. A scalar belongs to the same context as the tensors it was computed from.
"""
struct EagerScalar{T,G}
    graph::G
    id::Int64
end

"""Owns the graph containing a collection of traced tensors."""
struct TracedContext{G}
    graph::G
end
TracedContext() = TracedContext(_RustState(RustCrate.TracedGraph()))
Base.close(ctx::TracedContext) = _close_state(ctx.graph)

"""
    TracedTensor(ctx::TracedContext, data::AbstractArray{T})

A node in a tenferro-rs computation graph for tenferro-rs built-in CPU element types.
Construction copies the input; `Array(tensor)` compiles and executes the graph.
"""
struct TracedTensor{T,N,G}
    graph::G
    id::Int64
    dims::NTuple{N,Int}
end

function TracedTensor(ctx::TracedContext, x::AbstractArray{T,N}) where {T<:TensorElement,N}
    id = RustCall.result_to_exception(_rust_call(ctx.graph, RustCrate.traced_input_array, _bytes(x), _dims(x), _typed_kind(T)))
    id >= 0 || error("tenferro-rs could not create the traced input")
    return TracedTensor{T,N,typeof(ctx.graph)}(ctx.graph, id, size(x))
end

"""DifferentiationInterface backend using tenferro-rs traced graph transformations."""
struct AutoTenferroTraced <: AbstractADType end

"""
    TypedTensor(array::AbstractArray)

A CPU tensor backed by tenferro-rs and implementing Julia's `AbstractArray`
interface. Construction copies values in column-major order; `Array(tensor)`
returns another independent copy. Supports arbitrary dimensionality and element
types `Float32`, `Float64`, `Int32`, `Int64`, `Bool`, `ComplexF32`, and `ComplexF64`.
"""
struct TypedTensor{T,N,S} <: AbstractArray{T,N}
    storage::S
    dims::NTuple{N,Int}
end

const TypedElement = Union{Float32,Float64,Int32,Int64,Bool,ComplexF32,ComplexF64}
_typed_kind(::Type{Float32}) = Int32(0)
_typed_kind(::Type{Float64}) = Int32(1)
_typed_kind(::Type{Int32}) = Int32(2)
_typed_kind(::Type{Int64}) = Int32(3)
_typed_kind(::Type{ComplexF32}) = Int32(4)
_typed_kind(::Type{ComplexF64}) = Int32(5)
_typed_kind(::Type{Bool}) = Int32(6)

function TypedTensor(x::AbstractArray{T,N}) where {T<:TypedElement,N}
    dims = size(x)
    storage = _RustState(RustCall.result_to_exception(RustCrate.TypedStorage(_bytes(x), _dims(x), _typed_kind(T))))
    return TypedTensor{T,N,typeof(storage)}(storage, dims)
end
TypedTensor(x::AbstractArray) = throw(ArgumentError("unsupported TypedTensor element type: $(eltype(x))"))



Base.eltype(::Type{<:EagerTensor{T}}) where {T} = T
Base.eltype(::Type{<:EagerScalar{T}}) where {T} = T
Base.eltype(::Type{<:TracedTensor{T}}) where {T} = T

struct TensorSVD{U,S,V}
    U::U
    S::S
    Vt::V
end
struct TensorQR{Q,R}
    Q::Q
    R::R
end

struct TensorCholesky{L}
    L::L
end

struct TensorEigen{V,W}
    values::V
    vectors::W
end

struct TensorHermitian{A}
    data::A
    uplo::Symbol
end

struct TensorLU{P,L,U}
    P::P
    L::L
    U::U
end

struct TensorTriangular{A}
    data::A
    lower::Bool
end
