# RustCall borrows these vectors as checked `&[T]` / `&mut [T]` slices for the
# duration of one synchronous call; Rust copies anything it keeps.
_dense_vector(x::Array) = vec(x)
_dense_vector(x::AbstractArray) = vec(Array(x))

# Tensor payloads cross the boundary as native-endian bytes tagged by `_typed_kind`.
_bytes(x::AbstractArray) = reinterpret(UInt8, _dense_vector(x))
_dims(x::AbstractArray) = UInt[size(x)...]

# A new array filled by `f(bytes)`. Every bridge writer (`encode` on the Rust side) checks the
# length and overwrites the whole buffer, or fails before the array is returned, so the array
# is not initialized first (zeroing it cost about 15–20 µs of an MNIST MLP step).
function _read_array(f, ::Type{T}, dims) where {T}
    out = Array{T}(undef, dims)
    f(_bytes(out))
    return out
end

# RustCall exposes mutable Rust objects; serialize all accesses to each object.
mutable struct _RustState{T}
    value::Union{Nothing,T}
    lock::ReentrantLock
end
_RustState(value) = _RustState(value, ReentrantLock())
function _rust_call(state::_RustState, f, args...)
    lock(state.lock) do
        value = state.value
        isnothing(value) && throw(ArgumentError("tenferro context has been closed"))
        f(value, args...)
    end
end

# Closing frees the Rust object now rather than when the GC finalizes it.
function _close_state(state::_RustState)
    lock(state.lock) do
        value = state.value
        state.value = nothing
        isnothing(value) || finalize(value)
    end
    return nothing
end

"""
    Tenferro.device() -> Symbol

The process-wide backend: `:cpu`, or `:cuda` when a CUDA device was selected.
The device is taken from the `TENFERRO_DEVICE` environment variable (`cpu`,
`cuda`, `cuda:N`) when the engine is first used, and can be changed with
[`Tenferro.set_device!`](@ref) before any tensor is created.
"""
device() = _device_code() < 0 ? :cpu : :cuda

"Ordinal of the selected CUDA device (`0` on the CPU, where it is unused)."
_device_ordinal() = max(_device_code(), 0)

_device_code() = Int(RustCrate.device())

"""
    Tenferro.cuda_available() -> Bool

Whether the CUDA driver loads and reports at least one device. This probes the
driver; it does not require a device to have been selected.
"""
cuda_available() = cuda_device_count() > 0

"""
    Tenferro.cuda_device_count() -> Int

Number of CUDA devices the driver reports (`0` when CUDA is unavailable).
"""
cuda_device_count() = Int(RustCrate.cuda_device_count())

"""
    Tenferro.set_device!(device::Symbol, ordinal::Integer=0) -> Symbol

Select the process-wide backend and open its engine: `:cpu` (the default) or
`:cuda`, with an optional device `ordinal`. The engine is opened eagerly, so an
unavailable driver, runtime library or device throws here rather than on the
first tensor operation. Select the device before creating any tensor; the
previous engine is kept alive when switching so live tensors stay valid.
"""
function set_device!(device::Symbol, ordinal::Integer=0)
    code = if device === :cpu
        -1
    elseif device === :cuda
        ordinal >= 0 || throw(ArgumentError("CUDA device ordinal must be nonnegative, got $ordinal"))
        Int(ordinal)
    else
        throw(ArgumentError("device must be :cpu or :cuda, got $device"))
    end
    RustCall.result_to_exception(RustCrate.set_device(Int32(code)))
    _NATIVE_KERNELS[] = code < 0
    return device
end

"""
    Tenferro.num_threads() -> Int

Number of CPU worker threads tenferro-rs kernels run on.

All tenferro-rs operations of the process share one CPU execution engine, which keeps its
buffer pool and kernel plan cache between calls. Its thread count is taken from the
`TENFERRO_NUM_THREADS` environment variable when the engine is first used (default `1`,
serial) and can be changed with [`Tenferro.set_num_threads`](@ref).
"""
num_threads() = Int(RustCrate.num_threads())

"""
    Tenferro.set_num_threads(n::Integer) -> Int

Run tenferro-rs kernels on `n ≥ 1` CPU worker threads (`1` is serial) and return the new
thread count. The shared engine is rebuilt with a new worker pool, so its buffer pool and
kernel plan cache start empty. Tensors and contexts created before the change remain valid.

Threaded kernels may sum in a different order than serial ones, so results can differ in
the last bits. Julia threads that use tenferro concurrently take turns on the engine.
"""
function set_num_threads(n::Integer)
    n >= 1 || throw(ArgumentError("number of threads must be at least 1, got $n"))
    return Int(RustCrate.set_num_threads(UInt(n)))
end
