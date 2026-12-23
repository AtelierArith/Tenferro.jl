# RustCall borrows these vectors as checked `&[T]` / `&mut [T]` slices for the
# duration of one synchronous call; Rust copies anything it keeps.
_dense_vector(x::Array) = vec(x)
_dense_vector(x::AbstractArray) = vec(Array(x))

# Tensor payloads cross the boundary as native-endian bytes tagged by `_typed_kind`.
_bytes(x::AbstractArray) = reinterpret(UInt8, _dense_vector(x))
_dims(x::AbstractArray) = UInt[size(x)...]

# Device-to-device transfer counters, for tests and benchmarks. A GPU array that
# cannot use the device path increments `host_fallbacks`.
const _BORROWED_INPUTS = Ref(0)
const _D2D_INPUTS = Ref(0)
const _D2D_GRADIENTS = Ref(0)
const _D2D_OUTPUTS = Ref(0)
const _HOST_FALLBACKS = Ref(0)

"""
    Tenferro.transfer_stats() -> NamedTuple

Counts of the GPU transfer paths since the last [`Tenferro.reset_transfer_stats!`](@ref):
`borrowed_inputs` (CUDA array borrowed zero-copy through DLPack), `device_inputs` (CUDA
array copied device-to-device into a device tensor), `device_gradients` (device gradient →
CUDA array), `device_outputs` (other device tensor → CUDA array, such as states), and
`host_fallbacks` (a GPU array that had to go through the host).
"""
transfer_stats() = (;
    borrowed_inputs=_BORROWED_INPUTS[],
    device_inputs=_D2D_INPUTS[],
    device_gradients=_D2D_GRADIENTS[],
    device_outputs=_D2D_OUTPUTS[],
    host_fallbacks=_HOST_FALLBACKS[],
)

"""
    Tenferro.reset_transfer_stats!()

Reset the counters returned by [`Tenferro.transfer_stats`](@ref).
"""
function reset_transfer_stats!()
    _BORROWED_INPUTS[] = 0
    _D2D_INPUTS[] = 0
    _D2D_GRADIENTS[] = 0
    _D2D_OUTPUTS[] = 0
    _HOST_FALLBACKS[] = 0
    return nothing
end

# Julia owners of borrowed CUDA.jl allocations. Keeping the array here (keyed by the token
# passed to Rust) roots it until tenferro's DLPack deleter queues the token and we drain it.
const _BORROWED_OWNERS = Dict{UInt64,Any}()
const _BORROWED_LOCK = ReentrantLock()
const _BORROWED_TOKEN = Ref{UInt64}(0)

function _register_borrowed(x)
    lock(_BORROWED_LOCK) do
        token = (_BORROWED_TOKEN[] += 1)
        _BORROWED_OWNERS[token] = x
        return token
    end
end

# Drop the Julia GC roots of allocations whose DLPack deleter has run. The deleter only queues
# a notification (it runs under tenferro's runtime lock), so this is safe to call from Julia.
function _drain_borrowed!()
    buf = Vector{UInt64}(undef, 64)
    while true
        n = Int(RustCrate.drain_dlpack_notifications(buf))
        n == 0 && break
        lock(_BORROWED_LOCK) do
            for i in 1:n
                delete!(_BORROWED_OWNERS, buf[i])
            end
        end
    end
    return nothing
end

"""
    Tenferro.synchronize_borrowed!()

Synchronize the CUDA engine and runtime so that completed reads of borrowed CUDA.jl
allocations release their tenferro ownership, then drop the corresponding Julia GC roots.
Borrowed allocations are read-only while any tenferro value refers to them, so call this
after dropping those values and before writing to the CUDA.jl array in place. Gradient calls
through DifferentiationInterface close their context and call this automatically; call it
yourself after using a borrowed [`Tenferro.EagerTensor`](@ref) directly.
"""
function synchronize_borrowed!()
    RustCall.result_to_exception(RustCrate.synchronize_device())
    _drain_borrowed!()
    return nothing
end


# Device pointer and byte length of a contiguous GPU array, or `nothing`.
function _device_buffer(x::AbstractGPUArray)
    try
        p = pointer(x)
        p === nothing && return nothing
        return (UInt(p), length(x) * sizeof(eltype(x)))
    catch
        return nothing
    end
end

# Column-major contiguous without gaps (the device copy assumes this layout).
function _is_contiguous_array(x)
    expected = 1
    for (dim, stride) in enumerate(strides(x))
        stride == expected || return false
        expected *= size(x, dim)
    end
    return true
end

# Try importing a contiguous CUDA array as a read-only borrowed leaf through DLPack. Returns
# the node id, or `-1` on rejection (the caller falls back to the device-to-device copy).
function _try_borrow_device(graph, call, ptr::UInt64, dims, x, kind)
    _drain_borrowed!()
    token = _register_borrowed(x)
    id = try
        RustCall.result_to_exception(_rust_call(graph, call, ptr, dims, kind, token))
    catch
        -1
    end
    id >= 0 && return id
    # The Rust side queues the token on failures before import; a failure after import
    # leaves the descriptor to the runtime, whose deleter notifies later.
    _drain_borrowed!()
    return -1
end

# A new array filled by `f(bytes)`. Every bridge writer (`encode` on the Rust side) checks the
# length and overwrites the whole buffer, or fails before the array is returned, so the array
# is not initialized first (zeroing it cost about 15–20 µs of an MNIST MLP step).
function _read_array(f, ::Type{T}, dims) where {T}
    out = Array{T}(undef, dims)
    f(_bytes(out))
    return out
end

# Whether the device came from the environment or `set_device!` (then GPU arrays
# do not switch it implicitly).
const _DEVICE_EXPLICIT = Ref(false)

# Load the system CUDA driver before CUDA.jl can load its bundled one. cudarc
# resolves `libcuda.so.1` by name, and a process where CUDA.jl loaded its bundled
# driver first fails tenferro's driver probe.
function _preload_cuda_driver()
    try
        Libdl.dlopen("libcuda.so.1", Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
    catch
        # No driver on this host: CPU use is unaffected.
    end
    return nothing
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

# CUDA libraries from Julia artifacts (see TenferroCUDAExt).
#
# `dlopen`ing them with `RTLD_GLOBAL` registers the CUDA 12 sonames cudarc looks up
# by name (libcudart.so.12, libnvrtc.so.12); the explicit TENFERRO_*_PATH variables
# cover the libraries tenferro loads by path.
# Directories of common CUDA installations: the CUDA toolkit, pip packages
# (`nvidia-*-cu12`), and the user-local library directory.
function _cuda_library_dirs()
    dirs = String[]
    for key in ("CUDA_PATH", "CUDA_HOME")
        root = get(ENV, key, "")
        isempty(root) || append!(dirs, (joinpath(root, "lib64"), joinpath(root, "lib")))
    end
    for root in readdir("/usr/local"; join = true)
        occursin(r"^cuda", basename(root)) || continue
        append!(dirs, (joinpath(root, "lib64"), joinpath(root, "lib")))
    end
    for python in ("python3.13", "python3.12", "python3.11", "python3.10")
        base = joinpath(homedir(), ".local", "lib", python, "site-packages", "nvidia")
        isdir(base) || continue
        for package in readdir(base; join = true)
            lib = joinpath(package, "lib")
            isdir(lib) && push!(dirs, lib)
        end
    end
    append!(dirs, [
        joinpath(homedir(), ".local", "lib"),
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
    ])
    return unique(filter(isdir, dirs))
end

function _cutensor_library_dirs()
    dirs = String[]
    for root in readdir("/usr/local"; join = true)
        occursin(r"^cuda", basename(root)) || continue
        push!(dirs, joinpath(root, "lib64"))
    end
    append!(dirs, [
        "/usr/lib/x86_64-linux-gnu/libcutensor/12",
        "/usr/lib/x86_64-linux-gnu/libcutensor/11",
        joinpath(homedir(), ".local", "lib", "libcutensor", "12"),
        joinpath(homedir(), ".local", "lib"),
    ])
    return unique(filter(isdir, dirs))
end

# `libfoo.so` or its first versioned sibling `libfoo.so.12`.
function _library_in(dirs, name)
    for dir in dirs
        path = joinpath(dir, name)
        isfile(path) && return path
        for entry in readdir(dir)
            startswith(entry, name) && isfile(joinpath(dir, entry)) && return joinpath(dir, entry)
        end
    end
    return nothing
end

# A lazy artifact from a JLL package, selected for a CUDA 12 platform. The JLL
# modules are deliberately not loaded (their `__init__` opens the libraries with
# RTLD_DEEPBIND, which gives cuTENSOR a different cuBLAS instance).
const _JLL_UUIDS = Dict(
    "CUDA_Runtime_jll" => Base.UUID("76a88914-d11a-5bdc-97e0-2f5a05c973a2"),
    "CUDA_Compiler_jll" => Base.UUID("d1e2174e-dfdc-576e-b43e-73b79eb1aca8"),
    "CUTENSOR_jll" => Base.UUID("35b6c64b-1ee1-5834-92a3-3f624899209a"),
)

function _jll_artifact_dir(package, artifact, cuda_versions)
    uuid = get(_JLL_UUIDS, package, nothing)
    uuid === nothing && return nothing
    path = Base.locate_package(Base.PkgId(uuid, package))
    path === nothing && return nothing
    toml = joinpath(dirname(dirname(path)), "Artifacts.toml")
    isfile(toml) || return nothing
    host = Base.BinaryPlatforms.HostPlatform()
    for cuda in cuda_versions
        platform = Base.BinaryPlatforms.Platform(
            Base.BinaryPlatforms.arch(host), Base.BinaryPlatforms.os(host); cuda, libc = "glibc"
        )
        hash = try
            Artifacts.artifact_hash(artifact, toml; platform)
        catch
            nothing
        end
        hash === nothing && continue
        return try
            LazyArtifacts.ensure_artifact_installed(artifact, toml; platform)
        catch
            Artifacts.artifact_path(hash)
        end
    end
    return nothing
end

# CUDA libraries from the JLL artifacts (no toolkit or pip install needed).
function _jll_cuda_paths()
    cuda = _jll_artifact_dir(
        "CUDA_Runtime_jll", "CUDA_Runtime", ("12.8", "12.9", "12.6", "12.5", "12.0")
    )
    compiler = _jll_artifact_dir(
        "CUDA_Compiler_jll", "CUDA_Compiler", ("12.8", "12.9", "12.6", "12.5", "12.0")
    )
    cutensor = _jll_artifact_dir("CUTENSOR_jll", "CUTENSOR", ("12.0",))
    lib(path, name) = path === nothing ? nothing : _library_in([joinpath(path, "lib")], name)
    return (;
        cudart=lib(cuda, "libcudart.so"),
        nvrtc=lib(compiler, "libnvrtc.so"),
        nvrtc_builtins=lib(compiler, "libnvrtc-builtins.so"),
        nvjitlink=lib(compiler, "libnvJitLink.so"),
        cublas=lib(cuda, "libcublas.so"),
        cublaslt=lib(cuda, "libcublasLt.so"),
        cusolver=lib(cuda, "libcusolver.so"),
        cusparse=lib(cuda, "libcusparse.so"),
        cufft=lib(cuda, "libcufft.so"),
        cutensor=lib(cutensor, "libcutensor.so"),
    )
end

const _CUDA_SETUP = Ref(false)

"""
    Tenferro.setup_cuda!(; force=false) -> NamedTuple

Locate the CUDA runtime, cuBLAS, cuSOLVER, cuFFT, NVRTC and cuTENSOR from common
installations (the CUDA toolkit, `nvidia-*-cu12` pip packages, and
`~/.local/lib`) and configure the loader tenferro-rs uses. Explicit
`TENFERRO_*_PATH` environment variables win. Called automatically when the CUDA
device is selected; returns the paths it found (`nothing` for a missing library).
"""
function setup_cuda!(; force::Bool=false)
    (force || !_CUDA_SETUP[]) || return _cuda_paths()
    # The JLL artifacts are self-contained and version-matched; an installed
    # toolkit or pip package is the fallback.
    jll = _jll_cuda_paths()
    dirs = _cuda_library_dirs()
    cudart = _first(jll.cudart, _library_in(dirs, "libcudart.so"))
    nvrtc = _first(jll.nvrtc, _library_in(dirs, "libnvrtc.so"))
    nvrtc_builtins = _first(jll.nvrtc_builtins, _library_in(dirs, "libnvrtc-builtins.so"))
    nvjitlink = _first(jll.nvjitlink, _library_in(dirs, "libnvJitLink.so"))
    # An explicit path wins over the detected one.
    cublas = _first(get(ENV, "TENFERRO_CUBLAS_PATH", nothing), _first(jll.cublas, _library_in(dirs, "libcublas.so")))
    cublaslt = _first(jll.cublaslt, _library_in(dirs, "libcublasLt.so"))
    cusolver = _first(get(ENV, "TENFERRO_CUSOLVER_PATH", nothing), _first(jll.cusolver, _library_in(dirs, "libcusolver.so")))
    cusparse = _first(jll.cusparse, _library_in(dirs, "libcusparse.so"))
    cufft = _first(get(ENV, "TENFERRO_CUFFT_PATH", nothing), _first(jll.cufft, _library_in(dirs, "libcufft.so")))
    cutensor = _first(
        get(ENV, "TENFERRO_CUTENSOR_PATH", nothing),
        _first(jll.cutensor, _library_in(_cutensor_library_dirs(), "libcutensor.so")),
    )
    # cudarc resolves libcudart/libnvrtc by soname; RTLD_GLOBAL makes the loaded
    # copies visible to it. tenferro loads cuBLAS/cuSOLVER/cuFFT/cuTENSOR by path.
    for lib in (cudart, nvrtc, nvrtc_builtins, nvjitlink, cublas, cublaslt, cusolver, cusparse, cufft, cutensor)
        lib === nothing && continue
        try
            Libdl.dlopen(lib, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        catch
            # `set_device!` reports the typed failure when the library is needed.
        end
    end
    _env_default("TENFERRO_CUBLAS_PATH", cublas)
    _env_default("TENFERRO_CUSOLVER_PATH", cusolver)
    _env_default("TENFERRO_CUFFT_PATH", cufft)
    _env_default("TENFERRO_CUTENSOR_PATH", cutensor)
    _CUDA_SETUP[] = true
    return _cuda_paths()
end

_first(a, b) = a === nothing ? b : a

_env_default(key, value) = (value !== nothing && !haskey(ENV, key) && (ENV[key] = value); nothing)

_cuda_paths() = (;
    cudart=get(ENV, "TENFERRO_CUDART_PATH", nothing),
    nvrtc=nothing,
    cublas=get(ENV, "TENFERRO_CUBLAS_PATH", nothing),
    cusolver=get(ENV, "TENFERRO_CUSOLVER_PATH", nothing),
    cufft=get(ENV, "TENFERRO_CUFFT_PATH", nothing),
    cutensor=get(ENV, "TENFERRO_CUTENSOR_PATH", nothing),
)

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
    Tenferro.trim_cuda_pool!()

Release idle cached device memory held by the open CUDA runtime's allocator
(a no-op when no CUDA engine is open). Live allocations are unaffected. Useful
when sharing a GPU process with CUDA.jl under tenferro-rs's default VMM
caching allocator (`TENFERRO_CUDA_ALLOCATOR=vmm`); alternatively set
`TENFERRO_CUDA_ALLOCATOR=pool` before opening the CUDA engine.
"""
function trim_cuda_pool!()
    RustCall.result_to_exception(RustCrate.trim_cuda_pool())
    return nothing
end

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
    code < 0 || setup_cuda!()
    RustCall.result_to_exception(RustCrate.set_device(Int32(code)))
    _DEVICE_EXPLICIT[] = true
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
