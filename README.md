# Tenferro.jl

Tenferro.jl is an experimental Julia interface to [tenferro-rs](https://github.com/tensor4all/tenferro-rs). It uses RustCall.jl to run tensor operations and exposes tenferro-rs automatic differentiation through DifferentiationInterface.jl.

The bundled tenferro-rs submodule is pinned to the 0.17.0 release commit
(`d92ff483`, tagged `v0.17.0`). The Rust bridge uses its one-call-grammar
APIs and semantic-program AD APIs. It builds the `colmat`/`faer`-backed CPU
stack (`threadteam` 0.7) and the CUDA backend (`tenferro-gpu`); CUDA libraries
are loaded at run time and are not needed for CPU use.

## Setup

Julia 1.13 or later and Rust 1.96 or later are required. Initialize the tenferro-rs submodule, then instantiate and build the package:

```sh
git submodule update --init --recursive
julia --project -e 'using Pkg; Pkg.instantiate(; workspace=true); Pkg.build("Tenferro")'
```

The first load compiles the Rust dependencies if the build cache is missing. The Rust crate is in `deps/rust`; `deps/build.jl` can warm RustCall's build cache.

## Automatic differentiation

`AutoTenferro()` differentiates functions composed of supported Tenferro tensor operations. It uses tenferro-rs JVP and VJP transformations directly; it does not require Zygote or ChainRules rules.

```julia
using Tenferro, DifferentiationInterface

x = [1.0 2.0; 3.0 4.0]
f(x) = sum(x * x)

gradient(f, AutoTenferro(), x)
# [7.0 11.0; 9.0 13.0]
```

`pushforward` computes a Jacobian-vector product for each input tangent. `pullback` computes a vector-Jacobian product for each output cotangent. Both take an outer tuple of directions:

```julia
dx = ones(2, 2)
(dy,) = pushforward(a -> a * a, AutoTenferro(), x, (dx,))
# dy ≈ dx * x + x * dx

seed = ones(2, 2)
(dx_back,) = pullback(a -> a * a, AutoTenferro(), x, (seed,))
# dx_back ≈ seed * x' + x' * seed
```

For multiple active inputs, pass a tuple as the single DifferentiationInterface input. Each tangent or returned cotangent follows that input structure:

```julia
f(x, y) = x * y
y = [2.0 0.0; 0.0 3.0]
((dx, dy),) = pullback(args -> f(args...), AutoTenferro(), (x, y), (seed,))
# dx ≈ seed * y'; dy ≈ x' * seed

gx, gy = gradient(args -> sum(f(args...)), AutoTenferro(), (x, y))
```

`value_and_gradient`, `value_and_pullback` and `value_and_pushforward` also return the primal value, DifferentiationInterface `Constant` arguments are passed through undifferentiated, and the active input may be a nested `Tuple`/`NamedTuple` parameter tree (gradients keep its structure):

```julia
ps = (weight = [1.0 2.0; 3.0 4.0], bias = [0.5, -1.0])
loss(p, x) = sum(abs2.(p.weight * x .+ p.bias))
value, g = value_and_gradient(loss, AutoTenferro(), ps, Constant([1.0, 2.0]))
# g.weight, g.bias
```

Use `Tenferro.stopgrad(x)` (or `ChainRulesCore.ignore_derivatives(x)`) to block gradient flow. Eager scalar results (`EagerScalar`, for example from `sum(x)`) are read with `s[]`, `only(s)` or `Float64(s)`. `Tenferro.DifferentiableElement` is the union of differentiable element types (`Float32`, `Float64`, `ComplexF32`, `ComplexF64`).

Seeds and tangents must match the corresponding value's shape and element type. Complex cotangents use the real Hermitian inner-product convention; a complex scalar gradient is a VJP with seed `one(eltype(output))`. See the [autodiff guide](docs/src/autodiff.md) for details.

Supported differentiable inputs are arrays of `Float32`, `Float64`, `ComplexF32`, and `ComplexF64` on the CPU. On CUDA, `AbstractGPUArray` inputs (for example `CuArray`) are accepted and transferred through the host; see the CUDA section. Supported operations include arithmetic broadcast, comparisons and `ifelse` selection, elementwise mathematical functions, reductions (including `var`/`std`), shape, concatenation, slicing and integer-vector indexing operations, and selected linear algebra. See the [autodiff guide](docs/src/autodiff.md) for the current list and limitations.

Element types are converted with broadcasting, as in `Float32.(x)` or `Float64.(x .> 0)` (differentiable between floating-point and complex types). Conversions follow Julia: `Int64.(x)` and `Bool.(x)` throw `InexactError` on an eager tensor whose values are not exactly representable, and are rejected with an `ArgumentError` on a traced tensor; use `trunc.(Int64, x)`, `round.(Int64, x)` (ties to even), `floor.(Int64, x)`, `ceil.(Int64, x)` or `x .!= 0` instead. `trunc.`, `floor.`, `ceil.` and `round.` also round floating-point tensors, with a zero derivative. Inside a differentiated function, `Tenferro.constant(x, array)` creates a constant tensor in the context of `x` (`Tenferro.context(x)` returns that context), and plain arrays can be mixed with tensors in arithmetic and in `cat`/`hcat`/`vcat`. `vec`, `repeat`, `sum(f, x; dims)`-style mapped reductions, `count`/`any`/`all` and sums of `Bool` tensors, n-ary `max.`/`min.`/`+`/`*`, and `muladd.`/`fma.` are also supported.

Arbitrary Julia functions are supported only when their tensor operations are supported by Tenferro. Broadcasting any other function, including an anonymous function, throws an `ArgumentError` naming it; `(f ∘ g).(x...)` is expanded to `f.(g.(x...))`. Prepared calls and higher-order derivatives are not yet supported. Defining an `rrule` does not make an arbitrary Julia function traceable by `AutoTenferro()`.

## Performance

All tenferro-rs operations of a process run on one shared CPU engine, which keeps its buffer pool and kernel plan cache between calls. The engine is serial by default. Set `TENFERRO_NUM_THREADS=n` before the first operation, or call `Tenferro.set_num_threads(n)`, to run kernels on `n` worker threads. `Tenferro.num_threads()` reports the current count. Threaded kernels may round differently from serial ones.

All eager contexts share one runtime whose compiled derivative programs persist across calls (bounded by tenferro-ad's cache limits), and gradients for all inputs come from one reverse pass. Repeated `gradient` calls on the same computation and shapes therefore compile it only once.

Medians for one MNIST training step (`TenferroLux.withgradient`, batch 128, Float32; the MLP is 784→128→64→10, the CNN has two conv/max-pool layers), with bitwise identical results:

| Step | before (44aac49) | now, serial | 4 threads | Zygote |
|:--|--:|--:|--:|--:|
| MLP, `AutoTenferro` | 24.9 ms | 3.3 ms | 3.4 ms | 0.65 ms |
| MLP, `AutoTenferroTraced` | 23.1 ms | 4.9 ms | 4.4 ms | |
| CNN, `AutoTenferro` | 246 ms | 71 ms | 47 ms | 30 ms |
| CNN, `AutoTenferroTraced` | 273 ms | 71 ms | 41 ms | |

See the [performance guide](docs/src/performance.md) for micro benchmarks and the cost of each call.

## CUDA

The eager backend can run on an NVIDIA GPU. Select the device before creating any
tensor, either with the environment variable or from Julia:

```sh
TENFERRO_DEVICE=cuda julia --project   # cuda:N selects a device by ordinal
```

```julia
using Tenferro
Tenferro.set_device!(:cuda)      # or set_device!(:cuda, 1)
Tenferro.device()                # :cuda
Tenferro.cuda_device_count()     # devices reported by the driver
Tenferro.set_device!(:cpu)       # back to the CPU
```

The engine uses tenferro-rs's CUDA backend (CUDA 12.6.2 or later, cuBLAS,
cuSOLVER, cuFFT and cuTENSOR 2.x). Its libraries are found automatically:
`Tenferro.setup_cuda!` uses the CUDA JLL artifacts (`CUDA_Runtime_jll`,
`CUDA_Compiler_jll`, `CUTENSOR_jll`), which are downloaded on first GPU use, and
falls back to an installed toolkit (`CUDA_PATH`, `/usr/local/cuda*`), the
`nvidia-*-cu12` pip packages and `~/.local/lib`. It is called for you when CUDA is
selected, so `TENFERRO_DEVICE=cuda` is enough: no `LD_LIBRARY_PATH`, no manual
cuTENSOR. Only non-standard installations need explicit `TENFERRO_CUTENSOR_PATH`,
`TENFERRO_CUBLAS_PATH`, `TENFERRO_CUSOLVER_PATH` and `TENFERRO_CUFFT_PATH`
variables. `Tenferro.cuda_available()` probes the driver without opening an engine.

CUDA.jl is not required. It does not ship cuTENSOR, which the CUDA backend needs,
and its JLL wrappers open the CUDA libraries with `RTLD_DEEPBIND`, which gives
cuTENSOR a different cuBLAS instance from the engine's. Tenferro reads the same
JLL artifacts directly, without loading the wrappers. CUDA.jl can share the
process: load Tenferro before CUDA.jl, or make CUDA.jl use the system driver
instead of its bundled one, once:

```julia
using Pkg
Pkg.add("CUDA_Driver_jll")   # must be a direct dependency for the preference to apply
Pkg.set_preferences!("CUDA_Driver_jll", "compat" => false)
# restart Julia; any load order now works
```

Two drivers in one process (the bundled one and the system one) break tenferro's
driver probe, so the preference keeps CUDA.jl on the system driver. **This is a
one-time setting per project**: it is stored in the project's
`LocalPreferences.toml`, not globally, so each project that loads CUDA.jl before
Tenferro needs it once. Projects that load Tenferro first do not need it.

Eager tensors are uploaded when a leaf is created from a host Julia array and
values or gradients are downloaded when they are read back with `Array` (or a
scalar's `[]`). CUDA.jl `CuArray`s can instead be borrowed read-only through
DLPack with no copy and no device allocation (see below), so GPU-resident
parameters and inputs stay in place. Float32 is the practical choice (the RTX
3060, for example, runs Float64 at 1/64 of its Float32 rate).

`AbstractGPUArray` inputs (for example, CUDA.jl's `CuArray`) are accepted and
select the CUDA backend automatically when no device was chosen explicitly.
A contiguous CUDA array on the selected device and primary context is imported
as a read-only borrowed leaf through DLPack 1.x (no host round trip, no D2D
copy, no fresh allocation); gradients and tensor-valued states are copied back
device-to-device, and non-contiguous views, other devices and other GPU backends
fall back to the device copy or host path. `Tenferro.transfer_stats()` reports
`borrowed_inputs` and the device/host counts. Because tenferro cannot observe a
write to a borrowed allocation, it is read-only while a tenferro value refers
to it. Gradient calls through DifferentiationInterface release and synchronize
borrowed arrays before returning, so an optimizer can update the `CuArray`s in
place; after using a borrowed `EagerTensor` directly, drop it and call
`Tenferro.synchronize_borrowed!()` first. Load Tenferro before CUDA.jl, or disable
CUDA.jl's bundled driver with the `CUDA_Driver_jll` preference above; otherwise
the device probe fails (Tenferro warns with the exact commands when it sees
CUDA.jl already loaded).

The bridge's fused dense, cross-entropy, ReLU and sliding-window kernels are
CPU-only. On CUDA the same operations are composed from core operations
(`dot_general`, slicing, reductions, elementwise broadcasts), so they stay
differentiable; `Tenferro.dense` and `Tenferro.logitcrossentropy` dispatch to
those compositions automatically, while `sigmoid`, `swish`, `softplus`,
`gelu_erf` and `gelu_tanh` run directly through tenferro-rs on CUDA as well.
CUDA defaults to tenferro-rs's coalescing VMM caching allocator (`vmm`), which
retains freed device blocks for reuse; call `Tenferro.trim_cuda_pool!()` to
release idle cached memory when sharing a GPU with CUDA.jl, or set
`TENFERRO_CUDA_ALLOCATOR=pool` before opening the CUDA engine.
`AutoTenferroTraced()` is not supported on CUDA yet and throws an
`ArgumentError`.

## Tensor types

Detailed axis, dtype, domain, ownership, and factorization contracts are in the
[operation guide](docs/src/operations.md).

- `TypedTensor(array)` wraps CPU tensor storage and implements Julia's `AbstractArray` interface. Conversion to and from Julia arrays copies the data. Supported element types are `Float32`, `Float64`, `Int32`, `Int64`, `Bool`, `ComplexF32`, and `ComplexF64`; arbitrary `Number` subtypes are not implicitly converted.
- `EagerTensor(ctx, array)` executes operations eagerly in a shared `EagerContext` and records them for tenferro-rs AD. Tensors used in an operation must belong to the same context.
- `TracedTensor(ctx, array)` builds a graph in a `TracedContext`. `AutoTenferroTraced()` exposes gradients, pushforwards and pullbacks using traced graph transformations. Prepared execution and symbolic inputs are not yet exposed.

```julia
ctx = EagerContext()
a = EagerTensor(ctx, [1.0 2.0; 3.0 4.0])
b = EagerTensor(ctx, ones(2, 2))
Array(a + b)
```

## Optional ChainRules extension

Loading `ChainRulesCore` together with Tenferro activates the `TenferroChainRulesCoreExt` package extension. It provides first-order `rrule`s for `+`, `-`, matrix `*`, and `sum` on `EagerTensor`:

```julia
using Tenferro, ChainRulesCore

ctx = EagerContext()
x = EagerTensor(ctx, [1.0 2.0; 3.0 4.0])
output, back = rrule(*, x, x)
_, dx1, dx2 = back(EagerTensor(ctx, ones(2, 2)))
```

The pullbacks return `EagerTensor` cotangents. Compatibility with a particular external AD engine is not guaranteed. This extension is separate from Tenferro's own `AutoTenferro()` backend.

## Optional NNlib extension

Loading NNlib.jl together with Tenferro activates the `TenferroNNlibExt` package extension, so the NNlib operations that Lux.jl layers use work on `EagerTensor` and `TracedTensor` and can be differentiated by `AutoTenferro()` and `AutoTenferroTraced()`:

- activation broadcasts such as `relu.(x)`, `gelu.(x)`, `swish.(x)`, `sigmoid.(x)`, `softplus.(x)` and `leakyrelu.(x, 0.2)`, plus `NNlib.fast_act(f, x)`. Derivatives at kinks follow NNlib's ChainRules (for example `relu'(0) == 0`);
- `softmax`, `logsoftmax` and `logsumexp` with `dims`;
- `batched_mul` (`⊠`), `batched_transpose` and `batched_adjoint`;
- `pad_zeros` and `pad_constant`;
- `conv` (stride, asymmetric padding, dilation, groups, `flipped`), `depthwiseconv`, `∇conv_data` (transposed convolution) and `∇conv_filter` with 1-3 spatial dimensions;
- `maxpool` (gradients go to the first maximum of each window, like NNlib), `meanpool` and `lpnormpool` with `PoolDims` or keywords, including what Lux's global and adaptive pooling layers call;
- `upsample_nearest`, `upsample_linear`/`upsample_bilinear`/`upsample_trilinear` (both `align_corners`) and `pixel_shuffle`;
- `gather` and `scatter` (`+`, `-`, `mean`).

```julia
using Tenferro, NNlib, DifferentiationInterface

layer(p, x) = sum(softmax(relu.(p.W * x .+ p.b); dims=1) .* [1.0, 2.0])
ps = (W = [1.0 -2.0; 0.5 1.5], b = [0.1, -0.3])
value, g = value_and_gradient(layer, AutoTenferro(), ps, Constant([1.0, 2.0]))
```

```julia
x = randn(Float32, 28, 28, 1, 8)
cnn(w) = sum(maxpool(relu.(conv(x, w; pad=1)), (2, 2)))
g = gradient(cnn, AutoTenferroTraced(), randn(Float32, 3, 3, 1, 4))
```

Normalization layers and dropout are not yet provided.

## Optional Functors extension

Loading Functors.jl activates `TenferroFunctorsExt`, which declares `EagerTensor`, `TracedTensor` and eager scalars as Functors.jl leaves, so `fmap` and `fleaves` over parameter trees (as Lux and Optimisers.jl use them) treat each tensor as one value.

## Tests and documentation

Run the test suite with `julia --project -e 'using Pkg; Pkg.test(; test_args=["--jobs=2"])'`. Tests use ParallelTestRunner, Aqua, JET, FiniteDiff, NNlib, and Functors. The opt-in CUDA tests need the libraries from the CUDA section and a device:

```sh
TENFERRO_TEST_CUDA=1 julia --project=test test/cuda.jl
```

Build the DocumenterVitepress documentation locally with:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate(; workspace=true)'
julia --project=docs docs/make.jl
```

Serve `docs/build/1` over HTTP to preview the generated site.

CI publishes the documentation to the `gh-pages` branch after tests and the
documentation build pass on `main`. The [development documentation](https://atelierarith.github.io/Tenferro.jl/dev/)
tracks `main`; pull requests only build the documentation. In **Settings → Pages**,
select **Deploy from a branch**, branch **gh-pages**, and folder **/ (root)**.
Deployment authenticates with the repository's `DOCUMENTER_KEY` secret and its
write-enabled deploy key so each push triggers a Pages update.
