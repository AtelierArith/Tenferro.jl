# AGENTS.md

Guidance for coding agents working on Tenferro.jl.

## What this repository is

Tenferro.jl is the Julia interface to [tenferro-rs](https://github.com/tensor4all/tenferro-rs).
`deps/rust` is a RustCall cdylib that owns the eager runtime and the process-wide CPU/CUDA
engines; `src/` exposes `EagerTensor`, `TracedTensor`, the DifferentiationInterface backends
(`AutoTenferro`, `AutoTenferroTraced`), and extensions for NNlib, Functors, ChainRulesCore and
SpecialFunctions. `extern/tenferro-rs` is the pinned v0.15.0 submodule.

## Layout

- `src/ffi.jl` — engine/device selection, `setup_cuda!`, RustCall helpers.
- `src/types.jl`, `src/operators.jl`, `src/interface.jl`, `src/arrayops.jl` — tensor types and
  the array/broadcast/linear-algebra surface.
- `src/autodiff.jl` — DI entry points, GPU-array detection, gradient array typing.
- `src/nnops.jl` — activations, softmax, padding, `dot_general`, window/conv/pool helpers.
- `ext/` — package extensions.
- `deps/rust/src/` — Rust bridge: `engine.rs` (CPU/CUDA engine and device selection),
  `lib.rs` (`EagerGraph`/`TracedGraph` FFI), `traced_cache.rs` (prepared traced programs), and
  the fused CPU kernels.
- `test/` — ParallelTestRunner files; `test/cuda.jl` is opt-in.

## Setup and builds

Julia 1.13+ and a Rust toolchain.

```sh
git submodule update --init --recursive
julia --project -e 'using Pkg; Pkg.instantiate(; workspace=true); Pkg.build("Tenferro")'
```

The first `using Tenferro` compiles `deps/rust` (minutes). For Rust edits, `cargo check` in
`deps/rust` is the fast loop; the next `using Tenferro` rebuilds the cdylib. After pulling a
new Tenferro checkout in a downstream project, run `Pkg.resolve()` so extensions resolve.

## Tests

- One CPU file: `julia --project=test test/<file>.jl` (the test project sources Tenferro from
  `..`).
- Full CPU suite: `julia --project -e 'using Pkg; Pkg.test(; test_args=["--jobs=2"])'`.
- CUDA: `TENFERRO_TEST_CUDA=1 julia --project=test test/cuda.jl`. It skips without the flag or
  a CUDA device. Keep the CPU path of every change covered by the CPU files.

## CUDA rules (non-obvious)

- The device is process-wide. `TENFERRO_DEVICE=cpu|cuda|cuda:N` or
  `Tenferro.set_device!`; select it before creating tensors. `__init__` reads the environment,
  preloads `libcuda.so.1`, and configures the loader when CUDA is selected.
- `Tenferro.setup_cuda!` uses the CUDA JLL artifacts (`CUDA_Runtime_jll`,
  `CUDA_Compiler_jll`, `CUTENSOR_jll`) by path, then falls back to a toolkit or `nvidia-*-cu12`
  pip install. Do **not** `import` the JLL wrapper modules: their `RTLD_DEEPBIND` loading
  gives cuTENSOR a different cuBLAS instance from the engine's and `cutensorCreate` fails.
  Read `Artifacts.toml` with `Artifacts.artifact_hash`/`LazyArtifacts` instead.
- Leaves are uploaded when created from a host array; values and gradients are downloaded on
  read. `AbstractGPUArray` leaves are accepted, auto-select CUDA when the device was not chosen
  explicitly, and gradients are returned in the input's array type (`similar` + `copyto!`).
  Contiguous CUDA arrays use the device-to-device path in `deps/rust` (`raw::alloc_output_uninit` +
  `copy_bytes`); non-contiguous views fall back to the host. `Tenferro.transfer_stats()` counts
  the paths. Zero-copy borrowing of a CUDA.jl allocation still needs a tenferro-rs API.
  Keep the `Array` fast paths allocation-free for host inputs.
- The bridge's fused dense, cross-entropy, ReLU and sliding-window kernels are CPU-only.
  `_native_kernels()` gates them; on CUDA the same operations are composed from core ops.
  `sigmoid`, `silu`, `softplus`, `gelu` and `gelu_tanh` run natively through tenferro-rs on
  both CPU and CUDA. Preserve differentiability and NNlib's kink conventions when adding a
  fallback.
- CUDA defaults to tenferro-rs's coalescing VMM caching allocator (`TENFERRO_CUDA_ALLOCATOR=vmm`),
  which retains freed blocks for reuse. When sharing a GPU process with CUDA.jl, call
  `Tenferro.trim_cuda_pool!()` to release idle cached pages, or set
  `TENFERRO_CUDA_ALLOCATOR=pool` before opening the CUDA engine.
- `AutoTenferroTraced()` is CPU-only and must keep throwing a clear `ArgumentError` on CUDA.
- CUDA.jl may share the process only when it uses the system driver: `CUDA_Driver_jll` as a
  direct dependency with the `compat = false` preference (once per project, in its
  `LocalPreferences.toml`), or Tenferro loaded first. Two drivers in one process break the
  probe. Never load the CUDA.jl JLL wrappers from Tenferro.

## Conventions

- Tensors are immutable; `similar` throws by design. Materialize with `Array(t)`/`copyto!`;
  Lux/LuxLib RNG helpers use host proxy arrays of the input size.
- Only lower operations Tenferro supports. Broadcasting an arbitrary closure throws; compose
  dotted operations instead.
- Keep `Float32` and `Float64` working; core ops also support complex types.
- Add a regression test in `test/` for every bridge/op change, and a CUDA case when the change
  touches the device path.
- Follow the surrounding style. No formatter is enforced; keep changes focused and document
  non-obvious device/lifetime behavior in comments.
