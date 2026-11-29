//! The process-wide execution engine shared by every bridge call.
//!
//! One engine owns the buffer pool that recycles outputs, the kernel plan cache
//! and (on the CPU) a worker pool. Building one per call threw all of that away,
//! so every call borrows this one engine instead. Calls from different Julia
//! threads serialize on the engine lock.
//!
//! The engine is either a [`CpuEngine`] or a CUDA [`CudaEngine`]. The device is
//! process-wide (like the engine itself): it is read from `TENFERRO_DEVICE` on
//! first use, or set explicitly with [`set_device`]. Tensors must belong to the
//! device they are executed on, so a device switch after tensors exist is not
//! safe; the old engine is intentionally leaked instead of freed while its
//! device allocations may still be referenced.

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::Mutex;

use tenferro_cpu::CpuEngine;
use tenferro_runtime::ExecutionEngine;
use tenferro_tensor::Tensor;

use crate::traced_cache::TracedPrograms;

/// Device code of the CPU.
const CPU: i32 = -1;
/// `REQUESTED_DEVICE` before the environment has been read.
const UNSET: i32 = i32::MIN;

/// Worker threads requested by the caller; `0` means "not set yet".
static REQUESTED_THREADS: AtomicUsize = AtomicUsize::new(0);
/// Device requested by the caller (`UNSET` until the environment is read).
static REQUESTED_DEVICE: AtomicI32 = AtomicI32::new(UNSET);

struct Shared {
    engine: Engine,
    /// The CPU thread count this engine was requested with (CUDA ignores it).
    requested: usize,
    /// The device this engine was opened on: `-1` (CPU) or a CUDA ordinal.
    device: i32,
    /// The runtime and prepared programs of traced evaluations on this engine.
    programs: TracedPrograms,
}

static ENGINE: Mutex<Option<Shared>> = Mutex::new(None);

/// The CPU engine or a CUDA engine, behind one borrow.
pub enum Engine {
    Cpu(CpuEngine),
    Cuda(tenferro_gpu::cuda::CudaEngine),
}

impl Engine {
    /// Whether this engine executes on a CUDA device.
    pub fn is_cuda(&self) -> bool {
        matches!(self, Engine::Cuda(_))
    }

    /// Borrow the runtime execution-engine interface used by eager AD.
    pub fn as_exec(&mut self) -> &mut dyn ExecutionEngine {
        match self {
            Engine::Cpu(engine) => engine,
            Engine::Cuda(engine) => engine,
        }
    }

    /// Borrow the tensor backend used by value materialization.
    pub fn as_tensor_engine(&mut self) -> &mut dyn tenferro_tensor::Engine {
        match self {
            Engine::Cpu(engine) => engine,
            Engine::Cuda(engine) => engine,
        }
    }

    /// Copy a host tensor to this engine's device (a no-op on the CPU).
    pub fn upload(&mut self, tensor: Tensor) -> Result<Tensor, String> {
        match self {
            Engine::Cpu(_) => Ok(tensor),
            Engine::Cuda(engine) => {
                tenferro_gpu::cuda::upload_tensor(engine.runtime(), &tensor).map_err(|err| err.to_string())
            }
        }
    }

    /// Copy a device tensor back to the host (a no-op on the CPU).
    pub fn download(&mut self, tensor: Tensor) -> Result<Tensor, String> {
        match self {
            Engine::Cpu(_) => Ok(tensor),
            Engine::Cuda(engine) => {
                tenferro_gpu::cuda::download_tensor(engine.runtime(), &tensor).map_err(|err| err.to_string())
            }
        }
    }

    fn is_broken(&self) -> bool {
        match self {
            Engine::Cpu(engine) => engine.is_broken(),
            // `CudaEngine` reports a failure on the operation that hit it; keep using it.
            Engine::Cuda(_) => false,
        }
    }

    fn threads(&self) -> usize {
        match self {
            Engine::Cpu(engine) => engine.num_threads(),
            Engine::Cuda(_) => 1,
        }
    }
}

/// The thread count from `TENFERRO_NUM_THREADS`, or 1 (serial) when unset or invalid.
fn env_threads() -> usize {
    std::env::var("TENFERRO_NUM_THREADS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1)
}

/// The device from `TENFERRO_DEVICE`: `cpu` (default), `cuda`/`gpu` (device 0), or an
/// ordinal such as `cuda:1`.
fn env_device() -> i32 {
    match std::env::var("TENFERRO_DEVICE") {
        Ok(value) => parse_device(&value).unwrap_or_else(|error| {
            panic!("TENFERRO_DEVICE={value:?} is invalid: {error}")
        }),
        Err(_) => CPU,
    }
}

fn parse_device(value: &str) -> Result<i32, String> {
    let value = value.trim();
    match value {
        "" | "cpu" => Ok(CPU),
        "cuda" | "gpu" => Ok(0),
        other => {
            let ordinal = other
                .strip_prefix("cuda:")
                .or_else(|| other.strip_prefix("gpu:"))
                .unwrap_or(other);
            ordinal
                .parse::<i32>()
                .map_err(|_| "expected `cpu`, `cuda`, `cuda:N` or an ordinal".to_string())
                .and_then(|n| if n >= 0 { Ok(n) } else { Err("the ordinal must be nonnegative".to_string()) })
        }
    }
}

/// The thread count the next CPU engine is built with.
pub fn requested_threads() -> usize {
    match REQUESTED_THREADS.load(Ordering::Relaxed) {
        0 => {
            let threads = env_threads();
            // Keep an explicit request that raced with this first read.
            let _ = REQUESTED_THREADS.compare_exchange(0, threads, Ordering::Relaxed, Ordering::Relaxed);
            REQUESTED_THREADS.load(Ordering::Relaxed)
        }
        n => n,
    }
}

/// Request `threads` workers; the engine is rebuilt on its next use.
pub fn set_threads(threads: usize) {
    REQUESTED_THREADS.store(threads.max(1), Ordering::Relaxed);
}

/// The device the process uses: `-1` (CPU) or a CUDA ordinal.
pub fn requested_device() -> i32 {
    match REQUESTED_DEVICE.load(Ordering::Relaxed) {
        UNSET => {
            let device = env_device();
            let _ = REQUESTED_DEVICE.compare_exchange(UNSET, device, Ordering::Relaxed, Ordering::Relaxed);
            REQUESTED_DEVICE.load(Ordering::Relaxed)
        }
        device => device,
    }
}

/// Open an engine on `device`, or return a message naming what failed.
fn build(threads: usize, device: i32) -> Result<Shared, String> {
    let engine = if device == CPU {
        let pool = (threads > 1)
            .then(|| tenferro_cpu::Pool::builder().threads(threads).build().ok())
            .flatten();
        Engine::Cpu(pool.map_or_else(CpuEngine::serial, CpuEngine::new))
    } else {
        let devices = tenferro_gpu::cuda::cuda_devices().map_err(|err| err.to_string())?;
        let info = devices.get(device as usize).ok_or_else(|| {
            format!(
                "CUDA device {device} does not exist ({} available)",
                devices.len()
            )
        })?;
        Engine::Cuda(tenferro_gpu::cuda::CudaEngine::open(info.id()).map_err(|err| err.to_string())?)
    };
    Ok(Shared {
        engine,
        requested: threads,
        device,
        programs: TracedPrograms::default(),
    })
}

/// Select the process-wide device (`-1` CPU, `>= 0` a CUDA ordinal).
///
/// The engine is opened eagerly, so a missing driver, runtime library or device
/// is reported here rather than on the first tensor operation.
pub fn set_device(device: i32) -> Result<i32, String> {
    let shared = build(requested_threads(), device)?;
    let mut guard = ENGINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    // Never drop an engine whose device allocations may still be referenced by live
    // tensors: leak it on an explicit switch instead.
    if let Some(old) = guard.replace(shared) {
        std::mem::forget(old);
    }
    REQUESTED_DEVICE.store(device, Ordering::Relaxed);
    Ok(device)
}

/// The process-wide device (`-1` CPU, `>= 0` a CUDA ordinal).
pub fn device() -> i32 {
    requested_device()
}

/// The number of CUDA devices visible to the driver (`0` when CUDA is unavailable).
pub fn cuda_device_count() -> i32 {
    tenferro_gpu::cuda::cuda_devices().map(|devices| devices.len() as i32).unwrap_or(0)
}

/// Run `f` with exclusive access to the shared engine.
///
/// The engine is (re)built when it does not exist yet, when the requested device
/// or CPU thread count changed, or when an earlier CPU panic left it broken.
pub fn with_backend<R>(f: impl FnOnce(&mut Engine) -> R) -> R {
    let mut guard = ENGINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let threads = requested_threads();
    let device = requested_device();
    let stale = match guard.as_ref() {
        None => true,
        Some(shared) => {
            shared.device != device
                || (shared.device == CPU && (shared.engine.is_broken() || shared.requested != threads))
        }
    };
    if stale {
        let built = build(threads, device).unwrap_or_else(|error| {
            panic!("tenferro: cannot use device {device}: {error}")
        });
        *guard = Some(built);
    }
    let shared = guard.as_mut().expect("engine was just built");
    f(&mut shared.engine)
}

/// Run `f` with the shared CPU engine and its traced-program cache.
///
/// Traced graphs are compiled for the CPU engine; a CUDA device returns an error
/// instead of silently running the program on the host.
pub fn with_engine_programs<R>(f: impl FnOnce(&mut CpuEngine, &mut TracedPrograms) -> R) -> Result<R, String> {
    let mut guard = ENGINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let threads = requested_threads();
    let device = requested_device();
    if device != CPU {
        return Err("the traced backend is not supported on CUDA yet; use AutoTenferro()".into());
    }
    let stale = match guard.as_ref() {
        None => true,
        Some(shared) => shared.engine.is_broken() || shared.requested != threads,
    };
    if stale {
        let built = build(threads, CPU).expect("a CPU engine is always available");
        *guard = Some(built);
    }
    let shared = guard.as_mut().expect("engine was just built");
    match &mut shared.engine {
        Engine::Cpu(engine) => Ok(f(engine, &mut shared.programs)),
        Engine::Cuda(_) => Err("the traced backend is not supported on CUDA yet; use AutoTenferro()".into()),
    }
}

/// The number of worker threads of the shared engine (building it if needed).
pub fn engine_threads() -> usize {
    with_backend(|engine| engine.threads())
}
