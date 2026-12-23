//! The process-wide execution engine shared by every bridge call.
//!
//! One engine owns the buffer pool that recycles outputs, the kernel plan cache
//! and (on the CPU) a worker pool. Building one per call threw all of that away,
//! so every call borrows this one engine instead. Calls from different Julia
//! threads serialize on the engine lock.
//!
//! The process has one CPU engine and at most one CUDA engine. `TENFERRO_DEVICE`
//! (or [`set_device`]) selects which one operations use. The CUDA engine is
//! opened once and kept when the CPU is selected again: the shared eager runtime
//! registers it under one engine id, so re-opening it would leave the runtime
//! pointing at the previous allocation domain.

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

struct CudaSlot {
    ordinal: i32,
    engine: tenferro_gpu::cuda::CudaEngine,
}

struct Shared {
    cpu: CpuEngine,
    /// The CPU thread count the engine was built with.
    threads: usize,
    /// The CUDA engine, opened on first use and kept across CPU selections.
    cuda: Option<CudaSlot>,
    /// The device operations currently use: `-1` (CPU) or a CUDA ordinal.
    device: i32,
    /// The runtime and prepared programs of traced evaluations (CPU only).
    programs: TracedPrograms,
}

static ENGINE: Mutex<Option<Shared>> = Mutex::new(None);

/// A borrow of the selected engine.
pub enum EngineRef<'a> {
    Cpu(&'a mut CpuEngine),
    Cuda(&'a mut tenferro_gpu::cuda::CudaEngine),
}

impl EngineRef<'_> {
    /// Borrow the runtime execution-engine interface used by eager AD.
    pub fn as_exec(&mut self) -> &mut dyn ExecutionEngine {
        match self {
            EngineRef::Cpu(engine) => *engine,
            EngineRef::Cuda(engine) => *engine,
        }
    }

    /// Borrow the tensor backend used by value materialization.
    pub fn as_tensor_engine(&mut self) -> &mut dyn tenferro_tensor::Engine {
        match self {
            EngineRef::Cpu(engine) => *engine,
            EngineRef::Cuda(engine) => *engine,
        }
    }

    /// Whether this engine executes on a CUDA device.
    pub fn is_cuda(&self) -> bool {
        matches!(self, EngineRef::Cuda(_))
    }

    /// Copy a host tensor to this engine's device (a no-op on the CPU).
    pub fn upload(&mut self, tensor: Tensor) -> Result<Tensor, String> {
        match self {
            EngineRef::Cpu(_) => Ok(tensor),
            EngineRef::Cuda(engine) => {
                tenferro_gpu::cuda::upload_tensor(engine.runtime(), &tensor).map_err(|err| err.to_string())
            }
        }
    }

    /// Copy a device tensor back to the host (a no-op on the CPU).
    pub fn download(&mut self, tensor: Tensor) -> Result<Tensor, String> {
        match self {
            EngineRef::Cpu(_) => Ok(tensor),
            EngineRef::Cuda(engine) => {
                tenferro_gpu::cuda::download_tensor(engine.runtime(), &tensor).map_err(|err| err.to_string())
            }
        }
    }
}

impl Shared {
    fn new(threads: usize) -> Self {
        Self {
            cpu: build_cpu(threads),
            threads,
            cuda: None,
            device: CPU,
            programs: TracedPrograms::default(),
        }
    }

    /// Open the CUDA engine for `ordinal`, unless that device is already open.
    ///
    /// The eager runtime registers one CUDA engine id, so a second device in the
    /// same process would share an allocation domain with the first; reject it
    /// rather than mixing device memory.
    fn open_cuda(&mut self, ordinal: i32) -> Result<(), String> {
        if let Some(slot) = &self.cuda {
            return if slot.ordinal == ordinal {
                Ok(())
            } else {
                Err(format!(
                    "CUDA device {} is already open; a process can use one CUDA device (restart to change it)",
                    slot.ordinal
                ))
            };
        }
        let devices = tenferro_gpu::cuda::cuda_devices().map_err(|err| err.to_string())?;
        let info = devices.get(ordinal as usize).ok_or_else(|| {
            format!(
                "CUDA device {ordinal} does not exist ({} available)",
                devices.len()
            )
        })?;
        let engine = tenferro_gpu::cuda::CudaEngine::open(info.id()).map_err(|err| err.to_string())?;
        self.cuda = Some(CudaSlot { ordinal, engine });
        Ok(())
    }
}

fn build_cpu(threads: usize) -> CpuEngine {
    let pool = (threads > 1)
        .then(|| tenferro_cpu::Pool::builder().threads(threads).build().ok())
        .flatten();
    pool.map_or_else(CpuEngine::serial, CpuEngine::new)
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

/// Request `threads` workers; the CPU engine is rebuilt on its next use.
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

/// Select the process-wide device (`-1` CPU, `>= 0` a CUDA ordinal).
///
/// The CUDA engine is opened eagerly, so a missing driver, runtime library or
/// device is reported here rather than on the first tensor operation.
pub fn set_device(device: i32) -> Result<i32, String> {
    let mut guard = ENGINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let threads = requested_threads();
    let shared = guard.get_or_insert_with(|| Shared::new(threads));
    if device >= 0 {
        shared.open_cuda(device)?;
    }
    shared.device = device;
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

/// Release idle cached pages held by the open CUDA runtime's allocator.
///
/// A no-op when no CUDA engine has been opened. Useful when sharing a GPU
/// process with CUDA.jl under the default VMM caching allocator (`vmm`).
pub fn trim_cuda_pool() -> Result<(), String> {
    let guard = ENGINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(shared) = guard.as_ref() {
        if let Some(slot) = shared.cuda.as_ref() {
            slot.engine
                .runtime()
                .trim_pool(0)
                .map_err(|err| err.to_string())?;
        }
    }
    Ok(())
}

/// Run `f` with exclusive access to the selected engine.
pub fn with_backend<R>(f: impl FnOnce(&mut EngineRef<'_>) -> R) -> R {
    let mut guard = ENGINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let threads = requested_threads();
    let device = requested_device();
    let shared = guard.get_or_insert_with(|| Shared::new(threads));
    if shared.cpu.is_broken() || shared.threads != threads {
        shared.cpu = build_cpu(threads);
        shared.threads = threads;
    }
    if device >= 0 {
        shared.open_cuda(device).unwrap_or_else(|error| {
            panic!("tenferro: cannot use CUDA device {device}: {error}")
        });
    }
    shared.device = device;
    if device == CPU {
        f(&mut EngineRef::Cpu(&mut shared.cpu))
    } else {
        let slot = shared.cuda.as_mut().expect("the CUDA engine was just opened");
        f(&mut EngineRef::Cuda(&mut slot.engine))
    }
}

/// Run `f` with the shared CPU engine and its traced-program cache.
///
/// Traced graphs are compiled for the CPU engine; a CUDA device returns an error
/// instead of silently running the program on the host.
pub fn with_engine_programs<R>(f: impl FnOnce(&mut CpuEngine, &mut TracedPrograms) -> R) -> Result<R, String> {
    let mut guard = ENGINE.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let threads = requested_threads();
    if requested_device() != CPU {
        return Err("the traced backend is not supported on CUDA yet; use AutoTenferro()".into());
    }
    let shared = guard.get_or_insert_with(|| Shared::new(threads));
    if shared.cpu.is_broken() || shared.threads != threads {
        shared.cpu = build_cpu(threads);
        shared.threads = threads;
    }
    Ok(f(&mut shared.cpu, &mut shared.programs))
}

/// Synchronize the selected engine and complete pending device work and foreign releases.
pub fn synchronize() -> Result<(), String> {
    with_backend(|engine| match engine {
        EngineRef::Cpu(_) => Ok(()),
        EngineRef::Cuda(engine) => {
            engine.synchronize().map_err(|err| err.to_string())?;
            engine.runtime().synchronize().map_err(|err| err.to_string())?;
            Ok(())
        }
    })
}

/// The number of worker threads of the shared engine (1 on CUDA).
pub fn engine_threads() -> usize {
    with_backend(|engine| match engine {
        EngineRef::Cpu(engine) => engine.num_threads(),
        EngineRef::Cuda(_) => 1,
    })
}
