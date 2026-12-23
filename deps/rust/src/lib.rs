mod alloc;
mod dense_extension;
mod engine;
mod kernels;
mod rem_extension;
mod traced_cache;
mod relu_extension;
mod window_extension;
mod xent_extension;

use rustcall_julia_macros::julia;

/// Large blocks freed by one step are reused by the next (see `alloc`).
#[global_allocator]
static ALLOCATOR: alloc::CachingAlloc = alloc::CachingAlloc;

use std::sync::Mutex;

use tenferro_ad::{EagerRuntime, EagerSession, EagerTensor, Tensor};
use tenferro_gpu::cuda::dlpack::{
    DLDevice, DLDataType, DLPackVersion, DLTensor, DLManagedTensorVersioned, DlpackTensor,
    ReadyOn, DLPACK_FLAG_BITMASK_READ_ONLY, DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION,
    K_DL_COMPLEX, K_DL_CUDA, K_DL_FLOAT, K_DL_INT,
};

/// Tokens of borrowed DLPack owners whose deleter has run.
///
/// The deleter queues here instead of calling back into Julia or tenferro: it can run on any
/// host thread while tenferro's runtime lock is held. Julia drains this queue and drops its GC
/// roots on its own thread.
static DLPACK_NOTIFICATIONS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

fn queue_dlpack_notification(token: u64) {
    DLPACK_NOTIFICATIONS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(token);
}

/// What the DLPack deleter needs: the token of the Julia owner (the `CuArray`) and the axes the
/// descriptor points to, which must outlive the descriptor.
struct BridgeKeepalive {
    token: u64,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn dlpack_deleter(raw: *mut DLManagedTensorVersioned) {
    // SAFETY: `dlpack_descriptor` leaked both boxes, and tenferro calls the deleter once.
    let managed = unsafe { Box::from_raw(raw) };
    let keepalive = unsafe { Box::from_raw(managed.manager_ctx.cast::<BridgeKeepalive>()) };
    queue_dlpack_notification(keepalive.token);
}

/// Describe a CUDA.jl allocation as a read-only DLPack 1.x descriptor with explicit compact
/// column-major strides.
fn dlpack_descriptor(
    data: u64,
    shape: &[usize],
    kind: i32,
    token: u64,
    device: usize,
) -> FfiResult<DlpackTensor> {
    let (code, bits) = match kind {
        0 => (K_DL_FLOAT, 32),
        1 => (K_DL_FLOAT, 64),
        2 => (K_DL_INT, 32),
        3 => (K_DL_INT, 64),
        4 => (K_DL_COMPLEX, 64),
        5 => (K_DL_COMPLEX, 128),
        _ => return Err("unsupported element type for DLPack import".into()),
    };
    let shape: Vec<i64> = shape
        .iter()
        .map(|&extent| i64::try_from(extent).map_err(|_| "shape extent overflows i64"))
        .collect::<Result<_, _>>()?;
    let mut stride = 1i64;
    let mut strides = Vec::with_capacity(shape.len());
    for &extent in &shape {
        strides.push(stride);
        stride = stride
            .checked_mul(extent)
            .ok_or("compact column-major strides overflow i64")?;
    }
    let ndim = i32::try_from(shape.len()).map_err(|_| "rank overflows i32")?;
    let device_id = i32::try_from(device).map_err(|_| "CUDA device ordinal overflows i32")?;
    let mut keepalive = Box::new(BridgeKeepalive {
        token,
        shape,
        strides,
    });
    let dl_tensor = DLTensor {
        data: data as usize as *mut std::ffi::c_void,
        device: DLDevice {
            device_type: K_DL_CUDA,
            device_id,
        },
        ndim,
        dtype: DLDataType { code, bits, lanes: 1 },
        shape: keepalive.shape.as_mut_ptr(),
        strides: keepalive.strides.as_mut_ptr(),
        byte_offset: 0,
    };
    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion {
            major: DLPACK_MAJOR_VERSION,
            minor: DLPACK_MINOR_VERSION,
        },
        manager_ctx: Box::into_raw(keepalive).cast(),
        deleter: Some(dlpack_deleter),
        flags: DLPACK_FLAG_BITMASK_READ_ONLY,
        dl_tensor,
    });
    // SAFETY: `managed` is uniquely owned and its shape/strides live inside the keepalive
    // box freed by `dlpack_deleter`; the caller keeps the device memory alive through `token`.
    unsafe { DlpackTensor::from_raw(Box::into_raw(managed)) }.map_err(|err| err.to_string().into())
}

/// Import a CUDA.jl allocation as a borrowed device tensor of the selected runtime: no new
/// allocation and no copy. The producer is synchronized before the runtime reads it.
///
/// Once the descriptor is constructed, its deleter (or the runtime that retains the tensor)
/// is responsible for queueing `token` exactly when the allocation is released. Errors before
/// that queue `token` here, so the caller may drain the notification queue and drop its root
/// on either failure path.
fn borrowed_device_tensor(
    shape: &[usize],
    kind: i32,
    data: u64,
    token: u64,
) -> FfiResult<Tensor> {
    engine::with_backend(|be| {
        let engine::EngineRef::Cuda(engine) = be else {
            queue_dlpack_notification(token);
            return Err("DLPack import requires the CUDA backend".into());
        };
        let device = engine.runtime().device_ordinal();
        cuda_context_sync();
        let descriptor = match dlpack_descriptor(data, shape, kind, token, device) {
            Ok(descriptor) => descriptor,
            Err(error) => {
                queue_dlpack_notification(token);
                return Err(error);
            }
        };
        match engine.import_dlpack(descriptor, ReadyOn::synchronized()) {
            Ok((tensor, _lease)) => Ok(tensor),
            // Dropping `rejected` calls the descriptor's deleter, which queues `token`.
            Err(rejected) => Err(format!("DLPack import rejected: {}", rejected.error).into()),
        }
    })
}

/// Drain up to `out.len()` DLPack deleter notifications and return how many were written.
#[julia]
pub fn drain_dlpack_notifications(out: &mut [u64]) -> usize {
    let mut queue = DLPACK_NOTIFICATIONS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let n = queue.len().min(out.len());
    out[..n].copy_from_slice(&queue[..n]);
    queue.drain(..n);
    n
}

/// Synchronize the selected engine and complete pending foreign releases.
#[julia]
pub fn synchronize_device() -> Result<i32, String> {
    engine::synchronize()?;
    Ok(0)
}

/// CUDA runtime counters used to check the zero-copy path:
/// `[device allocations, live allocations, live foreign imports, launches]`.
#[julia]
pub fn cuda_runtime_stats(out: &mut [u64]) -> Result<i32, String> {
    if out.len() != 4 {
        return Err("runtime stats buffer must have four entries".into());
    }
    engine::with_backend(|be| -> Result<(), String> {
        match be {
            engine::EngineRef::Cpu(_) => out.fill(0),
            engine::EngineRef::Cuda(engine) => {
                let stats = engine.runtime().stats().map_err(|err| err.to_string())?;
                out[0] = stats.retirement.allocations;
                out[1] = stats.live_allocations as u64;
                out[2] = stats.foreign_live as u64;
                out[3] = stats.retirement.launches;
            }
        }
        Ok(())
    })?;
    Ok(0)
}

/// Run `f` in an eager session of `ctx` on the shared engine (CPU or CUDA).
fn eager_session<T, E: From<tenferro_ad::Error>>(
    ctx: &std::sync::Arc<EagerRuntime>,
    f: impl FnOnce(&mut EagerSession<'_>) -> Result<T, E>,
) -> Result<T, E> {
    engine::with_backend(|engine| ctx.with_eager_session(engine.as_exec(), f))
}

/// Import `tensor` (already on the shared engine's device) as a leaf.
///
/// A host tensor becomes a leaf without a session on the CPU; a device tensor
/// needs the engine, so CUDA leaves are created inside an eager session.
fn leaf_from(
    ctx: &std::sync::Arc<EagerRuntime>,
    tensor: Tensor,
    requires_grad: bool,
) -> FfiResult<EagerTensor> {
    if engine::with_backend(|engine| engine.is_cuda()) {
        Ok(eager_session(ctx, |session| {
            if requires_grad {
                session.variable_from(tensor)
            } else {
                session.constant_from(tensor)
            }
        })?)
    } else {
        Ok(if requires_grad {
            ctx.variable_from(tensor)?
        } else {
            ctx.constant_from(tensor)?
        })
    }
}

/// Run `f` in the CUDA engine's raw scope.
fn cuda_raw<R>(
    engine: &mut dyn tenferro_tensor::Engine,
    op: &'static str,
    f: impl FnOnce(&mut tenferro_gpu::cuda::raw::Session<'_>) -> tenferro_tensor::Result<R>,
) -> FfiResult<R> {
    let result = tenferro_gpu::cuda::raw::with_cuda_engine(engine, |cuda| cuda.with_raw(op, f))
        .ok_or_else(|| "the selected engine is not a CUDA engine".to_string())?;
    result.map_err(|error| error.to_string().into())
}

/// Barrier between CUDA.jl and the tenferro runtime. Both use the primary context;
/// a device-wide synchronize makes CUDA.jl's queued writes visible before the copy
/// and the copy visible before CUDA.jl reads the destination.
fn cuda_context_sync() {
    unsafe {
        tenferro_gpu::cuda::cudarc::driver::sys::cuCtxSynchronize();
    }
}

/// Copy a CUDA.jl allocation (`data`, `shape` × `kind`) into a fresh device tensor
/// of the selected runtime, on the GPU: no host round trip.
fn device_tensor(shape: &[usize], kind: i32, data: u64) -> FfiResult<Tensor> {
    if !(0..=6).contains(&kind) {
        return Err("unsupported element type".into());
    }
    engine::with_backend(|be| {
        let exec = be.as_tensor_engine();
        cuda_raw(exec, "tenferro device input", |session| {
            macro_rules! make {
                ($t:ty) => {{
                    let out = session.alloc_output_uninit::<$t>(shape)?;
                    cuda_context_sync();
                    // SAFETY: `copy_bytes` writes every byte of `out` on `session.stream()`
                    // before `cuda_context_sync` completes and `assume_init` exposes the tensor.
                    unsafe {
                        session.copy_bytes(
                            out.raw_ptr(),
                            data as usize as *const std::ffi::c_void,
                            out.byte_len(),
                            "tenferro device input",
                        )?;
                    }
                    cuda_context_sync();
                    let typed = unsafe { out.assume_init()? };
                    Ok(Tensor::from_typed(typed))
                }};
            }
            match kind {
                0 => make!(f32),
                1 => make!(f64),
                2 => make!(i32),
                3 => make!(i64),
                4 => make!(num_complex::Complex32),
                5 => make!(num_complex::Complex64),
                6 => make!(bool),
                _ => unreachable!(),
            }
        })
    })
}

/// Select the process-wide backend: `-1` is the CPU, `0` and above are CUDA
/// device ordinals. The engine is opened eagerly, so an unavailable device or
/// driver is reported here.
#[julia]
pub fn set_device(device: i32) -> Result<i32, String> {
    engine::set_device(device)
}

/// The process-wide backend: `-1` is the CPU, `0` and above are CUDA ordinals.
#[julia]
pub fn device() -> i32 {
    engine::device()
}

/// The number of CUDA devices visible to the driver (`0` when CUDA is unavailable).
#[julia]
pub fn cuda_device_count() -> i32 {
    engine::cuda_device_count()
}

/// Release idle cached pages held by the open CUDA runtime's allocator (no-op on CPU).
#[julia]
pub fn trim_cuda_pool() -> Result<i32, String> {
    engine::trim_cuda_pool().map(|()| 0)
}

/// Request `threads` CPU worker threads for tenferro-rs kernels (1 = serial).
#[julia]
pub fn set_num_threads(threads: usize) -> usize {
    engine::set_threads(threads);
    engine::engine_threads()
}

/// Run the dense kernels' GEMMs on the ILP64 Fortran `sgemm`/`dgemm` at these addresses
/// (Julia passes libblastrampoline's `sgemm_64_`/`dgemm_64_`; 0 selects the built-in GEMM).
/// Returns 1 when a BLAS `sgemm` was registered before the call, else 0.
#[julia]
pub fn set_blas_gemm(sgemm: usize, dgemm: usize) -> i32 {
    // SAFETY: Julia passes libblastrampoline's entry points, which have the Fortran ILP64
    // `?gemm` signature and live as long as the process, or 0.
    i32::from(unsafe { kernels::set_blas_gemm(sgemm, dgemm) })
}

/// The number of CPU worker threads tenferro-rs kernels run on.
#[julia]
pub fn num_threads() -> usize {
    engine::engine_threads()
}

type FfiResult<T> = Result<T, Box<dyn std::error::Error>>;

fn float_dtype(kind: i32) -> FfiResult<tenferro_ad::DType> {
    Ok(match kind {
        0 => tenferro_ad::DType::F32,
        1 => tenferro_ad::DType::F64,
        4 => tenferro_ad::DType::C32,
        5 => tenferro_ad::DType::C64,
        _ => return Err("unsupported promotion dtype".into()),
    })
}

/// Element types exchanged with Julia as native-endian bytes.
///
/// RustCall checks each byte slice's span and lifetime; decoding here checks
/// the length and never reinterprets bytes as a typed reference.
trait HostElement: Copy {
    const SIZE: usize;
    /// Every bit pattern of `SIZE` bytes is a valid value, so whole buffers can be copied
    /// as bytes.
    const PLAIN: bool;
    fn read(bytes: &[u8]) -> Self;
    fn write(self, out: &mut [u8]);
}

macro_rules! numeric_host_element {
    ($($ty:ty),*) => {$(
        impl HostElement for $ty {
            const SIZE: usize = std::mem::size_of::<$ty>();
            const PLAIN: bool = true;
            fn read(bytes: &[u8]) -> Self {
                <$ty>::from_ne_bytes(bytes.try_into().expect("element width"))
            }
            fn write(self, out: &mut [u8]) {
                out.copy_from_slice(&self.to_ne_bytes());
            }
        }
    )*};
}
numeric_host_element!(f32, f64, i32, i64);

impl HostElement for bool {
    const SIZE: usize = 1;
    const PLAIN: bool = false;
    fn read(bytes: &[u8]) -> Self {
        bytes[0] != 0
    }
    fn write(self, out: &mut [u8]) {
        out[0] = u8::from(self);
    }
}

// Julia's `Complex{T}` and `num_complex::Complex<T>` both store `re` then `im`.
impl<T: HostElement> HostElement for num_complex::Complex<T> {
    const SIZE: usize = 2 * T::SIZE;
    const PLAIN: bool = T::PLAIN;
    fn read(bytes: &[u8]) -> Self {
        num_complex::Complex::new(T::read(&bytes[..T::SIZE]), T::read(&bytes[T::SIZE..]))
    }
    fn write(self, out: &mut [u8]) {
        let (re, im) = out.split_at_mut(T::SIZE);
        self.re.write(re);
        self.im.write(im);
    }
}

fn element_count(shape: &[usize]) -> FfiResult<usize> {
    Ok(shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or("shape overflow")?)
}

fn decode<T: HostElement>(bytes: &[u8], len: usize) -> FfiResult<Vec<T>> {
    if len.checked_mul(T::SIZE) != Some(bytes.len()) {
        return Err("input buffer does not match the tensor shape".into());
    }
    if T::PLAIN && std::mem::size_of::<T>() == T::SIZE {
        let mut values = Vec::<T>::with_capacity(len);
        // SAFETY: `values` has room for `len` elements, i.e. `bytes.len()` bytes; every bit
        // pattern is a valid `T` (`PLAIN`), and the source is read as bytes, so its
        // alignment does not matter.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), values.as_mut_ptr().cast::<u8>(), bytes.len());
            values.set_len(len);
        }
        return Ok(values);
    }
    Ok(bytes.chunks_exact(T::SIZE).map(T::read).collect())
}

fn encode<T: HostElement>(values: &[T], out: &mut [u8]) -> FfiResult<()> {
    if values.len().checked_mul(T::SIZE) != Some(out.len()) {
        return Err("shape mismatch".into());
    }
    if T::PLAIN && std::mem::size_of::<T>() == T::SIZE {
        // SAFETY: `values` spans exactly `out.len()` bytes of plain values.
        let bytes = unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), out.len()) };
        out.copy_from_slice(bytes);
        return Ok(());
    }
    for (value, bytes) in values.iter().zip(out.chunks_exact_mut(T::SIZE)) {
        value.write(bytes);
    }
    Ok(())
}

fn input_tensor(data: &[u8], shape: &[usize], kind: i32) -> FfiResult<Tensor> {
    let len = element_count(shape)?;
    let dims = shape.to_vec();
    macro_rules! make {
        ($ty:ty) => {
            Tensor::from_vec_col_major(dims, decode::<$ty>(data, len)?)?
        };
    }
    Ok(match kind {
        0 => make!(f32),
        1 => make!(f64),
        2 => make!(i32),
        3 => make!(i64),
        6 => make!(bool),
        4 => make!(num_complex::Complex32),
        5 => make!(num_complex::Complex64),
        _ => return Err("unsupported element type".into()),
    })
}

fn copy_tensor(value: &Tensor, out: &mut [u8], kind: i32) -> FfiResult<()> {
    macro_rules! copy {
        ($ty:ty) => {
            encode(value.as_slice::<$ty>()?, out)
        };
    }
    match kind {
        0 => copy!(f32),
        1 => copy!(f64),
        2 => copy!(i32),
        3 => copy!(i64),
        6 => copy!(bool),
        4 => copy!(num_complex::Complex32),
        5 => copy!(num_complex::Complex64),
        _ => Err("unsupported element type".into()),
    }
}

/// Copy a compact host value into `out` without an intermediate tensor; fails for a
/// non-compact or non-host value.
fn copy_view(value: &tenferro_ad::ValueGuard<'_>, out: &mut [u8], kind: i32) -> FfiResult<()> {
    macro_rules! copy {
        ($ty:ty) => {
            encode(value.as_slice::<$ty>()?, out)
        };
    }
    match kind {
        0 => copy!(f32),
        1 => copy!(f64),
        2 => copy!(i32),
        3 => copy!(i64),
        6 => copy!(bool),
        4 => copy!(num_complex::Complex32),
        5 => copy!(num_complex::Complex64),
        _ => Err("unsupported element type".into()),
    }
}

fn compare_dir(code: i32) -> FfiResult<tenferro_ad::CompareDir> {
    Ok(match code {
        0 => tenferro_ad::CompareDir::Eq,
        1 => tenferro_ad::CompareDir::Lt,
        2 => tenferro_ad::CompareDir::Le,
        3 => tenferro_ad::CompareDir::Gt,
        4 => tenferro_ad::CompareDir::Ge,
        _ => return Err("unsupported comparison".into()),
    })
}

/// Gather whole slices of `shape` along `axis` using an `(m, 1)` index tensor.
/// The gathered axis keeps its position in the output.
fn gather_axis_config(shape: &[usize], axis: usize) -> FfiResult<tenferro_ad::GatherConfig> {
    if axis >= shape.len() {
        return Err("gather axis out of range".into());
    }
    let mut slice_sizes = shape.to_vec();
    slice_sizes[axis] = 1;
    Ok(tenferro_ad::GatherConfig {
        offset_dims: (0..shape.len()).filter(|&d| d != axis).collect(),
        collapsed_slice_dims: vec![axis],
        start_index_map: vec![axis],
        index_vector_dim: 1,
        slice_sizes,
    })
}

/// Any tensor dtype, for explicit (possibly lossy) casts.
fn any_dtype(kind: i32) -> FfiResult<tenferro_ad::DType> {
    Ok(match kind {
        2 => tenferro_ad::DType::I32,
        3 => tenferro_ad::DType::I64,
        6 => tenferro_ad::DType::Bool,
        _ => float_dtype(kind)?,
    })
}

/// Scatter-add whole slices along `axis`: `updates` has the operand's shape
/// except along `axis`, where it has one entry per row of the `(m, 1)` indices.
fn scatter_axis_config(rank: usize, axis: usize) -> FfiResult<tenferro_ad::ScatterConfig> {
    if axis >= rank {
        return Err("scatter axis out of range".into());
    }
    Ok(tenferro_ad::ScatterConfig {
        update_window_dims: (0..rank).filter(|&d| d != axis).collect(),
        inserted_window_dims: vec![axis],
        scatter_dims_to_operand_dims: vec![axis],
        index_vector_dim: 1,
    })
}

/// Decode `[low..., high..., interior...]` padding amounts for a rank-`rank` tensor.
fn pad_config(rank: usize, amounts: &[i64]) -> FfiResult<tenferro_ad::PadConfig> {
    if amounts.len() != 3 * rank {
        return Err("padding must contain low, high and interior amounts".into());
    }
    Ok(tenferro_ad::PadConfig {
        edge_padding_low: amounts[..rank].to_vec(),
        edge_padding_high: amounts[rank..2 * rank].to_vec(),
        interior_padding: amounts[2 * rank..].to_vec(),
    })
}

/// Decode `[n_contract, n_batch, lhs_contract..., rhs_contract..., lhs_batch..., rhs_batch...]`.
fn dot_general_config(dims: &[usize]) -> FfiResult<tenferro_ad::DotGeneralConfig> {
    let (nc, nb) = match dims {
        [nc, nb, ..] => (*nc, *nb),
        _ => return Err("missing dot_general dimension counts".into()),
    };
    if dims.len() != 2 + 2 * nc + 2 * nb {
        return Err("dot_general dimension numbers have the wrong length".into());
    }
    let rest = &dims[2..];
    Ok(tenferro_ad::DotGeneralConfig {
        lhs_contracting_dims: rest[..nc].into(),
        rhs_contracting_dims: rest[nc..2 * nc].into(),
        lhs_batch_dims: rest[2 * nc..2 * nc + nb].into(),
        rhs_batch_dims: rest[2 * nc + nb..].into(),
    })
}

/// The dense-layer op for `n_inputs` inputs (`W, x[, b]`) and activation code `act`.
fn dense_op(n_inputs: usize, act: i32) -> FfiResult<dense_extension::DenseOp> {
    let act = dense_extension::Act::from_code(act).ok_or("unsupported dense activation")?;
    match n_inputs {
        2 | 3 => Ok(dense_extension::DenseOp::Dense { act, bias: n_inputs == 3 }),
        _ => Err("a dense layer takes a weight, an input and an optional bias".into()),
    }
}

/// The AD context with tenferro-linalg and remainder rules, shared by all traced graphs so
/// its AD transform cache persists across calls.
fn ad_context() -> FfiResult<&'static tenferro_ad::AdContext> {
    static AD: std::sync::OnceLock<Result<tenferro_ad::AdContext, String>> = std::sync::OnceLock::new();
    AD.get_or_init(|| {
        (|| -> FfiResult<tenferro_ad::AdContext> {
            Ok(tenferro_ad::AdContext::builder()
                .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules()?)?
                .with_semantic_extension_rules(rem_extension::rules()?)?
                .with_semantic_extension_rules(window_extension::rules()?)?
                .with_semantic_extension_rules(relu_extension::rules()?)?
                .with_semantic_extension_rules(dense_extension::rules()?)?
                .with_semantic_extension_rules(xent_extension::rules()?)?
                .build()?)
        })()
        .map_err(|err| err.to_string())
    })
    .as_ref()
    .map_err(|err| err.clone().into())
}

/// The eager runtime shared by all eager graphs of the process.
///
/// Its prepared-derivative and AD transform caches (bounded by tenferro-ad's default
/// limits) persist across contexts, so repeated differentiation of the same computation
/// reuses compiled derivative programs. Each `EagerGraph` still owns its own nodes.
fn shared_runtime() -> Result<std::sync::Arc<EagerRuntime>, String> {
    static RUNTIME: std::sync::OnceLock<Result<std::sync::Arc<EagerRuntime>, String>> =
        std::sync::OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            ad_context()
                .and_then(|ad| Ok(EagerRuntime::with_ad_context(ad)?))
                .map_err(|err| err.to_string())
        })
        .clone()
}

/// Derivative cache statistics of the shared eager runtime: `[entries, hits, misses]`
/// combined across the per-node variant-fragment table (used by `backward`/`jvp`) and
/// the whole-program prepared-derivative cache.
#[julia]
pub fn derivative_cache_stats(out: &mut [u64]) -> Result<i32, String> {
    let stats = shared_runtime()?.cache_stats().map_err(|err| err.to_string())?;
    let p = stats.prepared_derivatives;
    let v = stats.variant_fragments;
    let values = [(p.entries + v.entries) as u64, p.hits + v.hits, p.misses + v.misses];
    if out.len() != values.len() {
        return Err("statistics buffer must have three entries".into());
    }
    out.copy_from_slice(&values);
    Ok(0)
}

/// Copy an accumulated eager gradient into an owned host tensor.
///
/// On CUDA the gradient is materialized in device memory and downloaded; on the
/// CPU it is the same host copy as before.
fn gradient_host_tensor(grad: &tenferro_ad::GradientValue) -> FfiResult<Tensor> {
    engine::with_backend(|engine| -> FfiResult<Tensor> {
        let tensor = grad.to_tensor(engine.as_tensor_engine())?;
        Ok(engine.download(tensor)?)
    })
}

#[julia]
pub struct EagerGraph {
    ctx: Option<std::sync::Arc<EagerRuntime>>,
    init_error: String,
    nodes: Vec<EagerTensor>,
    /// Gradients computed by `vjp_nodes`, read back with `copy_gradient`.
    grads: Vec<GradEntry>,
}

/// A reverse-mode result: an accumulated gradient slot, or the node of a per-leaf VJP.
enum GradEntry {
    Slot(tenferro_ad::GradientValue),
    Node(EagerTensor),
}

/// The one-element unit seed of a scalar output of element type `dtype`.
fn unit_tensor(dtype: tenferro_ad::DType) -> FfiResult<Tensor> {
    use tenferro_ad::DType;
    Ok(match dtype {
        DType::F32 => Tensor::from_vec_col_major(vec![], vec![1.0f32])?,
        DType::F64 => Tensor::from_vec_col_major(vec![], vec![1.0f64])?,
        DType::C32 => Tensor::from_vec_col_major(vec![], vec![num_complex::Complex32::new(1.0, 0.0)])?,
        DType::C64 => Tensor::from_vec_col_major(vec![], vec![num_complex::Complex64::new(1.0, 0.0)])?,
        _ => return Err("unsupported seed element type".into()),
    })
}

#[julia]
impl EagerGraph {
    #[julia]
    pub fn new() -> Self {
        match shared_runtime() {
            Ok(ctx) => Self {
                ctx: Some(ctx),
                init_error: String::new(),
                nodes: Vec::new(),
                grads: Vec::new(),
            },
            Err(err) => Self {
                ctx: None,
                init_error: err,
                nodes: Vec::new(),
                grads: Vec::new(),
            },
        }
    }

    #[julia]
    pub fn input_array(
        &mut self,
        data: &[u8],
        shape: &[usize],
        kind: i32,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let tensor = input_tensor(data, shape, kind)?;
            let tensor = engine::with_backend(|engine| engine.upload(tensor))?;
            let ctx = self
                .ctx
                .as_ref()
                .ok_or_else(|| self.init_error.as_str())?;
            leaf_from(ctx, tensor, matches!(kind, 0 | 1 | 4 | 5))
        })();
        let value = result.map_err(|err: Box<dyn std::error::Error>| err.to_string())?;
        Ok(self.push(value))
    }

    /// Like `input_array`, but the tensor is an untracked leaf: no gradient is accumulated
    /// for it and it is not a target of reverse passes.
    #[julia]
    pub fn constant_array(
        &mut self,
        data: &[u8],
        shape: &[usize],
        kind: i32,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let tensor = input_tensor(data, shape, kind)?;
            let tensor = engine::with_backend(|engine| engine.upload(tensor))?;
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            leaf_from(ctx, tensor, false)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// Copy a device tensor into a contiguous CUDA array at `destination`.
fn copy_tensor_to_device(tensor: &Tensor, destination: u64, kind: i32) -> FfiResult<()> {
    let matches = matches!(
        (kind, tensor.dtype()),
        (0, tenferro_tensor::DType::F32)
            | (1, tenferro_tensor::DType::F64)
            | (2, tenferro_tensor::DType::I32)
            | (3, tenferro_tensor::DType::I64)
            | (4, tenferro_tensor::DType::C32)
            | (5, tenferro_tensor::DType::C64)
            | (6, tenferro_tensor::DType::Bool)
    );
    if !matches {
        return Err("tensor element type mismatch".into());
    }
    engine::with_backend(|be| {
        let exec = be.as_tensor_engine();
        cuda_raw(exec, "tenferro tensor to device", |session| {
            macro_rules! copy {
                ($t:ty) => {{
                    let typed = tensor.as_typed::<$t>().expect("dtype checked");
                    let src = session.tensor(typed)?;
                    cuda_context_sync();
                    unsafe {
                        session.copy_bytes(
                            destination as usize as *mut std::ffi::c_void,
                            src.raw_ptr(),
                            src.byte_len(),
                            "tenferro tensor to device",
                        )?;
                    }
                    cuda_context_sync();
                    Ok(())
                }};
            }
            match kind {
                0 => copy!(f32),
                1 => copy!(f64),
                2 => copy!(i32),
                3 => copy!(i64),
                4 => copy!(num_complex::Complex32),
                5 => copy!(num_complex::Complex64),
                6 => copy!(bool),
                _ => unreachable!(),
            }
        })
    })
}

/// Like `input_array`, but `data` is a device pointer to a contiguous CUDA array.
    #[julia]
    pub fn input_device_array(&mut self, data: u64, shape: &[usize], kind: i32) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let tensor = device_tensor(shape, kind, data)?;
            leaf_from(ctx, tensor, matches!(kind, 0 | 1 | 4 | 5))
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// Like `constant_array`, but `data` is a device pointer to a contiguous CUDA array.
    #[julia]
    pub fn constant_device_array(&mut self, data: u64, shape: &[usize], kind: i32) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let tensor = device_tensor(shape, kind, data)?;
            leaf_from(ctx, tensor, false)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// Like `input_device_array`, but the contiguous CUDA allocation is borrowed through a
    /// read-only DLPack 1.x descriptor instead of copied. `owner` is a Julia token whose GC root
    /// is kept until the descriptor's deleter queues it for draining.
    #[julia]
    pub fn input_device_dlpack(
        &mut self,
        data: u64,
        shape: &[usize],
        kind: i32,
        owner: u64,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = match self.ctx.as_ref() {
                Some(ctx) => ctx,
                None => {
                    queue_dlpack_notification(owner);
                    return Err(self.init_error.as_str().into());
                }
            };
            let tensor = borrowed_device_tensor(shape, kind, data, owner)?;
            leaf_from(ctx, tensor, matches!(kind, 0 | 1 | 4 | 5))
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// Like `constant_device_array`, but borrowing the CUDA allocation read-only through
    /// DLPack instead of copying it.
    #[julia]
    pub fn constant_device_dlpack(
        &mut self,
        data: u64,
        shape: &[usize],
        kind: i32,
        owner: u64,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = match self.ctx.as_ref() {
                Some(ctx) => ctx,
                None => {
                    queue_dlpack_notification(owner);
                    return Err(self.init_error.as_str().into());
                }
            };
            let tensor = borrowed_device_tensor(shape, kind, data, owner)?;
            leaf_from(ctx, tensor, false)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn copy_array(
        &self,
        node: usize,
        out: &mut [u8],
        kind: i32,
    ) -> Result<i32, String> {
        let result = (|| -> FfiResult<()> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let node = self.nodes.get(node).ok_or("invalid node")?;
            // A compact host value is copied straight out; anything else is duplicated
            // into a compact tensor first.
            if let Ok(value) = node.value() {
                if copy_view(&value, out, kind).is_ok() {
                    return Ok(());
                }
            }
            let value = eager_session(ctx, |s| s.duplicate_value(node))?;
            let value = engine::with_backend(|engine| engine.download(value))?;
            copy_tensor(&value, out, kind)
        })();
        result.map(|_| 0).map_err(|err| err.to_string())
    }

    #[julia]
    pub fn rule_input(&mut self, node: usize) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let input = self.nodes.get(node).ok_or("invalid input")?;
            let value = eager_session(ctx, |s| s.duplicate_value(input))?;
            leaf_from(ctx, value, true)
        })();
        let value = result.map_err(|err: Box<dyn std::error::Error>| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn vjp_node(&mut self, output: usize, input: usize, seed: usize) -> Result<i64, String> {
        let result = (|| -> FfiResult<Option<EagerTensor>> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let y = self.nodes.get(output).ok_or("invalid output")?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let seed = self.nodes.get(seed).ok_or("invalid cotangent")?;
            Ok(eager_session(ctx, |s| {
                s.vjp_optional(y, x, seed)
            })?)
        })();
        match result {
            Ok(Some(value)) => Ok(self.push(value)),
            Ok(None) => Ok(-2),
            Err(err) => Err(err.to_string()),
        }
    }

    /// Reverse-mode derivatives of `output` with respect to every node in `inputs`, from one
    /// reverse pass. Writes one gradient id per input to `out` (`-2`: no dependency); read a
    /// gradient with `copy_gradient`. A negative `seed` is the unit seed of a scalar output.
    #[julia]
    pub fn vjp_nodes(
        &mut self,
        output: usize,
        inputs: &[usize],
        seed: i64,
        out: &mut [i64],
    ) -> Result<i32, String> {
        let result = (|| -> FfiResult<Vec<Option<GradEntry>>> {
            if out.len() != inputs.len() {
                return Err("output id buffer does not match the inputs".into());
            }
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let y = self.nodes.get(output).ok_or("invalid output")?;
            let seed = match usize::try_from(seed) {
                Ok(id) => Some(self.nodes.get(id).ok_or("invalid cotangent")?),
                Err(_) => None,
            };
            let xs = inputs
                .iter()
                .map(|&id| self.nodes.get(id).ok_or("invalid input"))
                .collect::<Result<Vec<_>, _>>()?;
            for x in &xs {
                x.clear_grad()?;
            }
            // `backward` differentiates every reachable tracked leaf in one pass. It fails
            // without accumulating when a reachable leaf has no cotangent flow (for example
            // through an integer cast); the per-leaf VJPs report that as `None`.
            let pass = eager_session(ctx, |s| match seed {
                Some(seed) => s.backward_with(y, seed),
                None => s.backward(y),
            });
            if pass.is_ok() {
                let grads = xs
                    .iter()
                    .map(|x| x.grad().map(|grad| grad.map(GradEntry::Slot)))
                    .collect::<Result<Vec<_>, _>>();
                for x in &xs {
                    x.clear_grad()?;
                }
                if let Ok(grads) = grads {
                    return Ok(grads);
                }
            }
            let unit;
            let seed = match seed {
                Some(seed) => seed,
                None => {
                    unit = leaf_from(ctx, unit_tensor(y.dtype())?, false)?;
                    &unit
                }
            };
            xs.iter()
                .map(|x| Ok(eager_session(ctx, |s| s.vjp_optional(y, x, seed))?.map(GradEntry::Node)))
                .collect()
        })();
        let grads = result.map_err(|err| err.to_string())?;
        for (slot, grad) in out.iter_mut().zip(grads) {
            *slot = match grad {
                Some(grad) => {
                    self.grads.push(grad);
                    (self.grads.len() - 1) as i64
                }
                None => -2,
            };
        }
        Ok(0)
    }

    /// Copy gradient `id` (from `vjp_nodes`) into `out`.
    #[julia]
    pub fn copy_gradient(&self, id: usize, out: &mut [u8], kind: i32) -> Result<i32, String> {
        let result = (|| -> FfiResult<()> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            match self.grads.get(id).ok_or("invalid gradient")? {
                GradEntry::Slot(grad) => {
                    if let Ok(value) = grad.value() {
                        if copy_view(&value, out, kind).is_ok() {
                            return Ok(());
                        }
                    }
                    copy_tensor(&gradient_host_tensor(grad)?, out, kind)
                }
                GradEntry::Node(node) => {
                    if let Ok(value) = node.value() {
                        if copy_view(&value, out, kind).is_ok() {
                            return Ok(());
                        }
                    }
                    let value = eager_session(ctx, |s| s.duplicate_value(node))?;
                    let value = engine::with_backend(|engine| engine.download(value))?;
                    copy_tensor(&value, out, kind)
                }
            }
        })();
        result.map(|_| 0).map_err(|err| err.to_string())
    }

    /// Copy a gradient into a contiguous CUDA array at `destination` (device pointer).
    ///
    /// This is the device-to-device counterpart of `copy_gradient`: unlike the host
    /// readback it does not allocate or transfer through the CPU.
    #[julia]
    pub fn copy_gradient_to_device(&self, id: usize, destination: u64, kind: i32) -> Result<i32, String> {
        let result = (|| -> FfiResult<()> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let tensor = match self.grads.get(id).ok_or("invalid gradient")? {
                GradEntry::Slot(grad) => engine::with_backend(|be| -> FfiResult<Tensor> {
                    Ok(grad.to_tensor(be.as_tensor_engine())?)
                })?,
                GradEntry::Node(node) => eager_session(ctx, |s| s.duplicate_value(node))?,
            };
            Self::copy_tensor_to_device(&tensor, destination, kind)
        })();
        result.map(|_| 0).map_err(|err| err.to_string())
    }

    /// Copy a graph value (for example a returned state) into a contiguous CUDA array.
    #[julia]
    pub fn copy_array_to_device(&self, node: usize, destination: u64, kind: i32) -> Result<i32, String> {
        let result = (|| -> FfiResult<()> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let node = self.nodes.get(node).ok_or("invalid node")?;
            let tensor = eager_session(ctx, |s| s.duplicate_value(node))?;
            Self::copy_tensor_to_device(&tensor, destination, kind)
        })();
        result.map(|_| 0).map_err(|err| err.to_string())
    }

    #[julia]
    pub fn jvp_node(&mut self, output: usize, input: usize, seed: usize) -> Result<i64, String> {
        let result = (|| -> FfiResult<Option<EagerTensor>> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let y = self.nodes.get(output).ok_or("invalid output")?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let seed = self.nodes.get(seed).ok_or("invalid tangent")?;
            Ok(eager_session(ctx, |s| {
                s.jvp_optional(y, x, seed)
            })?)
        })();
        match result {
            Ok(Some(value)) => Ok(self.push(value)),
            Ok(None) => Ok(-2),
            Err(err) => Err(err.to_string()),
        }
    }

    #[julia]
    pub fn unary(&mut self, input: usize, op: i32) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| match op {
                    0 => s.neg(x),
                    1 => s.exp(x),
                    2 => s.log(x),
                    3 => s.sqrt(x),
                    4 => s.sin(x),
                    5 => s.cos(x),
                    6 => s.tanh(x),
                    7 => s.expm1(x),
                    8 => s.log1p(x),
                    9 => s.conj(x),
                    10 => s.sign(x),
                    11 => s.abs(x),
                    12 => s.erf(x),
                    13 => s.erfc(x),
                    _ => unreachable!(),
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn cast_node(&mut self, input: usize, kind: i32) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let dtype = any_dtype(kind)?;
            Ok(
                eager_session(ctx, |s| {
                    s.cast(x, dtype)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn scatter_add_axis(
        &mut self,
        operand: usize,
        indices: usize,
        updates: usize,
        axis: usize,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(operand).ok_or("invalid operand")?;
            let ix = self.nodes.get(indices).ok_or("invalid indices")?;
            let u = self.nodes.get(updates).ok_or("invalid updates")?;
            let config = scatter_axis_config(x.shape().len(), axis)?;
            Ok(
                eager_session(ctx, |s| {
                    s.scatter(x, ix, u, config)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn gather_axis(&mut self, input: usize, indices: usize, axis: usize) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let ix = self.nodes.get(indices).ok_or("invalid indices")?;
            let config = gather_axis_config(x.shape(), axis)?;
            Ok(
                eager_session(ctx, |s| {
                    s.gather(x, ix, config)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn compare_node(&mut self, lhs: usize, rhs: usize, dir: i32) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            let dir = compare_dir(dir)?;
            Ok(
                eager_session(ctx, |s| {
                    s.compare(a, b, dir)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn select_node(
        &mut self,
        condition: usize,
        on_true: usize,
        on_false: usize,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let c = self.nodes.get(condition).ok_or("invalid condition")?;
            let t = self.nodes.get(on_true).ok_or("invalid true branch")?;
            let f = self.nodes.get(on_false).ok_or("invalid false branch")?;
            Ok(
                eager_session(ctx, |s| {
                    s.where_select(c, t, f)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn detach_node(&mut self, input: usize) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(eager_session(ctx, |s| s.detach(x))?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn concatenate(
        &mut self,
        ids: &[usize],
        axis: usize,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let inputs: Vec<&EagerTensor> = ids
                .iter()
                .map(|id| self.nodes.get(*id).ok_or("invalid input"))
                .collect::<Result<_, _>>()?;
            Ok(
                eager_session(ctx, |s| {
                    s.concatenate(&inputs, axis as isize)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn linalg_factor(&mut self, input: usize, op: i32) -> Result<i64, String> {
        use tenferro_linalg::EagerLinalgOps;
        let result = (|| -> FfiResult<Vec<EagerTensor>> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| match op {
                    0 => {
                        let r = s.svd(x)?;
                        Ok::<_, tenferro_ad::Error>(vec![r.u, r.s, r.vh])
                    }
                    1 => {
                        let r = s.qr(x)?;
                        Ok::<_, tenferro_ad::Error>(vec![r.q, r.r])
                    }
                    2 => {
                        let r = s.eig(x)?;
                        Ok::<_, tenferro_ad::Error>(vec![r.values, r.vectors])
                    }
                    3 => {
                        let r = s.eigh(x)?;
                        Ok::<_, tenferro_ad::Error>(vec![r.values, r.vectors])
                    }
                    4 => {
                        let r = s.lu(x)?;
                        Ok::<_, tenferro_ad::Error>(vec![r.p, r.l, r.u, r.parity])
                    }
                    _ => unreachable!(),
                })?,
            )
        })();
        let values = result.map_err(|err| err.to_string())?;
        let first = self.nodes.len() as i64;
        self.nodes.extend(values);
        Ok(first)
    }

    #[julia]
    pub fn norm_node(&mut self, input: usize) -> Result<i64, String> {
        use tenferro_linalg::EagerLinalgOps;
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| {
                    s.norm(x)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn linalg_unary(&mut self, input: usize, op: i32) -> Result<i64, String> {
        use tenferro_linalg::EagerLinalgOps;
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| match op {
                    0 => s.det(x),
                    1 => s.inv(x),
                    2 => s.pinv(x),
                    3 => s.cholesky(x),
                    _ => unreachable!(),
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn linalg_solve(
        &mut self,
        lhs: usize,
        rhs: usize,
        least_squares: bool,
    ) -> Result<i64, String> {
        use tenferro_linalg::EagerLinalgOps;
        let result = (|| -> FfiResult<EagerTensor> {
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            Ok(eager_session(ctx, |s| {
                if least_squares {
                    s.lstsq(a, b)
                } else {
                    s.solve(a, b)
                }
            })?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn matrix_structure(&mut self, input: usize, op: i32, k: i64) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| match op {
                    0 => s.tril(x, k),
                    1 => s.triu(x, k),
                    2 => s.extract_diag(x, 0, 1),
                    _ => unreachable!(),
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn slice_node(
        &mut self,
        input: usize,
        bounds: &[usize],
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let rank = x.shape().len();
            if bounds.len() != 3 * rank {
                return Err("slice bounds must contain starts, limits and strides".into());
            }
            let config = tenferro_ad::SliceConfig {
                starts: bounds[..rank].to_vec(),
                limits: bounds[rank..2 * rank].to_vec(),
                strides: bounds[2 * rank..].to_vec(),
            };
            Ok(
                eager_session(ctx, |s| {
                    s.slice(x, config)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn broadcast_to(
        &mut self,
        input: usize,
        shape: &[usize],
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let dims: Vec<usize> = (0..x.shape().len()).collect();
            Ok(
                eager_session(ctx, |s| {
                    s.broadcast_in_dim(x, shape, &dims)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn shape_op(
        &mut self,
        input: usize,
        args: &[usize],
        op: i32,
    ) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let axes: Vec<isize> = args.iter().map(|&axis| axis as isize).collect();
            Ok(
                eager_session(ctx, |s| match op {
                    0 => s.reshape(x, args),
                    1 => s.transpose(x, &axes),
                    2 => s.reduce_sum(x, Some(&axes)),
                    3 => s.reverse(x, &axes),
                    4 => s.reduce_prod(x, Some(&axes)),
                    5 => s.reduce_max(x, Some(&axes)),
                    6 => s.reduce_min(x, Some(&axes)),
                    7 => s.reduce_mean(x, Some(&axes)),
                    _ => unreachable!(),
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn binary(&mut self, lhs: usize, rhs: usize, op: i32) -> Result<i64, String> {
        let result = (|| -> Result<EagerTensor, Box<dyn std::error::Error>> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            Ok(
                eager_session(ctx, |s| match op {
                    0 => s.add(a, b),
                    1 => s.sub(a, b),
                    2 => s.mul(a, b),
                    3 => s.div(a, b),
                    4 => s.pow(a, b),
                    5 => {
                        let values =
                            tenferro_ad::extension::apply_eager_with_targeted_extension_in_session(
                                s,
                                std::sync::Arc::new(rem_extension::Remainder),
                                &[a, b],
                                |target| {
                                    rem_extension::extension_module::<tenferro_cpu::CpuEngine>(
                                        target.into_engine_id(),
                                    )
                                    .map_err(|e| {
                                        tenferro_runtime::Error::runtime_state_source(
                                            "remainder extension",
                                            tenferro_runtime::ErrorPhase::Execution,
                                            e,
                                        )
                                    })
                                },
                            )?;
                        values.into_iter().next().ok_or_else(|| {
                            tenferro_ad::Error::Internal("missing remainder output".into())
                        })
                    }
                    6 => s.maximum(a, b),
                    7 => s.minimum(a, b),
                    _ => unreachable!(),
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn matmul(&mut self, lhs: usize, rhs: usize) -> Result<i64, String> {
        let result = (|| -> Result<EagerTensor, Box<dyn std::error::Error>> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            Ok(eager_session(ctx, |s| s.matmul(a, b))?)
        })();
        let value = result.map_err(|err: Box<dyn std::error::Error>| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn sum(&mut self, input: usize) -> Result<i64, String> {
        let result = (|| -> Result<EagerTensor, Box<dyn std::error::Error>> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| {
                    s.reduce_sum(x, None)
                })?,
            )
        })();
        let value = result.map_err(|err: Box<dyn std::error::Error>| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn activation(&mut self, input: usize, op: i32) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| match op {
                    0 => s.sigmoid(x),
                    1 => s.silu(x),
                    2 => s.softplus(x),
                    3 => s.gelu(x),
                    4 => s.gelu_tanh(x),
                    5 => relu_extension::apply_eager(s, x),
                    _ => unreachable!(),
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn softmax_node(&mut self, input: usize, axis: usize, log: bool) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(
                eager_session(ctx, |s| {
                    if log {
                        s.log_softmax(x, axis as isize)
                    } else {
                        s.softmax(x, axis as isize)
                    }
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// Apply window kernel `kind` (see `window_extension`) to `inputs`.
    #[julia]
    pub fn window_node(&mut self, inputs: &[usize], kind: i32, geometry: &[i64]) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let op = window_extension::WindowOp::new(kind, geometry)?;
            let xs = inputs
                .iter()
                .map(|&i| self.nodes.get(i).ok_or("invalid input"))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(eager_session(ctx, |s| window_extension::apply_eager(s, op, &xs))?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// `act(W x [+ b])` for `inputs = [W, x[, b]]` and activation code `act` (see
    /// `dense_extension::Act::from_code`).
    #[julia]
    pub fn dense_node(&mut self, inputs: &[usize], act: i32) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let op = dense_op(inputs.len(), act)?;
            let xs = inputs
                .iter()
                .map(|&i| self.nodes.get(i).ok_or("invalid input"))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(eager_session(ctx, |s| dense_extension::apply_eager(s, op, &xs))?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// `-scale * sum(y .* logsoftmax(yhat; dims=1))` for `c × n` logits and targets.
    #[julia]
    pub fn xent_node(&mut self, yhat: usize, y: usize, scale: f64) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let yhat = self.nodes.get(yhat).ok_or("invalid logits")?;
            let y = self.nodes.get(y).ok_or("invalid targets")?;
            Ok(eager_session(ctx, |s| xent_extension::apply_eager(s, scale, yhat, y))?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn pad_node(&mut self, input: usize, amounts: &[i64]) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let config = pad_config(x.shape().len(), amounts)?;
            Ok(eager_session(ctx, |s| s.pad(x, config))?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn dot_general_node(&mut self, lhs: usize, rhs: usize, dims: &[usize]) -> Result<i64, String> {
        let result = (|| -> FfiResult<EagerTensor> {
            let ctx = self.ctx.as_ref().ok_or_else(|| self.init_error.as_str())?;
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            let config = dot_general_config(dims)?;
            Ok(
                eager_session(ctx, |s| {
                    s.dot_general(a, b, config)
                })?,
            )
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }
}

impl EagerGraph {
    fn push(&mut self, value: EagerTensor) -> i64 {
        let id = self.nodes.len();
        self.nodes.push(value);
        id as i64
    }
}

/// A runtime on `engine` with every extension module of the bridge installed.
fn build_runtime(engine: &mut tenferro_cpu::CpuEngine) -> FfiResult<tenferro_runtime::Runtime> {
    let id = tenferro_cpu::runtime_engine_id()?;
    let mut builder = tenferro_runtime::Runtime::builder();
    builder.register_engine(tenferro_cpu::runtime_engine_registration(engine)?)?;
    builder.install_extension_module(rem_extension::extension_module::<tenferro_cpu::CpuEngine>(id.clone())?)?;
    builder.install_extension_module(window_extension::extension_module::<tenferro_cpu::CpuEngine>(id.clone())?)?;
    builder.install_extension_module(relu_extension::extension_module::<tenferro_cpu::CpuEngine>(id.clone())?)?;
    builder.install_extension_module(dense_extension::extension_module::<tenferro_cpu::CpuEngine>(id.clone())?)?;
    builder.install_extension_module(xent_extension::extension_module::<tenferro_cpu::CpuEngine>(id.clone())?)?;
    builder.install_extension_module(tenferro_linalg::extension_module::<tenferro_cpu::CpuEngine>(id)?)?;
    Ok(builder.build()?)
}

/// The input tensors of `program` in program input order, or `None` when that order cannot be
/// established.
///
/// Every input of a traced program is bound to a tensor: the leaves made from Julia arrays, and
/// constants the AD transform adds. The program keeps them sorted by input slot. The order is
/// accepted only when there is exactly one binding per input and every input that is one of the
/// leaves among `nodes` finds exactly that leaf's tensor at its position. (Running a prepared
/// program also checks the dtypes and shapes of its inputs.)
fn traced_inputs<'a>(
    program: &'a tenferro_runtime::CompiledGraph,
    nodes: &[tenferro_runtime::TracedTensor],
) -> FfiResult<Option<Vec<tenferro_tensor::TensorRead<'a>>>> {
    let semantic = program.program();
    let bound: Vec<_> = program.bindings().iter().map(|(_, value)| value).collect();
    if bound.len() != semantic.inputs().len() || program.input_keys().len() != bound.len() {
        return Ok(None);
    }
    let mut leaves = std::collections::HashMap::new();
    for node in nodes {
        if let (Some(key), Some(value)) = (node.input_key(), node.attached_value()) {
            leaves.insert(key, std::sync::Arc::as_ptr(value));
        }
    }
    for (key, &value) in program.input_keys().iter().zip(&bound) {
        if leaves.get(key).is_some_and(|&leaf| !std::ptr::eq(leaf, value)) {
            return Ok(None);
        }
    }
    Ok(Some(bound.into_iter().map(|value| value.tensor_read()).collect::<Result<Vec<_>, _>>()?))
}

/// Compile `outputs` (nodes of a graph whose nodes are `nodes`) into one program and run it
/// on the shared CPU engine, reusing the prepared program of an earlier graph of the same
/// structure (see `traced_cache`).
///
/// With `call`, the call log of the graph and the request (see `TracedGraph::evaluate_ids`), a
/// program whose inputs could be matched is also remembered under that log, so a later graph
/// with the same log runs it without tracing the derivative or compiling.
fn run_traced(
    nodes: &[tenferro_runtime::TracedTensor],
    outputs: &[&tenferro_runtime::TracedTensor],
    call: Option<Box<[u64]>>,
) -> FfiResult<Vec<Tensor>> {
    let program = tenferro_runtime::GraphCompiler::new().compile(outputs, &[])?;
    let inputs = traced_inputs(&program, nodes)?;
    let call = match (&inputs, call) {
        (Some(_), Some(key)) => traced_sources(&program, nodes).map(|sources| (key, sources)),
        _ => None,
    };
    let values =
        engine::with_engine_programs(|engine, programs| programs.run(engine, &program, inputs.as_deref(), call))??;
    if values.len() != outputs.len() {
        return Err("traced program returned the wrong number of outputs".into());
    }
    Ok(values)
}

/// The leaf among `nodes` (by node id) whose tensor each input of `program` holds, or `None`
/// when an input holds no leaf's tensor.
///
/// Such inputs are tensors the AD transform made, and it can make them from a leaf's data (an
/// imported tangent, say), so a program with one is not reused by call log: the next graph's
/// data would not reach it.
fn traced_sources(
    program: &tenferro_runtime::CompiledGraph,
    nodes: &[tenferro_runtime::TracedTensor],
) -> Option<Box<[usize]>> {
    let mut leaves = std::collections::HashMap::new();
    let mut values = std::collections::HashMap::new();
    for (id, node) in nodes.iter().enumerate() {
        if let (Some(key), Some(value)) = (node.input_key(), node.attached_value()) {
            leaves.insert(key, id);
            values.entry(std::sync::Arc::as_ptr(value)).or_insert(id);
        }
    }
    program
        .input_keys()
        .iter()
        .zip(program.bindings().iter())
        .map(|(key, (_, value))| {
            // An input under a key of its own can still hold a leaf's tensor (the AD transform
            // imports seeds and tangents that way); it is that leaf's data too.
            leaves.get(key).or_else(|| values.get(&std::ptr::from_ref(value))).copied()
        })
        .collect()
}

/// Whether every call-log cache hit is checked against a fresh trace
/// (`TENFERRO_VERIFY_TRACED_CALLS=1`; for tests).
fn verify_calls() -> bool {
    static VERIFY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VERIFY.get_or_init(|| std::env::var("TENFERRO_VERIFY_TRACED_CALLS").is_ok_and(|value| value.trim() == "1"))
}

/// Fail unless `a` and `b` hold the same dtypes, shapes and bits.
fn check_same_values(a: &[Tensor], b: &[Tensor]) -> FfiResult<()> {
    fn bytes(tensor: &Tensor) -> FfiResult<Vec<u8>> {
        let (kind, size) = match tensor.dtype() {
            tenferro_tensor::DType::F32 => (0, 4),
            tenferro_tensor::DType::F64 => (1, 8),
            tenferro_tensor::DType::I32 => (2, 4),
            tenferro_tensor::DType::I64 => (3, 8),
            tenferro_tensor::DType::C32 => (4, 8),
            tenferro_tensor::DType::C64 => (5, 16),
            tenferro_tensor::DType::Bool => (6, 1),
            _ => return Err("unsupported element type".into()),
        };
        let mut out = vec![0u8; size * tensor.shape().iter().product::<usize>()];
        copy_tensor(tensor, &mut out, kind)?;
        Ok(out)
    }
    let same = a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.dtype() == y.dtype() && x.shape() == y.shape() && matches!((bytes(x), bytes(y)), (Ok(p), Ok(q)) if p == q)
        });
    if same {
        Ok(())
    } else {
        Err("a cached traced call differs from a fresh trace".into())
    }
}

/// Entries, hits and misses of the prepared traced program cache of the shared engine.
#[julia]
pub fn traced_cache_stats(out: &mut [u64]) -> Result<i32, String> {
    let (entries, hits, misses) = engine::with_engine_programs(|_, programs| programs.stats())?;
    if out.len() != 3 {
        return Err("statistics buffer must have three entries".into());
    }
    out.copy_from_slice(&[entries as u64, hits, misses]);
    Ok(0)
}

#[julia]
pub struct TracedGraph {
    trace: tenferro_runtime::TraceContext,
    nodes: Vec<tenferro_runtime::TracedTensor>,
    /// Values of evaluated nodes. Traced nodes are immutable, so a value never goes stale.
    values: std::collections::HashMap<usize, Tensor>,
    /// Every call that built this graph, with its arguments (but not the data of leaves).
    ///
    /// Two graphs with the same log have the same structure, so the log keys what the shared
    /// engine remembers about earlier graphs (see `traced_cache`).
    log: Vec<u64>,
    /// Reverse passes not traced yet, because an earlier graph with the same log showed which
    /// derivatives they have; their nodes are reserved after `nodes`.
    pending: Vec<PendingVjp>,
    /// Node ids reserved by `pending`.
    reserved: usize,
}

struct PendingVjp {
    output: usize,
    inputs: Vec<usize>,
    seed: usize,
    pattern: Box<[bool]>,
}

#[julia]
impl TracedGraph {
    #[julia]
    pub fn new() -> Self {
        Self {
            trace: tenferro_runtime::TraceContext::new(),
            nodes: Vec::new(),
            values: std::collections::HashMap::new(),
            log: Vec::new(),
            pending: Vec::new(),
            reserved: 0,
        }
    }

    #[julia]
    pub fn traced_input_array(
        &mut self,
        data: &[u8],
        shape: &[usize],
        kind: i32,
    ) -> Result<i64, String> {
        self.begin(1, &[kind as u64])?;
        self.rec_slice(shape);
        let result = (|| {
            Ok(self.trace.from_tensor_concrete_shape(
                input_tensor(data, shape, kind)?,
            )?)
        })();
        let value = result.map_err(|err: Box<dyn std::error::Error>| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_copy_array(
        &mut self,
        node: usize,
        out: &mut [u8],
        kind: i32,
    ) -> Result<i32, String> {
        let result = (|| -> FfiResult<()> {
            if !self.values.contains_key(&node) {
                if node >= self.node_count() {
                    return Err("invalid node".into());
                }
                self.evaluate_ids(vec![node])?;
            }
            copy_tensor(&self.values[&node], out, kind)
        })();
        result.map(|_| 0).map_err(|err| err.to_string())
    }

    /// Reverse-mode derivatives of `output` with respect to every node in `inputs`, traced as
    /// one transformation. Writes one node id per input to `out` (`-2`: no dependency).
    #[julia]
    pub fn traced_vjp_nodes(
        &mut self,
        output: usize,
        inputs: &[usize],
        seed: usize,
        out: &mut [i64],
    ) -> Result<i32, String> {
        self.begin(28, &[output as u64, seed as u64])?;
        self.rec_slice(inputs);
        if out.len() != inputs.len() {
            return Err("output id buffer does not match the inputs".to_string());
        }
        // A graph with this log was differentiated before: defer tracing the reverse pass,
        // which a later evaluation of the same log does not need.
        let log = &self.log;
        let known = engine::with_engine_programs(|_, programs| programs.vjp_pattern(log))?;
        if let Some(pattern) = known.filter(|pattern| pattern.len() == inputs.len()) {
            let mut next = self.node_count();
            for (slot, &has) in out.iter_mut().zip(pattern.iter()) {
                *slot = if has {
                    next += 1;
                    (next - 1) as i64
                } else {
                    -2
                };
            }
            self.reserved += pattern.iter().filter(|&&has| has).count();
            self.pending.push(PendingVjp { output, inputs: inputs.to_vec(), seed, pattern });
            return Ok(0);
        }
        let result = (|| -> FfiResult<Vec<Option<tenferro_runtime::TracedTensor>>> {
            let y = self.nodes.get(output).ok_or("invalid output")?;
            let seed = self.nodes.get(seed).ok_or("invalid seed")?;
            let xs = inputs
                .iter()
                .map(|&id| self.nodes.get(id).ok_or("invalid input"))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ad_context()?.vjp_many(y, &xs, seed)?)
        })();
        let grads = result.map_err(|err| err.to_string())?;
        let pattern: Box<[bool]> = grads.iter().map(Option::is_some).collect();
        let key: Box<[u64]> = self.log.as_slice().into();
        engine::with_engine_programs(|_, programs| programs.store_vjp(key, pattern))?;
        for (slot, grad) in out.iter_mut().zip(grads) {
            *slot = match grad {
                Some(value) => self.push(value),
                None => -2,
            };
        }
        Ok(0)
    }

    /// Compile and run the given nodes as one program and keep their values, so later
    /// `traced_copy_array` calls on them do not compile again.
    #[julia]
    pub fn traced_evaluate(&mut self, nodes: &[usize]) -> Result<i32, String> {
        let result = (|| -> FfiResult<()> {
            let mut ids: Vec<usize> = Vec::with_capacity(nodes.len());
            for &id in nodes {
                if !self.values.contains_key(&id) && !ids.contains(&id) {
                    if id >= self.node_count() {
                        return Err("invalid node".into());
                    }
                    ids.push(id);
                }
            }
            if ids.is_empty() {
                return Ok(());
            }
            self.evaluate_ids(ids)
        })();
        result.map(|_| 0).map_err(|err| err.to_string())
    }

    #[julia]
    pub fn traced_unary(&mut self, input: usize, op: i32) -> Result<i64, String> {
        self.begin(2, &[input as u64, op as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(match op {
                0 => x.neg()?,
                1 => x.exp()?,
                2 => x.log()?,
                3 => x.sqrt()?,
                4 => x.sin()?,
                5 => x.cos()?,
                6 => x.tanh()?,
                7 => x.expm1()?,
                8 => x.log1p()?,
                9 => x.conj()?,
                10 => x.sign()?,
                11 => x.abs()?,
                12 => x.erf()?,
                13 => x.erfc()?,
                _ => unreachable!(),
            })
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_cast_node(&mut self, input: usize, kind: i32) -> Result<i64, String> {
        self.begin(3, &[input as u64, kind as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(x.cast(any_dtype(kind)?)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_scatter_add_axis(
        &mut self,
        operand: usize,
        indices: usize,
        updates: usize,
        axis: usize,
    ) -> Result<i64, String> {
        self.begin(4, &[operand as u64, indices as u64, updates as u64, axis as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(operand).ok_or("invalid operand")?;
            let ix = self.nodes.get(indices).ok_or("invalid indices")?;
            let u = self.nodes.get(updates).ok_or("invalid updates")?;
            let rank = x.try_concrete_shape().ok_or("scatter requires a concrete shape")?.len();
            Ok(x.scatter(ix, u, scatter_axis_config(rank, axis)?)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_gather_axis(
        &mut self,
        input: usize,
        indices: usize,
        axis: usize,
    ) -> Result<i64, String> {
        self.begin(5, &[input as u64, indices as u64, axis as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let ix = self.nodes.get(indices).ok_or("invalid indices")?;
            let shape = x.try_concrete_shape().ok_or("gather requires a concrete shape")?;
            Ok(x.gather(ix, gather_axis_config(&shape, axis)?)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_compare_node(&mut self, lhs: usize, rhs: usize, dir: i32) -> Result<i64, String> {
        self.begin(6, &[lhs as u64, rhs as u64, dir as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            Ok(a.compare(b, compare_dir(dir)?)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_select_node(
        &mut self,
        condition: usize,
        on_true: usize,
        on_false: usize,
    ) -> Result<i64, String> {
        self.begin(7, &[condition as u64, on_true as u64, on_false as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let c = self.nodes.get(condition).ok_or("invalid condition")?;
            let t = self.nodes.get(on_true).ok_or("invalid true branch")?;
            let f = self.nodes.get(on_false).ok_or("invalid false branch")?;
            Ok(tenferro_runtime::TracedTensor::where_select(c, t, f)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_concatenate(
        &mut self,
        ids: &[usize],
        axis: usize,
    ) -> Result<i64, String> {
        self.begin(8, &[axis as u64])?;
        self.rec_slice(ids);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let inputs: Vec<&tenferro_runtime::TracedTensor> = ids
                .iter()
                .map(|id| self.nodes.get(*id).ok_or("invalid input"))
                .collect::<Result<_, _>>()?;
            Ok(tenferro_runtime::TracedTensor::concatenate(
                &inputs,
                axis as isize,
            )?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_linalg_factor(&mut self, input: usize, op: i32) -> Result<i64, String> {
        self.begin(9, &[input as u64, op as u64])?;
        use tenferro_linalg::TracedLinalgOps;
        let result = (|| -> FfiResult<Vec<tenferro_runtime::TracedTensor>> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(match op {
                0 => {
                    let r = x.svd()?;
                    vec![r.u, r.s, r.vh]
                }
                1 => {
                    let r = x.qr()?;
                    vec![r.q, r.r]
                }
                2 => {
                    let r = x.eig()?;
                    vec![r.values, r.vectors]
                }
                3 => {
                    let r = x.eigh()?;
                    vec![r.values, r.vectors]
                }
                4 => {
                    let r = x.lu()?;
                    vec![r.p, r.l, r.u, r.parity]
                }
                _ => unreachable!(),
            })
        })();
        let values = result.map_err(|err| err.to_string())?;
        let first = self.nodes.len() as i64;
        self.nodes.extend(values);
        Ok(first)
    }

    #[julia]
    pub fn traced_norm_node(&mut self, input: usize) -> Result<i64, String> {
        self.begin(10, &[input as u64])?;
        use tenferro_linalg::TracedLinalgOps;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(x.norm()?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_linalg_unary(&mut self, input: usize, op: i32) -> Result<i64, String> {
        self.begin(11, &[input as u64, op as u64])?;
        use tenferro_linalg::TracedLinalgOps;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(match op {
                0 => x.det()?,
                1 => x.inv()?,
                2 => x.pinv()?,
                3 => x.cholesky()?,
                _ => unreachable!(),
            })
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_linalg_solve(
        &mut self,
        lhs: usize,
        rhs: usize,
        least_squares: bool,
    ) -> Result<i64, String> {
        self.begin(12, &[lhs as u64, rhs as u64, least_squares as u64])?;
        use tenferro_linalg::TracedLinalgOps;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            Ok(if least_squares {
                a.lstsq(b)?
            } else {
                a.solve(b)?
            })
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_matrix_structure(
        &mut self,
        input: usize,
        op: i32,
        k: i64,
    ) -> Result<i64, String> {
        self.begin(13, &[input as u64, op as u64, k as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(match op {
                0 => x.tril(k)?,
                1 => x.triu(k)?,
                2 => x.extract_diag(0, 1)?,
                _ => unreachable!(),
            })
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_slice_node(
        &mut self,
        input: usize,
        bounds: &[usize],
    ) -> Result<i64, String> {
        self.begin(14, &[input as u64])?;
        self.rec_slice(bounds);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let rank = x.rank();
            if bounds.len() != 3 * rank {
                return Err("slice bounds must contain starts, limits and strides".into());
            }
            let config = tenferro_runtime::SliceConfig {
                starts: bounds[..rank].to_vec(),
                limits: bounds[rank..2 * rank].to_vec(),
                strides: bounds[2 * rank..].to_vec(),
            };
            Ok(x.slice(config)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_broadcast_to(
        &mut self,
        input: usize,
        shape: &[usize],
    ) -> Result<i64, String> {
        self.begin(15, &[input as u64])?;
        self.rec_slice(shape);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let dims: Vec<usize> = (0..x.rank()).collect();
            Ok(x.broadcast_in_dim(shape, &dims)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_shape_op(
        &mut self,
        input: usize,
        args: &[usize],
        op: i32,
    ) -> Result<i64, String> {
        self.begin(16, &[input as u64, op as u64])?;
        self.rec_slice(args);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let axes: Vec<isize> = args.iter().map(|&axis| axis as isize).collect();
            Ok(match op {
                0 => x.reshape(args)?,
                1 => x.transpose(&axes)?,
                2 => x.reduce_sum(Some(&axes))?,
                3 => x.reverse(&axes)?,
                4 => x.reduce_prod(Some(&axes))?,
                5 => x.reduce_max(Some(&axes))?,
                6 => x.reduce_min(Some(&axes))?,
                7 => x.reduce_mean(Some(&axes))?,
                _ => unreachable!(),
            })
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_binary(&mut self, lhs: usize, rhs: usize, op: i32) -> Result<i64, String> {
        self.begin(17, &[lhs as u64, rhs as u64, op as u64])?;
        let result = (|| {
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            Ok(match op {
                0 => a.add(b)?,
                1 => a.sub(b)?,
                2 => a.matmul(b)?,
                3 => a.mul(b)?,
                4 => a.div(b)?,
                5 => a.pow(b)?,
                6 => tenferro_runtime::extension::apply(
                    std::sync::Arc::new(rem_extension::Remainder),
                    &[a, b],
                )?
                .into_iter()
                .next()
                .ok_or("missing remainder output")?,
                7 => a.maximum(b)?,
                8 => a.minimum(b)?,
                _ => unreachable!(),
            })
        })();
        let value = result.map_err(|err: Box<dyn std::error::Error>| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_sum(&mut self, input: usize) -> Result<i64, String> {
        self.begin(18, &[input as u64])?;
        let result = (|| {
            Ok(self
                .nodes
                .get(input)
                .ok_or("invalid input")?
                .reduce_sum(None)?)
        })();
        let value = result.map_err(|err: Box<dyn std::error::Error>| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_activation(&mut self, input: usize, op: i32) -> Result<i64, String> {
        self.begin(19, &[input as u64, op as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(match op {
                0 => x.sigmoid()?,
                1 => x.silu()?,
                2 => x.softplus()?,
                3 => x.gelu()?,
                4 => x.gelu_tanh()?,
                5 => tenferro_runtime::extension::apply(
                    std::sync::Arc::new(relu_extension::ReluOp { mask: false }),
                    &[x],
                )?
                .into_iter()
                .next()
                .ok_or("missing relu output")?,
                _ => unreachable!(),
            })
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_softmax_node(&mut self, input: usize, axis: usize, log: bool) -> Result<i64, String> {
        self.begin(20, &[input as u64, axis as u64, log as u64])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(if log {
                x.log_softmax(axis as isize)?
            } else {
                x.softmax(axis as isize)?
            })
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    /// Traced [`EagerGraph::window_node`].
    #[julia]
    pub fn traced_window_node(&mut self, inputs: &[usize], kind: i32, geometry: &[i64]) -> Result<i64, String> {
        self.begin(21, &[kind as u64])?;
        self.rec_slice(inputs);
        self.rec_islice(geometry);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let op = window_extension::WindowOp::new(kind, geometry)?;
            let xs = inputs
                .iter()
                .map(|&i| self.nodes.get(i).ok_or("invalid input"))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(tenferro_runtime::extension::apply(std::sync::Arc::new(op), &xs)?
                .into_iter()
                .next()
                .ok_or("missing window output")?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_dense_node(&mut self, inputs: &[usize], act: i32) -> Result<i64, String> {
        self.begin(22, &[act as u64])?;
        self.rec_slice(inputs);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let op = dense_op(inputs.len(), act)?;
            let xs = inputs
                .iter()
                .map(|&i| self.nodes.get(i).ok_or("invalid input"))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(tenferro_runtime::extension::apply(std::sync::Arc::new(op), &xs)?
                .into_iter()
                .next()
                .ok_or("missing dense output")?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_xent_node(&mut self, yhat: usize, y: usize, scale: f64) -> Result<i64, String> {
        self.begin(23, &[yhat as u64, y as u64, scale.to_bits()])?;
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let yhat = self.nodes.get(yhat).ok_or("invalid logits")?;
            let y = self.nodes.get(y).ok_or("invalid targets")?;
            Ok(tenferro_runtime::extension::apply(
                std::sync::Arc::new(xent_extension::XentOp::loss(scale)),
                &[yhat, y],
            )?
            .into_iter()
            .next()
            .ok_or("missing cross-entropy output")?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_pad_node(&mut self, input: usize, amounts: &[i64]) -> Result<i64, String> {
        self.begin(24, &[input as u64])?;
        self.rec_islice(amounts);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let x = self.nodes.get(input).ok_or("invalid input")?;
            Ok(x.pad(pad_config(x.rank(), amounts)?)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_dot_general_node(
        &mut self,
        lhs: usize,
        rhs: usize,
        dims: &[usize],
    ) -> Result<i64, String> {
        self.begin(25, &[lhs as u64, rhs as u64])?;
        self.rec_slice(dims);
        let result = (|| -> FfiResult<tenferro_runtime::TracedTensor> {
            let a = self.nodes.get(lhs).ok_or("invalid lhs")?;
            let b = self.nodes.get(rhs).ok_or("invalid rhs")?;
            Ok(a.dot_general(b, dot_general_config(dims)?)?)
        })();
        let value = result.map_err(|err| err.to_string())?;
        Ok(self.push(value))
    }

    #[julia]
    pub fn traced_derivative(
        &mut self,
        output: usize,
        input: usize,
        seed: usize,
        forward: bool,
    ) -> Result<i64, String> {
        self.begin(26, &[output as u64, input as u64, seed as u64, forward as u64])?;
        let result = (|| -> FfiResult<Option<tenferro_runtime::TracedTensor>> {
            let y = self.nodes.get(output).ok_or("invalid output")?;
            let x = self.nodes.get(input).ok_or("invalid input")?;
            let seed = self.nodes.get(seed).ok_or("invalid seed")?;
            let ad = ad_context()?;
            Ok(if forward {
                ad.jvp_optional(y, x, seed)?
            } else {
                ad.vjp_optional(y, x, seed)?
            })
        })();
        match result {
            Ok(Some(value)) => Ok(self.push(value)),
            Ok(None) => Ok(-2),
            Err(err) => Err(err.to_string()),
        }
    }

    #[julia]
    pub fn traced_grad(&mut self, output: usize, input: usize) -> Result<i64, String> {
        self.begin(27, &[output as u64, input as u64])?;
        let result: Result<Option<tenferro_runtime::TracedTensor>, Box<dyn std::error::Error>> =
            (|| {
                let y = self.nodes.get(output).ok_or("invalid output")?;
                let x = self.nodes.get(input).ok_or("invalid input")?;
                let ad = ad_context()?;
                Ok(ad.grad_optional(y, x)?)
            })();
        match result {
            Ok(Some(value)) => Ok(self.push(value)),
            Ok(None) => Ok(-2),
            Err(err) => Err(err.to_string()),
        }
    }
}

impl TracedGraph {
    /// Nodes made so far, including the reserved ones of deferred reverse passes.
    fn node_count(&self) -> usize {
        self.nodes.len() + self.reserved
    }

    /// Trace the deferred reverse passes, then log the call `tag(words)` that is about to
    /// change the graph.
    fn begin(&mut self, tag: u64, words: &[u64]) -> Result<(), String> {
        self.materialize().map_err(|err| err.to_string())?;
        self.log.push(tag);
        self.log.extend_from_slice(words);
        Ok(())
    }

    fn rec_slice(&mut self, values: &[usize]) {
        self.log.push(values.len() as u64);
        self.log.extend(values.iter().map(|&value| value as u64));
    }

    fn rec_islice(&mut self, values: &[i64]) {
        self.log.push(values.len() as u64);
        self.log.extend(values.iter().map(|&value| value as u64));
    }

    /// Trace the deferred reverse passes; their derivatives get the reserved node ids.
    fn materialize(&mut self) -> FfiResult<()> {
        for pending in std::mem::take(&mut self.pending) {
            let y = self.nodes.get(pending.output).ok_or("invalid output")?;
            let seed = self.nodes.get(pending.seed).ok_or("invalid seed")?;
            let xs = pending
                .inputs
                .iter()
                .map(|&id| self.nodes.get(id).ok_or("invalid input"))
                .collect::<Result<Vec<_>, _>>()?;
            let grads = ad_context()?.vjp_many(y, &xs, seed)?;
            if !grads.iter().map(Option::is_some).eq(pending.pattern.iter().copied()) {
                return Err("a deferred reverse pass has other derivatives than its earlier trace".into());
            }
            self.reserved -= pending.pattern.iter().filter(|&&has| has).count();
            self.nodes.extend(grads.into_iter().flatten());
        }
        Ok(())
    }

    /// Compute the values of the nodes `ids` (none evaluated yet) as one program.
    ///
    /// The program is looked up first by the call log of this graph and `ids`: when an earlier
    /// graph with the same log evaluated the same nodes, its prepared program runs on this
    /// graph's leaves, and neither the deferred reverse passes nor the program are traced.
    fn evaluate_ids(&mut self, ids: Vec<usize>) -> FfiResult<()> {
        let mut key = Vec::with_capacity(self.log.len() + ids.len() + 2);
        key.extend_from_slice(&self.log);
        key.push(u64::MAX);
        key.push(ids.len() as u64);
        key.extend(ids.iter().map(|&id| id as u64));
        let nodes = &self.nodes;
        let cached = engine::with_engine_programs(|engine, programs| programs.run_call(engine, &key, nodes))??;
        let values = match cached {
            Some(values) if !verify_calls() => values,
            cached => {
                self.materialize()?;
                let tensors = ids
                    .iter()
                    .map(|&id| self.nodes.get(id).ok_or("invalid node"))
                    .collect::<Result<Vec<_>, _>>()?;
                let values = run_traced(&self.nodes, &tensors, Some(key.into()))?;
                if let Some(cached) = cached {
                    check_same_values(&cached, &values)?;
                }
                values
            }
        };
        if values.len() != ids.len() {
            return Err("traced program returned the wrong number of outputs".into());
        }
        self.values.extend(ids.into_iter().zip(values));
        Ok(())
    }

    fn push(&mut self, value: tenferro_runtime::TracedTensor) -> i64 {
        let id = self.nodes.len();
        self.nodes.push(value);
        id as i64
    }
}

enum TypedData {
    Bool(tenferro_tensor::TypedTensor<bool, tenferro_tensor::DynRank, tenferro_tensor::Host>),
    F32(tenferro_tensor::TypedTensor<f32, tenferro_tensor::DynRank, tenferro_tensor::Host>),
    F64(tenferro_tensor::TypedTensor<f64, tenferro_tensor::DynRank, tenferro_tensor::Host>),
    I32(tenferro_tensor::TypedTensor<i32, tenferro_tensor::DynRank, tenferro_tensor::Host>),
    I64(tenferro_tensor::TypedTensor<i64, tenferro_tensor::DynRank, tenferro_tensor::Host>),
    C32(
        tenferro_tensor::TypedTensor<
            num_complex::Complex32,
            tenferro_tensor::DynRank,
            tenferro_tensor::Host,
        >,
    ),
    C64(
        tenferro_tensor::TypedTensor<
            num_complex::Complex64,
            tenferro_tensor::DynRank,
            tenferro_tensor::Host,
        >,
    ),
}

macro_rules! typed_match {
    ($data:expr, |$tensor:ident| $body:expr) => {
        match $data {
            TypedData::Bool($tensor) => $body,
            TypedData::F32($tensor) => $body,
            TypedData::F64($tensor) => $body,
            TypedData::I32($tensor) => $body,
            TypedData::I64($tensor) => $body,
            TypedData::C32($tensor) => $body,
            TypedData::C64($tensor) => $body,
        }
    };
}

#[julia]
pub struct TypedStorage {
    data: TypedData,
}

#[julia]
impl TypedStorage {
    #[julia]
    pub fn new(data: &[u8], shape: &[usize], kind: i32) -> Result<Self, String> {
        let result = (|| -> FfiResult<TypedData> {
            let len = element_count(shape)?;
            macro_rules! make {
                ($variant:ident) => {
                    TypedData::$variant(tenferro_tensor::TypedTensor::from_host_vec_col_major(
                        shape.to_vec(),
                        decode(data, len)?,
                    )?)
                };
            }
            Ok(match kind {
                0 => make!(F32),
                1 => make!(F64),
                2 => make!(I32),
                3 => make!(I64),
                4 => make!(C32),
                5 => make!(C64),
                6 => make!(Bool),
                _ => return Err("unsupported element type".into()),
            })
        })();
        result
            .map(|data| Self { data })
            .map_err(|err| err.to_string())
    }
    #[julia]
    pub fn typed_copy(&self, out: &mut [u8]) -> i32 {
        typed_match!(&self.data, |t| i32::from(encode(t.as_slice(), out).is_err()))
    }
    #[julia]
    pub fn typed_get(&self, index: usize, out: &mut [u8]) -> i32 {
        typed_match!(&self.data, |t| match t.as_slice().get(index) {
            Some(v) => i32::from(encode(std::slice::from_ref(v), out).is_err()),
            None => 1,
        })
    }
    #[julia]
    pub fn typed_set(&mut self, index: usize, value: &[u8]) -> i32 {
        typed_match!(&mut self.data, |t| match t.host_data_mut().get_mut(index) {
            Some(v) => match decode(value, 1) {
                Ok(decoded) => {
                    *v = decoded[0];
                    0
                }
                Err(_) => 1,
            },
            None => 1,
        })
    }
}
