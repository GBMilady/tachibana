//! Tier 2 GPU compute backends (`gpu-metal`, `gpu-cuda`, `gpu-rocm`, `gpu-wgpu`) and unified
//! [`select_backend`] / [`env_backend`] runtime selection.
//!
//! - **`gpu-metal` (macOS / Apple Silicon):** Native Metal GPU compute backend using
//!   `Metal.framework` + `Foundation.framework` with zero external crate dependencies,
//!   persistent weight-buffer caching, reusable unified-memory activation scratch buffers,
//!   simdgroup-reduction `float4` GEMV (`tachibana_gemv_simd`), and 16x16 threadgroup-tiled
//!   shared-memory GEMM (`tachibana_gemm_tiled`).
//! - **`gpu-cuda` (Linux / NVIDIA):** Zero-SDK dynamic `dlopen` bridge to `libcudart.so` +
//!   `libcublas.so` with persistent VRAM weight-buffer caching and reusable scratch buffers.
//! - **`gpu-rocm` (Linux / AMD Instinct & Radeon):** Zero-SDK dynamic `dlopen` bridge to
//!   `libamdhip64.so` + `libhipblas.so` with persistent VRAM weight-buffer caching.
//! - **`gpu-wgpu` (Vulkan / DX12 / Metal / Intel Arc / AMD Windows / WebGPU):** Cross-vendor
//!   WGSL compute shader backend with 16x16 workgroup-tiled GEMM and persistent GPU buffers.

use crate::backend::{default_backend, ComputeBackend, CpuBackend};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

/// Preferred compute backend requested by a session, CLI flag, environment variable, or scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendPreference {
    /// Picks the best available compiled accelerator (Metal/CUDA/ROCm/wgpu if compiled & present,
    /// otherwise native CPU Accelerate/SIMD).
    #[default]
    Auto,
    CpuNative,
    CpuPortableSimd,
    Metal,
    Cuda,
    Rocm,
    Wgpu,
}

impl BackendPreference {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" | "cpu_native" | "native" => Some(Self::CpuNative),
            "simd" | "cpu_portable_simd" | "portable" => Some(Self::CpuPortableSimd),
            "metal" | "gpu-metal" => Some(Self::Metal),
            "cuda" | "gpu-cuda" => Some(Self::Cuda),
            "rocm" | "hip" | "gpu-rocm" => Some(Self::Rocm),
            "wgpu" | "gpu-wgpu" | "vulkan" | "dx12" | "webgpu" => Some(Self::Wgpu),
            _ => None,
        }
    }
}

/// Lists all Tier 2 GPU backend features compiled into this build of `tachibana-core`.
pub fn compiled_gpu_backends() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut out = Vec::new();
    #[cfg(all(target_os = "macos", feature = "gpu-metal"))]
    out.push("gpu-metal");
    #[cfg(feature = "gpu-cuda")]
    out.push("gpu-cuda");
    #[cfg(feature = "gpu-rocm")]
    out.push("gpu-rocm");
    #[cfg(feature = "gpu-wgpu")]
    out.push("gpu-wgpu");
    out
}

/// Resolves a [`BackendPreference`] into a ready [`ComputeBackend`].
pub fn select_backend(pref: BackendPreference) -> Result<Arc<dyn ComputeBackend>> {
    match pref {
        BackendPreference::Auto => {
            #[cfg(all(target_os = "macos", feature = "gpu-metal"))]
            if let Ok(m) = metal::MetalBackend::try_new() {
                return Ok(Arc::new(m));
            }
            #[cfg(feature = "gpu-cuda")]
            if let Ok(c) = cuda::CudaBackend::try_new() {
                return Ok(Arc::new(c));
            }
            #[cfg(feature = "gpu-rocm")]
            if let Ok(r) = rocm::RocmBackend::try_new() {
                return Ok(Arc::new(r));
            }
            #[cfg(feature = "gpu-wgpu")]
            if let Ok(w) = wgpu_slot::WgpuBackend::try_new() {
                return Ok(Arc::new(w));
            }
            Ok(default_backend())
        }
        BackendPreference::CpuNative => Ok(default_backend()),
        BackendPreference::CpuPortableSimd => Ok(Arc::new(CpuBackend::portable_simd())),
        BackendPreference::Metal => {
            #[cfg(all(target_os = "macos", feature = "gpu-metal"))]
            {
                return Ok(Arc::new(metal::MetalBackend::try_new()?));
            }
            #[cfg(not(all(target_os = "macos", feature = "gpu-metal")))]
            anyhow::bail!("Metal GPU backend not enabled in this build (compile on macOS with feature `gpu-metal`)")
        }
        BackendPreference::Cuda => {
            #[cfg(feature = "gpu-cuda")]
            {
                return Ok(Arc::new(cuda::CudaBackend::try_new()?));
            }
            #[cfg(not(feature = "gpu-cuda"))]
            anyhow::bail!("CUDA GPU backend not enabled in this build (compile with feature `gpu-cuda`)")
        }
        BackendPreference::Rocm => {
            #[cfg(feature = "gpu-rocm")]
            {
                return Ok(Arc::new(rocm::RocmBackend::try_new()?));
            }
            #[cfg(not(feature = "gpu-rocm"))]
            anyhow::bail!("AMD ROCm/HIP GPU backend not enabled in this build (compile with feature `gpu-rocm`)")
        }
        BackendPreference::Wgpu => {
            #[cfg(feature = "gpu-wgpu")]
            {
                return Ok(Arc::new(wgpu_slot::WgpuBackend::try_new()?));
            }
            #[cfg(not(feature = "gpu-wgpu"))]
            anyhow::bail!("wgpu backend not enabled in this build (compile with feature `gpu-wgpu`)")
        }
    }
}

/// Reads `TACHIBANA_BACKEND` (`auto|cpu|simd|metal|cuda|rocm|wgpu`), returning `None` if unset.
pub fn preferred_backend_from_env() -> Option<BackendPreference> {
    std::env::var("TACHIBANA_BACKEND")
        .ok()
        .and_then(|v| BackendPreference::parse(&v))
}

/// Process-wide backend honoring `TACHIBANA_BACKEND` if set (falling back to [`default_backend`]).
///
/// Unlike [`default_backend`] (always CPU for strict determinism unless overridden), `env_backend()`
/// lets `tachibana serve` and `NativeProvider` opt into compiled Metal/CUDA/ROCm/wgpu backends
/// via `--backend` or `TACHIBANA_BACKEND`.
pub fn env_backend() -> Arc<dyn ComputeBackend> {
    if let Some(pref) = preferred_backend_from_env() {
        static ENV_BACKEND: OnceLock<Arc<dyn ComputeBackend>> = OnceLock::new();
        return ENV_BACKEND
            .get_or_init(|| select_backend(pref).unwrap_or_else(|_| default_backend()))
            .clone();
    }
    default_backend()
}

/// Fast 4-word content fingerprint (`O(1)`, ~2 ns) guarding `(ptr, len)` GPU weight caches
/// against host buffer reuse or in-place mutation (e.g., LoRA merge or reused test Vecs).
#[allow(dead_code)]
#[inline]
fn weight_fingerprint(a: &[f32]) -> [u32; 4] {
    let n = a.len();
    if n == 0 {
        return [0; 4];
    }
    [
        a[0].to_bits(),
        a[n / 3].to_bits(),
        a[(2 * n) / 3].to_bits(),
        a[n - 1].to_bits(),
    ]
}

#[allow(dead_code)]
const WEIGHT_CACHE_MAX_ENTRIES: usize = 512;
#[allow(dead_code)]
#[cfg(target_pointer_width = "64")]
const WEIGHT_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4 GiB
#[allow(dead_code)]
#[cfg(not(target_pointer_width = "64"))]
const WEIGHT_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024; // 512 MiB on 32-bit / wasm32

// ---- Native Apple Silicon Metal GPU Compute Backend (Zero External Crates) ---------------

#[cfg(all(target_os = "macos", feature = "gpu-metal"))]
pub mod metal {
    use super::{weight_fingerprint, WEIGHT_CACHE_MAX_BYTES, WEIGHT_CACHE_MAX_ENTRIES};
    use crate::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use crate::capabilities::ExecutionPolicy;
    use anyhow::{anyhow, bail, Result};
    use std::collections::HashMap;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::sync::Mutex;

    type ObjcId = *mut c_void;
    type ObjcSel = *const c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MtlSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KernelDims {
        rows: u32,
        cols: u32,
        batch: u32,
    }

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> ObjcId;
        fn MTLCopyAllDevices() -> ObjcId;
    }

    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}

    #[link(name = "objc")]
    extern "C" {
        fn objc_getClass(name: *const c_char) -> ObjcId;
        fn sel_registerName(name: *const c_char) -> ObjcSel;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    struct AutoreleasePool(*mut c_void);
    impl AutoreleasePool {
        unsafe fn new() -> Self {
            Self(objc_autoreleasePoolPush())
        }
    }
    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            unsafe { objc_autoreleasePoolPop(self.0) };
        }
    }

    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;

    /// Inline Metal Shading Language kernels compiled live on the Apple Silicon GPU:
    /// - `tachibana_gemv_simd`: 32-lane simdgroup-reduction `float4` GEMV (1 simdgroup per row).
    /// - `tachibana_gemm_tiled`: 16x16 threadgroup shared-memory tiled GEMM.
    /// - `tachibana_gemv_t` / `tachibana_gemv_t_accum`: transposed matvec kernels.
    pub const METAL_SHADER_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Dims {
    uint rows;
    uint cols;
    uint batch;
};

// One 32-thread simdgroup cooperatively computes one output row with perfectly coalesced loads.
kernel void tachibana_gemv_simd(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= d.rows) return;
    device const float* row = A + (size_t)r * (size_t)d.cols;
    float acc = 0.0f;
    for (uint c = lane; c < d.cols; c += 32u) {
        acc = fma(row[c], x[c], acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        y[r] = total;
    }
}

kernel void tachibana_gemv_t(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= d.cols) return;
    float acc = 0.0f;
    for (uint r = 0; r < d.rows; ++r) {
        acc += A[(size_t)r * (size_t)d.cols + (size_t)col] * x[r];
    }
    y[col] = acc;
}

kernel void tachibana_gemv_t_accum(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= d.cols) return;
    float acc = y[col];
    for (uint r = 0; r < d.rows; ++r) {
        acc += A[(size_t)r * (size_t)d.cols + (size_t)col] * x[r];
    }
    y[col] = acc;
}

// 16x16 shared-memory tiled GEMM: Y[b, r] = sum_k X[b, k] * A[r, k]
kernel void tachibana_gemm_tiled(
    device const float* A [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]])
{
    constexpr uint TILE = 16u;
    threadgroup float As[TILE][TILE];
    threadgroup float Xs[TILE][TILE];

    uint r = tgid.x * TILE + lid.x;
    uint b = tgid.y * TILE + lid.y;
    float acc = 0.0f;

    uint n_tiles = (d.cols + TILE - 1u) / TILE;
    for (uint t = 0u; t < n_tiles; ++t) {
        uint k_a = t * TILE + lid.y;
        uint k_x = t * TILE + lid.x;
        As[lid.x][lid.y] = (r < d.rows && k_a < d.cols) ? A[(size_t)r * (size_t)d.cols + (size_t)k_a] : 0.0f;
        Xs[lid.y][lid.x] = (b < d.batch && k_x < d.cols) ? X[(size_t)b * (size_t)d.cols + (size_t)k_x] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < TILE; ++k) {
            acc = fma(As[lid.x][k], Xs[lid.y][k], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r < d.rows && b < d.batch) {
        Y[(size_t)b * (size_t)d.rows + (size_t)r] = acc;
    }
}
"#;

    unsafe fn sel(name: &str) -> ObjcSel {
        let c = CString::new(name).unwrap();
        sel_registerName(c.as_ptr())
    }

    unsafe fn ns_string(s: &str) -> ObjcId {
        let cls = objc_getClass(c"NSString".as_ptr());
        let c = CString::new(s).unwrap();
        let f: extern "C" fn(ObjcId, ObjcSel, *const c_char) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
        f(cls, sel("stringWithUTF8String:"), c.as_ptr())
    }

    unsafe fn ns_string_to_rust(ns: ObjcId) -> String {
        if ns.is_null() {
            return String::new();
        }
        let f: extern "C" fn(ObjcId, ObjcSel) -> *const c_char = std::mem::transmute(objc_msgSend as *const ());
        let p = f(ns, sel("UTF8String"));
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }

    unsafe fn objc_retain(obj: ObjcId) -> ObjcId {
        if !obj.is_null() {
            let f: extern "C" fn(ObjcId, ObjcSel) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
            f(obj, sel("retain"))
        } else {
            obj
        }
    }

    unsafe fn objc_release(obj: ObjcId) {
        if !obj.is_null() {
            let f: extern "C" fn(ObjcId, ObjcSel) = std::mem::transmute(objc_msgSend as *const ());
            f(obj, sel("release"));
        }
    }

    unsafe fn acquire_metal_device() -> ObjcId {
        let dev = MTLCreateSystemDefaultDevice();
        if !dev.is_null() {
            return dev;
        }
        let devices = MTLCopyAllDevices();
        if devices.is_null() {
            return std::ptr::null_mut();
        }
        let f_count: extern "C" fn(ObjcId, ObjcSel) -> usize = std::mem::transmute(objc_msgSend as *const ());
        let count = f_count(devices, sel("count"));
        let picked = if count > 0 {
            let f_obj: extern "C" fn(ObjcId, ObjcSel, usize) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
            objc_retain(f_obj(devices, sel("objectAtIndex:"), 0))
        } else {
            std::ptr::null_mut()
        };
        objc_release(devices);
        picked
    }

    unsafe fn objc_msg0(obj: ObjcId, s: &str) -> ObjcId {
        let f: extern "C" fn(ObjcId, ObjcSel) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
        f(obj, sel(s))
    }

    unsafe fn objc_msg0_void(obj: ObjcId, s: &str) {
        let f: extern "C" fn(ObjcId, ObjcSel) = std::mem::transmute(objc_msgSend as *const ());
        f(obj, sel(s));
    }

    unsafe fn buf_contents_mut(buf: ObjcId) -> *mut f32 {
        let f: extern "C" fn(ObjcId, ObjcSel) -> *mut f32 = std::mem::transmute(objc_msgSend as *const ());
        f(buf, sel("contents"))
    }

    unsafe fn new_buf_empty(device: ObjcId, bytes: usize) -> ObjcId {
        let f: extern "C" fn(ObjcId, ObjcSel, usize, usize) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
        f(device, sel("newBufferWithLength:options:"), bytes.max(4), MTL_RESOURCE_STORAGE_MODE_SHARED)
    }

    unsafe fn new_buf_from_slice(device: ObjcId, data: &[f32]) -> ObjcId {
        let f: extern "C" fn(ObjcId, ObjcSel, *const c_void, usize, usize) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
        f(device, sel("newBufferWithBytes:length:options:"), data.as_ptr() as *const c_void, std::mem::size_of_val(data), MTL_RESOURCE_STORAGE_MODE_SHARED)
    }

    unsafe fn make_pipeline(device: ObjcId, lib: ObjcId, fn_name: &str) -> Result<ObjcId> {
        let f_fn: extern "C" fn(ObjcId, ObjcSel, ObjcId) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
        let func = f_fn(lib, sel("newFunctionWithName:"), ns_string(fn_name));
        if func.is_null() {
            bail!("Metal shader function `{fn_name}` not found");
        }
        let mut err: ObjcId = std::ptr::null_mut();
        let f_pso: extern "C" fn(ObjcId, ObjcSel, ObjcId, *mut ObjcId) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
        let pso = f_pso(device, sel("newComputePipelineStateWithFunction:error:"), func, &mut err);
        objc_release(func);
        if pso.is_null() {
            let desc = if !err.is_null() {
                ns_string_to_rust(objc_msg0(err, "localizedDescription"))
            } else {
                "unknown error".into()
            };
            bail!("Metal failed to compile pipeline `{fn_name}`: {desc}");
        }
        Ok(pso)
    }

    struct MetalWeightEntry {
        buf: ObjcId,
        bytes: usize,
        fp: [u32; 4],
        tick: u64,
    }

    struct MetalScratch {
        buf: ObjcId,
        cap_bytes: usize,
    }

    impl MetalScratch {
        fn empty() -> Self {
            Self { buf: std::ptr::null_mut(), cap_bytes: 0 }
        }
        unsafe fn ensure(&mut self, device: ObjcId, bytes: usize) -> ObjcId {
            let need = bytes.max(4);
            if self.cap_bytes < need || self.buf.is_null() {
                if !self.buf.is_null() {
                    objc_release(self.buf);
                }
                self.buf = new_buf_empty(device, need);
                self.cap_bytes = if self.buf.is_null() { 0 } else { need };
            }
            self.buf
        }
        unsafe fn release(&mut self) {
            if !self.buf.is_null() {
                objc_release(self.buf);
                self.buf = std::ptr::null_mut();
                self.cap_bytes = 0;
            }
        }
    }

    struct MetalCache {
        weights: HashMap<(usize, usize), MetalWeightEntry>,
        total_weight_bytes: usize,
        clock: u64,
        scratch_x: MetalScratch,
        scratch_y: MetalScratch,
    }

    impl MetalCache {
        fn new() -> Self {
            Self {
                weights: HashMap::new(),
                total_weight_bytes: 0,
                clock: 0,
                scratch_x: MetalScratch::empty(),
                scratch_y: MetalScratch::empty(),
            }
        }

        unsafe fn get_or_upload_weight(&mut self, device: ObjcId, a: &[f32]) -> ObjcId {
            self.clock += 1;
            let tick = self.clock;
            let bytes = std::mem::size_of_val(a);
            let key = (a.as_ptr() as usize, bytes);
            let fp = weight_fingerprint(a);

            if let Some(entry) = self.weights.get_mut(&key) {
                entry.tick = tick;
                if entry.fp != fp {
                    // Underlying host slice changed in place; update shared buffer in place.
                    let ptr = buf_contents_mut(entry.buf);
                    if !ptr.is_null() {
                        std::ptr::copy_nonoverlapping(a.as_ptr(), ptr, a.len());
                        entry.fp = fp;
                    }
                }
                return entry.buf;
            }

            // Evict oldest entries if cache exceeds count or byte budget.
            while (self.weights.len() >= WEIGHT_CACHE_MAX_ENTRIES || self.total_weight_bytes + bytes > WEIGHT_CACHE_MAX_BYTES)
                && !self.weights.is_empty()
            {
                if let Some((&evict_key, _)) = self.weights.iter().min_by_key(|(_, e)| e.tick) {
                    if let Some(old) = self.weights.remove(&evict_key) {
                        self.total_weight_bytes = self.total_weight_bytes.saturating_sub(old.bytes);
                        objc_release(old.buf);
                    }
                } else {
                    break;
                }
            }

            let buf = new_buf_from_slice(device, a);
            if !buf.is_null() {
                self.total_weight_bytes += bytes;
                self.weights.insert(key, MetalWeightEntry { buf, bytes, fp, tick });
            }
            buf
        }

        unsafe fn release_all(&mut self) {
            for (_, entry) in self.weights.drain() {
                objc_release(entry.buf);
            }
            self.total_weight_bytes = 0;
            self.scratch_x.release();
            self.scratch_y.release();
        }
    }

    /// Native Apple Silicon Metal [`ComputeBackend`] with persistent weight buffer caching,
    /// simdgroup GEMV, and 16x16 shared-memory tiled GEMM.
    pub struct MetalBackend {
        device: ObjcId,
        queue: ObjcId,
        pso_gemv_simd: ObjcId,
        pso_gemv_t: ObjcId,
        pso_gemv_t_accum: ObjcId,
        pso_gemm_tiled: ObjcId,
        cache: Mutex<MetalCache>,
        device_name: String,
        min_gpu_macs: usize,
        cpu_fallback: CpuBackend,
    }

    unsafe impl Send for MetalBackend {}
    unsafe impl Sync for MetalBackend {}

    impl Drop for MetalBackend {
        fn drop(&mut self) {
            unsafe {
                let _pool = AutoreleasePool::new();
                if let Ok(mut c) = self.cache.lock() {
                    c.release_all();
                }
                objc_release(self.pso_gemv_simd);
                objc_release(self.pso_gemv_t);
                objc_release(self.pso_gemv_t_accum);
                objc_release(self.pso_gemm_tiled);
                objc_release(self.queue);
                objc_release(self.device);
            }
        }
    }

    impl MetalBackend {
        pub fn try_new() -> Result<Self> {
            Self::try_new_with_threshold(524_288)
        }

        pub fn try_new_force_gpu() -> Result<Self> {
            Self::try_new_with_threshold(0)
        }

        pub fn try_new_with_threshold(min_gpu_macs: usize) -> Result<Self> {
            unsafe {
                let _pool = AutoreleasePool::new();
                let device = acquire_metal_device();
                if device.is_null() {
                    bail!("no Metal GPU device available on this macOS host");
                }
                let device_name = ns_string_to_rust(objc_msg0(device, "name"));
                let queue = objc_msg0(device, "newCommandQueue");
                if queue.is_null() {
                    objc_release(device);
                    bail!("Metal failed to create command queue");
                }
                let mut err: ObjcId = std::ptr::null_mut();
                let f_lib: extern "C" fn(ObjcId, ObjcSel, ObjcId, ObjcId, *mut ObjcId) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
                let lib = f_lib(device, sel("newLibraryWithSource:options:error:"), ns_string(METAL_SHADER_SRC), std::ptr::null_mut(), &mut err);
                if lib.is_null() {
                    let desc = if !err.is_null() {
                        ns_string_to_rust(objc_msg0(err, "localizedDescription"))
                    } else {
                        "unknown shader compile error".into()
                    };
                    objc_release(queue);
                    objc_release(device);
                    return Err(anyhow!("Metal shader compilation failed: {desc}"));
                }
                let pso_gemv_simd = match make_pipeline(device, lib, "tachibana_gemv_simd") {
                    Ok(p) => p,
                    Err(e) => {
                        objc_release(lib);
                        objc_release(queue);
                        objc_release(device);
                        return Err(e);
                    }
                };
                let pso_gemv_t = match make_pipeline(device, lib, "tachibana_gemv_t") {
                    Ok(p) => p,
                    Err(e) => {
                        objc_release(pso_gemv_simd);
                        objc_release(lib);
                        objc_release(queue);
                        objc_release(device);
                        return Err(e);
                    }
                };
                let pso_gemv_t_accum = match make_pipeline(device, lib, "tachibana_gemv_t_accum") {
                    Ok(p) => p,
                    Err(e) => {
                        objc_release(pso_gemv_t);
                        objc_release(pso_gemv_simd);
                        objc_release(lib);
                        objc_release(queue);
                        objc_release(device);
                        return Err(e);
                    }
                };
                let pso_gemm_tiled = match make_pipeline(device, lib, "tachibana_gemm_tiled") {
                    Ok(p) => p,
                    Err(e) => {
                        objc_release(pso_gemv_t_accum);
                        objc_release(pso_gemv_t);
                        objc_release(pso_gemv_simd);
                        objc_release(lib);
                        objc_release(queue);
                        objc_release(device);
                        return Err(e);
                    }
                };
                objc_release(lib);
                Ok(Self {
                    device,
                    queue,
                    pso_gemv_simd,
                    pso_gemv_t,
                    pso_gemv_t_accum,
                    pso_gemm_tiled,
                    cache: Mutex::new(MetalCache::new()),
                    device_name,
                    min_gpu_macs,
                    cpu_fallback: CpuBackend::native(),
                })
            }
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        /// Number of persistent weight matrices currently cached in Metal GPU memory.
        pub fn cached_weight_buffers(&self) -> usize {
            self.cache.lock().map(|c| c.weights.len()).unwrap_or(0)
        }

        unsafe fn dispatch(
            &self,
            pso: ObjcId,
            a: &[f32],
            x: &[f32],
            y: &mut [f32],
            init_y: bool,
            dims: KernelDims,
            use_threadgroups: bool,
            grid_or_tgs: MtlSize,
            tg: MtlSize,
        ) -> bool {
            let _pool = AutoreleasePool::new();
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            let buf_a = cache.get_or_upload_weight(self.device, a);
            let buf_x = cache.scratch_x.ensure(self.device, std::mem::size_of_val(x));
            let buf_y = cache.scratch_y.ensure(self.device, std::mem::size_of_val(y));
            if buf_a.is_null() || buf_x.is_null() || buf_y.is_null() {
                return false;
            }
            let ptr_x = buf_contents_mut(buf_x);
            let ptr_y = buf_contents_mut(buf_y);
            if ptr_x.is_null() || ptr_y.is_null() {
                return false;
            }
            std::ptr::copy_nonoverlapping(x.as_ptr(), ptr_x, x.len());
            if init_y {
                std::ptr::copy_nonoverlapping(y.as_ptr(), ptr_y, y.len());
            }

            let cmd = objc_msg0(self.queue, "commandBuffer");
            let enc = if cmd.is_null() { std::ptr::null_mut() } else { objc_msg0(cmd, "computeCommandEncoder") };
            if cmd.is_null() || enc.is_null() {
                return false;
            }

            let set_pso: extern "C" fn(ObjcId, ObjcSel, ObjcId) = std::mem::transmute(objc_msgSend as *const ());
            set_pso(enc, sel("setComputePipelineState:"), pso);

            let set_buf: extern "C" fn(ObjcId, ObjcSel, ObjcId, usize, usize) = std::mem::transmute(objc_msgSend as *const ());
            set_buf(enc, sel("setBuffer:offset:atIndex:"), buf_a, 0, 0);
            set_buf(enc, sel("setBuffer:offset:atIndex:"), buf_x, 0, 1);
            set_buf(enc, sel("setBuffer:offset:atIndex:"), buf_y, 0, 2);

            let set_bytes: extern "C" fn(ObjcId, ObjcSel, *const c_void, usize, usize) = std::mem::transmute(objc_msgSend as *const ());
            set_bytes(enc, sel("setBytes:length:atIndex:"), &dims as *const KernelDims as *const c_void, std::mem::size_of::<KernelDims>(), 3);

            let dispatch_fn: extern "C" fn(ObjcId, ObjcSel, MtlSize, MtlSize) = std::mem::transmute(objc_msgSend as *const ());
            if use_threadgroups {
                dispatch_fn(enc, sel("dispatchThreadgroups:threadsPerThreadgroup:"), grid_or_tgs, tg);
            } else {
                dispatch_fn(enc, sel("dispatchThreads:threadsPerThreadgroup:"), grid_or_tgs, tg);
            }

            objc_msg0_void(enc, "endEncoding");
            objc_msg0_void(cmd, "commit");
            objc_msg0_void(cmd, "waitUntilCompleted");

            // MTLCommandBufferStatusCompleted == 4
            let get_status: extern "C" fn(ObjcId, ObjcSel) -> usize = std::mem::transmute(objc_msgSend as *const ());
            let ok = get_status(cmd, sel("status")) == 4;
            if ok {
                std::ptr::copy_nonoverlapping(ptr_y as *const f32, y.as_mut_ptr(), y.len());
            }
            ok
        }
    }

    impl ComputeBackend for MetalBackend {
        fn name(&self) -> &'static str {
            "gpu-metal"
        }

        fn device_kind(&self) -> DeviceKind {
            DeviceKind::Metal
        }

        fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 {
            self.cpu_fallback.dot(x, y, policy)
        }

        fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
            if rows == 0 || cols == 0 {
                y[..rows].fill(0.0);
                return;
            }
            if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                self.cpu_fallback.gemv(a, rows, cols, x, y, policy);
                return;
            }
            let dims = KernelDims { rows: rows as u32, cols: cols as u32, batch: 1 };
            // 1 threadgroup (32-lane simdgroup) per output row
            let grid = MtlSize { width: rows * 32, height: 1, depth: 1 };
            let tg = MtlSize { width: 32, height: 1, depth: 1 };
            if !unsafe { self.dispatch(self.pso_gemv_simd, &a[..rows * cols], &x[..cols], &mut y[..rows], false, dims, false, grid, tg) } {
                self.cpu_fallback.gemv(a, rows, cols, x, y, policy);
            }
        }

        fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
            if rows == 0 || cols == 0 {
                y[..cols].fill(0.0);
                return;
            }
            if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                self.cpu_fallback.gemv_t(a, rows, cols, x, y, policy);
                return;
            }
            let dims = KernelDims { rows: rows as u32, cols: cols as u32, batch: 1 };
            let grid = MtlSize { width: cols, height: 1, depth: 1 };
            let tg = MtlSize { width: cols.min(64).max(1), height: 1, depth: 1 };
            if !unsafe { self.dispatch(self.pso_gemv_t, &a[..rows * cols], &x[..rows], &mut y[..cols], false, dims, false, grid, tg) } {
                self.cpu_fallback.gemv_t(a, rows, cols, x, y, policy);
            }
        }

        fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
            if rows == 0 || cols == 0 {
                return;
            }
            if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                self.cpu_fallback.gemv_t_accum(a, rows, cols, x, y, policy);
                return;
            }
            let dims = KernelDims { rows: rows as u32, cols: cols as u32, batch: 1 };
            let grid = MtlSize { width: cols, height: 1, depth: 1 };
            let tg = MtlSize { width: cols.min(64).max(1), height: 1, depth: 1 };
            if !unsafe { self.dispatch(self.pso_gemv_t_accum, &a[..rows * cols], &x[..rows], &mut y[..cols], true, dims, false, grid, tg) } {
                self.cpu_fallback.gemv_t_accum(a, rows, cols, x, y, policy);
            }
        }

        fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= batch * cols && y.len() >= batch * rows);
            if batch == 0 || rows == 0 || cols == 0 {
                y[..batch * rows].fill(0.0);
                return;
            }
            if batch == 1 {
                self.gemv(a, rows, cols, &x[..cols], &mut y[..rows], policy);
                return;
            }
            if policy == ExecutionPolicy::ParityStrict || batch.saturating_mul(rows).saturating_mul(cols) < self.min_gpu_macs {
                self.cpu_fallback.gemm(a, rows, cols, x, batch, y, policy);
                return;
            }
            let dims = KernelDims { rows: rows as u32, cols: cols as u32, batch: batch as u32 };
            let grid = MtlSize { width: rows.div_ceil(16) * 16, height: batch.div_ceil(16) * 16, depth: 1 };
            let tg = MtlSize { width: 16, height: 16, depth: 1 };
            if !unsafe { self.dispatch(self.pso_gemm_tiled, &a[..rows * cols], &x[..batch * cols], &mut y[..batch * rows], false, dims, false, grid, tg) } {
                self.cpu_fallback.gemm(a, rows, cols, x, batch, y, policy);
            }
        }

        fn gemm_ephemeral(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
            self.cpu_fallback.gemm(a, rows, cols, x, batch, y, policy);
        }

        fn exp_inplace(&self, x: &mut [f32]) {
            self.cpu_fallback.exp_inplace(x);
        }
    }
}

// ---- Zero-SDK Dynamic CUDA / cuBLAS Compute Backend (`gpu-cuda`) -------------------------

#[cfg(feature = "gpu-cuda")]
pub mod cuda {
    #[cfg(target_os = "linux")]
    use super::{weight_fingerprint, WEIGHT_CACHE_MAX_BYTES, WEIGHT_CACHE_MAX_ENTRIES};
    use crate::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use crate::capabilities::ExecutionPolicy;
    use anyhow::{bail, Result};

    #[cfg(target_os = "linux")]
    mod imp {
        use super::*;
        use std::collections::HashMap;
        use std::ffi::{c_int, c_void, CStr};
        use std::sync::Mutex;

        const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
        const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
        const CUBLAS_OP_N: c_int = 0;
        const CUBLAS_OP_T: c_int = 1;

        type FnCudaGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
        type FnCudaMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
        type FnCudaFree = unsafe extern "C" fn(*mut c_void) -> c_int;
        type FnCudaMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
        type FnCudaDeviceSynchronize = unsafe extern "C" fn() -> c_int;

        type FnCublasCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
        type FnCublasDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
        type FnCublasSgemv = unsafe extern "C" fn(
            *mut c_void, c_int, c_int, c_int, *const f32, *const f32, c_int, *const f32, c_int, *const f32, *mut f32, c_int,
        ) -> c_int;
        type FnCublasSgemm = unsafe extern "C" fn(
            *mut c_void, c_int, c_int, c_int, c_int, c_int, *const f32, *const f32, c_int, *const f32, c_int, *const f32, *mut f32, c_int,
        ) -> c_int;

        struct DevBuf {
            ptr: *mut c_void,
            cap: usize,
        }

        impl DevBuf {
            fn empty() -> Self {
                Self { ptr: std::ptr::null_mut(), cap: 0 }
            }
            unsafe fn ensure(&mut self, bytes: usize, malloc: FnCudaMalloc, free: FnCudaFree) -> Result<*mut c_void> {
                let need = bytes.max(4);
                if self.cap < need {
                    if !self.ptr.is_null() {
                        free(self.ptr);
                        self.ptr = std::ptr::null_mut();
                        self.cap = 0;
                    }
                    let rc = malloc(&mut self.ptr, need);
                    if rc != 0 || self.ptr.is_null() {
                        bail!("cudaMalloc({need} bytes) failed with status {rc}");
                    }
                    self.cap = need;
                }
                Ok(self.ptr)
            }
            unsafe fn free_if_needed(&mut self, free: FnCudaFree) {
                if !self.ptr.is_null() {
                    free(self.ptr);
                    self.ptr = std::ptr::null_mut();
                    self.cap = 0;
                }
            }
        }

        struct CudaWeightEntry {
            ptr: *mut c_void,
            bytes: usize,
            fp: [u32; 4],
            tick: u64,
        }

        struct CudaState {
            cudart_lib: *mut c_void,
            cublas_lib: *mut c_void,
            handle: *mut c_void,
            cuda_malloc: FnCudaMalloc,
            cuda_free: FnCudaFree,
            cuda_memcpy: FnCudaMemcpy,
            cuda_sync: FnCudaDeviceSynchronize,
            cublas_destroy: FnCublasDestroy,
            cublas_sgemv: FnCublasSgemv,
            cublas_sgemm: FnCublasSgemm,
            weights: HashMap<(usize, usize), CudaWeightEntry>,
            total_weight_bytes: usize,
            clock: u64,
            d_x: DevBuf,
            d_y: DevBuf,
        }

        unsafe impl Send for CudaState {}

        impl CudaState {
            unsafe fn get_or_upload_weight(&mut self, a: &[f32]) -> Result<*mut c_void> {
                self.clock += 1;
                let tick = self.clock;
                let bytes = std::mem::size_of_val(a);
                let key = (a.as_ptr() as usize, bytes);
                let fp = weight_fingerprint(a);

                if let Some(entry) = self.weights.get_mut(&key) {
                    entry.tick = tick;
                    if entry.fp != fp {
                        let rc = (self.cuda_memcpy)(entry.ptr, a.as_ptr() as *const c_void, bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                        if rc != 0 {
                            bail!("cudaMemcpy H2D weight refresh failed ({rc})");
                        }
                        entry.fp = fp;
                    }
                    return Ok(entry.ptr);
                }

                while (self.weights.len() >= WEIGHT_CACHE_MAX_ENTRIES || self.total_weight_bytes + bytes > WEIGHT_CACHE_MAX_BYTES)
                    && !self.weights.is_empty()
                {
                    if let Some((&evict_key, _)) = self.weights.iter().min_by_key(|(_, e)| e.tick) {
                        if let Some(old) = self.weights.remove(&evict_key) {
                            self.total_weight_bytes = self.total_weight_bytes.saturating_sub(old.bytes);
                            (self.cuda_free)(old.ptr);
                        }
                    } else {
                        break;
                    }
                }

                let mut ptr: *mut c_void = std::ptr::null_mut();
                let rc = (self.cuda_malloc)(&mut ptr, bytes.max(4));
                if rc != 0 || ptr.is_null() {
                    bail!("cudaMalloc weight ({bytes} bytes) failed ({rc})");
                }
                let rc = (self.cuda_memcpy)(ptr, a.as_ptr() as *const c_void, bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                if rc != 0 {
                    (self.cuda_free)(ptr);
                    bail!("cudaMemcpy H2D weight failed ({rc})");
                }
                self.total_weight_bytes += bytes;
                self.weights.insert(key, CudaWeightEntry { ptr, bytes, fp, tick });
                Ok(ptr)
            }
        }

        impl Drop for CudaState {
            fn drop(&mut self) {
                unsafe {
                    for (_, entry) in self.weights.drain() {
                        (self.cuda_free)(entry.ptr);
                    }
                    self.d_x.free_if_needed(self.cuda_free);
                    self.d_y.free_if_needed(self.cuda_free);
                    if !self.handle.is_null() {
                        (self.cublas_destroy)(self.handle);
                    }
                    if !self.cublas_lib.is_null() {
                        libc::dlclose(self.cublas_lib);
                    }
                    if !self.cudart_lib.is_null() {
                        libc::dlclose(self.cudart_lib);
                    }
                }
            }
        }

        unsafe fn dlopen_any(names: &[&CStr]) -> *mut c_void {
            for name in names {
                let h = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !h.is_null() {
                    return h;
                }
            }
            std::ptr::null_mut()
        }

        unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &CStr) -> Result<T> {
            let p = libc::dlsym(lib, name.as_ptr());
            if p.is_null() {
                bail!("missing CUDA symbol {}", name.to_string_lossy());
            }
            Ok(std::mem::transmute_copy(&p))
        }

        fn query_device_name() -> String {
            if let Ok(out) = std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=name", "--format=csv,noheader"])
                .output()
            {
                if out.status.success() {
                    if let Some(first) = String::from_utf8_lossy(&out.stdout).lines().next() {
                        let s = first.trim();
                        if !s.is_empty() {
                            return s.to_string();
                        }
                    }
                }
            }
            "NVIDIA CUDA GPU".into()
        }

        pub fn driver_available() -> bool {
            unsafe {
                let rt = dlopen_any(&[
                    c"libcudart.so",
                    c"libcudart.so.13",
                    c"libcudart.so.12",
                    c"libcudart.so.11.0",
                    c"libcudart.so.11",
                    c"/usr/local/cuda/lib64/libcudart.so",
                ]);
                if rt.is_null() {
                    return false;
                }
                let ok = load_sym::<FnCudaGetDeviceCount>(rt, c"cudaGetDeviceCount")
                    .ok()
                    .map(|f| {
                        let mut n: c_int = 0;
                        f(&mut n) == 0 && n > 0
                    })
                    .unwrap_or(false);
                libc::dlclose(rt);
                if !ok {
                    return false;
                }
                let blas = dlopen_any(&[
                    c"libcublas.so",
                    c"libcublas.so.13",
                    c"libcublas.so.12",
                    c"libcublas.so.11",
                    c"/usr/local/cuda/lib64/libcublas.so",
                ]);
                if blas.is_null() {
                    return false;
                }
                libc::dlclose(blas);
                true
            }
        }

        pub struct CudaBackend {
            state: Mutex<CudaState>,
            device_name: String,
            min_gpu_macs: usize,
            fallback: CpuBackend,
        }

        impl CudaBackend {
            pub fn try_new() -> Result<Self> {
                Self::try_new_with_threshold(65_536)
            }

            pub fn try_new_force_gpu() -> Result<Self> {
                Self::try_new_with_threshold(0)
            }

            pub fn try_new_with_threshold(min_gpu_macs: usize) -> Result<Self> {
                unsafe {
                    let cudart_lib = dlopen_any(&[
                        c"libcudart.so",
                        c"libcudart.so.13",
                        c"libcudart.so.12",
                        c"libcudart.so.11.0",
                        c"libcudart.so.11",
                        c"/usr/local/cuda/lib64/libcudart.so",
                    ]);
                    if cudart_lib.is_null() {
                        bail!("NVIDIA CUDA runtime (libcudart.so) not found");
                    }
                    let cublas_lib = dlopen_any(&[
                        c"libcublas.so",
                        c"libcublas.so.13",
                        c"libcublas.so.12",
                        c"libcublas.so.11",
                        c"/usr/local/cuda/lib64/libcublas.so",
                    ]);
                    if cublas_lib.is_null() {
                        libc::dlclose(cudart_lib);
                        bail!("NVIDIA cuBLAS (libcublas.so) not found");
                    }

                    let cleanup = || {
                        libc::dlclose(cublas_lib);
                        libc::dlclose(cudart_lib);
                    };

                    let get_count: FnCudaGetDeviceCount = match load_sym(cudart_lib, c"cudaGetDeviceCount") {
                        Ok(f) => f,
                        Err(e) => { cleanup(); return Err(e); }
                    };
                    let mut count: c_int = 0;
                    if get_count(&mut count) != 0 || count <= 0 {
                        cleanup();
                        bail!("no NVIDIA CUDA GPU device available");
                    }

                    let cuda_malloc: FnCudaMalloc = match load_sym(cudart_lib, c"cudaMalloc") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let cuda_free: FnCudaFree = match load_sym(cudart_lib, c"cudaFree") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let cuda_memcpy: FnCudaMemcpy = match load_sym(cudart_lib, c"cudaMemcpy") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let cuda_sync: FnCudaDeviceSynchronize = match load_sym(cudart_lib, c"cudaDeviceSynchronize") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let cublas_create: FnCublasCreate = match load_sym(cublas_lib, c"cublasCreate_v2") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let cublas_destroy: FnCublasDestroy = match load_sym(cublas_lib, c"cublasDestroy_v2") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let cublas_sgemv: FnCublasSgemv = match load_sym(cublas_lib, c"cublasSgemv_v2") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let cublas_sgemm: FnCublasSgemm = match load_sym(cublas_lib, c"cublasSgemm_v2") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };

                    let mut handle: *mut c_void = std::ptr::null_mut();
                    let rc = cublas_create(&mut handle);
                    if rc != 0 || handle.is_null() {
                        cleanup();
                        bail!("cublasCreate_v2 failed with status {rc}");
                    }

                    let device_name = query_device_name();
                    Ok(Self {
                        state: Mutex::new(CudaState {
                            cudart_lib,
                            cublas_lib,
                            handle,
                            cuda_malloc,
                            cuda_free,
                            cuda_memcpy,
                            cuda_sync,
                            cublas_destroy,
                            cublas_sgemv,
                            cublas_sgemm,
                            weights: HashMap::new(),
                            total_weight_bytes: 0,
                            clock: 0,
                            d_x: DevBuf::empty(),
                            d_y: DevBuf::empty(),
                        }),
                        device_name,
                        min_gpu_macs,
                        fallback: CpuBackend::native(),
                    })
                }
            }

            pub fn device_name(&self) -> &str {
                &self.device_name
            }

            fn run_gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], trans: c_int, beta: f32) -> Result<()> {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                unsafe {
                    let x_bytes = std::mem::size_of_val(x);
                    let y_bytes = std::mem::size_of_val(y);
                    let malloc = st.cuda_malloc;
                    let free = st.cuda_free;
                    let memcpy = st.cuda_memcpy;
                    let sync = st.cuda_sync;
                    let handle = st.handle;
                    let sgemv = st.cublas_sgemv;

                    let da = st.get_or_upload_weight(a)?;
                    let dx = st.d_x.ensure(x_bytes, malloc, free)?;
                    let dy = st.d_y.ensure(y_bytes, malloc, free)?;

                    let rc = memcpy(dx, x.as_ptr() as *const c_void, x_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                    if rc != 0 { bail!("cudaMemcpy H2D x failed ({rc})"); }
                    if beta != 0.0 {
                        let rc = memcpy(dy, y.as_ptr() as *const c_void, y_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                        if rc != 0 { bail!("cudaMemcpy H2D y failed ({rc})"); }
                    }
                    let alpha = 1.0f32;
                    let rc = sgemv(
                        handle, trans, cols as c_int, rows as c_int,
                        &alpha, da as *const f32, cols as c_int,
                        dx as *const f32, 1, &beta, dy as *mut f32, 1,
                    );
                    if rc != 0 { bail!("cublasSgemv_v2 failed ({rc})"); }
                    let rc = sync();
                    if rc != 0 { bail!("cudaDeviceSynchronize failed ({rc})"); }
                    let rc = memcpy(y.as_mut_ptr() as *mut c_void, dy, y_bytes, CUDA_MEMCPY_DEVICE_TO_HOST);
                    if rc != 0 { bail!("cudaMemcpy D2H y failed ({rc})"); }
                }
                Ok(())
            }

            fn run_gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32]) -> Result<()> {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                unsafe {
                    let x_bytes = std::mem::size_of_val(x);
                    let y_bytes = std::mem::size_of_val(y);
                    let malloc = st.cuda_malloc;
                    let free = st.cuda_free;
                    let memcpy = st.cuda_memcpy;
                    let sync = st.cuda_sync;
                    let handle = st.handle;
                    let sgemm = st.cublas_sgemm;

                    let da = st.get_or_upload_weight(a)?;
                    let dx = st.d_x.ensure(x_bytes, malloc, free)?;
                    let dy = st.d_y.ensure(y_bytes, malloc, free)?;

                    let rc = memcpy(dx, x.as_ptr() as *const c_void, x_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                    if rc != 0 { bail!("cudaMemcpy H2D X failed ({rc})"); }
                    let alpha = 1.0f32;
                    let beta = 0.0f32;
                    let rc = sgemm(
                        handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        rows as c_int, batch as c_int, cols as c_int,
                        &alpha, da as *const f32, cols as c_int,
                        dx as *const f32, cols as c_int,
                        &beta, dy as *mut f32, rows as c_int,
                    );
                    if rc != 0 { bail!("cublasSgemm_v2 failed ({rc})"); }
                    let rc = sync();
                    if rc != 0 { bail!("cudaDeviceSynchronize failed ({rc})"); }
                    let rc = memcpy(y.as_mut_ptr() as *mut c_void, dy, y_bytes, CUDA_MEMCPY_DEVICE_TO_HOST);
                    if rc != 0 { bail!("cudaMemcpy D2H Y failed ({rc})"); }
                }
                Ok(())
            }
        }

        impl ComputeBackend for CudaBackend {
            fn name(&self) -> &'static str { "gpu-cuda" }
            fn device_kind(&self) -> DeviceKind { DeviceKind::Cuda }
            fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 { self.fallback.dot(x, y, policy) }
            fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
                if rows == 0 || cols == 0 { y[..rows].fill(0.0); return; }
                if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemv(a, rows, cols, x, y, policy);
                    return;
                }
                if self.run_gemv(&a[..rows * cols], rows, cols, &x[..cols], &mut y[..rows], CUBLAS_OP_T, 0.0).is_err() {
                    self.fallback.gemv(a, rows, cols, x, y, policy);
                }
            }
            fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
                if rows == 0 || cols == 0 { y[..cols].fill(0.0); return; }
                if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemv_t(a, rows, cols, x, y, policy);
                    return;
                }
                if self.run_gemv(&a[..rows * cols], rows, cols, &x[..rows], &mut y[..cols], CUBLAS_OP_N, 0.0).is_err() {
                    self.fallback.gemv_t(a, rows, cols, x, y, policy);
                }
            }
            fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
                if rows == 0 || cols == 0 { return; }
                if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
                    return;
                }
                if self.run_gemv(&a[..rows * cols], rows, cols, &x[..rows], &mut y[..cols], CUBLAS_OP_N, 1.0).is_err() {
                    self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
                }
            }
            fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= batch * cols && y.len() >= batch * rows);
                if batch == 0 || rows == 0 || cols == 0 { y[..batch * rows].fill(0.0); return; }
                if batch == 1 { self.gemv(a, rows, cols, &x[..cols], &mut y[..rows], policy); return; }
                if policy == ExecutionPolicy::ParityStrict || batch.saturating_mul(rows).saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemm(a, rows, cols, x, batch, y, policy);
                    return;
                }
                if self.run_gemm(&a[..rows * cols], rows, cols, &x[..batch * cols], batch, &mut y[..batch * rows]).is_err() {
                    self.fallback.gemm(a, rows, cols, x, batch, y, policy);
                }
            }
            fn gemm_ephemeral(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
                self.fallback.gemm(a, rows, cols, x, batch, y, policy);
            }
            fn exp_inplace(&self, x: &mut [f32]) { self.fallback.exp_inplace(x); }
        }
    }

    #[cfg(not(target_os = "linux"))]
    mod imp {
        use super::*;
        pub fn driver_available() -> bool { false }
        pub struct CudaBackend { fallback: CpuBackend }
        impl CudaBackend {
            pub fn try_new() -> Result<Self> { bail!("NVIDIA CUDA backend is only supported on Linux hosts with libcudart.so + libcublas.so") }
            pub fn try_new_force_gpu() -> Result<Self> { Self::try_new() }
            pub fn try_new_with_threshold(_min_gpu_macs: usize) -> Result<Self> { Self::try_new() }
            pub fn device_name(&self) -> &str { "unavailable" }
        }
        impl ComputeBackend for CudaBackend {
            fn name(&self) -> &'static str { "gpu-cuda" }
            fn device_kind(&self) -> DeviceKind { DeviceKind::Cuda }
            fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 { self.fallback.dot(x, y, policy) }
            fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemv(a, rows, cols, x, y, policy); }
            fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemv_t(a, rows, cols, x, y, policy); }
            fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemv_t_accum(a, rows, cols, x, y, policy); }
            fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemm(a, rows, cols, x, batch, y, policy); }
            fn gemm_ephemeral(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemm(a, rows, cols, x, batch, y, policy); }
            fn exp_inplace(&self, x: &mut [f32]) { self.fallback.exp_inplace(x); }
        }
    }

    pub use imp::{driver_available, CudaBackend};
}

// ---- Zero-SDK Dynamic AMD ROCm / hipBLAS Compute Backend (`gpu-rocm`) --------------------

#[cfg(feature = "gpu-rocm")]
pub mod rocm {
    #[cfg(target_os = "linux")]
    use super::{weight_fingerprint, WEIGHT_CACHE_MAX_BYTES, WEIGHT_CACHE_MAX_ENTRIES};
    use crate::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use crate::capabilities::ExecutionPolicy;
    use anyhow::{bail, Result};

    #[cfg(target_os = "linux")]
    mod imp {
        use super::*;
        use std::collections::HashMap;
        use std::ffi::{c_int, c_void, CStr};
        use std::sync::Mutex;

        const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
        const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
        const HIPBLAS_OP_N: c_int = 111;
        const HIPBLAS_OP_T: c_int = 112;

        type FnHipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> c_int;
        type FnHipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
        type FnHipFree = unsafe extern "C" fn(*mut c_void) -> c_int;
        type FnHipMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
        type FnHipDeviceSynchronize = unsafe extern "C" fn() -> c_int;

        type FnHipblasCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
        type FnHipblasDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
        type FnHipblasSgemv = unsafe extern "C" fn(
            *mut c_void, c_int, c_int, c_int, *const f32, *const f32, c_int, *const f32, c_int, *const f32, *mut f32, c_int,
        ) -> c_int;
        type FnHipblasSgemm = unsafe extern "C" fn(
            *mut c_void, c_int, c_int, c_int, c_int, c_int, *const f32, *const f32, c_int, *const f32, c_int, *const f32, *mut f32, c_int,
        ) -> c_int;

        struct HipDevBuf {
            ptr: *mut c_void,
            cap: usize,
        }

        impl HipDevBuf {
            fn empty() -> Self { Self { ptr: std::ptr::null_mut(), cap: 0 } }
            unsafe fn ensure(&mut self, bytes: usize, malloc: FnHipMalloc, free: FnHipFree) -> Result<*mut c_void> {
                let need = bytes.max(4);
                if self.cap < need {
                    if !self.ptr.is_null() {
                        free(self.ptr);
                        self.ptr = std::ptr::null_mut();
                        self.cap = 0;
                    }
                    let rc = malloc(&mut self.ptr, need);
                    if rc != 0 || self.ptr.is_null() {
                        bail!("hipMalloc({need} bytes) failed ({rc})");
                    }
                    self.cap = need;
                }
                Ok(self.ptr)
            }
            unsafe fn free_if_needed(&mut self, free: FnHipFree) {
                if !self.ptr.is_null() {
                    free(self.ptr);
                    self.ptr = std::ptr::null_mut();
                    self.cap = 0;
                }
            }
        }

        struct HipWeightEntry {
            ptr: *mut c_void,
            bytes: usize,
            fp: [u32; 4],
            tick: u64,
        }

        struct RocmState {
            hip_lib: *mut c_void,
            hipblas_lib: *mut c_void,
            handle: *mut c_void,
            hip_malloc: FnHipMalloc,
            hip_free: FnHipFree,
            hip_memcpy: FnHipMemcpy,
            hip_sync: FnHipDeviceSynchronize,
            hipblas_destroy: FnHipblasDestroy,
            hipblas_sgemv: FnHipblasSgemv,
            hipblas_sgemm: FnHipblasSgemm,
            weights: HashMap<(usize, usize), HipWeightEntry>,
            total_weight_bytes: usize,
            clock: u64,
            d_x: HipDevBuf,
            d_y: HipDevBuf,
        }

        unsafe impl Send for RocmState {}

        impl RocmState {
            unsafe fn get_or_upload_weight(&mut self, a: &[f32]) -> Result<*mut c_void> {
                self.clock += 1;
                let tick = self.clock;
                let bytes = std::mem::size_of_val(a);
                let key = (a.as_ptr() as usize, bytes);
                let fp = weight_fingerprint(a);

                if let Some(entry) = self.weights.get_mut(&key) {
                    entry.tick = tick;
                    if entry.fp != fp {
                        let rc = (self.hip_memcpy)(entry.ptr, a.as_ptr() as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE);
                        if rc != 0 { bail!("hipMemcpy H2D weight refresh failed ({rc})"); }
                        entry.fp = fp;
                    }
                    return Ok(entry.ptr);
                }

                while (self.weights.len() >= WEIGHT_CACHE_MAX_ENTRIES || self.total_weight_bytes + bytes > WEIGHT_CACHE_MAX_BYTES)
                    && !self.weights.is_empty()
                {
                    if let Some((&evict_key, _)) = self.weights.iter().min_by_key(|(_, e)| e.tick) {
                        if let Some(old) = self.weights.remove(&evict_key) {
                            self.total_weight_bytes = self.total_weight_bytes.saturating_sub(old.bytes);
                            (self.hip_free)(old.ptr);
                        }
                    } else {
                        break;
                    }
                }

                let mut ptr: *mut c_void = std::ptr::null_mut();
                let rc = (self.hip_malloc)(&mut ptr, bytes.max(4));
                if rc != 0 || ptr.is_null() { bail!("hipMalloc weight ({bytes}) failed ({rc})"); }
                let rc = (self.hip_memcpy)(ptr, a.as_ptr() as *const c_void, bytes, HIP_MEMCPY_HOST_TO_DEVICE);
                if rc != 0 {
                    (self.hip_free)(ptr);
                    bail!("hipMemcpy H2D weight failed ({rc})");
                }
                self.total_weight_bytes += bytes;
                self.weights.insert(key, HipWeightEntry { ptr, bytes, fp, tick });
                Ok(ptr)
            }
        }

        impl Drop for RocmState {
            fn drop(&mut self) {
                unsafe {
                    for (_, e) in self.weights.drain() { (self.hip_free)(e.ptr); }
                    self.d_x.free_if_needed(self.hip_free);
                    self.d_y.free_if_needed(self.hip_free);
                    if !self.handle.is_null() { (self.hipblas_destroy)(self.handle); }
                    if !self.hipblas_lib.is_null() { libc::dlclose(self.hipblas_lib); }
                    if !self.hip_lib.is_null() { libc::dlclose(self.hip_lib); }
                }
            }
        }

        unsafe fn dlopen_any(names: &[&CStr]) -> *mut c_void {
            for name in names {
                let h = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                if !h.is_null() { return h; }
            }
            std::ptr::null_mut()
        }

        unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &CStr) -> Result<T> {
            let p = libc::dlsym(lib, name.as_ptr());
            if p.is_null() { bail!("missing ROCm/HIP symbol {}", name.to_string_lossy()); }
            Ok(std::mem::transmute_copy(&p))
        }

        pub fn driver_available() -> bool {
            unsafe {
                let hip = dlopen_any(&[
                    c"libamdhip64.so",
                    c"libamdhip64.so.6",
                    c"libamdhip64.so.5",
                    c"/opt/rocm/lib/libamdhip64.so",
                ]);
                if hip.is_null() { return false; }
                let ok = load_sym::<FnHipGetDeviceCount>(hip, c"hipGetDeviceCount")
                    .ok()
                    .map(|f| { let mut n: c_int = 0; f(&mut n) == 0 && n > 0 })
                    .unwrap_or(false);
                libc::dlclose(hip);
                if !ok { return false; }
                let blas = dlopen_any(&[
                    c"libhipblas.so",
                    c"libhipblas.so.2",
                    c"libhipblas.so.1",
                    c"/opt/rocm/lib/libhipblas.so",
                ]);
                if blas.is_null() { return false; }
                libc::dlclose(blas);
                true
            }
        }

        pub struct RocmBackend {
            state: Mutex<RocmState>,
            device_name: String,
            min_gpu_macs: usize,
            fallback: CpuBackend,
        }

        impl RocmBackend {
            pub fn try_new() -> Result<Self> { Self::try_new_with_threshold(65_536) }
            pub fn try_new_force_gpu() -> Result<Self> { Self::try_new_with_threshold(0) }

            pub fn try_new_with_threshold(min_gpu_macs: usize) -> Result<Self> {
                unsafe {
                    let hip_lib = dlopen_any(&[
                        c"libamdhip64.so",
                        c"libamdhip64.so.6",
                        c"libamdhip64.so.5",
                        c"/opt/rocm/lib/libamdhip64.so",
                    ]);
                    if hip_lib.is_null() { bail!("AMD ROCm HIP runtime (libamdhip64.so) not found"); }
                    let hipblas_lib = dlopen_any(&[
                        c"libhipblas.so",
                        c"libhipblas.so.2",
                        c"libhipblas.so.1",
                        c"/opt/rocm/lib/libhipblas.so",
                    ]);
                    if hipblas_lib.is_null() {
                        libc::dlclose(hip_lib);
                        bail!("AMD hipBLAS (libhipblas.so) not found");
                    }
                    let cleanup = || { libc::dlclose(hipblas_lib); libc::dlclose(hip_lib); };
                    let get_count: FnHipGetDeviceCount = match load_sym(hip_lib, c"hipGetDeviceCount") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let mut count: c_int = 0;
                    if get_count(&mut count) != 0 || count <= 0 { cleanup(); bail!("no AMD ROCm GPU device available"); }

                    let hip_malloc: FnHipMalloc = match load_sym(hip_lib, c"hipMalloc") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let hip_free: FnHipFree = match load_sym(hip_lib, c"hipFree") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let hip_memcpy: FnHipMemcpy = match load_sym(hip_lib, c"hipMemcpy") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let hip_sync: FnHipDeviceSynchronize = match load_sym(hip_lib, c"hipDeviceSynchronize") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let hipblas_create: FnHipblasCreate = match load_sym(hipblas_lib, c"hipblasCreate") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let hipblas_destroy: FnHipblasDestroy = match load_sym(hipblas_lib, c"hipblasDestroy") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let hipblas_sgemv: FnHipblasSgemv = match load_sym(hipblas_lib, c"hipblasSgemv") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };
                    let hipblas_sgemm: FnHipblasSgemm = match load_sym(hipblas_lib, c"hipblasSgemm") { Ok(f) => f, Err(e) => { cleanup(); return Err(e); } };

                    let mut handle: *mut c_void = std::ptr::null_mut();
                    let rc = hipblas_create(&mut handle);
                    if rc != 0 || handle.is_null() { cleanup(); bail!("hipblasCreate failed ({rc})"); }

                    Ok(Self {
                        state: Mutex::new(RocmState {
                            hip_lib, hipblas_lib, handle,
                            hip_malloc, hip_free, hip_memcpy, hip_sync,
                            hipblas_destroy, hipblas_sgemv, hipblas_sgemm,
                            weights: HashMap::new(), total_weight_bytes: 0, clock: 0,
                            d_x: HipDevBuf::empty(), d_y: HipDevBuf::empty(),
                        }),
                        device_name: "AMD ROCm GPU".into(),
                        min_gpu_macs,
                        fallback: CpuBackend::native(),
                    })
                }
            }

            pub fn device_name(&self) -> &str { &self.device_name }

            fn run_gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], trans: c_int, beta: f32) -> Result<()> {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                unsafe {
                    let x_bytes = std::mem::size_of_val(x);
                    let y_bytes = std::mem::size_of_val(y);
                    let (malloc, free, memcpy, sync, handle, sgemv) = (st.hip_malloc, st.hip_free, st.hip_memcpy, st.hip_sync, st.handle, st.hipblas_sgemv);
                    let da = st.get_or_upload_weight(a)?;
                    let dx = st.d_x.ensure(x_bytes, malloc, free)?;
                    let dy = st.d_y.ensure(y_bytes, malloc, free)?;
                    if memcpy(dx, x.as_ptr() as *const c_void, x_bytes, HIP_MEMCPY_HOST_TO_DEVICE) != 0 { bail!("hipMemcpy H2D x failed"); }
                    if beta != 0.0 && memcpy(dy, y.as_ptr() as *const c_void, y_bytes, HIP_MEMCPY_HOST_TO_DEVICE) != 0 { bail!("hipMemcpy H2D y failed"); }
                    let alpha = 1.0f32;
                    if sgemv(handle, trans, cols as c_int, rows as c_int, &alpha, da as *const f32, cols as c_int, dx as *const f32, 1, &beta, dy as *mut f32, 1) != 0 {
                        bail!("hipblasSgemv failed");
                    }
                    if sync() != 0 { bail!("hipDeviceSynchronize failed"); }
                    if memcpy(y.as_mut_ptr() as *mut c_void, dy, y_bytes, HIP_MEMCPY_DEVICE_TO_HOST) != 0 { bail!("hipMemcpy D2H y failed"); }
                }
                Ok(())
            }

            fn run_gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32]) -> Result<()> {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                unsafe {
                    let x_bytes = std::mem::size_of_val(x);
                    let y_bytes = std::mem::size_of_val(y);
                    let (malloc, free, memcpy, sync, handle, sgemm) = (st.hip_malloc, st.hip_free, st.hip_memcpy, st.hip_sync, st.handle, st.hipblas_sgemm);
                    let da = st.get_or_upload_weight(a)?;
                    let dx = st.d_x.ensure(x_bytes, malloc, free)?;
                    let dy = st.d_y.ensure(y_bytes, malloc, free)?;
                    if memcpy(dx, x.as_ptr() as *const c_void, x_bytes, HIP_MEMCPY_HOST_TO_DEVICE) != 0 { bail!("hipMemcpy H2D X failed"); }
                    let (alpha, beta) = (1.0f32, 0.0f32);
                    if sgemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, rows as c_int, batch as c_int, cols as c_int, &alpha, da as *const f32, cols as c_int, dx as *const f32, cols as c_int, &beta, dy as *mut f32, rows as c_int) != 0 {
                        bail!("hipblasSgemm failed");
                    }
                    if sync() != 0 { bail!("hipDeviceSynchronize failed"); }
                    if memcpy(y.as_mut_ptr() as *mut c_void, dy, y_bytes, HIP_MEMCPY_DEVICE_TO_HOST) != 0 { bail!("hipMemcpy D2H Y failed"); }
                }
                Ok(())
            }
        }

        impl ComputeBackend for RocmBackend {
            fn name(&self) -> &'static str { "gpu-rocm" }
            fn device_kind(&self) -> DeviceKind { DeviceKind::Rocm }
            fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 { self.fallback.dot(x, y, policy) }
            fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
                if rows == 0 || cols == 0 { y[..rows].fill(0.0); return; }
                if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemv(a, rows, cols, x, y, policy);
                    return;
                }
                if self.run_gemv(&a[..rows * cols], rows, cols, &x[..cols], &mut y[..rows], HIPBLAS_OP_T, 0.0).is_err() {
                    self.fallback.gemv(a, rows, cols, x, y, policy);
                }
            }
            fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
                if rows == 0 || cols == 0 { y[..cols].fill(0.0); return; }
                if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemv_t(a, rows, cols, x, y, policy);
                    return;
                }
                if self.run_gemv(&a[..rows * cols], rows, cols, &x[..rows], &mut y[..cols], HIPBLAS_OP_N, 0.0).is_err() {
                    self.fallback.gemv_t(a, rows, cols, x, y, policy);
                }
            }
            fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
                if rows == 0 || cols == 0 { return; }
                if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
                    return;
                }
                if self.run_gemv(&a[..rows * cols], rows, cols, &x[..rows], &mut y[..cols], HIPBLAS_OP_N, 1.0).is_err() {
                    self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
                }
            }
            fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= batch * cols && y.len() >= batch * rows);
                if batch == 0 || rows == 0 || cols == 0 { y[..batch * rows].fill(0.0); return; }
                if batch == 1 { self.gemv(a, rows, cols, &x[..cols], &mut y[..rows], policy); return; }
                if policy == ExecutionPolicy::ParityStrict || batch.saturating_mul(rows).saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemm(a, rows, cols, x, batch, y, policy);
                    return;
                }
                if self.run_gemm(&a[..rows * cols], rows, cols, &x[..batch * cols], batch, &mut y[..batch * rows]).is_err() {
                    self.fallback.gemm(a, rows, cols, x, batch, y, policy);
                }
            }
            fn gemm_ephemeral(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
                self.fallback.gemm(a, rows, cols, x, batch, y, policy);
            }
            fn exp_inplace(&self, x: &mut [f32]) { self.fallback.exp_inplace(x); }
        }
    }

    #[cfg(not(target_os = "linux"))]
    mod imp {
        use super::*;
        pub fn driver_available() -> bool { false }
        pub struct RocmBackend { fallback: CpuBackend }
        impl RocmBackend {
            pub fn try_new() -> Result<Self> { bail!("AMD ROCm/HIP backend is only supported on Linux hosts with libamdhip64.so + libhipblas.so") }
            pub fn try_new_force_gpu() -> Result<Self> { Self::try_new() }
            pub fn try_new_with_threshold(_min_gpu_macs: usize) -> Result<Self> { Self::try_new() }
            pub fn device_name(&self) -> &str { "unavailable" }
        }
        impl ComputeBackend for RocmBackend {
            fn name(&self) -> &'static str { "gpu-rocm" }
            fn device_kind(&self) -> DeviceKind { DeviceKind::Rocm }
            fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 { self.fallback.dot(x, y, policy) }
            fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemv(a, rows, cols, x, y, policy); }
            fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemv_t(a, rows, cols, x, y, policy); }
            fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemv_t_accum(a, rows, cols, x, y, policy); }
            fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemm(a, rows, cols, x, batch, y, policy); }
            fn gemm_ephemeral(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) { self.fallback.gemm(a, rows, cols, x, batch, y, policy); }
            fn exp_inplace(&self, x: &mut [f32]) { self.fallback.exp_inplace(x); }
        }
    }

    pub use imp::{driver_available, RocmBackend};
}

// ---- Cross-Vendor Portable WGSL / wgpu Compute Backend (`gpu-wgpu`) ----------------------

#[cfg(feature = "gpu-wgpu")]
pub mod wgpu_slot {
    use super::{weight_fingerprint, WEIGHT_CACHE_MAX_BYTES, WEIGHT_CACHE_MAX_ENTRIES};
    use crate::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use crate::capabilities::ExecutionPolicy;
    use anyhow::{anyhow, Result};
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Portable WGSL compute shaders targeting Vulkan / Metal / DX12 / WebGPU
    /// (Intel Arc, AMD Radeon on Windows/Linux, Apple Silicon, NVIDIA).
    pub const WGSL_GEMM_SHADER: &str = r#"
struct Dims { rows: u32, cols: u32, batch: u32, _pad: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;

var<workgroup> tileA: array<array<f32, 16>, 16>;
var<workgroup> tileX: array<array<f32, 16>, 16>;

@compute @workgroup_size(64, 1, 1)
fn tachibana_gemv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= d.rows) { return; }
    var acc: f32 = 0.0;
    let base = r * d.cols;
    for (var c: u32 = 0u; c < d.cols; c = c + 1u) {
        acc = fma(A[base + c], X[c], acc);
    }
    Y[r] = acc;
}

@compute @workgroup_size(64, 1, 1)
fn tachibana_gemv_t(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= d.cols) { return; }
    var acc: f32 = 0.0;
    for (var r: u32 = 0u; r < d.rows; r = r + 1u) {
        acc = fma(A[r * d.cols + col], X[r], acc);
    }
    Y[col] = acc;
}

@compute @workgroup_size(64, 1, 1)
fn tachibana_gemv_t_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= d.cols) { return; }
    var acc: f32 = Y[col];
    for (var r: u32 = 0u; r < d.rows; r = r + 1u) {
        acc = fma(A[r * d.cols + col], X[r], acc);
    }
    Y[col] = acc;
}

@compute @workgroup_size(16, 16, 1)
fn tachibana_gemm(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let r = wgid.x * 16u + lid.x;
    let b = wgid.y * 16u + lid.y;
    var acc: f32 = 0.0;
    let n_tiles = (d.cols + 15u) / 16u;
    for (var t: u32 = 0u; t < n_tiles; t = t + 1u) {
        let k_a = t * 16u + lid.y;
        let k_x = t * 16u + lid.x;
        if (r < d.rows && k_a < d.cols) {
            tileA[lid.x][lid.y] = A[r * d.cols + k_a];
        } else {
            tileA[lid.x][lid.y] = 0.0;
        }
        if (b < d.batch && k_x < d.cols) {
            tileX[lid.y][lid.x] = X[b * d.cols + k_x];
        } else {
            tileX[lid.y][lid.x] = 0.0;
        }
        workgroupBarrier();
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = fma(tileA[lid.x][k], tileX[lid.y][k], acc);
        }
        workgroupBarrier();
    }
    if (r < d.rows && b < d.batch) {
        Y[b * d.rows + r] = acc;
    }
}
"#;

    #[inline]
    fn f32_as_bytes(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    }

    struct WgpuWeightEntry {
        buf: wgpu::Buffer,
        bytes: usize,
        fp: [u32; 4],
        tick: u64,
    }

    struct WgpuCache {
        weights: HashMap<(usize, usize), WgpuWeightEntry>,
        total_weight_bytes: usize,
        clock: u64,
    }

    /// Real cross-vendor `wgpu` compute backend (Vulkan / DX12 / Metal / Intel Arc / AMD / WebGPU).
    pub struct WgpuBackend {
        device: wgpu::Device,
        queue: wgpu::Queue,
        bgl: wgpu::BindGroupLayout,
        pso_gemv: wgpu::ComputePipeline,
        pso_gemv_t: wgpu::ComputePipeline,
        pso_gemv_t_accum: wgpu::ComputePipeline,
        pso_gemm: wgpu::ComputePipeline,
        dims_buf: wgpu::Buffer,
        cache: Mutex<WgpuCache>,
        adapter_name: String,
        min_gpu_macs: usize,
        fallback: CpuBackend,
    }

    impl WgpuBackend {
        pub fn try_new() -> Result<Self> {
            Self::try_new_with_threshold(262_144)
        }

        pub fn try_new_force_gpu() -> Result<Self> {
            Self::try_new_with_threshold(0)
        }

        pub fn try_new_with_threshold(min_gpu_macs: usize) -> Result<Self> {
            pollster::block_on(async move {
                let instance = wgpu::Instance::default();
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                    })
                    .await
                    .ok_or_else(|| anyhow!("no wgpu GPU adapter available"))?;
                let adapter_name = format!("{} ({:?})", adapter.get_info().name, adapter.get_info().backend);
                let (device, queue) = adapter
                    .request_device(
                        &wgpu::DeviceDescriptor {
                            label: Some("tachibana-wgpu"),
                            required_features: wgpu::Features::empty(),
                            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
                            memory_hints: wgpu::MemoryHints::Performance,
                        },
                        None,
                    )
                    .await
                    .map_err(|e| anyhow!("wgpu request_device failed: {e}"))?;

                let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("tachibana-wgsl"),
                    source: wgpu::ShaderSource::Wgsl(WGSL_GEMM_SHADER.into()),
                });

                let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("tachibana-bgl"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                            count: None,
                        },
                    ],
                });

                let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("tachibana-pl"),
                    bind_group_layouts: &[&bgl],
                    push_constant_ranges: &[],
                });

                let make_pso = |entry: &str| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: Some(&pl),
                        module: &shader,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    })
                };

                let pso_gemv = make_pso("tachibana_gemv");
                let pso_gemv_t = make_pso("tachibana_gemv_t");
                let pso_gemv_t_accum = make_pso("tachibana_gemv_t_accum");
                let pso_gemm = make_pso("tachibana_gemm");
                let dims_buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("dims"),
                    size: 16,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });

                Ok(Self {
                    device,
                    queue,
                    bgl,
                    pso_gemv,
                    pso_gemv_t,
                    pso_gemv_t_accum,
                    pso_gemm,
                    dims_buf,
                    cache: Mutex::new(WgpuCache { weights: HashMap::new(), total_weight_bytes: 0, clock: 0 }),
                    adapter_name,
                    min_gpu_macs,
                    fallback: CpuBackend::native(),
                })
            })
        }

        pub fn device_name(&self) -> &str {
            &self.adapter_name
        }

        fn dispatch(
            &self,
            pso: &wgpu::ComputePipeline,
            a: &[f32],
            x: &[f32],
            y: &mut [f32],
            init_y: bool,
            dims: [u32; 4],
            wg_x: u32,
            wg_y: u32,
        ) -> bool {
            let mut cache = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            cache.clock += 1;
            let tick = cache.clock;
            let a_bytes = std::mem::size_of_val(a);
            let key = (a.as_ptr() as usize, a_bytes);
            let fp = weight_fingerprint(a);

            if !cache.weights.contains_key(&key) {
                while (cache.weights.len() >= WEIGHT_CACHE_MAX_ENTRIES || cache.total_weight_bytes + a_bytes > WEIGHT_CACHE_MAX_BYTES)
                    && !cache.weights.is_empty()
                {
                    if let Some((&evict_key, _)) = cache.weights.iter().min_by_key(|(_, e)| e.tick) {
                        if let Some(old) = cache.weights.remove(&evict_key) {
                            cache.total_weight_bytes = cache.total_weight_bytes.saturating_sub(old.bytes);
                        }
                    } else {
                        break;
                    }
                }
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("w-cache"),
                    size: a_bytes.max(4) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.queue.write_buffer(&buf, 0, f32_as_bytes(a));
                cache.total_weight_bytes += a_bytes;
                cache.weights.insert(key, WgpuWeightEntry { buf, bytes: a_bytes, fp, tick });
            } else if let Some(entry) = cache.weights.get_mut(&key) {
                entry.tick = tick;
                if entry.fp != fp {
                    self.queue.write_buffer(&entry.buf, 0, f32_as_bytes(a));
                    entry.fp = fp;
                }
            }
            let buf_a = &cache.weights.get(&key).unwrap().buf;

            let x_bytes = std::mem::size_of_val(x).max(4) as u64;
            let y_bytes = std::mem::size_of_val(y).max(4) as u64;
            let buf_x = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("x"),
                size: x_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let buf_y = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y"),
                size: y_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("y-stage"),
                size: y_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            self.queue.write_buffer(&buf_x, 0, f32_as_bytes(x));
            if init_y {
                self.queue.write_buffer(&buf_y, 0, f32_as_bytes(y));
            }
            let dims_bytes: [u8; 16] = unsafe { std::mem::transmute(dims) };
            self.queue.write_buffer(&self.dims_buf, 0, &dims_bytes);

            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg"),
                layout: &self.bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buf_x.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_y.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.dims_buf.as_entire_binding() },
                ],
            });

            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("pass"), timestamp_writes: None });
                pass.set_pipeline(pso);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
            encoder.copy_buffer_to_buffer(&buf_y, 0, &staging, 0, y_bytes);
            self.queue.submit(Some(encoder.finish()));

            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
            self.device.poll(wgpu::Maintain::Wait);
            if rx.recv().ok().and_then(Result::ok).is_none() {
                return false;
            }
            let data = slice.get_mapped_range();
            let out_bytes = std::mem::size_of_val(y);
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), y.as_mut_ptr() as *mut u8, out_bytes);
            }
            drop(data);
            staging.unmap();
            true
        }
    }

    impl ComputeBackend for WgpuBackend {
        fn name(&self) -> &'static str { "gpu-wgpu" }
        fn device_kind(&self) -> DeviceKind { DeviceKind::Wgpu }
        fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 { self.fallback.dot(x, y, policy) }
        fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
            if rows == 0 || cols == 0 { y[..rows].fill(0.0); return; }
            if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                self.fallback.gemv(a, rows, cols, x, y, policy);
                return;
            }
            if !self.dispatch(&self.pso_gemv, &a[..rows * cols], &x[..cols], &mut y[..rows], false, [rows as u32, cols as u32, 1, 0], rows.div_ceil(64) as u32, 1) {
                self.fallback.gemv(a, rows, cols, x, y, policy);
            }
        }
        fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
            if rows == 0 || cols == 0 { y[..cols].fill(0.0); return; }
            if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                self.fallback.gemv_t(a, rows, cols, x, y, policy);
                return;
            }
            if !self.dispatch(&self.pso_gemv_t, &a[..rows * cols], &x[..rows], &mut y[..cols], false, [rows as u32, cols as u32, 1, 0], cols.div_ceil(64) as u32, 1) {
                self.fallback.gemv_t(a, rows, cols, x, y, policy);
            }
        }
        fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
            if rows == 0 || cols == 0 { return; }
            if policy == ExecutionPolicy::ParityStrict || rows.saturating_mul(cols) < self.min_gpu_macs {
                self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
                return;
            }
            if !self.dispatch(&self.pso_gemv_t_accum, &a[..rows * cols], &x[..rows], &mut y[..cols], true, [rows as u32, cols as u32, 1, 0], cols.div_ceil(64) as u32, 1) {
                self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
            }
        }
        fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
            assert!(a.len() >= rows * cols && x.len() >= batch * cols && y.len() >= batch * rows);
            if batch == 0 || rows == 0 || cols == 0 { y[..batch * rows].fill(0.0); return; }
            if batch == 1 { self.gemv(a, rows, cols, &x[..cols], &mut y[..rows], policy); return; }
            if policy == ExecutionPolicy::ParityStrict || batch.saturating_mul(rows).saturating_mul(cols) < self.min_gpu_macs {
                self.fallback.gemm(a, rows, cols, x, batch, y, policy);
                return;
            }
            if !self.dispatch(&self.pso_gemm, &a[..rows * cols], &x[..batch * cols], &mut y[..batch * rows], false, [rows as u32, cols as u32, batch as u32, 0], rows.div_ceil(16) as u32, batch.div_ceil(16) as u32) {
                self.fallback.gemm(a, rows, cols, x, batch, y, policy);
            }
        }
        fn gemm_ephemeral(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
            self.fallback.gemm(a, rows, cols, x, batch, y, policy);
        }
        fn exp_inplace(&self, x: &mut [f32]) { self.fallback.exp_inplace(x); }
    }
}

#[cfg(all(test, target_os = "macos", feature = "gpu-metal"))]
mod metal_tests {
    use super::metal::MetalBackend;
    use crate::backend::{ComputeBackend, CpuBackend};
    use crate::capabilities::ExecutionPolicy;

    #[test]
    fn metal_cached_gemv_and_tiled_gemm_match_cpu() {
        let m = MetalBackend::try_new_force_gpu().expect("metal");
        let cpu = CpuBackend::native();
        let (rows, cols, batch) = (128, 96, 17);
        let a: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.017 - 0.5).sin()).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).cos()).collect();
        let xb: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.019).cos()).collect();
        let (mut yg, mut yc) = (vec![0f32; rows], vec![0f32; rows]);
        m.gemv(&a, rows, cols, &x, &mut yg, ExecutionPolicy::Fast);
        m.gemv(&a, rows, cols, &x, &mut yg, ExecutionPolicy::Fast);
        assert_eq!(m.cached_weight_buffers(), 1);
        cpu.gemv(&a, rows, cols, &x, &mut yc, ExecutionPolicy::ParityStrict);
        for (u, v) in yg.iter().zip(&yc) {
            assert!((u - v).abs() < 1e-4, "gemv mismatch {u} vs {v}");
        }
        let (mut mg, mut mc) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
        m.gemm(&a, rows, cols, &xb, batch, &mut mg, ExecutionPolicy::Fast);
        cpu.gemm(&a, rows, cols, &xb, batch, &mut mc, ExecutionPolicy::Fast);
        for (u, v) in mg.iter().zip(&mc) {
            assert!((u - v).abs() < 1e-4, "gemm mismatch {u} vs {v}");
        }
    }

    #[test]
    fn metal_gemm_ephemeral_bypasses_gpu_weight_cache() {
        use crate::quant_kernels::{encode_q8_0, matmul_tensor};
        use crate::tensor::{TensorStorage, WeightDtype, WeightTensor};
        use std::sync::Arc;

        let m = MetalBackend::try_new_force_gpu().expect("metal");
        let cpu = CpuBackend::native();
        let (rows, cols, batch) = (128, 96, 8);
        let a: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.013).sin()).collect();
        let xb: Vec<f32> = (0..batch * cols).map(|i| ((i as f32) * 0.023).cos()).collect();
        let (mut mg, mut mc) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
        m.gemm_ephemeral(&a, rows, cols, &xb, batch, &mut mg, ExecutionPolicy::Fast);
        assert_eq!(m.cached_weight_buffers(), 0);
        cpu.gemm(&a, rows, cols, &xb, batch, &mut mc, ExecutionPolicy::Fast);
        for (u, v) in mg.iter().zip(&mc) {
            assert!((u - v).abs() < 1e-4, "gemm_ephemeral mismatch {u} vs {v}");
        }

        // Quantized matmul_tensor must also leave MetalBackend's weight cache untouched.
        let q8 = encode_q8_0(&a);
        let wt = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q8)), rows, cols, WeightDtype::Q8_0).unwrap();
        let (mut qmg, mut qmc) = (vec![0f32; batch * rows], vec![0f32; batch * rows]);
        let mut sbuf = Vec::new();
        matmul_tensor(&m, &wt, &xb, batch, &mut qmg, ExecutionPolicy::Fast, &mut sbuf);
        assert_eq!(m.cached_weight_buffers(), 0);
        matmul_tensor(&cpu, &wt, &xb, batch, &mut qmc, ExecutionPolicy::Fast, &mut sbuf);
        for (u, v) in qmg.iter().zip(&qmc) {
            assert!((u - v).abs() < 1e-4, "quantized matmul_tensor mismatch {u} vs {v}");
        }
    }
}
