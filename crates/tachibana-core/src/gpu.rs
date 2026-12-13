//! Tier 2 GPU compute backends (`gpu-metal`, `gpu-cuda`, `gpu-wgpu`) and unified
//! [`select_backend`] runtime selection.
//!
//! - **`gpu-metal` (macOS / Apple Silicon):** Real native Metal GPU compute backend using
//!   `Metal.framework` + `Foundation.framework` with zero external crate dependencies,
//!   compiling inline Metal Shading Language (MSL) kernels (`tachibana_gemv`,
//!   `tachibana_gemv_t`, `tachibana_gemv_t_accum`, `tachibana_gemm`) on unified memory
//!   (`MTLResourceStorageModeShared`).
//! - **`gpu-cuda`:** Dynamic NVIDIA CUDA/cuBLAS runtime driver bridge (`dlopen` probing,
//!   no compile-time CUDA SDK required).
//! - **`gpu-wgpu`:** Portable WGSL compute shader backend slot (Vulkan / Metal / DX12 / WebGPU).

use crate::backend::{default_backend, ComputeBackend, CpuBackend};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Preferred compute backend requested by a session, CLI flag, or scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendPreference {
    /// Picks the best available compiled accelerator (Metal/CUDA/wgpu if compiled & present,
    /// otherwise native CPU Accelerate/SIMD).
    #[default]
    Auto,
    CpuNative,
    CpuPortableSimd,
    Metal,
    Cuda,
    Wgpu,
}

impl BackendPreference {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "cpu" | "cpu_native" | "native" => Some(Self::CpuNative),
            "simd" | "cpu_portable_simd" | "portable" => Some(Self::CpuPortableSimd),
            "metal" | "gpu-metal" => Some(Self::Metal),
            "cuda" | "gpu-cuda" => Some(Self::Cuda),
            "wgpu" | "gpu-wgpu" | "vulkan" | "webgpu" => Some(Self::Wgpu),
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

// ---- Native Apple Silicon Metal GPU Compute Backend (Zero External Crates) ---------------

#[cfg(all(target_os = "macos", feature = "gpu-metal"))]
pub mod metal {
    use crate::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use crate::capabilities::ExecutionPolicy;
    use anyhow::{anyhow, bail, Result};
    use std::ffi::{c_char, c_void, CStr, CString};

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

    /// Inline Metal Shading Language kernels compiled live on the Apple Silicon GPU.
    pub const METAL_SHADER_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Dims {
    uint rows;
    uint cols;
    uint batch;
};

kernel void tachibana_gemv(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    uint r [[thread_position_in_grid]])
{
    if (r >= d.rows) return;
    device const float* row = A + (size_t)r * (size_t)d.cols;
    float acc = 0.0f;
    uint c = 0;
    for (; c + 4 <= d.cols; c += 4) {
        acc += row[c] * x[c] + row[c + 1] * x[c + 1] + row[c + 2] * x[c + 2] + row[c + 3] * x[c + 3];
    }
    for (; c < d.cols; ++c) {
        acc += row[c] * x[c];
    }
    y[r] = acc;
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

kernel void tachibana_gemm(
    device const float* A [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant Dims& d [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint r = gid.x;
    uint b = gid.y;
    if (r >= d.rows || b >= d.batch) return;
    device const float* a_row = A + (size_t)r * (size_t)d.cols;
    device const float* x_row = X + (size_t)b * (size_t)d.cols;
    float acc = 0.0f;
    uint c = 0;
    for (; c + 4 <= d.cols; c += 4) {
        acc += a_row[c] * x_row[c] + a_row[c + 1] * x_row[c + 1] + a_row[c + 2] * x_row[c + 2] + a_row[c + 3] * x_row[c + 3];
    }
    for (; c < d.cols; ++c) {
        acc += a_row[c] * x_row[c];
    }
    Y[(size_t)b * (size_t)d.rows + (size_t)r] = acc;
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
        // Headless / display-asleep / SSH macOS sessions often return NULL from
        // MTLCreateSystemDefaultDevice() even when an Apple Silicon GPU is present.
        let devices = MTLCopyAllDevices();
        if devices.is_null() {
            return std::ptr::null_mut();
        }
        let f_count: extern "C" fn(ObjcId, ObjcSel) -> usize = std::mem::transmute(objc_msgSend as *const ());
        let count = f_count(devices, sel("count"));
        let chosen = if count > 0 {
            let f_at: extern "C" fn(ObjcId, ObjcSel, usize) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
            objc_retain(f_at(devices, sel("objectAtIndex:"), 0))
        } else {
            std::ptr::null_mut()
        };
        objc_release(devices);
        chosen
    }

    unsafe fn objc_msg0(obj: ObjcId, s: &str) -> ObjcId {
        let f: extern "C" fn(ObjcId, ObjcSel) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
        f(obj, sel(s))
    }

    unsafe fn objc_msg0_void(obj: ObjcId, s: &str) {
        let f: extern "C" fn(ObjcId, ObjcSel) = std::mem::transmute(objc_msgSend as *const ());
        f(obj, sel(s));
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
                "unknown pipeline error".into()
            };
            bail!("Metal pipeline `{fn_name}` failed: {desc}");
        }
        Ok(pso)
    }

    /// Native Apple Silicon Metal GPU [`ComputeBackend`] over unified memory.
    pub struct MetalBackend {
        device: ObjcId,
        queue: ObjcId,
        pso_gemv: ObjcId,
        pso_gemv_t: ObjcId,
        pso_gemv_t_accum: ObjcId,
        pso_gemm: ObjcId,
        device_name: String,
        /// Minimum MACs before dispatching to the GPU (below this, CPU avoids command-buffer latency).
        min_gpu_macs: usize,
        cpu_fallback: CpuBackend,
    }

    // Metal device, command queue, and compiled pipeline states are thread-safe by Apple's Metal spec.
    unsafe impl Send for MetalBackend {}
    unsafe impl Sync for MetalBackend {}

    impl Drop for MetalBackend {
        fn drop(&mut self) {
            unsafe {
                objc_release(self.pso_gemv);
                objc_release(self.pso_gemv_t);
                objc_release(self.pso_gemv_t_accum);
                objc_release(self.pso_gemm);
                objc_release(self.queue);
                objc_release(self.device);
            }
        }
    }

    impl MetalBackend {
        /// Initializes the default system Metal GPU and compiles all MSL compute kernels.
        pub fn try_new() -> Result<Self> {
            Self::try_new_with_threshold(65_536)
        }

        /// Initializes Metal with `min_gpu_macs = 0` so every matvec/matmul dispatches on the GPU
        /// (ideal for GPU numerical verification tests).
        pub fn try_new_force_gpu() -> Result<Self> {
            Self::try_new_with_threshold(0)
        }

        pub fn try_new_with_threshold(min_gpu_macs: usize) -> Result<Self> {
            unsafe {
                let _pool = AutoreleasePool::new();
                let device = acquire_metal_device();
                if device.is_null() {
                    bail!("no Metal GPU device available");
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
                let pso_gemv = make_pipeline(device, lib, "tachibana_gemv")?;
                let pso_gemv_t = make_pipeline(device, lib, "tachibana_gemv_t")?;
                let pso_gemv_t_accum = make_pipeline(device, lib, "tachibana_gemv_t_accum")?;
                let pso_gemm = make_pipeline(device, lib, "tachibana_gemm")?;
                objc_release(lib);
                Ok(Self {
                    device,
                    queue,
                    pso_gemv,
                    pso_gemv_t,
                    pso_gemv_t_accum,
                    pso_gemm,
                    device_name,
                    min_gpu_macs,
                    cpu_fallback: CpuBackend::native(),
                })
            }
        }

        pub fn device_name(&self) -> &str {
            &self.device_name
        }

        unsafe fn new_buf_from_slice(&self, data: &[f32]) -> ObjcId {
            let f: extern "C" fn(ObjcId, ObjcSel, *const c_void, usize, usize) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
            f(self.device, sel("newBufferWithBytes:length:options:"), data.as_ptr() as *const c_void, std::mem::size_of_val(data), MTL_RESOURCE_STORAGE_MODE_SHARED)
        }

        unsafe fn new_buf_empty(&self, len_floats: usize) -> ObjcId {
            let f: extern "C" fn(ObjcId, ObjcSel, usize, usize) -> ObjcId = std::mem::transmute(objc_msgSend as *const ());
            f(self.device, sel("newBufferWithLength:options:"), len_floats * 4, MTL_RESOURCE_STORAGE_MODE_SHARED)
        }

        unsafe fn dispatch_2d(&self, pso: ObjcId, a: &[f32], x: &[f32], y: &mut [f32], init_y: bool, dims: KernelDims, grid: MtlSize, tg: MtlSize) -> bool {
            let _pool = AutoreleasePool::new();
            let buf_a = self.new_buf_from_slice(a);
            let buf_x = self.new_buf_from_slice(x);
            let buf_y = if init_y { self.new_buf_from_slice(y) } else { self.new_buf_empty(y.len()) };
            if buf_a.is_null() || buf_x.is_null() || buf_y.is_null() {
                if !buf_a.is_null() { objc_release(buf_a); }
                if !buf_x.is_null() { objc_release(buf_x); }
                if !buf_y.is_null() { objc_release(buf_y); }
                return false;
            }

            let cmd = objc_msg0(self.queue, "commandBuffer");
            let enc = if cmd.is_null() { std::ptr::null_mut() } else { objc_msg0(cmd, "computeCommandEncoder") };
            if cmd.is_null() || enc.is_null() {
                objc_release(buf_a);
                objc_release(buf_x);
                objc_release(buf_y);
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

            let dispatch: extern "C" fn(ObjcId, ObjcSel, MtlSize, MtlSize) = std::mem::transmute(objc_msgSend as *const ());
            dispatch(enc, sel("dispatchThreads:threadsPerThreadgroup:"), grid, tg);

            objc_msg0_void(enc, "endEncoding");
            objc_msg0_void(cmd, "commit");
            objc_msg0_void(cmd, "waitUntilCompleted");

            // MTLCommandBufferStatusCompleted == 4
            let get_status: extern "C" fn(ObjcId, ObjcSel) -> usize = std::mem::transmute(objc_msgSend as *const ());
            let status = get_status(cmd, sel("status"));
            let mut ok = status == 4;
            if ok {
                let contents: extern "C" fn(ObjcId, ObjcSel) -> *const f32 = std::mem::transmute(objc_msgSend as *const ());
                let ptr = contents(buf_y, sel("contents"));
                if !ptr.is_null() {
                    std::ptr::copy_nonoverlapping(ptr, y.as_mut_ptr(), y.len());
                } else {
                    ok = false;
                }
            }

            objc_release(buf_a);
            objc_release(buf_x);
            objc_release(buf_y);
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
            let grid = MtlSize { width: rows, height: 1, depth: 1 };
            let tg = MtlSize { width: rows.min(64).max(1), height: 1, depth: 1 };
            if !unsafe { self.dispatch_2d(self.pso_gemv, &a[..rows * cols], &x[..cols], &mut y[..rows], false, dims, grid, tg) } {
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
            if !unsafe { self.dispatch_2d(self.pso_gemv_t, &a[..rows * cols], &x[..rows], &mut y[..cols], false, dims, grid, tg) } {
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
            if !unsafe { self.dispatch_2d(self.pso_gemv_t_accum, &a[..rows * cols], &x[..rows], &mut y[..cols], true, dims, grid, tg) } {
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
            let grid = MtlSize { width: rows, height: batch, depth: 1 };
            let tg = MtlSize { width: rows.min(16).max(1), height: batch.min(16).max(1), depth: 1 };
            if !unsafe { self.dispatch_2d(self.pso_gemm, &a[..rows * cols], &x[..batch * cols], &mut y[..batch * rows], false, dims, grid, tg) } {
                self.cpu_fallback.gemm(a, rows, cols, x, batch, y, policy);
            }
        }

        fn exp_inplace(&self, x: &mut [f32]) {
            self.cpu_fallback.exp_inplace(x);
        }
    }
}

// ---- Zero-SDK Dynamic CUDA / cuBLAS Compute Backend (`gpu-cuda`) -------------------------

#[cfg(feature = "gpu-cuda")]
pub mod cuda {
    use crate::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use crate::capabilities::ExecutionPolicy;
    use anyhow::{bail, Result};

    #[cfg(target_os = "linux")]
    mod imp {
        use super::*;
        use std::ffi::{c_char, c_int, c_void, CStr};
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
            *mut c_void,
            c_int,
            c_int,
            c_int,
            *const f32,
            *const f32,
            c_int,
            *const f32,
            c_int,
            *const f32,
            *mut f32,
            c_int,
        ) -> c_int;
        type FnCublasSgemm = unsafe extern "C" fn(
            *mut c_void,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int,
            *const f32,
            *const f32,
            c_int,
            *const f32,
            c_int,
            *const f32,
            *mut f32,
            c_int,
        ) -> c_int;

        type FnCuInit = unsafe extern "C" fn(u32) -> c_int;
        type FnCuDeviceGet = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
        type FnCuDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;

        unsafe fn dlopen_any(candidates: &[&CStr]) -> *mut c_void {
            for name in candidates {
                let h = libc::dlopen(name.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL);
                if !h.is_null() {
                    return h;
                }
            }
            std::ptr::null_mut()
        }

        unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &CStr) -> Result<T> {
            let p = libc::dlsym(lib, name.as_ptr());
            if p.is_null() {
                bail!("missing CUDA symbol `{}`", name.to_string_lossy());
            }
            Ok(std::mem::transmute_copy(&p))
        }

        fn query_device_name() -> String {
            unsafe {
                let lib = dlopen_any(&[c"libcuda.so.1", c"libcuda.so"]);
                if lib.is_null() {
                    return "NVIDIA CUDA GPU".into();
                }
                let name = (|| -> Option<String> {
                    let cu_init: FnCuInit = load_sym(lib, c"cuInit").ok()?;
                    let cu_dev_get: FnCuDeviceGet = load_sym(lib, c"cuDeviceGet").ok()?;
                    let cu_dev_name: FnCuDeviceGetName = load_sym(lib, c"cuDeviceGetName").ok()?;
                    if cu_init(0) != 0 {
                        return None;
                    }
                    let mut dev: c_int = 0;
                    if cu_dev_get(&mut dev, 0) != 0 {
                        return None;
                    }
                    let mut buf = [0u8; 256];
                    if cu_dev_name(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev) != 0 {
                        return None;
                    }
                    let s = CStr::from_ptr(buf.as_ptr() as *const c_char).to_string_lossy().trim().to_string();
                    (!s.is_empty()).then_some(s)
                })();
                libc::dlclose(lib);
                name.unwrap_or_else(|| "NVIDIA CUDA GPU".into())
            }
        }

        struct DevBuf {
            ptr: *mut c_void,
            cap_bytes: usize,
        }

        impl DevBuf {
            fn empty() -> Self {
                Self { ptr: std::ptr::null_mut(), cap_bytes: 0 }
            }

            unsafe fn ensure(&mut self, bytes: usize, malloc: FnCudaMalloc, free: FnCudaFree) -> Result<*mut c_void> {
                if bytes <= self.cap_bytes && !self.ptr.is_null() {
                    return Ok(self.ptr);
                }
                if !self.ptr.is_null() {
                    let _ = free(self.ptr);
                    self.ptr = std::ptr::null_mut();
                    self.cap_bytes = 0;
                }
                let alloc_bytes = bytes.max(256).next_power_of_two();
                let mut p: *mut c_void = std::ptr::null_mut();
                let rc = malloc(&mut p, alloc_bytes);
                if rc != 0 || p.is_null() {
                    bail!("cudaMalloc({alloc_bytes}) failed with status {rc}");
                }
                self.ptr = p;
                self.cap_bytes = alloc_bytes;
                Ok(self.ptr)
            }

            unsafe fn release(&mut self, free: FnCudaFree) {
                if !self.ptr.is_null() {
                    let _ = free(self.ptr);
                    self.ptr = std::ptr::null_mut();
                    self.cap_bytes = 0;
                }
            }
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
            d_a: DevBuf,
            d_x: DevBuf,
            d_y: DevBuf,
        }

        unsafe impl Send for CudaState {}

        impl Drop for CudaState {
            fn drop(&mut self) {
                unsafe {
                    self.d_a.release(self.cuda_free);
                    self.d_x.release(self.cuda_free);
                    self.d_y.release(self.cuda_free);
                    if !self.handle.is_null() {
                        let _ = (self.cublas_destroy)(self.handle);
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

        /// Dynamic CUDA + cuBLAS runtime detection (no compile-time CUDA SDK required).
        pub fn driver_available() -> bool {
            unsafe {
                let rt = dlopen_any(&[
                    c"libcudart.so",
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

        /// Native NVIDIA CUDA + cuBLAS [`ComputeBackend`] loaded dynamically at runtime via
        /// `dlopen` (`libcudart.so` + `libcublas.so`) with reusable device scratch buffers.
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

                    let get_count: FnCudaGetDeviceCount = load_sym(cudart_lib, c"cudaGetDeviceCount")?;
                    let mut count: c_int = 0;
                    if get_count(&mut count) != 0 || count <= 0 {
                        libc::dlclose(cublas_lib);
                        libc::dlclose(cudart_lib);
                        bail!("no NVIDIA CUDA GPU device available");
                    }

                    let cuda_malloc: FnCudaMalloc = load_sym(cudart_lib, c"cudaMalloc")?;
                    let cuda_free: FnCudaFree = load_sym(cudart_lib, c"cudaFree")?;
                    let cuda_memcpy: FnCudaMemcpy = load_sym(cudart_lib, c"cudaMemcpy")?;
                    let cuda_sync: FnCudaDeviceSynchronize = load_sym(cudart_lib, c"cudaDeviceSynchronize")?;
                    let cublas_create: FnCublasCreate = load_sym(cublas_lib, c"cublasCreate_v2")?;
                    let cublas_destroy: FnCublasDestroy = load_sym(cublas_lib, c"cublasDestroy_v2")?;
                    let cublas_sgemv: FnCublasSgemv = load_sym(cublas_lib, c"cublasSgemv_v2")?;
                    let cublas_sgemm: FnCublasSgemm = load_sym(cublas_lib, c"cublasSgemm_v2")?;

                    let mut handle: *mut c_void = std::ptr::null_mut();
                    let rc = cublas_create(&mut handle);
                    if rc != 0 || handle.is_null() {
                        libc::dlclose(cublas_lib);
                        libc::dlclose(cudart_lib);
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
                            d_a: DevBuf::empty(),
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
                    let a_bytes = std::mem::size_of_val(a);
                    let x_bytes = std::mem::size_of_val(x);
                    let y_bytes = std::mem::size_of_val(y);
                    let malloc = st.cuda_malloc;
                    let free = st.cuda_free;
                    let memcpy = st.cuda_memcpy;
                    let sync = st.cuda_sync;
                    let handle = st.handle;
                    let sgemv = st.cublas_sgemv;

                    let da = st.d_a.ensure(a_bytes, malloc, free)?;
                    let dx = st.d_x.ensure(x_bytes, malloc, free)?;
                    let dy = st.d_y.ensure(y_bytes, malloc, free)?;

                    let rc = memcpy(da, a.as_ptr() as *const c_void, a_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                    if rc != 0 { bail!("cudaMemcpy H2D A failed ({rc})"); }
                    let rc = memcpy(dx, x.as_ptr() as *const c_void, x_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                    if rc != 0 { bail!("cudaMemcpy H2D x failed ({rc})"); }
                    if beta != 0.0 {
                        let rc = memcpy(dy, y.as_ptr() as *const c_void, y_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                        if rc != 0 { bail!("cudaMemcpy H2D y failed ({rc})"); }
                    }
                    let alpha = 1.0f32;
                    // Row-major A[rows, cols] is column-major A_col[cols, rows] (lda = cols).
                    let rc = sgemv(
                        handle,
                        trans,
                        cols as c_int,
                        rows as c_int,
                        &alpha,
                        da as *const f32,
                        cols as c_int,
                        dx as *const f32,
                        1,
                        &beta,
                        dy as *mut f32,
                        1,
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
                    let a_bytes = std::mem::size_of_val(a);
                    let x_bytes = std::mem::size_of_val(x);
                    let y_bytes = std::mem::size_of_val(y);
                    let malloc = st.cuda_malloc;
                    let free = st.cuda_free;
                    let memcpy = st.cuda_memcpy;
                    let sync = st.cuda_sync;
                    let handle = st.handle;
                    let sgemm = st.cublas_sgemm;

                    let da = st.d_a.ensure(a_bytes, malloc, free)?;
                    let dx = st.d_x.ensure(x_bytes, malloc, free)?;
                    let dy = st.d_y.ensure(y_bytes, malloc, free)?;

                    let rc = memcpy(da, a.as_ptr() as *const c_void, a_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                    if rc != 0 { bail!("cudaMemcpy H2D A failed ({rc})"); }
                    let rc = memcpy(dx, x.as_ptr() as *const c_void, x_bytes, CUDA_MEMCPY_HOST_TO_DEVICE);
                    if rc != 0 { bail!("cudaMemcpy H2D X failed ({rc})"); }
                    let alpha = 1.0f32;
                    let beta = 0.0f32;
                    // Row-major Y[batch, rows] = X[batch, cols] * A^T[cols, rows]
                    // <=> Col-major Y_col[rows, batch] = A_col^T[rows, cols] * X_col[cols, batch].
                    let rc = sgemm(
                        handle,
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        rows as c_int,
                        batch as c_int,
                        cols as c_int,
                        &alpha,
                        da as *const f32,
                        cols as c_int,
                        dx as *const f32,
                        cols as c_int,
                        &beta,
                        dy as *mut f32,
                        rows as c_int,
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
            fn name(&self) -> &'static str {
                "gpu-cuda"
            }
            fn device_kind(&self) -> DeviceKind {
                DeviceKind::Cuda
            }
            fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 {
                self.fallback.dot(x, y, policy)
            }
            fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
                if rows == 0 || cols == 0 {
                    y[..rows].fill(0.0);
                    return;
                }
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
                if rows == 0 || cols == 0 {
                    y[..cols].fill(0.0);
                    return;
                }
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
                if rows == 0 || cols == 0 {
                    return;
                }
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
                if batch == 0 || rows == 0 || cols == 0 {
                    y[..batch * rows].fill(0.0);
                    return;
                }
                if batch == 1 {
                    self.gemv(a, rows, cols, &x[..cols], &mut y[..rows], policy);
                    return;
                }
                if policy == ExecutionPolicy::ParityStrict || batch.saturating_mul(rows).saturating_mul(cols) < self.min_gpu_macs {
                    self.fallback.gemm(a, rows, cols, x, batch, y, policy);
                    return;
                }
                if self.run_gemm(&a[..rows * cols], rows, cols, &x[..batch * cols], batch, &mut y[..batch * rows]).is_err() {
                    self.fallback.gemm(a, rows, cols, x, batch, y, policy);
                }
            }
            fn exp_inplace(&self, x: &mut [f32]) {
                self.fallback.exp_inplace(x);
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    mod imp {
        use super::*;

        pub fn driver_available() -> bool {
            false
        }

        pub struct CudaBackend {
            fallback: CpuBackend,
        }

        impl CudaBackend {
            pub fn try_new() -> Result<Self> {
                bail!("NVIDIA CUDA backend is only supported on Linux hosts with libcudart.so + libcublas.so")
            }
            pub fn try_new_force_gpu() -> Result<Self> {
                Self::try_new()
            }
            pub fn try_new_with_threshold(_min_gpu_macs: usize) -> Result<Self> {
                Self::try_new()
            }
            pub fn device_name(&self) -> &str {
                "unavailable"
            }
        }

        impl ComputeBackend for CudaBackend {
            fn name(&self) -> &'static str {
                "gpu-cuda"
            }
            fn device_kind(&self) -> DeviceKind {
                DeviceKind::Cuda
            }
            fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 {
                self.fallback.dot(x, y, policy)
            }
            fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                self.fallback.gemv(a, rows, cols, x, y, policy);
            }
            fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                self.fallback.gemv_t(a, rows, cols, x, y, policy);
            }
            fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
                self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
            }
            fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
                self.fallback.gemm(a, rows, cols, x, batch, y, policy);
            }
            fn exp_inplace(&self, x: &mut [f32]) {
                self.fallback.exp_inplace(x);
            }
        }
    }

    pub use imp::{driver_available, CudaBackend};
}

// ---- Optional Portable WGSL / wgpu Backend Slot (`gpu-wgpu`) -----------------------------

#[cfg(feature = "gpu-wgpu")]
pub mod wgpu_slot {
    use crate::backend::{ComputeBackend, CpuBackend, DeviceKind};
    use crate::capabilities::ExecutionPolicy;
    use anyhow::Result;

    /// Portable WGSL compute shader for batched `Y = X A^T` targeting Vulkan / Metal / DX12 / WebGPU.
    pub const WGSL_GEMM_SHADER: &str = r#"
struct Dims { rows: u32, cols: u32, batch: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;

@compute @workgroup_size(16, 16, 1)
fn tachibana_gemm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    let b = gid.y;
    if (r >= d.rows || b >= d.batch) { return; }
    var acc: f32 = 0.0;
    let a_off = r * d.cols;
    let x_off = b * d.cols;
    for (var c: u32 = 0u; c < d.cols; c = c + 1u) {
        acc = acc + A[a_off + c] * X[x_off + c];
    }
    Y[b * d.rows + r] = acc;
}
"#;

    pub struct WgpuBackend {
        fallback: CpuBackend,
    }

    impl WgpuBackend {
        pub fn try_new() -> Result<Self> {
            Ok(Self { fallback: CpuBackend::native() })
        }
    }

    impl ComputeBackend for WgpuBackend {
        fn name(&self) -> &'static str {
            "gpu-wgpu"
        }
        fn device_kind(&self) -> DeviceKind {
            DeviceKind::Wgpu
        }
        fn dot(&self, x: &[f32], y: &[f32], policy: ExecutionPolicy) -> f32 {
            self.fallback.dot(x, y, policy)
        }
        fn gemv(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            self.fallback.gemv(a, rows, cols, x, y, policy);
        }
        fn gemv_t(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            self.fallback.gemv_t(a, rows, cols, x, y, policy);
        }
        fn gemv_t_accum(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32], policy: ExecutionPolicy) {
            self.fallback.gemv_t_accum(a, rows, cols, x, y, policy);
        }
        fn gemm(&self, a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy) {
            self.fallback.gemm(a, rows, cols, x, batch, y, policy);
        }
        fn exp_inplace(&self, x: &mut [f32]) {
            self.fallback.exp_inplace(x);
        }
    }
}
