//! Dense kernel shims forwarding to [`crate::backend::default_backend`].
//!
//! Preserves the existing `blas::{dot, exp_inplace, gemv, gemv_t}` API while adding
//! batched `gemm` backed by Apple Accelerate on macOS and portable SIMD + optional threads
//! everywhere else.

use crate::backend::default_backend;
use crate::capabilities::ExecutionPolicy;

#[inline]
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    default_backend().dot(x, y, ExecutionPolicy::ParityStrict)
}

#[inline]
pub fn gemv(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    default_backend().gemv(a, rows, cols, x, y, ExecutionPolicy::ParityStrict);
}

#[inline]
pub fn gemv_t(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
    default_backend().gemv_t(a, rows, cols, x, y, ExecutionPolicy::ParityStrict);
}

#[inline]
pub fn gemm(a: &[f32], rows: usize, cols: usize, x: &[f32], batch: usize, y: &mut [f32]) {
    default_backend().gemm(a, rows, cols, x, batch, y, ExecutionPolicy::Fast);
}

#[inline]
pub fn exp_inplace(x: &mut [f32]) {
    default_backend().exp_inplace(x);
}
