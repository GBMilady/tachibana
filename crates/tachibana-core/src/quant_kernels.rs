//! Fused quantized dot-product, matvec, tile-batched matmul, and row-dequantization kernels for
//! `WeightTensor` across F32, F16, BF16, FP8 E4M3, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL,
//! MXFP4, TQ1_0, and TQ2_0.
//!
//! All GGML block layouts (`Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `MXFP4`,
//! `TQ1_0`, `TQ2_0`) match the canonical GGUF/ggml specification bit-for-bit so real `.gguf`
//! checkpoints execute directly without expanding weights to FP32 in RAM.
//!
//! On `aarch64` (NEON) and `x86_64` (AVX2+FMA), hot kernels use hardware SIMD with 2-row
//! activation reuse and persistent [`crate::pool::WorkPool`] thread dispatch. Batched prefill
//! (`batch >= 4`) uses cache-resident tile-dequantization (`TILE_ROWS = 64`) into `backend.gemm`
//! so quantized prefill runs at full GEMM throughput without full-matrix expansion.

use crate::backend::ComputeBackend;
use crate::capabilities::ExecutionPolicy;
use crate::tensor::{
    bf16_to_f32, e8m0_to_f32_half, f16_to_f32, f32_to_f16, FP8_E4M3_LUT, WeightDtype, WeightTensor,
};
use std::cell::RefCell;

/// Canonical GGML non-linear 4-bit quantization table for `IQ4_NL`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Canonical GGML doubled E2M1 table (`2 * E2M1`) for OCP `MXFP4` blocks (paired with [`e8m0_to_f32_half`]).
pub const KVALUES_MXFP4: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

#[inline]
fn read_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, mn)
    }
}

// ---- Row dequantization (every WeightDtype -> f32) ---------------------------------------

/// Decodes one raw encoded row `[cols]` of `dtype` into `out`.
pub fn dequantize_raw_row(dtype: WeightDtype, raw: &[u8], out: &mut [f32]) {
    let cols = out.len();
    let out = &mut out[..cols];

    match dtype {
        WeightDtype::F32 => {
            for (o, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                *o = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        WeightDtype::F16 => {
            for (o, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        WeightDtype::BF16 => {
            let need_bytes = cols.checked_mul(2).expect("BF16 row byte length overflow");
            assert!(
                raw.len() >= need_bytes,
                "BF16 raw row too short: {} < {need_bytes} for {cols} cols",
                raw.len()
            );
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            unsafe {
                use std::arch::aarch64::*;
                let mut i = 0usize;
                let src = raw.as_ptr();
                let dst = out.as_mut_ptr();
                while i + 8 <= cols {
                    let h = vreinterpretq_u16_u8(vld1q_u8(src.add(i * 2)));
                    let lo = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(h))));
                    let hi = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(h)));
                    vst1q_f32(dst.add(i), lo);
                    vst1q_f32(dst.add(i + 4), hi);
                    i += 8;
                }
                while i < cols {
                    *dst.add(i) = bf16_to_f32(read_u16(raw, i * 2));
                    i += 1;
                }
                return;
            }
            #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
            for (o, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        WeightDtype::Fp8E4M3 => {
            for (o, &b) in out.iter_mut().zip(raw) {
                *o = FP8_E4M3_LUT[b as usize];
            }
        }
        WeightDtype::Q8_0 => {
            for (blk, dst) in raw.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16(blk, 0));
                for (o, &q) in dst.iter_mut().zip(&blk[2..34]) {
                    *o = (q as i8) as f32 * d;
                }
            }
        }
        WeightDtype::Q4_0 => {
            for (blk, dst) in raw.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16(blk, 0));
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst[j] = ((byte & 0x0F) as i32 - 8) as f32 * d;
                    dst[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        WeightDtype::Iq4Nl => {
            for (blk, dst) in raw.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(read_u16(blk, 0));
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst[j] = KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32 * d;
                    dst[j + 16] = KVALUES_IQ4NL[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        WeightDtype::Mxfp4 => {
            for (blk, dst) in raw.chunks_exact(17).zip(out.chunks_exact_mut(32)) {
                let d = e8m0_to_f32_half(blk[0]);
                for j in 0..16 {
                    let byte = blk[1 + j];
                    dst[j] = KVALUES_MXFP4[(byte & 0x0F) as usize] as f32 * d;
                    dst[j + 16] = KVALUES_MXFP4[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        WeightDtype::Q4K => {
            for (blk, dst) in raw.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_u16(blk, 0));
                let dmin = f16_to_f32(read_u16(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let base = chunk * 64;
                    for l in 0..32 {
                        dst[base + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                        dst[base + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                }
            }
        }
        WeightDtype::Q5K => {
            for (blk, dst) in raw.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
                let d = f16_to_f32(read_u16(blk, 0));
                let dmin = f16_to_f32(read_u16(blk, 2));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let u1 = 1u8 << (chunk * 2);
                    let u2 = 1u8 << (chunk * 2 + 1);
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let base = chunk * 64;
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                        let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                        dst[base + l] = d1 * ((q[l] & 0x0F) + h1) as f32 - min1;
                        dst[base + 32 + l] = d2 * ((q[l] >> 4) + h2) as f32 - min2;
                    }
                }
            }
        }
        WeightDtype::Q6K => {
            for (blk, dst) in raw.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(read_u16(blk, 208));
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let base = half * 128;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        dst[base + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        dst[base + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        dst[base + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        dst[base + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        WeightDtype::TQ1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            for (blk, dst) in raw.chunks_exact(54).zip(out.chunks_exact_mut(256)) {
                let qs = &blk[0..48];
                let qh = &blk[48..52];
                let d = f16_to_f32(read_u16(blk, 52));
                let mut pos = 0usize;
                for &p in &POW3 {
                    for &qb in &qs[0..32] {
                        let q = qb.wrapping_mul(p);
                        let xi = ((q as u16) * 3) >> 8;
                        dst[pos] = (xi as i32 - 1) as f32 * d;
                        pos += 1;
                    }
                }
                for &p in &POW3 {
                    for &qb in &qs[32..48] {
                        let q = qb.wrapping_mul(p);
                        let xi = ((q as u16) * 3) >> 8;
                        dst[pos] = (xi as i32 - 1) as f32 * d;
                        pos += 1;
                    }
                }
                for &p in &POW3[..4] {
                    for &qb in qh {
                        let q = qb.wrapping_mul(p);
                        let xi = ((q as u16) * 3) >> 8;
                        dst[pos] = (xi as i32 - 1) as f32 * d;
                        pos += 1;
                    }
                }
            }
        }
        WeightDtype::TQ2_0 => {
            for (blk, dst) in raw.chunks_exact(66).zip(out.chunks_exact_mut(256)) {
                let qs = &blk[0..64];
                let d = f16_to_f32(read_u16(blk, 64));
                let mut pos = 0usize;
                for chunk in 0..2 {
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    for shift in [0u8, 2, 4, 6] {
                        for &qb in q {
                            let v = ((qb >> shift) & 0x03) as i32 - 1;
                            dst[pos] = v as f32 * d;
                            pos += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Decodes one row `[cols]` of `wt` into `out`.
pub fn dequantize_row(wt: &WeightTensor, row: usize, out: &mut [f32]) {
    let cols = wt.cols;
    let rb = wt.dtype.row_bytes(cols).expect("validated row_bytes");
    let raw = &wt.storage.as_bytes()[row * rb..(row + 1) * rb];
    dequantize_raw_row(wt.dtype, raw, &mut out[..cols]);
}

// ---- ARM64 NEON SIMD Quantized Dot Kernels -----------------------------------------------

#[cfg(target_arch = "aarch64")]
mod neon_q {
    use super::*;
    use std::arch::aarch64::*;

    /// Vectorized normal/zero IEEE-754 F16 -> F32 for 4 lanes (exact scalar fallback on subnormal/Inf/NaN).
    #[inline(always)]
    unsafe fn f16x4_to_f32x4(h: uint16x4_t) -> float32x4_t {
        let u = vmovl_u16(h);
        let exp = vandq_u32(vshrq_n_u32::<10>(u), vdupq_n_u32(0x1F));
        let exp_is_zero = vceqzq_u32(exp);
        let exp_is_inf = vceqq_u32(exp, vdupq_n_u32(31));
        let frac = vandq_u32(u, vdupq_n_u32(0x03FF));
        let special = vorrq_u32(exp_is_inf, vandq_u32(exp_is_zero, vmvnq_u32(vceqzq_u32(frac))));
        if vmaxvq_u32(special) == 0 {
            let sign = vshlq_n_u32::<16>(vandq_u32(u, vdupq_n_u32(0x8000)));
            let norm_exp = vshlq_n_u32::<23>(vaddq_u32(exp, vdupq_n_u32(112)));
            let norm_bits = vorrq_u32(vorrq_u32(sign, norm_exp), vshlq_n_u32::<13>(frac));
            // Zero lanes (exp == 0 && frac == 0) become signed zero
            let bits = vbslq_u32(exp_is_zero, sign, norm_bits);
            vreinterpretq_f32_u32(bits)
        } else {
            let mut lanes = [0u16; 4];
            vst1_u16(lanes.as_mut_ptr(), h);
            let out = [
                f16_to_f32(lanes[0]),
                f16_to_f32(lanes[1]),
                f16_to_f32(lanes[2]),
                f16_to_f32(lanes[3]),
            ];
            vld1q_f32(out.as_ptr())
        }
    }

    #[inline(always)]
    unsafe fn dot_s8x16_f32x16(q: int8x16_t, xp: *const f32) -> float32x4_t {
        let lo16 = vmovl_s8(vget_low_s8(q));
        let hi16 = vmovl_high_s8(q);
        let q0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        let q1 = vcvtq_f32_s32(vmovl_high_s16(lo16));
        let q2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        let q3 = vcvtq_f32_s32(vmovl_high_s16(hi16));
        let a0 = vmulq_f32(q0, vld1q_f32(xp));
        let a1 = vmulq_f32(q1, vld1q_f32(xp.add(4)));
        let a0 = vfmaq_f32(a0, q2, vld1q_f32(xp.add(8)));
        let a1 = vfmaq_f32(a1, q3, vld1q_f32(xp.add(12)));
        vaddq_f32(a0, a1)
    }

    #[inline(always)]
    unsafe fn dot_u8x16_f32x16(q: uint8x16_t, xp: *const f32) -> float32x4_t {
        let lo16 = vmovl_u8(vget_low_u8(q));
        let hi16 = vmovl_high_u8(q);
        let q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
        let q1 = vcvtq_f32_u32(vmovl_high_u16(lo16));
        let q2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
        let q3 = vcvtq_f32_u32(vmovl_high_u16(hi16));
        let a0 = vmulq_f32(q0, vld1q_f32(xp));
        let a1 = vmulq_f32(q1, vld1q_f32(xp.add(4)));
        let a0 = vfmaq_f32(a0, q2, vld1q_f32(xp.add(8)));
        let a1 = vfmaq_f32(a1, q3, vld1q_f32(xp.add(12)));
        vaddq_f32(a0, a1)
    }

    pub unsafe fn dot2_f16(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let n = x.len();
        let p0 = r0.as_ptr() as *const u16;
        let p1 = r1.as_ptr() as *const u16;
        let xp = x.as_ptr();
        let mut s0a = vdupq_n_f32(0.0);
        let mut s0b = vdupq_n_f32(0.0);
        let mut s1a = vdupq_n_f32(0.0);
        let mut s1b = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let xv0 = vld1q_f32(xp.add(i));
            let xv1 = vld1q_f32(xp.add(i + 4));
            let h0 = vld1q_u16(p0.add(i));
            let h1 = vld1q_u16(p1.add(i));
            s0a = vfmaq_f32(s0a, f16x4_to_f32x4(vget_low_u16(h0)), xv0);
            s0b = vfmaq_f32(s0b, f16x4_to_f32x4(vget_high_u16(h0)), xv1);
            s1a = vfmaq_f32(s1a, f16x4_to_f32x4(vget_low_u16(h1)), xv0);
            s1b = vfmaq_f32(s1b, f16x4_to_f32x4(vget_high_u16(h1)), xv1);
            i += 8;
        }
        let mut t0 = vaddvq_f32(vaddq_f32(s0a, s0b));
        let mut t1 = vaddvq_f32(vaddq_f32(s1a, s1b));
        while i < n {
            let xv = *xp.add(i);
            t0 += f16_to_f32(read_u16(r0, i * 2)) * xv;
            t1 += f16_to_f32(read_u16(r1, i * 2)) * xv;
            i += 1;
        }
        (t0, t1)
    }

    pub unsafe fn dot1_f16(r0: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let p0 = r0.as_ptr() as *const u16;
        let xp = x.as_ptr();
        let mut sa = vdupq_n_f32(0.0);
        let mut sb = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let h = vld1q_u16(p0.add(i));
            sa = vfmaq_f32(sa, f16x4_to_f32x4(vget_low_u16(h)), vld1q_f32(xp.add(i)));
            sb = vfmaq_f32(sb, f16x4_to_f32x4(vget_high_u16(h)), vld1q_f32(xp.add(i + 4)));
            i += 8;
        }
        let mut t = vaddvq_f32(vaddq_f32(sa, sb));
        while i < n {
            t += f16_to_f32(read_u16(r0, i * 2)) * *xp.add(i);
            i += 1;
        }
        t
    }

    pub unsafe fn dot2_bf16(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let n = x.len();
        let p0 = r0.as_ptr() as *const u16;
        let p1 = r1.as_ptr() as *const u16;
        let xp = x.as_ptr();
        let mut s0a = vdupq_n_f32(0.0);
        let mut s0b = vdupq_n_f32(0.0);
        let mut s1a = vdupq_n_f32(0.0);
        let mut s1b = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let xv0 = vld1q_f32(xp.add(i));
            let xv1 = vld1q_f32(xp.add(i + 4));
            let h0 = vld1q_u16(p0.add(i));
            let h1 = vld1q_u16(p1.add(i));
            let f0a = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(h0))));
            let f0b = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(h0)));
            let f1a = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(h1))));
            let f1b = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(h1)));
            s0a = vfmaq_f32(s0a, f0a, xv0);
            s0b = vfmaq_f32(s0b, f0b, xv1);
            s1a = vfmaq_f32(s1a, f1a, xv0);
            s1b = vfmaq_f32(s1b, f1b, xv1);
            i += 8;
        }
        let mut t0 = vaddvq_f32(vaddq_f32(s0a, s0b));
        let mut t1 = vaddvq_f32(vaddq_f32(s1a, s1b));
        while i < n {
            let xv = *xp.add(i);
            t0 += bf16_to_f32(read_u16(r0, i * 2)) * xv;
            t1 += bf16_to_f32(read_u16(r1, i * 2)) * xv;
            i += 1;
        }
        (t0, t1)
    }

    pub unsafe fn dot1_bf16(r0: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let p0 = r0.as_ptr() as *const u16;
        let xp = x.as_ptr();
        let mut sa = vdupq_n_f32(0.0);
        let mut sb = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let h = vld1q_u16(p0.add(i));
            let fa = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(h))));
            let fb = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(h)));
            sa = vfmaq_f32(sa, fa, vld1q_f32(xp.add(i)));
            sb = vfmaq_f32(sb, fb, vld1q_f32(xp.add(i + 4)));
            i += 8;
        }
        let mut t = vaddvq_f32(vaddq_f32(sa, sb));
        while i < n {
            t += bf16_to_f32(read_u16(r0, i * 2)) * *xp.add(i);
            i += 1;
        }
        t
    }

    pub unsafe fn dot2_fp8(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let n = x.len();
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let xp = x.as_ptr();
        let lut = FP8_E4M3_LUT.as_ptr();
        let mut s0 = vdupq_n_f32(0.0);
        let mut s1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let xv = vld1q_f32(xp.add(i));
            let w0 = [
                *lut.add(*p0.add(i) as usize),
                *lut.add(*p0.add(i + 1) as usize),
                *lut.add(*p0.add(i + 2) as usize),
                *lut.add(*p0.add(i + 3) as usize),
            ];
            let w1 = [
                *lut.add(*p1.add(i) as usize),
                *lut.add(*p1.add(i + 1) as usize),
                *lut.add(*p1.add(i + 2) as usize),
                *lut.add(*p1.add(i + 3) as usize),
            ];
            s0 = vfmaq_f32(s0, vld1q_f32(w0.as_ptr()), xv);
            s1 = vfmaq_f32(s1, vld1q_f32(w1.as_ptr()), xv);
            i += 4;
        }
        let mut t0 = vaddvq_f32(s0);
        let mut t1 = vaddvq_f32(s1);
        while i < n {
            let xv = *xp.add(i);
            t0 += *lut.add(*p0.add(i) as usize) * xv;
            t1 += *lut.add(*p1.add(i) as usize) * xv;
            i += 1;
        }
        (t0, t1)
    }

    pub unsafe fn dot2_q8_0(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let nb = x.len() / 32;
        let mut p0 = r0.as_ptr();
        let mut p1 = r1.as_ptr();
        let mut xp = x.as_ptr();
        let mut t0 = vdupq_n_f32(0.0);
        let mut t1 = vdupq_n_f32(0.0);
        for _ in 0..nb {
            let d0 = f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]));
            let d1 = f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)]));
            let q0a = vld1q_s8(p0.add(2) as *const i8);
            let q0b = vld1q_s8(p0.add(18) as *const i8);
            let q1a = vld1q_s8(p1.add(2) as *const i8);
            let q1b = vld1q_s8(p1.add(18) as *const i8);
            let sum0 = vaddq_f32(dot_s8x16_f32x16(q0a, xp), dot_s8x16_f32x16(q0b, xp.add(16)));
            let sum1 = vaddq_f32(dot_s8x16_f32x16(q1a, xp), dot_s8x16_f32x16(q1b, xp.add(16)));
            t0 = vfmaq_n_f32(t0, sum0, d0);
            t1 = vfmaq_n_f32(t1, sum1, d1);
            p0 = p0.add(34);
            p1 = p1.add(34);
            xp = xp.add(32);
        }
        (vaddvq_f32(t0), vaddvq_f32(t1))
    }

    pub unsafe fn dot1_q8_0(r0: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 32;
        let mut p0 = r0.as_ptr();
        let mut xp = x.as_ptr();
        let mut t0 = vdupq_n_f32(0.0);
        for _ in 0..nb {
            let d0 = f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]));
            let qa = vld1q_s8(p0.add(2) as *const i8);
            let qb = vld1q_s8(p0.add(18) as *const i8);
            let sum0 = vaddq_f32(dot_s8x16_f32x16(qa, xp), dot_s8x16_f32x16(qb, xp.add(16)));
            t0 = vfmaq_n_f32(t0, sum0, d0);
            p0 = p0.add(34);
            xp = xp.add(32);
        }
        vaddvq_f32(t0)
    }

    pub unsafe fn dot2_q4_0(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let nb = x.len() / 32;
        let mut p0 = r0.as_ptr();
        let mut p1 = r1.as_ptr();
        let mut xp = x.as_ptr();
        let mask = vdupq_n_u8(0x0F);
        let off8 = vdupq_n_s8(8);
        let mut t0 = vdupq_n_f32(0.0);
        let mut t1 = vdupq_n_f32(0.0);
        for _ in 0..nb {
            let d0 = f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]));
            let d1 = f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)]));
            let b0 = vld1q_u8(p0.add(2));
            let b1 = vld1q_u8(p1.add(2));
            let lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b0, mask)), off8);
            let hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(b0)), off8);
            let lo1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b1, mask)), off8);
            let hi1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(b1)), off8);
            let s0 = vaddq_f32(dot_s8x16_f32x16(lo0, xp), dot_s8x16_f32x16(hi0, xp.add(16)));
            let s1 = vaddq_f32(dot_s8x16_f32x16(lo1, xp), dot_s8x16_f32x16(hi1, xp.add(16)));
            t0 = vfmaq_n_f32(t0, s0, d0);
            t1 = vfmaq_n_f32(t1, s1, d1);
            p0 = p0.add(18);
            p1 = p1.add(18);
            xp = xp.add(32);
        }
        (vaddvq_f32(t0), vaddvq_f32(t1))
    }

    pub unsafe fn dot1_q4_0(r0: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 32;
        let mut p0 = r0.as_ptr();
        let mut xp = x.as_ptr();
        let mask = vdupq_n_u8(0x0F);
        let off8 = vdupq_n_s8(8);
        let mut t0 = vdupq_n_f32(0.0);
        for _ in 0..nb {
            let d0 = f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]));
            let b0 = vld1q_u8(p0.add(2));
            let lo0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b0, mask)), off8);
            let hi0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(b0)), off8);
            let s0 = vaddq_f32(dot_s8x16_f32x16(lo0, xp), dot_s8x16_f32x16(hi0, xp.add(16)));
            t0 = vfmaq_n_f32(t0, s0, d0);
            p0 = p0.add(18);
            xp = xp.add(32);
        }
        vaddvq_f32(t0)
    }

    /// 16-entry NEON `vqtbl1q_s8` LUT dot for `IQ4_NL` (18 bytes/blk) and `MXFP4` (17 bytes/blk).
    pub unsafe fn dot2_lut4(r0: &[u8], r1: &[u8], x: &[f32], lut_arr: &[i8; 16], is_mxfp4: bool) -> (f32, f32) {
        let nb = x.len() / 32;
        let stride = if is_mxfp4 { 17 } else { 18 };
        let q_off = if is_mxfp4 { 1 } else { 2 };
        let mut p0 = r0.as_ptr();
        let mut p1 = r1.as_ptr();
        let mut xp = x.as_ptr();
        let mask = vdupq_n_u8(0x0F);
        let lut = vld1q_s8(lut_arr.as_ptr());
        let mut t0 = vdupq_n_f32(0.0);
        let mut t1 = vdupq_n_f32(0.0);
        for _ in 0..nb {
            let (d0, d1) = if is_mxfp4 {
                (e8m0_to_f32_half(*p0), e8m0_to_f32_half(*p1))
            } else {
                (
                    f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])),
                    f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)])),
                )
            };
            let b0 = vld1q_u8(p0.add(q_off));
            let b1 = vld1q_u8(p1.add(q_off));
            let lo0 = vqtbl1q_s8(lut, vandq_u8(b0, mask));
            let hi0 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b0));
            let lo1 = vqtbl1q_s8(lut, vandq_u8(b1, mask));
            let hi1 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b1));
            let s0 = vaddq_f32(dot_s8x16_f32x16(lo0, xp), dot_s8x16_f32x16(hi0, xp.add(16)));
            let s1 = vaddq_f32(dot_s8x16_f32x16(lo1, xp), dot_s8x16_f32x16(hi1, xp.add(16)));
            t0 = vfmaq_n_f32(t0, s0, d0);
            t1 = vfmaq_n_f32(t1, s1, d1);
            p0 = p0.add(stride);
            p1 = p1.add(stride);
            xp = xp.add(32);
        }
        (vaddvq_f32(t0), vaddvq_f32(t1))
    }

    pub unsafe fn dot1_lut4(r0: &[u8], x: &[f32], lut_arr: &[i8; 16], is_mxfp4: bool) -> f32 {
        let nb = x.len() / 32;
        let stride = if is_mxfp4 { 17 } else { 18 };
        let q_off = if is_mxfp4 { 1 } else { 2 };
        let mut p0 = r0.as_ptr();
        let mut xp = x.as_ptr();
        let mask = vdupq_n_u8(0x0F);
        let lut = vld1q_s8(lut_arr.as_ptr());
        let mut t0 = vdupq_n_f32(0.0);
        for _ in 0..nb {
            let d0 = if is_mxfp4 {
                e8m0_to_f32_half(*p0)
            } else {
                f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]))
            };
            let b0 = vld1q_u8(p0.add(q_off));
            let lo0 = vqtbl1q_s8(lut, vandq_u8(b0, mask));
            let hi0 = vqtbl1q_s8(lut, vshrq_n_u8::<4>(b0));
            let s0 = vaddq_f32(dot_s8x16_f32x16(lo0, xp), dot_s8x16_f32x16(hi0, xp.add(16)));
            t0 = vfmaq_n_f32(t0, s0, d0);
            p0 = p0.add(stride);
            xp = xp.add(32);
        }
        vaddvq_f32(t0)
    }

    #[inline(always)]
    unsafe fn sum_f32x32(xp: *const f32) -> f32 {
        let a = vaddq_f32(vld1q_f32(xp), vld1q_f32(xp.add(4)));
        let b = vaddq_f32(vld1q_f32(xp.add(8)), vld1q_f32(xp.add(12)));
        let c = vaddq_f32(vld1q_f32(xp.add(16)), vld1q_f32(xp.add(20)));
        let d = vaddq_f32(vld1q_f32(xp.add(24)), vld1q_f32(xp.add(28)));
        vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)))
    }

    pub unsafe fn dot2_q4k(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let nb = x.len() / 256;
        let mask = vdupq_n_u8(0x0F);
        let mut t0 = 0.0f32;
        let mut t1 = 0.0f32;
        for b in 0..nb {
            let blk0 = &r0[b * 144..(b + 1) * 144];
            let blk1 = &r1[b * 144..(b + 1) * 144];
            let xc = x.as_ptr().add(b * 256);
            let d0 = f16_to_f32(read_u16(blk0, 0));
            let dm0 = f16_to_f32(read_u16(blk0, 2));
            let d1 = f16_to_f32(read_u16(blk1, 0));
            let dm1 = f16_to_f32(read_u16(blk1, 2));
            let sc0 = &blk0[4..16];
            let sc1 = &blk1[4..16];
            let qs0 = blk0.as_ptr().add(16);
            let qs1 = blk1.as_ptr().add(16);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (s0a, m0a) = get_scale_min_k4(is, sc0);
                let (s0b, m0b) = get_scale_min_k4(is + 1, sc0);
                let (s1a, m1a) = get_scale_min_k4(is, sc1);
                let (s1b, m1b) = get_scale_min_k4(is + 1, sc1);
                let x0 = xc.add(chunk * 64);
                let x1 = x0.add(32);
                let sx0 = sum_f32x32(x0);
                let sx1 = sum_f32x32(x1);

                let q0_a = vld1q_u8(qs0.add(chunk * 32));
                let q0_b = vld1q_u8(qs0.add(chunk * 32 + 16));
                let dot0_lo = vaddvq_f32(vaddq_f32(
                    dot_u8x16_f32x16(vandq_u8(q0_a, mask), x0),
                    dot_u8x16_f32x16(vandq_u8(q0_b, mask), x0.add(16)),
                ));
                let dot0_hi = vaddvq_f32(vaddq_f32(
                    dot_u8x16_f32x16(vshrq_n_u8::<4>(q0_a), x1),
                    dot_u8x16_f32x16(vshrq_n_u8::<4>(q0_b), x1.add(16)),
                ));
                t0 += (d0 * s0a as f32 * dot0_lo - dm0 * m0a as f32 * sx0)
                    + (d0 * s0b as f32 * dot0_hi - dm0 * m0b as f32 * sx1);

                let q1_a = vld1q_u8(qs1.add(chunk * 32));
                let q1_b = vld1q_u8(qs1.add(chunk * 32 + 16));
                let dot1_lo = vaddvq_f32(vaddq_f32(
                    dot_u8x16_f32x16(vandq_u8(q1_a, mask), x0),
                    dot_u8x16_f32x16(vandq_u8(q1_b, mask), x0.add(16)),
                ));
                let dot1_hi = vaddvq_f32(vaddq_f32(
                    dot_u8x16_f32x16(vshrq_n_u8::<4>(q1_a), x1),
                    dot_u8x16_f32x16(vshrq_n_u8::<4>(q1_b), x1.add(16)),
                ));
                t1 += (d1 * s1a as f32 * dot1_lo - dm1 * m1a as f32 * sx0)
                    + (d1 * s1b as f32 * dot1_hi - dm1 * m1b as f32 * sx1);
            }
        }
        (t0, t1)
    }

    pub unsafe fn dot1_q4k(r0: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 256;
        let mask = vdupq_n_u8(0x0F);
        let mut t0 = 0.0f32;
        for b in 0..nb {
            let blk0 = &r0[b * 144..(b + 1) * 144];
            let xc = x.as_ptr().add(b * 256);
            let d0 = f16_to_f32(read_u16(blk0, 0));
            let dm0 = f16_to_f32(read_u16(blk0, 2));
            let sc0 = &blk0[4..16];
            let qs0 = blk0.as_ptr().add(16);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (s0a, m0a) = get_scale_min_k4(is, sc0);
                let (s0b, m0b) = get_scale_min_k4(is + 1, sc0);
                let x0 = xc.add(chunk * 64);
                let x1 = x0.add(32);
                let sx0 = sum_f32x32(x0);
                let sx1 = sum_f32x32(x1);
                let q0_a = vld1q_u8(qs0.add(chunk * 32));
                let q0_b = vld1q_u8(qs0.add(chunk * 32 + 16));
                let dot0_lo = vaddvq_f32(vaddq_f32(
                    dot_u8x16_f32x16(vandq_u8(q0_a, mask), x0),
                    dot_u8x16_f32x16(vandq_u8(q0_b, mask), x0.add(16)),
                ));
                let dot0_hi = vaddvq_f32(vaddq_f32(
                    dot_u8x16_f32x16(vshrq_n_u8::<4>(q0_a), x1),
                    dot_u8x16_f32x16(vshrq_n_u8::<4>(q0_b), x1.add(16)),
                ));
                t0 += (d0 * s0a as f32 * dot0_lo - dm0 * m0a as f32 * sx0)
                    + (d0 * s0b as f32 * dot0_hi - dm0 * m0b as f32 * sx1);
            }
        }
        t0
    }

    pub unsafe fn dot1_q5k(r0: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 256;
        let mask = vdupq_n_u8(0x0F);
        let bit16 = vdupq_n_u8(16);
        let mut t0 = 0.0f32;
        for b in 0..nb {
            let blk = &r0[b * 176..(b + 1) * 176];
            let xc = x.as_ptr().add(b * 256);
            let d = f16_to_f32(read_u16(blk, 0));
            let dm = f16_to_f32(read_u16(blk, 2));
            let sc = &blk[4..16];
            let qh_a = vld1q_u8(blk.as_ptr().add(16));
            let qh_b = vld1q_u8(blk.as_ptr().add(32));
            let qs = blk.as_ptr().add(48);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (sa, ma) = get_scale_min_k4(is, sc);
                let (sb, mb) = get_scale_min_k4(is + 1, sc);
                let u1 = vdupq_n_u8(1u8 << (chunk * 2));
                let u2 = vdupq_n_u8(1u8 << (chunk * 2 + 1));
                let x0 = xc.add(chunk * 64);
                let x1 = x0.add(32);
                let sx0 = sum_f32x32(x0);
                let sx1 = sum_f32x32(x1);

                let qa = vld1q_u8(qs.add(chunk * 32));
                let qb = vld1q_u8(qs.add(chunk * 32 + 16));
                let h1a = vandq_u8(vtstq_u8(qh_a, u1), bit16);
                let h1b = vandq_u8(vtstq_u8(qh_b, u1), bit16);
                let h2a = vandq_u8(vtstq_u8(qh_a, u2), bit16);
                let h2b = vandq_u8(vtstq_u8(qh_b, u2), bit16);

                let lo_a = vorrq_u8(vandq_u8(qa, mask), h1a);
                let lo_b = vorrq_u8(vandq_u8(qb, mask), h1b);
                let hi_a = vorrq_u8(vshrq_n_u8::<4>(qa), h2a);
                let hi_b = vorrq_u8(vshrq_n_u8::<4>(qb), h2b);

                let dot_lo = vaddvq_f32(vaddq_f32(dot_u8x16_f32x16(lo_a, x0), dot_u8x16_f32x16(lo_b, x0.add(16))));
                let dot_hi = vaddvq_f32(vaddq_f32(dot_u8x16_f32x16(hi_a, x1), dot_u8x16_f32x16(hi_b, x1.add(16))));
                t0 += (d * sa as f32 * dot_lo - dm * ma as f32 * sx0)
                    + (d * sb as f32 * dot_hi - dm * mb as f32 * sx1);
            }
        }
        t0
    }

    pub unsafe fn dot1_q6k(r0: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 256;
        let mask4 = vdupq_n_u8(0x0F);
        let mask2 = vdupq_n_u8(0x03);
        let off32 = vdupq_n_s8(32);
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &r0[b * 210..(b + 1) * 210];
            let xc = x.as_ptr().add(b * 256);
            let ql_all = blk.as_ptr();
            let qh_all = blk.as_ptr().add(128);
            let sc_all = &blk[192..208];
            let d = f16_to_f32(read_u16(blk, 208));
            let mut sum = 0.0f32;
            for half in 0..2 {
                let ql = ql_all.add(half * 64);
                let qh = qh_all.add(half * 32);
                let sc = &sc_all[half * 8..(half + 1) * 8];
                let xb = xc.add(half * 128);
                for is in 0..2 {
                    let ql0 = vld1q_u8(ql.add(is * 16));
                    let ql1 = vld1q_u8(ql.add(32 + is * 16));
                    let qhv = vld1q_u8(qh.add(is * 16));

                    let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, mask4), vshlq_n_u8::<4>(vandq_u8(qhv, mask2)))), off32);
                    let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, mask4), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qhv), mask2)))), off32);
                    let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qhv), mask2)))), off32);
                    let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qhv)))), off32);

                    let s1 = vaddvq_f32(dot_s8x16_f32x16(q1, xb.add(is * 16)));
                    let s2 = vaddvq_f32(dot_s8x16_f32x16(q2, xb.add(32 + is * 16)));
                    let s3 = vaddvq_f32(dot_s8x16_f32x16(q3, xb.add(64 + is * 16)));
                    let s4 = vaddvq_f32(dot_s8x16_f32x16(q4, xb.add(96 + is * 16)));

                    sum += (sc[is] as i8) as f32 * s1
                        + (sc[is + 2] as i8) as f32 * s2
                        + (sc[is + 4] as i8) as f32 * s3
                        + (sc[is + 6] as i8) as f32 * s4;
                }
            }
            total += d * sum;
        }
        total
    }

    pub unsafe fn dot1_tq2_0(r0: &[u8], x: &[f32]) -> f32 {
        let nb = x.len() / 256;
        let mask2 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut total = 0.0f32;
        for b in 0..nb {
            let blk = &r0[b * 66..(b + 1) * 66];
            let xc = x.as_ptr().add(b * 256);
            let d = f16_to_f32(read_u16(blk, 64));
            let mut acc = vdupq_n_f32(0.0);
            for chunk in 0..2 {
                let q0 = vld1q_u8(blk.as_ptr().add(chunk * 32));
                let q1 = vld1q_u8(blk.as_ptr().add(chunk * 32 + 16));
                let xb = xc.add(chunk * 128);

                let t0a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, mask2)), one);
                let t0b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, mask2)), one);
                let t1a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q0), mask2)), one);
                let t1b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q1), mask2)), one);
                let t2a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q0), mask2)), one);
                let t2b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q1), mask2)), one);
                let t3a = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q0)), one);
                let t3b = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q1)), one);

                acc = vaddq_f32(acc, dot_s8x16_f32x16(t0a, xb));
                acc = vaddq_f32(acc, dot_s8x16_f32x16(t0b, xb.add(16)));
                acc = vaddq_f32(acc, dot_s8x16_f32x16(t1a, xb.add(32)));
                acc = vaddq_f32(acc, dot_s8x16_f32x16(t1b, xb.add(48)));
                acc = vaddq_f32(acc, dot_s8x16_f32x16(t2a, xb.add(64)));
                acc = vaddq_f32(acc, dot_s8x16_f32x16(t2b, xb.add(80)));
                acc = vaddq_f32(acc, dot_s8x16_f32x16(t3a, xb.add(96)));
                acc = vaddq_f32(acc, dot_s8x16_f32x16(t3b, xb.add(112)));
            }
            total += d * vaddvq_f32(acc);
        }
        total
    }
}

// ---- x86_64 AVX2 + FMA (+ F16C) SIMD Quantized Dot Kernels -------------------------------

#[cfg(target_arch = "x86_64")]
mod avx2_q {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, sh);
        let sh2 = _mm_movehl_ps(s, s);
        _mm_cvtss_f32(_mm_add_ss(s, sh2))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dot2_bf16(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let n = x.len();
        let p0 = r0.as_ptr() as *const __m128i;
        let p1 = r1.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            let h0 = _mm_loadu_si128(p0.add(i / 8));
            let h1 = _mm_loadu_si128(p1.add(i / 8));
            let f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16));
            let f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16));
            s0 = _mm256_fmadd_ps(f0, xv, s0);
            s1 = _mm256_fmadd_ps(f1, xv, s1);
            i += 8;
        }
        let mut t0 = hsum256(s0);
        let mut t1 = hsum256(s1);
        while i < n {
            let xv = *xp.add(i);
            t0 += bf16_to_f32(read_u16(r0, i * 2)) * xv;
            t1 += bf16_to_f32(read_u16(r1, i * 2)) * xv;
            i += 1;
        }
        (t0, t1)
    }

    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    pub unsafe fn dot2_f16c(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let n = x.len();
        let p0 = r0.as_ptr() as *const __m128i;
        let p1 = r1.as_ptr() as *const __m128i;
        let xp = x.as_ptr();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let xv = _mm256_loadu_ps(xp.add(i));
            let f0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i / 8)));
            let f1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i / 8)));
            s0 = _mm256_fmadd_ps(f0, xv, s0);
            s1 = _mm256_fmadd_ps(f1, xv, s1);
            i += 8;
        }
        let mut t0 = hsum256(s0);
        let mut t1 = hsum256(s1);
        while i < n {
            let xv = *xp.add(i);
            t0 += f16_to_f32(read_u16(r0, i * 2)) * xv;
            t1 += f16_to_f32(read_u16(r1, i * 2)) * xv;
            i += 1;
        }
        (t0, t1)
    }

    #[inline(always)]
    unsafe fn dot_i8x16_f32x16(q: __m128i, xp: *const f32) -> __m256 {
        let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
        let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
        let a = _mm256_mul_ps(lo, _mm256_loadu_ps(xp));
        _mm256_fmadd_ps(hi, _mm256_loadu_ps(xp.add(8)), a)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dot2_q8_0(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let nb = x.len() / 32;
        let mut p0 = r0.as_ptr();
        let mut p1 = r1.as_ptr();
        let mut xp = x.as_ptr();
        let mut t0 = _mm256_setzero_ps();
        let mut t1 = _mm256_setzero_ps();
        for _ in 0..nb {
            let d0 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])));
            let d1 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)])));
            let s0 = _mm256_add_ps(
                dot_i8x16_f32x16(_mm_loadu_si128(p0.add(2) as *const __m128i), xp),
                dot_i8x16_f32x16(_mm_loadu_si128(p0.add(18) as *const __m128i), xp.add(16)),
            );
            let s1 = _mm256_add_ps(
                dot_i8x16_f32x16(_mm_loadu_si128(p1.add(2) as *const __m128i), xp),
                dot_i8x16_f32x16(_mm_loadu_si128(p1.add(18) as *const __m128i), xp.add(16)),
            );
            t0 = _mm256_fmadd_ps(s0, d0, t0);
            t1 = _mm256_fmadd_ps(s1, d1, t1);
            p0 = p0.add(34);
            p1 = p1.add(34);
            xp = xp.add(32);
        }
        (hsum256(t0), hsum256(t1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dot2_q4_0(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let nb = x.len() / 32;
        let mut p0 = r0.as_ptr();
        let mut p1 = r1.as_ptr();
        let mut xp = x.as_ptr();
        let mask = _mm_set1_epi8(0x0F);
        let off8 = _mm_set1_epi8(8);
        let mut t0 = _mm256_setzero_ps();
        let mut t1 = _mm256_setzero_ps();
        for _ in 0..nb {
            let d0 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)])));
            let d1 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)])));
            let b0 = _mm_loadu_si128(p0.add(2) as *const __m128i);
            let b1 = _mm_loadu_si128(p1.add(2) as *const __m128i);
            let lo0 = _mm_sub_epi8(_mm_and_si128(b0, mask), off8);
            let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b0, 4), mask), off8);
            let lo1 = _mm_sub_epi8(_mm_and_si128(b1, mask), off8);
            let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(b1, 4), mask), off8);
            let s0 = _mm256_add_ps(dot_i8x16_f32x16(lo0, xp), dot_i8x16_f32x16(hi0, xp.add(16)));
            let s1 = _mm256_add_ps(dot_i8x16_f32x16(lo1, xp), dot_i8x16_f32x16(hi1, xp.add(16)));
            t0 = _mm256_fmadd_ps(s0, d0, t0);
            t1 = _mm256_fmadd_ps(s1, d1, t1);
            p0 = p0.add(18);
            p1 = p1.add(18);
            xp = xp.add(32);
        }
        (hsum256(t0), hsum256(t1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dot2_lut4(r0: &[u8], r1: &[u8], x: &[f32], lut_arr: &[i8; 16], is_mxfp4: bool) -> (f32, f32) {
        let nb = x.len() / 32;
        let stride = if is_mxfp4 { 17 } else { 18 };
        let q_off = if is_mxfp4 { 1 } else { 2 };
        let mut p0 = r0.as_ptr();
        let mut p1 = r1.as_ptr();
        let mut xp = x.as_ptr();
        let mask = _mm_set1_epi8(0x0F);
        let lut = _mm_loadu_si128(lut_arr.as_ptr() as *const __m128i);
        let mut t0 = _mm256_setzero_ps();
        let mut t1 = _mm256_setzero_ps();
        for _ in 0..nb {
            let (d0, d1) = if is_mxfp4 {
                (_mm256_set1_ps(e8m0_to_f32_half(*p0)), _mm256_set1_ps(e8m0_to_f32_half(*p1)))
            } else {
                (
                    _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p0, *p0.add(1)]))),
                    _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*p1, *p1.add(1)]))),
                )
            };
            let b0 = _mm_loadu_si128(p0.add(q_off) as *const __m128i);
            let b1 = _mm_loadu_si128(p1.add(q_off) as *const __m128i);
            let lo0 = _mm_shuffle_epi8(lut, _mm_and_si128(b0, mask));
            let hi0 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b0, 4), mask));
            let lo1 = _mm_shuffle_epi8(lut, _mm_and_si128(b1, mask));
            let hi1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b1, 4), mask));
            let s0 = _mm256_add_ps(dot_i8x16_f32x16(lo0, xp), dot_i8x16_f32x16(hi0, xp.add(16)));
            let s1 = _mm256_add_ps(dot_i8x16_f32x16(lo1, xp), dot_i8x16_f32x16(hi1, xp.add(16)));
            t0 = _mm256_fmadd_ps(s0, d0, t0);
            t1 = _mm256_fmadd_ps(s1, d1, t1);
            p0 = p0.add(stride);
            p1 = p1.add(stride);
            xp = xp.add(32);
        }
        (hsum256(t0), hsum256(t1))
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub unsafe fn dot2_q4k(r0: &[u8], r1: &[u8], x: &[f32]) -> (f32, f32) {
        let nb = x.len() / 256;
        let mask = _mm_set1_epi8(0x0F);
        let mut t0 = 0.0f32;
        let mut t1 = 0.0f32;
        for b in 0..nb {
            let blk0 = &r0[b * 144..(b + 1) * 144];
            let blk1 = &r1[b * 144..(b + 1) * 144];
            let xc = x.as_ptr().add(b * 256);
            let d0 = f16_to_f32(read_u16(blk0, 0));
            let dm0 = f16_to_f32(read_u16(blk0, 2));
            let d1 = f16_to_f32(read_u16(blk1, 0));
            let dm1 = f16_to_f32(read_u16(blk1, 2));
            let sc0 = &blk0[4..16];
            let sc1 = &blk1[4..16];
            let qs0 = blk0.as_ptr().add(16);
            let qs1 = blk1.as_ptr().add(16);
            for chunk in 0..4 {
                let is = chunk * 2;
                let (s0a, m0a) = get_scale_min_k4(is, sc0);
                let (s0b, m0b) = get_scale_min_k4(is + 1, sc0);
                let (s1a, m1a) = get_scale_min_k4(is, sc1);
                let (s1b, m1b) = get_scale_min_k4(is + 1, sc1);
                let x0 = xc.add(chunk * 64);
                let x1 = x0.add(32);
                let sx0 = hsum256(_mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(x0), _mm256_loadu_ps(x0.add(8))),
                    _mm256_add_ps(_mm256_loadu_ps(x0.add(16)), _mm256_loadu_ps(x0.add(24))),
                ));
                let sx1 = hsum256(_mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(x1), _mm256_loadu_ps(x1.add(8))),
                    _mm256_add_ps(_mm256_loadu_ps(x1.add(16)), _mm256_loadu_ps(x1.add(24))),
                ));

                let q0a = _mm_loadu_si128(qs0.add(chunk * 32) as *const __m128i);
                let q0b = _mm_loadu_si128(qs0.add(chunk * 32 + 16) as *const __m128i);
                let d0_lo = hsum256(_mm256_add_ps(
                    dot_i8x16_f32x16(_mm_and_si128(q0a, mask), x0),
                    dot_i8x16_f32x16(_mm_and_si128(q0b, mask), x0.add(16)),
                ));
                let d0_hi = hsum256(_mm256_add_ps(
                    dot_i8x16_f32x16(_mm_and_si128(_mm_srli_epi16(q0a, 4), mask), x1),
                    dot_i8x16_f32x16(_mm_and_si128(_mm_srli_epi16(q0b, 4), mask), x1.add(16)),
                ));
                t0 += (d0 * s0a as f32 * d0_lo - dm0 * m0a as f32 * sx0)
                    + (d0 * s0b as f32 * d0_hi - dm0 * m0b as f32 * sx1);

                let q1a = _mm_loadu_si128(qs1.add(chunk * 32) as *const __m128i);
                let q1b = _mm_loadu_si128(qs1.add(chunk * 32 + 16) as *const __m128i);
                let d1_lo = hsum256(_mm256_add_ps(
                    dot_i8x16_f32x16(_mm_and_si128(q1a, mask), x0),
                    dot_i8x16_f32x16(_mm_and_si128(q1b, mask), x0.add(16)),
                ));
                let d1_hi = hsum256(_mm256_add_ps(
                    dot_i8x16_f32x16(_mm_and_si128(_mm_srli_epi16(q1a, 4), mask), x1),
                    dot_i8x16_f32x16(_mm_and_si128(_mm_srli_epi16(q1b, 4), mask), x1.add(16)),
                ));
                t1 += (d1 * s1a as f32 * d1_lo - dm1 * m1a as f32 * sx0)
                    + (d1 * s1b as f32 * d1_hi - dm1 * m1b as f32 * sx1);
            }
        }
        (t0, t1)
    }
}

// ---- Fused row dot products (zero full-matrix FP32 expansion) ----------------------------

#[inline]
fn dot_row_quant(dtype: WeightDtype, raw: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match dtype {
            WeightDtype::F16 => return neon_q::dot1_f16(raw, x),
            WeightDtype::BF16 => return neon_q::dot1_bf16(raw, x),
            WeightDtype::Q8_0 => return neon_q::dot1_q8_0(raw, x),
            WeightDtype::Q4_0 => return neon_q::dot1_q4_0(raw, x),
            WeightDtype::Iq4Nl => return neon_q::dot1_lut4(raw, x, &KVALUES_IQ4NL, false),
            WeightDtype::Mxfp4 => return neon_q::dot1_lut4(raw, x, &KVALUES_MXFP4, true),
            WeightDtype::Q4K => return neon_q::dot1_q4k(raw, x),
            WeightDtype::Q5K => return neon_q::dot1_q5k(raw, x),
            WeightDtype::Q6K => return neon_q::dot1_q6k(raw, x),
            WeightDtype::TQ2_0 => return neon_q::dot1_tq2_0(raw, x),
            _ => {}
        }
    }

    match dtype {
        WeightDtype::F32 => {
            let mut s = 0f32;
            for (chunk, &xv) in raw.chunks_exact(4).zip(x) {
                s += f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * xv;
            }
            s
        }
        WeightDtype::F16 => {
            let mut acc = [0f32; 4];
            let mut i = 0usize;
            while i + 4 <= x.len() {
                acc[0] += f16_to_f32(read_u16(raw, i * 2)) * x[i];
                acc[1] += f16_to_f32(read_u16(raw, (i + 1) * 2)) * x[i + 1];
                acc[2] += f16_to_f32(read_u16(raw, (i + 2) * 2)) * x[i + 2];
                acc[3] += f16_to_f32(read_u16(raw, (i + 3) * 2)) * x[i + 3];
                i += 4;
            }
            let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            while i < x.len() {
                s += f16_to_f32(read_u16(raw, i * 2)) * x[i];
                i += 1;
            }
            s
        }
        WeightDtype::BF16 => {
            let mut acc = [0f32; 4];
            let mut i = 0usize;
            while i + 4 <= x.len() {
                acc[0] += bf16_to_f32(read_u16(raw, i * 2)) * x[i];
                acc[1] += bf16_to_f32(read_u16(raw, (i + 1) * 2)) * x[i + 1];
                acc[2] += bf16_to_f32(read_u16(raw, (i + 2) * 2)) * x[i + 2];
                acc[3] += bf16_to_f32(read_u16(raw, (i + 3) * 2)) * x[i + 3];
                i += 4;
            }
            let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            while i < x.len() {
                s += bf16_to_f32(read_u16(raw, i * 2)) * x[i];
                i += 1;
            }
            s
        }
        WeightDtype::Fp8E4M3 => {
            let mut acc = [0f32; 4];
            let mut i = 0usize;
            while i + 4 <= x.len() {
                acc[0] += FP8_E4M3_LUT[raw[i] as usize] * x[i];
                acc[1] += FP8_E4M3_LUT[raw[i + 1] as usize] * x[i + 1];
                acc[2] += FP8_E4M3_LUT[raw[i + 2] as usize] * x[i + 2];
                acc[3] += FP8_E4M3_LUT[raw[i + 3] as usize] * x[i + 3];
                i += 4;
            }
            let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            while i < x.len() {
                s += FP8_E4M3_LUT[raw[i] as usize] * x[i];
                i += 1;
            }
            s
        }
        WeightDtype::Q8_0 => {
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16(blk, 0));
                let mut sum = 0f32;
                for (&q, &xv) in blk[2..34].iter().zip(xc) {
                    sum += (q as i8) as f32 * xv;
                }
                total += d * sum;
            }
            total
        }
        WeightDtype::Q4_0 => {
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16(blk, 0));
                let mut sum = 0f32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let q0 = (byte & 0x0F) as i32 - 8;
                    let q1 = (byte >> 4) as i32 - 8;
                    sum += q0 as f32 * xc[j] + q1 as f32 * xc[j + 16];
                }
                total += d * sum;
            }
            total
        }
        WeightDtype::Iq4Nl => {
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(18).zip(x.chunks_exact(32)) {
                let d = f16_to_f32(read_u16(blk, 0));
                let mut sum = 0f32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let q0 = KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
                    let q1 = KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
                    sum += q0 * xc[j] + q1 * xc[j + 16];
                }
                total += d * sum;
            }
            total
        }
        WeightDtype::Mxfp4 => {
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(17).zip(x.chunks_exact(32)) {
                let d = e8m0_to_f32_half(blk[0]);
                let mut sum = 0f32;
                for j in 0..16 {
                    let byte = blk[1 + j];
                    let q0 = KVALUES_MXFP4[(byte & 0x0F) as usize] as f32;
                    let q1 = KVALUES_MXFP4[(byte >> 4) as usize] as f32;
                    sum += q0 * xc[j] + q1 * xc[j + 16];
                }
                total += d * sum;
            }
            total
        }
        WeightDtype::Q4K => {
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(144).zip(x.chunks_exact(256)) {
                let d = f16_to_f32(read_u16(blk, 0));
                let dmin = f16_to_f32(read_u16(blk, 2));
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let x0 = &xc[chunk * 64..chunk * 64 + 32];
                    let x1 = &xc[chunk * 64 + 32..chunk * 64 + 64];
                    let (mut sq1, mut sx1, mut sq2, mut sx2) = (0f32, 0f32, 0f32, 0f32);
                    for l in 0..32 {
                        sq1 += (q[l] & 0x0F) as f32 * x0[l];
                        sx1 += x0[l];
                        sq2 += (q[l] >> 4) as f32 * x1[l];
                        sx2 += x1[l];
                    }
                    total += (d1 * sq1 - min1 * sx1) + (d2 * sq2 - min2 * sx2);
                }
            }
            total
        }
        WeightDtype::Q5K => {
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(176).zip(x.chunks_exact(256)) {
                let d = f16_to_f32(read_u16(blk, 0));
                let dmin = f16_to_f32(read_u16(blk, 2));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                for chunk in 0..4 {
                    let is = chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let u1 = 1u8 << (chunk * 2);
                    let u2 = 1u8 << (chunk * 2 + 1);
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let x0 = &xc[chunk * 64..chunk * 64 + 32];
                    let x1 = &xc[chunk * 64 + 32..chunk * 64 + 64];
                    let (mut sq1, mut sx1, mut sq2, mut sx2) = (0f32, 0f32, 0f32, 0f32);
                    for l in 0..32 {
                        let h1 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                        let h2 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                        sq1 += ((q[l] & 0x0F) + h1) as f32 * x0[l];
                        sx1 += x0[l];
                        sq2 += ((q[l] >> 4) + h2) as f32 * x1[l];
                        sx2 += x1[l];
                    }
                    total += (d1 * sq1 - min1 * sx1) + (d2 * sq2 - min2 * sx2);
                }
            }
            total
        }
        WeightDtype::Q6K => {
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(210).zip(x.chunks_exact(256)) {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_to_f32(read_u16(blk, 208));
                let mut sum = 0f32;
                for half in 0..2 {
                    let ql = &ql_all[half * 64..(half + 1) * 64];
                    let qh = &qh_all[half * 32..(half + 1) * 32];
                    let sc = &sc_all[half * 8..(half + 1) * 8];
                    let xb = &xc[half * 128..(half + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        sum += (sc[is] as i8) as f32 * q1 as f32 * xb[l]
                            + (sc[is + 2] as i8) as f32 * q2 as f32 * xb[l + 32]
                            + (sc[is + 4] as i8) as f32 * q3 as f32 * xb[l + 64]
                            + (sc[is + 6] as i8) as f32 * q4 as f32 * xb[l + 96];
                    }
                }
                total += d * sum;
            }
            total
        }
        WeightDtype::TQ1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            const TERNARY_LUT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(54).zip(x.chunks_exact(256)) {
                let qs = &blk[0..48];
                let qh = &blk[48..52];
                let d = f16_to_f32(read_u16(blk, 52));
                let mut sum = 0f32;
                let mut pos = 0usize;
                for &p in &POW3 {
                    let (mut s0, mut s1) = (0f32, 0f32);
                    for j in (0..32).step_by(2) {
                        let xi0 = (((qs[j].wrapping_mul(p)) as u16) * 3) >> 8;
                        let xi1 = (((qs[j + 1].wrapping_mul(p)) as u16) * 3) >> 8;
                        s0 += TERNARY_LUT[(xi0 & 3) as usize] * xc[pos + j];
                        s1 += TERNARY_LUT[(xi1 & 3) as usize] * xc[pos + j + 1];
                    }
                    sum += s0 + s1;
                    pos += 32;
                }
                for &p in &POW3 {
                    let (mut s0, mut s1) = (0f32, 0f32);
                    for j in (0..16).step_by(2) {
                        let xi0 = (((qs[32 + j].wrapping_mul(p)) as u16) * 3) >> 8;
                        let xi1 = (((qs[32 + j + 1].wrapping_mul(p)) as u16) * 3) >> 8;
                        s0 += TERNARY_LUT[(xi0 & 3) as usize] * xc[pos + j];
                        s1 += TERNARY_LUT[(xi1 & 3) as usize] * xc[pos + j + 1];
                    }
                    sum += s0 + s1;
                    pos += 16;
                }
                for &p in &POW3[..4] {
                    for &qb in qh {
                        let xi = (((qb.wrapping_mul(p)) as u16) * 3) >> 8;
                        sum += TERNARY_LUT[(xi & 3) as usize] * xc[pos];
                        pos += 1;
                    }
                }
                total += d * sum;
            }
            total
        }
        WeightDtype::TQ2_0 => {
            const TERNARY_LUT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
            let mut total = 0f32;
            for (blk, xc) in raw.chunks_exact(66).zip(x.chunks_exact(256)) {
                let qs = &blk[0..64];
                let d = f16_to_f32(read_u16(blk, 64));
                let mut sum = 0f32;
                for chunk in 0..2 {
                    let q = &qs[chunk * 32..(chunk + 1) * 32];
                    let xb = &xc[chunk * 128..(chunk + 1) * 128];
                    let (mut s0, mut s1, mut s2, mut s3) = (0f32, 0f32, 0f32, 0f32);
                    for j in 0..32 {
                        let qb = q[j] as usize;
                        s0 += TERNARY_LUT[qb & 3] * xb[j];
                        s1 += TERNARY_LUT[(qb >> 2) & 3] * xb[32 + j];
                        s2 += TERNARY_LUT[(qb >> 4) & 3] * xb[64 + j];
                        s3 += TERNARY_LUT[(qb >> 6) & 3] * xb[96 + j];
                    }
                    sum += (s0 + s1) + (s2 + s3);
                }
                total += d * sum;
            }
            total
        }
    }
}

/// Evaluates a contiguous range of rows using 2-row SIMD activation reuse wherever supported.
#[inline]
fn eval_quant_rows(dtype: WeightDtype, bytes: &[u8], rb: usize, r0: usize, xin: &[f32], y_out: &mut [f32]) {
    let n_rows = y_out.len();
    let mut local = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        while local + 2 <= n_rows {
            let r = r0 + local;
            let row0 = &bytes[r * rb..(r + 1) * rb];
            let row1 = &bytes[(r + 1) * rb..(r + 2) * rb];
            let (v0, v1) = unsafe {
                match dtype {
                    WeightDtype::F16 => neon_q::dot2_f16(row0, row1, xin),
                    WeightDtype::BF16 => neon_q::dot2_bf16(row0, row1, xin),
                    WeightDtype::Fp8E4M3 => neon_q::dot2_fp8(row0, row1, xin),
                    WeightDtype::Q8_0 => neon_q::dot2_q8_0(row0, row1, xin),
                    WeightDtype::Q4_0 => neon_q::dot2_q4_0(row0, row1, xin),
                    WeightDtype::Iq4Nl => neon_q::dot2_lut4(row0, row1, xin, &KVALUES_IQ4NL, false),
                    WeightDtype::Mxfp4 => neon_q::dot2_lut4(row0, row1, xin, &KVALUES_MXFP4, true),
                    WeightDtype::Q4K => neon_q::dot2_q4k(row0, row1, xin),
                    _ => (dot_row_quant(dtype, row0, xin), dot_row_quant(dtype, row1, xin)),
                }
            };
            y_out[local] = v0;
            y_out[local + 1] = v1;
            local += 2;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let has_avx2_fma = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        if has_avx2_fma {
            let has_f16c = std::is_x86_feature_detected!("f16c");
            while local + 2 <= n_rows {
                let r = r0 + local;
                let row0 = &bytes[r * rb..(r + 1) * rb];
                let row1 = &bytes[(r + 1) * rb..(r + 2) * rb];
                let (v0, v1) = unsafe {
                    match dtype {
                        WeightDtype::F16 if has_f16c => avx2_q::dot2_f16c(row0, row1, xin),
                        WeightDtype::BF16 => avx2_q::dot2_bf16(row0, row1, xin),
                        WeightDtype::Q8_0 => avx2_q::dot2_q8_0(row0, row1, xin),
                        WeightDtype::Q4_0 => avx2_q::dot2_q4_0(row0, row1, xin),
                        WeightDtype::Iq4Nl => avx2_q::dot2_lut4(row0, row1, xin, &KVALUES_IQ4NL, false),
                        WeightDtype::Mxfp4 => avx2_q::dot2_lut4(row0, row1, xin, &KVALUES_MXFP4, true),
                        WeightDtype::Q4K => avx2_q::dot2_q4k(row0, row1, xin),
                        _ => (dot_row_quant(dtype, row0, xin), dot_row_quant(dtype, row1, xin)),
                    }
                };
                y_out[local] = v0;
                y_out[local + 1] = v1;
                local += 2;
            }
        }
    }

    while local < n_rows {
        let r = r0 + local;
        y_out[local] = dot_row_quant(dtype, &bytes[r * rb..(r + 1) * rb], xin);
        local += 1;
    }
}

#[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
#[inline]
fn max_kernel_threads() -> usize {
    static MAX_THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_THREADS.get_or_init(|| {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8)
    })
}

/// Fused matrix-vector product `y = W x` for any [`WeightTensor`] dtype (handling optional
/// `scale_in` / `scale_out` boundary scales).
pub fn matvec_tensor(backend: &dyn ComputeBackend, w: &WeightTensor, x: &[f32], y: &mut [f32], policy: ExecutionPolicy, scale_buf: &mut Vec<f32>) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    let xin: &[f32] = if let Some(si) = &w.scale_in {
        assert!(si.len() >= w.cols, "scale_in length {} < cols {}", si.len(), w.cols);
        scale_buf.clear();
        scale_buf.extend(x[..w.cols].iter().zip(si.iter()).map(|(&a, &b)| a * b));
        &scale_buf[..w.cols]
    } else {
        &x[..w.cols]
    };

    if let Some(f32_w) = w.as_f32_slice() {
        backend.gemv(f32_w, w.rows, w.cols, xin, y, policy);
    } else {
        let rb = w.dtype.row_bytes(w.cols).expect("validated row_bytes");
        let bytes = w.storage.as_bytes();
        let dtype = w.dtype;
        let rows = w.rows;

        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
        let parallel = policy == ExecutionPolicy::Fast && rows >= 32 && rows.saturating_mul(w.cols) >= 65_536;
        #[cfg(not(all(not(target_arch = "wasm32"), feature = "threads")))]
        let parallel = false;

        if parallel {
            #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
            {
                let threads = max_kernel_threads().min(rows / 16).max(1);
                let chunk_rows = rows.div_ceil(threads);
                let n_chunks = rows.div_ceil(chunk_rows);
                let y_ptr = y.as_mut_ptr() as usize;
                crate::pool::WorkPool::global().parallel_for(n_chunks, threads, |c| {
                    let r0 = c * chunk_rows;
                    let r_end = (r0 + chunk_rows).min(rows);
                    let y_chunk = unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(r0), r_end - r0) };
                    eval_quant_rows(dtype, bytes, rb, r0, xin, y_chunk);
                });
            }
        } else {
            eval_quant_rows(dtype, bytes, rb, 0, xin, &mut y[..rows]);
        }
    }

    if let Some(so) = &w.scale_out {
        assert!(so.len() >= w.rows, "scale_out length {} < rows {}", so.len(), w.rows);
        for (o, &s) in y[..w.rows].iter_mut().zip(so.iter()) {
            *o *= s;
        }
    }
}

thread_local! {
    static TILE_W_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static TILE_Y_BUF: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Fused batched matrix-matrix product `Y = X W^T` (`X`: `[batch, cols]`, `Y`: `[batch, rows]`).
///
/// For quantized/low-precision weights with `batch >= 4`, uses cache-resident tile-dequantization
/// (`TILE_ROWS = 64`) into `backend.gemm_ephemeral` so weights are read once per tile and multiplied
/// at full BLAS/SIMD GEMM throughput without allocating a full FP32 copy of `W` or polluting GPU caches.
pub fn matmul_tensor(backend: &dyn ComputeBackend, w: &WeightTensor, x: &[f32], batch: usize, y: &mut [f32], policy: ExecutionPolicy, scale_buf: &mut Vec<f32>) {
    assert!(x.len() >= batch * w.cols && y.len() >= batch * w.rows);
    if batch == 0 || w.rows == 0 || w.cols == 0 {
        y[..batch * w.rows].fill(0.0);
        return;
    }
    if batch == 1 {
        matvec_tensor(backend, w, &x[..w.cols], &mut y[..w.rows], policy, scale_buf);
        return;
    }

    let xin: &[f32] = if let Some(si) = &w.scale_in {
        assert!(si.len() >= w.cols, "scale_in length {} < cols {}", si.len(), w.cols);
        scale_buf.clear();
        scale_buf.reserve(batch * w.cols);
        for b in 0..batch {
            let row = &x[b * w.cols..(b + 1) * w.cols];
            scale_buf.extend(row.iter().zip(si.iter()).map(|(&a, &b)| a * b));
        }
        &scale_buf[..batch * w.cols]
    } else {
        &x[..batch * w.cols]
    };

    if let Some(f32_w) = w.as_f32_slice() {
        backend.gemm(f32_w, w.rows, w.cols, xin, batch, y, policy);
    } else if policy == ExecutionPolicy::Fast && batch >= 4 {
        // Cache-resident tiled dequantize + backend.gemm_ephemeral (Accelerate / blocked SIMD)
        const TILE_ROWS: usize = 64;
        let rb = w.dtype.row_bytes(w.cols).expect("validated row_bytes");
        let bytes = w.storage.as_bytes();
        let dtype = w.dtype;
        let rows = w.rows;
        let cols = w.cols;

        TILE_W_BUF.with(|w_cell| {
            TILE_Y_BUF.with(|y_cell| {
                let mut w_tile = w_cell.borrow_mut();
                let mut y_tile = y_cell.borrow_mut();
                let max_tile_rows = rows.min(TILE_ROWS);
                let need_w = max_tile_rows * cols;
                if w_tile.len() < need_w {
                    w_tile.resize(need_w, 0.0);
                }
                let need_y = batch * max_tile_rows;
                if y_tile.len() < need_y {
                    y_tile.resize(need_y, 0.0);
                }

                let mut r0 = 0usize;
                while r0 < rows {
                    let tr = (rows - r0).min(TILE_ROWS);
                    let w_slice = &mut w_tile[..tr * cols];

                    #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
                    let par_deq = tr >= 16 && tr.saturating_mul(cols) >= 65_536;
                    #[cfg(not(all(not(target_arch = "wasm32"), feature = "threads")))]
                    let par_deq = false;

                    if par_deq {
                        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
                        {
                            let threads = max_kernel_threads().min(tr / 4).max(1);
                            let w_ptr = w_slice.as_mut_ptr() as usize;
                            crate::pool::WorkPool::global().parallel_for(tr, threads, |lr| {
                                let r = r0 + lr;
                                let dst = unsafe { std::slice::from_raw_parts_mut((w_ptr as *mut f32).add(lr * cols), cols) };
                                dequantize_raw_row(dtype, &bytes[r * rb..(r + 1) * rb], dst);
                            });
                        }
                    } else {
                        for lr in 0..tr {
                            let r = r0 + lr;
                            dequantize_raw_row(dtype, &bytes[r * rb..(r + 1) * rb], &mut w_slice[lr * cols..(lr + 1) * cols]);
                        }
                    }

                    let yt = &mut y_tile[..batch * tr];
                    backend.gemm_ephemeral(w_slice, tr, cols, xin, batch, yt, policy);
                    for b in 0..batch {
                        y[b * rows + r0..b * rows + r0 + tr].copy_from_slice(&yt[b * tr..(b + 1) * tr]);
                    }
                    r0 += tr;
                }
            });
        });
    } else {
        let rb = w.dtype.row_bytes(w.cols).expect("validated row_bytes");
        let bytes = w.storage.as_bytes();
        let dtype = w.dtype;
        let rows = w.rows;
        let cols = w.cols;

        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
        let parallel = policy == ExecutionPolicy::Fast && batch >= 2 && batch.saturating_mul(rows).saturating_mul(cols) >= 65_536;
        #[cfg(not(all(not(target_arch = "wasm32"), feature = "threads")))]
        let parallel = false;

        if parallel {
            #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
            {
                let threads = max_kernel_threads().min(batch).max(1);
                let y_ptr = y.as_mut_ptr() as usize;
                crate::pool::WorkPool::global().parallel_for(batch, threads, |b| {
                    let xb = &xin[b * cols..(b + 1) * cols];
                    let yb = unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut f32).add(b * rows), rows) };
                    eval_quant_rows(dtype, bytes, rb, 0, xb, yb);
                });
            }
        } else {
            for b in 0..batch {
                let xb = &xin[b * cols..(b + 1) * cols];
                let yb = &mut y[b * rows..(b + 1) * rows];
                eval_quant_rows(dtype, bytes, rb, 0, xb, yb);
            }
        }
    }

    if let Some(so) = &w.scale_out {
        assert!(so.len() >= w.rows, "scale_out length {} < rows {}", so.len(), w.rows);
        for b in 0..batch {
            let out = &mut y[b * w.rows..(b + 1) * w.rows];
            for (o, &s) in out.iter_mut().zip(so.iter()) {
                *o *= s;
            }
        }
    }
}

// ---- Reference encoders for tests & fixture quantization ---------------------------------

/// Encodes `src` (`len % 32 == 0`) into GGML `Q8_0` blocks (34 bytes per 32 floats).
pub fn encode_q8_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 34);
    for blk in src.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in blk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Encodes `src` (`len % 32 == 0`) into GGML `Q4_0` blocks (18 bytes per 32 floats).
pub fn encode_q4_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 18);
    for blk in src.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 7.0;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..16 {
            let q0 = ((blk[j] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            let q1 = ((blk[j + 16] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    out
}

/// Encodes `src` (`len % 32 == 0`) into GGML `IQ4_NL` blocks (18 bytes per 32 floats).
pub fn encode_iq4_nl(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 18);
    for blk in src.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let nearest = |val: f32| -> u8 {
            let target = val * inv;
            let mut best_i = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &kv) in KVALUES_IQ4NL.iter().enumerate() {
                let err = (target - kv as f32).abs();
                if err < best_err {
                    best_err = err;
                    best_i = idx as u8;
                }
            }
            best_i
        };
        for j in 0..16 {
            let q0 = nearest(blk[j]);
            let q1 = nearest(blk[j + 16]);
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    out
}

/// Encodes `src` (`len % 32 == 0`) into GGML `MXFP4` blocks (17 bytes per 32 floats).
pub fn encode_mxfp4(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 32, 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 17);
    for blk in src.chunks_exact(32) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        // Max representable magnitude is 6.0 * 2^(e - 127)
        let e: u8 = if amax <= 0.0 {
            0
        } else {
            let exp = (amax / 6.0).log2().ceil() as i32 + 127;
            exp.clamp(0, 254) as u8
        };
        let d = e8m0_to_f32_half(e);
        let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.push(e);
        let nearest = |val: f32| -> u8 {
            let target = val * inv;
            let mut best_i = 0u8;
            let mut best_err = f32::INFINITY;
            for (idx, &kv) in KVALUES_MXFP4.iter().enumerate() {
                let err = (target - kv as f32).abs();
                if err < best_err {
                    best_err = err;
                    best_i = idx as u8;
                }
            }
            best_i
        };
        for j in 0..16 {
            let q0 = nearest(blk[j]);
            let q1 = nearest(blk[j + 16]);
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    out
}

/// Encodes `src` (`len % 256 == 0`) into GGML `TQ2_0` ternary blocks (66 bytes per 256 floats).
pub fn encode_tq2_0(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 256, 0);
    let mut out = Vec::with_capacity((src.len() / 256) * 66);
    for blk in src.chunks_exact(256) {
        let absmean = (blk.iter().map(|v| v.abs()).sum::<f32>() / 256.0).max(1e-6);
        let mut qs = [0u8; 64];
        let mut pos = 0usize;
        for chunk in 0..2 {
            for shift in [0u8, 2, 4, 6] {
                for j in 0..32 {
                    let t = (blk[pos] / absmean).round().clamp(-1.0, 1.0) as i32;
                    qs[chunk * 32 + j] |= ((t + 1) as u8) << shift;
                    pos += 1;
                }
            }
        }
        out.extend_from_slice(&qs);
        out.extend_from_slice(&f32_to_f16(absmean).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CpuBackend;
    use crate::tensor::{f32_to_bf16, TensorStorage};
    use std::sync::Arc;

    fn det_vec(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(747796405).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn check_fused_matches_dequant(wt: &WeightTensor, name: &str) {
        let backend = CpuBackend::native();
        let x = det_vec(wt.cols, 77);
        let xb = det_vec(wt.cols * 5, 88);
        let deq = wt.to_f32_vec();

        let (mut y_fused, mut y_ref) = (vec![0f32; wt.rows], vec![0f32; wt.rows]);
        let mut sbuf = Vec::new();
        matvec_tensor(&backend, wt, &x, &mut y_fused, ExecutionPolicy::Fast, &mut sbuf);
        backend.gemv(&deq, wt.rows, wt.cols, &x, &mut y_ref, ExecutionPolicy::ParityStrict);
        for (r, (a, b)) in y_fused.iter().zip(&y_ref).enumerate() {
            let tol = 1e-4 + 1e-5 * b.abs();
            assert!((a - b).abs() < tol, "{name} matvec row {r}: {a} vs {b} (tol {tol})");
        }

        // Test both batch=2 (direct quantized) and batch=5 (tile-batched GEMM path)
        for batch in [2usize, 5usize] {
            let (mut m_fused, mut m_ref) = (vec![0f32; wt.rows * batch], vec![0f32; wt.rows * batch]);
            matmul_tensor(&backend, wt, &xb[..wt.cols * batch], batch, &mut m_fused, ExecutionPolicy::Fast, &mut sbuf);
            backend.gemm(&deq, wt.rows, wt.cols, &xb[..wt.cols * batch], batch, &mut m_ref, ExecutionPolicy::Fast);
            for (i, (a, b)) in m_fused.iter().zip(&m_ref).enumerate() {
                let tol = 1e-4 + 1e-5 * b.abs();
                assert!((a - b).abs() < tol, "{name} matmul(B={batch})[{i}]: {a} vs {b} (tol {tol})");
            }
        }
    }

    #[test]
    fn fused_kernels_match_dequant_for_every_dtype() {
        let (rows, cols) = (9, 256); // odd rows to exercise both 2-row SIMD pairs + 1-row tail!
        let fp = det_vec(rows * cols, 42);

        // F16
        let f16_bytes: Vec<u8> = fp.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let wt_f16 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(f16_bytes)), rows, cols, WeightDtype::F16).unwrap();
        check_fused_matches_dequant(&wt_f16, "F16");

        // BF16
        let bf16_bytes: Vec<u8> = fp.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        let wt_bf16 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(bf16_bytes)), rows, cols, WeightDtype::BF16).unwrap();
        check_fused_matches_dequant(&wt_bf16, "BF16");

        // Q8_0
        let q8 = encode_q8_0(&fp);
        let wt_q8 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q8)), rows, cols, WeightDtype::Q8_0).unwrap();
        check_fused_matches_dequant(&wt_q8, "Q8_0");

        // Q4_0
        let q4 = encode_q4_0(&fp);
        let wt_q4 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q4)), rows, cols, WeightDtype::Q4_0).unwrap();
        check_fused_matches_dequant(&wt_q4, "Q4_0");

        // IQ4_NL
        let iq4 = encode_iq4_nl(&fp);
        let wt_iq4 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(iq4)), rows, cols, WeightDtype::Iq4Nl).unwrap();
        check_fused_matches_dequant(&wt_iq4, "IQ4_NL");

        // MXFP4
        let mxfp4 = encode_mxfp4(&fp);
        let wt_mx = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(mxfp4)), rows, cols, WeightDtype::Mxfp4).unwrap();
        check_fused_matches_dequant(&wt_mx, "MXFP4");

        // TQ2_0
        let tq2 = encode_tq2_0(&fp);
        let wt_tq2 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(tq2)), rows, cols, WeightDtype::TQ2_0).unwrap();
        check_fused_matches_dequant(&wt_tq2, "TQ2_0");

        // Synthetic valid Q4_K, Q5_K, Q6_K, TQ1_0, and FP8 blocks
        let mut q4k: Vec<u8> = (0..rows * 144).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        for r in 0..rows {
            q4k[r * 144..r * 144 + 2].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
            q4k[r * 144 + 2..r * 144 + 4].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
        }
        let wt_q4k = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q4k)), rows, cols, WeightDtype::Q4K).unwrap();
        check_fused_matches_dequant(&wt_q4k, "Q4K");

        let mut q5k: Vec<u8> = (0..rows * 176).map(|i| ((i * 41 + 13) % 251) as u8).collect();
        for r in 0..rows {
            q5k[r * 176..r * 176 + 2].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
            q5k[r * 176 + 2..r * 176 + 4].copy_from_slice(&f32_to_f16(0.015).to_le_bytes());
        }
        let wt_q5k = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q5k)), rows, cols, WeightDtype::Q5K).unwrap();
        check_fused_matches_dequant(&wt_q5k, "Q5K");

        let mut q6k: Vec<u8> = (0..rows * 210).map(|i| ((i * 53 + 7) % 251) as u8).collect();
        for r in 0..rows {
            q6k[r * 210 + 208..r * 210 + 210].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
        }
        let wt_q6k = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q6k)), rows, cols, WeightDtype::Q6K).unwrap();
        check_fused_matches_dequant(&wt_q6k, "Q6K");

        let mut tq1: Vec<u8> = (0..rows * 54).map(|i| ((i * 29 + 5) % 243) as u8).collect();
        for r in 0..rows {
            tq1[r * 54 + 52..r * 54 + 54].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        }
        let wt_tq1 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(tq1)), rows, cols, WeightDtype::TQ1_0).unwrap();
        check_fused_matches_dequant(&wt_tq1, "TQ1_0");

        let fp8: Vec<u8> = (0..rows * cols).map(|i| ((i * 19 + 3) % 120) as u8).collect();
        let wt_fp8 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(fp8)), rows, cols, WeightDtype::Fp8E4M3).unwrap();
        check_fused_matches_dequant(&wt_fp8, "Fp8E4M3");
    }

    #[test]
    fn matmul_tensor_quantized_uses_gemm_ephemeral_not_gemm() {
        use crate::backend::{CpuBackend, DeviceKind};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingBackend {
            inner: CpuBackend,
            gemm_calls: AtomicUsize,
            ephemeral_calls: AtomicUsize,
        }
        impl ComputeBackend for CountingBackend {
            fn name(&self) -> &'static str { "counting" }
            fn device_kind(&self) -> DeviceKind { DeviceKind::Cpu }
            fn dot(&self, x: &[f32], y: &[f32], p: ExecutionPolicy) -> f32 { self.inner.dot(x, y, p) }
            fn gemv(&self, a: &[f32], r: usize, c: usize, x: &[f32], y: &mut [f32], p: ExecutionPolicy) {
                self.inner.gemv(a, r, c, x, y, p);
            }
            fn gemv_t(&self, a: &[f32], r: usize, c: usize, x: &[f32], y: &mut [f32], p: ExecutionPolicy) {
                self.inner.gemv_t(a, r, c, x, y, p);
            }
            fn gemv_t_accum(&self, a: &[f32], r: usize, c: usize, x: &[f32], y: &mut [f32], p: ExecutionPolicy) {
                self.inner.gemv_t_accum(a, r, c, x, y, p);
            }
            fn gemm(&self, a: &[f32], r: usize, c: usize, x: &[f32], b: usize, y: &mut [f32], p: ExecutionPolicy) {
                self.gemm_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.gemm(a, r, c, x, b, y, p);
            }
            fn gemm_ephemeral(&self, a: &[f32], r: usize, c: usize, x: &[f32], b: usize, y: &mut [f32], p: ExecutionPolicy) {
                self.ephemeral_calls.fetch_add(1, Ordering::Relaxed);
                self.inner.gemm_ephemeral(a, r, c, x, b, y, p);
            }
            fn exp_inplace(&self, x: &mut [f32]) { self.inner.exp_inplace(x); }
        }

        let (rows, cols, batch) = (16usize, 32usize, 4usize);
        let w_raw: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let q8 = encode_q8_0(&w_raw);
        let wt = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q8)), rows, cols, WeightDtype::Q8_0).unwrap();
        let x = vec![0.5f32; batch * cols];
        let mut y = vec![0f32; batch * rows];
        let mut sbuf = Vec::new();
        let backend = CountingBackend {
            inner: CpuBackend::portable_simd(),
            gemm_calls: AtomicUsize::new(0),
            ephemeral_calls: AtomicUsize::new(0),
        };
        matmul_tensor(&backend, &wt, &x, batch, &mut y, ExecutionPolicy::Fast, &mut sbuf);
        assert_eq!(backend.gemm_calls.load(Ordering::Relaxed), 0);
        assert!(backend.ephemeral_calls.load(Ordering::Relaxed) >= 1);
    }

    #[test]
    #[should_panic(expected = "scale_in length")]
    fn matvec_tensor_rejects_short_scale_in() {
        let wt = WeightTensor::from_f32_vec(vec![1.0; 8], 2, 4)
            .unwrap()
            .with_scales(Some(Arc::new(vec![1.0; 2])), None);
        let x = vec![1.0; 4];
        let mut y = vec![0.0; 2];
        let mut sbuf = Vec::new();
        matvec_tensor(&crate::backend::CpuBackend::portable_simd(), &wt, &x, &mut y, ExecutionPolicy::Fast, &mut sbuf);
    }

    #[test]
    #[should_panic(expected = "BF16 raw row too short")]
    fn dequantize_raw_row_bf16_rejects_short_raw_slice() {
        let raw = [0u8; 14]; // 7 bf16 elements, too short for 8 cols
        let mut out = [0.0f32; 8];
        dequantize_raw_row(WeightDtype::BF16, &raw, &mut out);
    }

    #[test]
    fn dequantize_raw_row_bf16_handles_unaligned_and_tail() {
        let vals = det_vec(19, 99);
        let mut buf = vec![0xAAu8]; // force odd byte offset
        for &v in &vals {
            buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let mut out = vec![0.0f32; vals.len()];
        dequantize_raw_row(WeightDtype::BF16, &buf[1..], &mut out);
        for (i, (&got, &orig)) in out.iter().zip(&vals).enumerate() {
            let expected = bf16_to_f32(f32_to_bf16(orig));
            assert_eq!(got.to_bits(), expected.to_bits(), "bf16 lane {i} mismatch");
        }
    }
}
