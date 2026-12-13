//! Fused quantized dot-product, matvec, matmul, and row-dequantization kernels for
//! `WeightTensor` across F32, F16, BF16, FP8 E4M3, Q8_0, Q4_0, Q4_K, Q6_K, TQ1_0, and TQ2_0.
//!
//! All GGML block layouts (`Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`, `TQ1_0`, `TQ2_0`) match the
//! canonical GGUF/ggml specification bit-for-bit so real `.gguf` checkpoints execute directly
//! without expanding weights to FP32 in RAM.

use crate::backend::ComputeBackend;
use crate::capabilities::ExecutionPolicy;
use crate::tensor::{bf16_to_f32, f16_to_f32, f32_to_f16, fp8_e4m3_to_f32, WeightDtype, WeightTensor};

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

/// Decodes one row `[cols]` of `wt` into `out`.
pub fn dequantize_row(wt: &WeightTensor, row: usize, out: &mut [f32]) {
    let cols = wt.cols;
    let rb = wt.dtype.row_bytes(cols).expect("validated row_bytes");
    let raw = &wt.storage.as_bytes()[row * rb..(row + 1) * rb];
    let out = &mut out[..cols];

    match wt.dtype {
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
            for (o, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        WeightDtype::Fp8E4M3 => {
            for (o, &b) in out.iter_mut().zip(raw) {
                *o = fp8_e4m3_to_f32(b);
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
                // First 32 bytes -> 5 * 32 = 160 values
                for &p in &POW3 {
                    for &qb in &qs[0..32] {
                        let q = qb.wrapping_mul(p);
                        let xi = ((q as u16) * 3) >> 8;
                        dst[pos] = (xi as i32 - 1) as f32 * d;
                        pos += 1;
                    }
                }
                // Next 16 bytes -> 5 * 16 = 80 values
                for &p in &POW3 {
                    for &qb in &qs[32..48] {
                        let q = qb.wrapping_mul(p);
                        let xi = ((q as u16) * 3) >> 8;
                        dst[pos] = (xi as i32 - 1) as f32 * d;
                        pos += 1;
                    }
                }
                // Final 4 bytes -> 4 * 4 = 16 values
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

// ---- Fused row dot products (zero full-matrix FP32 expansion) ----------------------------

#[inline]
fn dot_row_quant(dtype: WeightDtype, raw: &[u8], x: &[f32]) -> f32 {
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
            let mut s = 0f32;
            for (&b, &xv) in raw.iter().zip(x) {
                s += fp8_e4m3_to_f32(b) * xv;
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

/// Fused matrix-vector product `y = W x` for any [`WeightTensor`] dtype (handling optional
/// `scale_in` / `scale_out` boundary scales).
pub fn matvec_tensor(backend: &dyn ComputeBackend, w: &WeightTensor, x: &[f32], y: &mut [f32], policy: ExecutionPolicy, scale_buf: &mut Vec<f32>) {
    assert!(x.len() >= w.cols && y.len() >= w.rows);
    let xin: &[f32] = if let Some(si) = &w.scale_in {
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
        let parallel = policy == ExecutionPolicy::Fast && rows >= 64 && rows.saturating_mul(w.cols) >= 131_072;
        #[cfg(not(all(not(target_arch = "wasm32"), feature = "threads")))]
        let parallel = false;

        if parallel {
            #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
            {
                let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8).min(rows / 16).max(1);
                let chunk_rows = rows.div_ceil(threads);
                std::thread::scope(|s| {
                    for (t_idx, y_chunk) in y[..rows].chunks_mut(chunk_rows).enumerate() {
                        let r0 = t_idx * chunk_rows;
                        s.spawn(move || {
                            for (local_r, out) in y_chunk.iter_mut().enumerate() {
                                let r = r0 + local_r;
                                *out = dot_row_quant(dtype, &bytes[r * rb..(r + 1) * rb], xin);
                            }
                        });
                    }
                });
            }
        } else {
            for (r, out) in y[..rows].iter_mut().enumerate() {
                *out = dot_row_quant(dtype, &bytes[r * rb..(r + 1) * rb], xin);
            }
        }
    }

    if let Some(so) = &w.scale_out {
        for (o, &s) in y[..w.rows].iter_mut().zip(so.iter()) {
            *o *= s;
        }
    }
}

/// Fused batched matrix-matrix product `Y = X W^T` (`X`: `[batch, cols]`, `Y`: `[batch, rows]`).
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
    } else {
        let rb = w.dtype.row_bytes(w.cols).expect("validated row_bytes");
        let bytes = w.storage.as_bytes();
        let dtype = w.dtype;
        let rows = w.rows;
        let cols = w.cols;

        #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
        let parallel = policy == ExecutionPolicy::Fast && batch >= 2 && batch.saturating_mul(rows).saturating_mul(cols) >= 131_072;
        #[cfg(not(all(not(target_arch = "wasm32"), feature = "threads")))]
        let parallel = false;

        if parallel {
            #[cfg(all(not(target_arch = "wasm32"), feature = "threads"))]
            {
                let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8).min(batch).max(1);
                let chunk_b = batch.div_ceil(threads);
                std::thread::scope(|s| {
                    for (t_idx, y_chunk) in y[..batch * rows].chunks_mut(chunk_b * rows).enumerate() {
                        let b0 = t_idx * chunk_b;
                        let b_len = y_chunk.len() / rows;
                        s.spawn(move || {
                            for lb in 0..b_len {
                                let xb = &xin[(b0 + lb) * cols..(b0 + lb + 1) * cols];
                                let yb = &mut y_chunk[lb * rows..(lb + 1) * rows];
                                for (r, out) in yb.iter_mut().enumerate() {
                                    *out = dot_row_quant(dtype, &bytes[r * rb..(r + 1) * rb], xb);
                                }
                            }
                        });
                    }
                });
            }
        } else {
            for b in 0..batch {
                let xb = &xin[b * cols..(b + 1) * cols];
                let yb = &mut y[b * rows..(b + 1) * rows];
                for (r, out) in yb.iter_mut().enumerate() {
                    *out = dot_row_quant(dtype, &bytes[r * rb..(r + 1) * rb], xb);
                }
            }
        }
    }

    if let Some(so) = &w.scale_out {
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

        let (mut m_fused, mut m_ref) = (vec![0f32; wt.rows * 5], vec![0f32; wt.rows * 5]);
        matmul_tensor(&backend, wt, &xb, 5, &mut m_fused, ExecutionPolicy::Fast, &mut sbuf);
        backend.gemm(&deq, wt.rows, wt.cols, &xb, 5, &mut m_ref, ExecutionPolicy::Fast);
        for (i, (a, b)) in m_fused.iter().zip(&m_ref).enumerate() {
            let tol = 1e-4 + 1e-5 * b.abs();
            assert!((a - b).abs() < tol, "{name} matmul[{i}]: {a} vs {b} (tol {tol})");
        }
    }

    #[test]
    fn fused_kernels_match_dequant_for_every_dtype() {
        let (rows, cols) = (8, 256);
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

        // TQ2_0
        let tq2 = encode_tq2_0(&fp);
        let wt_tq2 = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(tq2)), rows, cols, WeightDtype::TQ2_0).unwrap();
        check_fused_matches_dequant(&wt_tq2, "TQ2_0");

        // Synthetic valid Q4_K, Q6_K, TQ1_0, and FP8 blocks
        let q4k_bytes: Vec<u8> = (0..rows * 144).map(|i| ((i * 37 + 11) % 251) as u8).collect();
        let mut q4k = q4k_bytes;
        for r in 0..rows {
            q4k[r * 144..r * 144 + 2].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
            q4k[r * 144 + 2..r * 144 + 4].copy_from_slice(&f32_to_f16(0.02).to_le_bytes());
        }
        let wt_q4k = WeightTensor::from_storage(TensorStorage::OwnedBytes(Arc::from(q4k)), rows, cols, WeightDtype::Q4K).unwrap();
        check_fused_matches_dequant(&wt_q4k, "Q4K");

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
}
