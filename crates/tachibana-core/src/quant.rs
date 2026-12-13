//! N64 fake-quantization, mirroring the `fake_quant_*_ste` functions of
//! `reference/lain_model.py` (forward values only; the STE is a training detail).
//! `torch.round` rounds half to even, hence `round_ties_even` everywhere.

/// How a weight matrix `[rows, cols]` is quantized in N64-QAT mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightQuant {
    None,
    /// Symmetric 4-bit, one max-abs/7 scale per `group` columns of each row.
    Q4(usize),
    /// ParetoQ {-3,-1,+1,+3}, one max-abs/3 scale per group.
    Pareto4(usize),
    /// Ternary {-1,0,+1}, one absmean scale per group.
    TernaryGroup(usize),
    /// Scale-free ternary for W_up: one absmean scale per output row.
    TernaryRow,
    /// Scale-free ternary for W_down: one absmean scale per input column.
    TernaryCol,
    /// Per-head absmean ternary for Wq/Wk: one scale per `head_dim` rows.
    TernaryHead(usize),
}

impl WeightQuant {
    /// `fake_quant_weight_ste(bits, group, alphabet, ternary_mode)`.
    pub fn from_bits(bits: usize, group: usize, alphabet: &str, mode: TernaryMode) -> Self {
        match bits {
            4 => WeightQuant::Q4(group),
            2 if alphabet == "ternary3" => match mode {
                TernaryMode::Row => WeightQuant::TernaryRow,
                TernaryMode::Col => WeightQuant::TernaryCol,
                TernaryMode::Head(hd) => WeightQuant::TernaryHead(hd),
                TernaryMode::Group => WeightQuant::TernaryGroup(group),
            },
            2 => WeightQuant::Pareto4(group),
            _ => WeightQuant::None,
        }
    }

    pub fn label(&self) -> String {
        match self {
            WeightQuant::None => "FP".into(),
            WeightQuant::Q4(g) => format!("Q4-g{g}"),
            WeightQuant::Pareto4(g) => format!("P4-g{g}"),
            WeightQuant::TernaryGroup(g) => format!("T3-g{g}"),
            WeightQuant::TernaryRow => "T3-row".into(),
            WeightQuant::TernaryCol => "T3-col".into(),
            WeightQuant::TernaryHead(_) => "T3-head".into(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryMode {
    Group,
    Row,
    Col,
    Head(usize),
}

// ---- torch's f32 summation order ---------------------------------------------------------
//
// The ternary scale is `mean(|w|)`, and a 1-ulp difference in it flips the weights that sit
// on a rounding boundary (one or two per model), which then cascades through the INT8 KV
// rounding into ~1e-3 logit differences. So the mean is summed exactly as torch does on
// arm64: `cascade_sum` in aten/src/ATen/native/cpu/SumKernel.cpp with 4-lane NEON vectors,
// f32 accumulators, an ILP factor of 4 and 4 cascade levels. Verified bit-identical against
// torch 2.8 (single-threaded) for contiguous and column reductions.

fn ceil_log2(x: usize) -> u32 {
    if x <= 1 {
        0
    } else {
        usize::BITS - (x - 1).leading_zeros()
    }
}

/// `multi_row_sum`: N independent accumulator chains over `size` rows, cascaded in blocks.
#[inline]
fn multi_row_sum<const N: usize>(size: usize, get: impl Fn(usize, usize) -> f32) -> [f32; N] {
    let lp = (ceil_log2(size) / 4).max(4);
    let step = 1usize << lp;
    let mask = step - 1;
    let mut acc = [[0f32; N]; 4];
    let mut i = 0;
    while i + step <= size {
        for _ in 0..step {
            for k in 0..N {
                acc[0][k] += get(i, k);
            }
            i += 1;
        }
        for j in 1..4 {
            for k in 0..N {
                acc[j][k] += acc[j - 1][k];
                acc[j - 1][k] = 0.0;
            }
            if i & (mask << (j as u32 * lp)) != 0 {
                break;
            }
        }
    }
    while i < size {
        for k in 0..N {
            acc[0][k] += get(i, k);
        }
        i += 1;
    }
    for j in 1..4 {
        for k in 0..N {
            acc[0][k] += acc[j][k];
        }
    }
    acc[0]
}

/// Sum of `|x|` over a contiguous run (`vectorized_inner_sum`).
fn abs_sum_contiguous(x: &[f32]) -> f32 {
    sum_contiguous_by(x, f32::abs)
}

/// `mean(x^2)` in torch's summation order, as `RMSNorm` and QK-Norm compute it.
pub fn mean_sq(x: &[f32]) -> f32 {
    sum_contiguous_by(x, |v| v * v) / x.len() as f32
}

#[inline]
fn sum_contiguous_by(x: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    let n = x.len();
    let vecs = n / 4;
    let si = vecs / 4;
    // 16 chains: ILP slot k / 4, lane k % 4
    let mut part = multi_row_sum::<16>(si, |i, k| f(x[i * 16 + k]));
    for v in si * 4..vecs {
        for lane in 0..4 {
            part[lane] += f(x[v * 4 + lane]);
        }
    }
    for k in 1..4 {
        for lane in 0..4 {
            part[lane] += part[k * 4 + lane];
        }
    }
    let mut fin = 0f32;
    for &v in &x[vecs * 4..] {
        fin += f(v);
    }
    for lane in 0..4 {
        fin += part[lane];
    }
    fin
}

/// Sum of `|w[r][col]|` over rows (`vectorized_outer_sum`, single-threaded chunking).
fn abs_sum_column(w: &[f32], rows: usize, cols: usize, col: usize) -> f32 {
    if col < cols / 16 * 16 {
        multi_row_sum::<1>(rows, |i, _| w[i * cols + col].abs())[0]
    } else {
        // leftover columns go through `row_sum` (ILP 4 over the rows)
        let si = rows / 4;
        let mut part = multi_row_sum::<4>(si, |i, k| w[(i * 4 + k) * cols + col].abs());
        for r in si * 4..rows {
            part[0] += w[r * cols + col].abs();
        }
        for k in 1..4 {
            part[0] += part[k];
        }
        part[0]
    }
}

#[inline]
fn clamp_scale(sum: f32, n: usize) -> f32 {
    (sum / n as f32).max(1e-6)
}

/// The STE forward value `w + (deq - w)`, in f32 like the reference (not exactly `deq`).
#[inline]
fn ste(w: f32, deq: f32) -> f32 {
    w + (deq - w)
}

#[inline]
fn ternary(v: f32, scale: f32) -> f32 {
    ste(v, (v / scale).round_ties_even().clamp(-1.0, 1.0) * scale)
}

/// Returns the dequantized weights, or an error when the shape does not fit the grouping
/// (the reference asserts `cols % group == 0`).
pub fn quantize_weight(w: &[f32], rows: usize, cols: usize, q: WeightQuant) -> Result<Vec<f32>, String> {
    debug_assert_eq!(w.len(), rows * cols);
    let mut out = vec![0f32; w.len()];
    match q {
        WeightQuant::None => out.copy_from_slice(w),
        WeightQuant::Q4(g) | WeightQuant::Pareto4(g) | WeightQuant::TernaryGroup(g) => {
            if g == 0 || cols % g != 0 {
                return Err(format!("{} needs cols % {g} == 0, got {cols}", q.label()));
            }
            for (src, dst) in w.chunks_exact(g).zip(out.chunks_exact_mut(g)) {
                match q {
                    WeightQuant::Q4(_) => {
                        let max_abs = src.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let scale = max_abs / 7.0;
                        let safe = if scale == 0.0 { 1.0 } else { scale };
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = ste(s, (s / safe).round_ties_even().clamp(-8.0, 7.0) * scale);
                        }
                    }
                    WeightQuant::Pareto4(_) => {
                        let max_abs = src.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let scale = max_abs / 3.0;
                        let safe = if scale == 0.0 { 1.0 } else { scale };
                        for (d, &s) in dst.iter_mut().zip(src) {
                            let u = s / safe;
                            let level = if u < -2.0 {
                                -3.0
                            } else if u < 0.0 {
                                -1.0
                            } else if u < 2.0 {
                                1.0
                            } else {
                                3.0
                            };
                            *d = ste(s, level * scale);
                        }
                    }
                    _ => {
                        let scale = clamp_scale(abs_sum_contiguous(src), g);
                        for (d, &s) in dst.iter_mut().zip(src) {
                            *d = ternary(s, scale);
                        }
                    }
                }
            }
        }
        WeightQuant::TernaryRow => {
            for (src, dst) in w.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
                let scale = clamp_scale(abs_sum_contiguous(src), cols);
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = ternary(s, scale);
                }
            }
        }
        WeightQuant::TernaryCol => {
            for c in 0..cols {
                let scale = clamp_scale(abs_sum_column(w, rows, cols, c), rows);
                for r in 0..rows {
                    out[r * cols + c] = ternary(w[r * cols + c], scale);
                }
            }
        }
        WeightQuant::TernaryHead(hd) => {
            // reshape(max(1, rows // hd), hd, cols): one scale per head block
            let n_h = (rows / hd.max(1)).max(1);
            if n_h * hd != rows {
                return Err(format!("T3-head needs rows % head_dim == 0, got {rows} / {hd}"));
            }
            let block = hd * cols;
            for (src, dst) in w.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
                let scale = clamp_scale(abs_sum_contiguous(src), block);
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = ternary(s, scale);
                }
            }
        }
    }
    Ok(out)
}

/// `fake_quant_act_g32_ste`: per-32 symmetric BF8 activation packets. A vector whose length
/// is not a multiple of 32 passes through unchanged.
pub fn act_quant_g32(x: &[f32], out: &mut Vec<f32>) {
    out.clear();
    out.extend_from_slice(x);
    if x.len() % 32 != 0 {
        return;
    }
    for g in out.chunks_exact_mut(32) {
        let max_abs = g.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = (max_abs / 127.0).max(1e-8);
        for v in g {
            *v = ste(*v, (*v / scale).round_ties_even().clamp(-127.0, 127.0) * scale);
        }
    }
}

/// `fake_quant_kv_int8_ste` over one head-position vector.
pub fn kv_quant_int8(x: &mut [f32]) {
    let max_abs = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = max_abs / 127.0;
    let safe = if scale == 0.0 { 1.0 } else { scale };
    for v in x {
        *v = ste(*v, (*v / safe).round_ties_even().clamp(-127.0, 127.0) * scale);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_levels_and_zero_group() {
        let mut w = vec![0f32; 64];
        w[0] = 7.0;
        w[1] = -3.4;
        w[2] = 2.5; // ties to even -> 2
        w[3] = 3.5; // ties to even -> 4
        w[4] = -7.0;
        let q = quantize_weight(&w, 1, 64, WeightQuant::Q4(32)).unwrap();
        for (got, want) in q[..5].iter().zip([7.0f32, -3.0, 2.0, 4.0, -7.0]) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
        assert!(q[32..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn ternary_group_is_absmean_scaled() {
        let w: Vec<f32> = (0..64).map(|i| if i % 2 == 0 { 1.0 } else { -0.2 }).collect();
        let q = quantize_weight(&w, 1, 64, WeightQuant::TernaryGroup(64)).unwrap();
        let scale = 0.6f32;
        assert!((q[0] - scale).abs() < 1e-6 && q[1].abs() < 1e-7);
    }

    #[test]
    fn pareto4_has_no_zero_level() {
        let w: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) / 31.5).collect();
        let q = quantize_weight(&w, 1, 64, WeightQuant::Pareto4(64)).unwrap();
        let s = 1.0f32 / 3.0;
        assert!(q.iter().all(|v| [-3.0 * s, -s, s, 3.0 * s].iter().any(|l| (v - l).abs() < 1e-6)));
    }

    #[test]
    fn act_quant_skips_non_multiple_of_32() {
        let x: Vec<f32> = (0..10).map(|i| i as f32 * 0.137).collect();
        let mut o = Vec::new();
        act_quant_g32(&x, &mut o);
        assert_eq!(o, x);
    }
}
