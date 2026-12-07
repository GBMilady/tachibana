//! Dense kernels. On macOS these go straight to Accelerate (`cblas_sgemv`, vForce);
//! elsewhere a portable fallback keeps the crate building.

#[cfg(target_os = "macos")]
mod imp {
    use std::os::raw::c_int;

    const ROW_MAJOR: c_int = 101;
    const NO_TRANS: c_int = 111;
    const TRANS: c_int = 112;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemv(
            order: c_int,
            trans: c_int,
            m: c_int,
            n: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            x: *const f32,
            incx: c_int,
            beta: f32,
            y: *mut f32,
            incy: c_int,
        );
        fn cblas_sdot(n: c_int, x: *const f32, incx: c_int, y: *const f32, incy: c_int) -> f32;
        fn vvexpf(y: *mut f32, x: *const f32, n: *const c_int);
    }

    pub fn gemv(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        assert!(a.len() >= rows * cols && x.len() >= cols && y.len() >= rows);
        if rows == 0 || cols == 0 {
            y[..rows].fill(0.0);
            return;
        }
        unsafe {
            cblas_sgemv(
                ROW_MAJOR,
                NO_TRANS,
                rows as c_int,
                cols as c_int,
                1.0,
                a.as_ptr(),
                cols as c_int,
                x.as_ptr(),
                1,
                0.0,
                y.as_mut_ptr(),
                1,
            );
        }
    }

    pub fn gemv_t(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        assert!(a.len() >= rows * cols && x.len() >= rows && y.len() >= cols);
        if rows == 0 || cols == 0 {
            y[..cols].fill(0.0);
            return;
        }
        unsafe {
            cblas_sgemv(
                ROW_MAJOR,
                TRANS,
                rows as c_int,
                cols as c_int,
                1.0,
                a.as_ptr(),
                cols as c_int,
                x.as_ptr(),
                1,
                0.0,
                y.as_mut_ptr(),
                1,
            );
        }
    }

    pub fn dot(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        unsafe { cblas_sdot(n as c_int, x.as_ptr(), 1, y.as_ptr(), 1) }
    }

    pub fn exp_inplace(x: &mut [f32]) {
        let n = x.len() as c_int;
        unsafe { vvexpf(x.as_mut_ptr(), x.as_ptr(), &n) }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    pub fn dot(x: &[f32], y: &[f32]) -> f32 {
        let n = x.len().min(y.len());
        let mut acc = [0f32; 8];
        let chunks = n / 8;
        for c in 0..chunks {
            for j in 0..8 {
                acc[j] += x[c * 8 + j] * y[c * 8 + j];
            }
        }
        let mut s: f32 = acc.iter().sum();
        for i in chunks * 8..n {
            s += x[i] * y[i];
        }
        s
    }

    pub fn gemv(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        for r in 0..rows {
            y[r] = dot(&a[r * cols..(r + 1) * cols], &x[..cols]);
        }
    }

    pub fn gemv_t(a: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        y[..cols].fill(0.0);
        for r in 0..rows {
            let xr = x[r];
            if xr != 0.0 {
                for (yc, ac) in y[..cols].iter_mut().zip(&a[r * cols..(r + 1) * cols]) {
                    *yc += xr * ac;
                }
            }
        }
    }

    pub fn exp_inplace(x: &mut [f32]) {
        for v in x {
            *v = v.exp();
        }
    }
}

pub use imp::{dot, exp_inplace, gemv, gemv_t};
