//! Direct linear solvers: Gaussian elimination with partial pivoting and
//! Householder QR for overdetermined least-squares systems.

#[cfg(not(feature = "std"))]
use alloc::{format, string::String, vec, vec::Vec};
#[cfg(not(feature = "std"))]
use crate::math::FloatExt as _;
use crate::config;
use crate::error::LevioError;
use crate::linalg::matrix::Matrix;

/// Solves the square linear system `A x = b` using Gaussian elimination with
/// partial pivoting.
///
/// Both `a` and `b` are consumed (modified in-place) during elimination.
/// `a` must be `n × n`; `b` and `x` must have length `n`.
///
/// # Errors
///
/// - [`LevioError::DimensionMismatch`] if slice lengths are inconsistent.
/// - [`LevioError::SingularMatrix`] if a pivot falls below
///   [`config::NUMERICAL_ZERO_THRESHOLD`].
pub fn solve_linear_gaussian(
    a: &mut [f32],
    b: &[f32],
    x: &mut [f32],
    n: usize,
) -> Result<(), LevioError> {
    if a.len() != n * n {
        return Err(LevioError::DimensionMismatch {
            expected: format!("{} elements for {n}×{n} matrix", n * n),
            got: format!("{}", a.len()),
        });
    }
    if b.len() != n || x.len() != n {
        return Err(LevioError::DimensionMismatch {
            expected: format!("{n} elements for rhs/solution vectors"),
            got: format!("b={}, x={}", b.len(), x.len()),
        });
    }

    // Stack buffer covers all VIO use cases (n=3); heap fallback for larger n.
    let mut rhs_buf = [0.0_f32; config::GAUSSIAN_STACK_SOLVE_N];
    let mut rhs_heap;
    let rhs: &mut [f32] = if n <= config::GAUSSIAN_STACK_SOLVE_N {
        rhs_buf[..n].copy_from_slice(b);
        &mut rhs_buf[..n]
    } else {
        rhs_heap = b.to_vec();
        &mut rhs_heap
    };

    // Forward elimination with partial pivoting.
    for col in 0..n {
        // Find pivot row.
        let mut max_row = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_val {
                max_val = val;
                max_row = row;
            }
        }

        if max_val < config::NUMERICAL_ZERO_THRESHOLD {
            return Err(LevioError::SingularMatrix);
        }

        // Swap rows in A and b.
        if max_row != col {
            for k in 0..n {
                a.swap(col * n + k, max_row * n + k);
            }
            rhs.swap(col, max_row);
        }

        // Eliminate below pivot.
        let pivot = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    // Back substitution.
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let diag = a[i * n + i];
        if diag.abs() < config::NUMERICAL_ZERO_THRESHOLD {
            return Err(LevioError::SingularMatrix);
        }
        x[i] = sum / diag;
    }

    Ok(())
}

/// Reusable scratch buffers for [`solve_linear_qr_scratch`].
///
/// Allocate once (e.g. in the optimizer struct), then pass a mutable reference
/// to each `solve_linear_qr_scratch` call to eliminate per-call heap allocations
/// for the R matrix copy, b copy, Householder vector, and back-substitution result.
/// The buffers grow lazily to the required size and never shrink.
#[derive(Debug, Clone, Default)]
pub struct QrScratch {
    r_data: Vec<f32>,
    bvec:   Vec<f32>,
    hh_buf: Vec<f32>,
    x_data: Vec<f32>,
}

impl QrScratch {
    /// Creates a new empty scratch.
    #[must_use]
    pub fn new() -> Self { Self::default() }

    fn ensure(&mut self, m: usize, n: usize) {
        if self.r_data.len() < m * n { self.r_data.resize(m * n, 0.0); }
        if self.bvec.len()   < m { self.bvec.resize(m, 0.0);   }
        if self.hh_buf.len() < m { self.hh_buf.resize(m, 0.0); }
        if self.x_data.len() < n { self.x_data.resize(n, 0.0); }
    }
}

/// Solves the (possibly overdetermined) system `A x ≈ b` in a least-squares
/// sense using Householder QR decomposition.
///
/// `a` is m × n (m ≥ n); `b` is m × 1; the solution `x` is n × 1.
/// Householder reflections are applied directly to `b` without forming `Q`.
///
/// # Errors
///
/// - [`LevioError::DimensionMismatch`] if dimensions are inconsistent.
/// - [`LevioError::SingularMatrix`] if a diagonal entry of R is near zero.
pub fn solve_linear_qr(a: &Matrix, b: &Matrix) -> Result<Matrix, LevioError> {
    let m = a.nrows();
    let n = a.ncols();

    if m < n {
        return Err(LevioError::DimensionMismatch {
            expected: String::from("nrows >= ncols for QR solve"),
            got: format!("{}×{}", m, n),
        });
    }
    if b.nrows() != m || b.ncols() != 1 {
        return Err(LevioError::DimensionMismatch {
            expected: format!("{m}×1 rhs vector"),
            got: format!("{}×{}", b.nrows(), b.ncols()),
        });
    }

    // Work copies.
    // to_contiguous() fast-paths the non-transposed case as clone().
    let mut r = a.to_contiguous();
    let r_data = r.as_raw_slice_mut();
    // b is always m×1 (or its transpose 1×m); in both cases data[i] == get_raw(i,0)
    // since a single column/row matrix has the same physical and logical ordering.
    let mut bvec: Vec<f32> = b.as_raw_slice().to_vec();

    // Pre-allocate Householder vector buffer once; reused each column to avoid
    // n heap allocations in the inner loop (column count can be in the hundreds
    // for the pose-graph normal equations).
    let mut hh_buf = vec![0.0_f32; m];

    // Householder QR: process each column k.
    for k in 0..n {
        let len = m - k;
        let hh = &mut hh_buf[..len];

        // Extract column k, rows k..m into hh.
        for (i, v) in hh.iter_mut().enumerate() {
            *v = r_data[(k + i) * n + k];
        }

        // Compute the Householder vector.
        let col_norm: f32 = hh.iter().map(|v| v * v).sum::<f32>().sqrt();
        if col_norm < config::NUMERICAL_ZERO_THRESHOLD {
            continue;
        }
        hh[0] += if hh[0] >= 0.0 { col_norm } else { -col_norm };

        let hh_norm_sq: f32 = hh.iter().map(|v| v * v).sum();
        if hh_norm_sq < config::NUMERICAL_ZERO_THRESHOLD {
            continue;
        }
        let inv_hh = 2.0 / hh_norm_sq;

        // Apply reflection to R (columns k..n).
        for j in k..n {
            let dot: f32 = (0..len).map(|i| hh[i] * r_data[(k + i) * n + j]).sum();
            let coeff = dot * inv_hh;
            for i in 0..len {
                r_data[(k + i) * n + j] -= coeff * hh[i];
            }
        }

        // Apply reflection to b.
        let dot: f32 = (0..len).map(|i| hh[i] * bvec[k + i]).sum();
        let coeff = dot * inv_hh;
        for i in 0..len {
            bvec[k + i] -= coeff * hh[i];
        }
    }

    // Back substitution on the upper-triangular R[0..n, 0..n].
    let mut x_data = vec![0.0_f32; n];
    for i in (0..n).rev() {
        let mut sum = bvec[i];
        for j in (i + 1)..n {
            sum -= r_data[i * n + j] * x_data[j];
        }
        let diag = r_data[i * n + i];
        if diag.abs() < config::NUMERICAL_ZERO_THRESHOLD {
            return Err(LevioError::SingularMatrix);
        }
        x_data[i] = sum / diag;
    }

    Matrix::from_slice(n, 1, &x_data)
}

/// Zero-allocation variant of [`solve_linear_qr`] that reuses caller-supplied scratch buffers.
///
/// `scratch` buffers grow lazily; no allocation occurs once they have been
/// sized for the problem (happens on the first call for each problem size).
/// The interface is otherwise identical to [`solve_linear_qr`].
///
/// # Errors
///
/// - [`LevioError::DimensionMismatch`] if dimensions are inconsistent.
/// - [`LevioError::SingularMatrix`] if a diagonal entry of R is near zero.
pub fn solve_linear_qr_scratch(
    a: &Matrix,
    b: &Matrix,
    scratch: &mut QrScratch,
) -> Result<Matrix, LevioError> {
    let m = a.nrows();
    let n = a.ncols();

    if m < n {
        return Err(LevioError::DimensionMismatch {
            expected: String::from("nrows >= ncols for QR solve"),
            got: format!("{}×{}", m, n),
        });
    }
    if b.nrows() != m || b.ncols() != 1 {
        return Err(LevioError::DimensionMismatch {
            expected: format!("{m}×1 rhs vector"),
            got: format!("{}×{}", b.nrows(), b.ncols()),
        });
    }

    // Ensure scratch buffers are large enough (grow lazily, never shrink).
    scratch.ensure(m, n);

    // Copy A into scratch.r_data — avoids the to_contiguous() heap clone (m*n f32s).
    // For non-transposed matrices (the common case) this is a single memcpy.
    // For transposed matrices we re-materialise element by element.
    if a.is_transposed() {
        for i in 0..m {
            for j in 0..n {
                scratch.r_data[i * n + j] = a.get_raw(i, j);
            }
        }
    } else {
        scratch.r_data[..m * n].copy_from_slice(a.as_raw_slice());
    }
    let r_data = &mut scratch.r_data[..m * n];

    // Copy b into scratch.bvec.
    scratch.bvec[..m].copy_from_slice(b.as_raw_slice());

    // Householder QR.
    for k in 0..n {
        let len = m - k;
        let hh = &mut scratch.hh_buf[..len];

        for (i, v) in hh.iter_mut().enumerate() {
            *v = r_data[(k + i) * n + k];
        }
        let col_norm: f32 = hh.iter().map(|v| v * v).sum::<f32>().sqrt();
        if col_norm < config::NUMERICAL_ZERO_THRESHOLD {
            continue;
        }
        hh[0] += if hh[0] >= 0.0 { col_norm } else { -col_norm };
        let hh_norm_sq: f32 = hh.iter().map(|v| v * v).sum();
        if hh_norm_sq < config::NUMERICAL_ZERO_THRESHOLD {
            continue;
        }
        let inv_hh = 2.0 / hh_norm_sq;

        for j in k..n {
            let dot: f32 = (0..len).map(|i| hh[i] * r_data[(k + i) * n + j]).sum();
            let coeff = dot * inv_hh;
            for i in 0..len { r_data[(k + i) * n + j] -= coeff * hh[i]; }
        }
        let dot: f32 = (0..len).map(|i| hh[i] * scratch.bvec[k + i]).sum();
        let coeff = dot * inv_hh;
        for i in 0..len { scratch.bvec[k + i] -= coeff * hh[i]; }
    }

    // Back substitution.
    for i in (0..n).rev() {
        let mut sum = scratch.bvec[i];
        for j in (i + 1)..n {
            sum -= r_data[i * n + j] * scratch.x_data[j];
        }
        let diag = r_data[i * n + i];
        if diag.abs() < config::NUMERICAL_ZERO_THRESHOLD {
            return Err(LevioError::SingularMatrix);
        }
        scratch.x_data[i] = sum / diag;
    }

    Matrix::from_slice(n, 1, &scratch.x_data[..n])
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn gaussian_3x3() {
        // 2x + 3y + z = 1, x + 2y + 3z = -1, 3x + y + 2z = 2  → [1, -1, 0]
        let mut a = [
            2.0_f32, 3.0, 1.0,
            1.0, 2.0, 3.0,
            3.0, 1.0, 2.0,
        ];
        let b = [1.0_f32, -1.0, 2.0];
        let mut x = [0.0_f32; 3];
        solve_linear_gaussian(&mut a, &b, &mut x, 3).unwrap();

        // Verify A*x ≈ b (using the original A recomputed for verification)
        let a_orig = [2.0_f32, 3.0, 1.0, 1.0, 2.0, 3.0, 3.0, 1.0, 2.0];
        for i in 0..3 {
            let row_dot: f32 = (0..3).map(|j| a_orig[i * 3 + j] * x[j]).sum();
            assert_abs_diff_eq!(row_dot, b[i], epsilon = 1e-4);
        }
    }

    #[test]
    fn gaussian_singular() {
        let mut a = [1.0_f32, 2.0, 2.0, 4.0];
        let b = [1.0_f32, 2.0];
        let mut x = [0.0_f32; 2];
        assert!(solve_linear_gaussian(&mut a, &b, &mut x, 2).is_err());
    }

    #[test]
    fn qr_least_squares_overdetermined() {
        // Overdetermined: 3 equations, 2 unknowns.
        let a = Matrix::from_slice(3, 2, &[1.0_f32, 1.0, 1.0, 2.0, 1.0, 3.0]).unwrap();
        let b = Matrix::from_slice(3, 1, &[6.0_f32, 5.0, 7.0]).unwrap();
        let x = solve_linear_qr(&a, &b).unwrap();
        assert_eq!(x.nrows(), 2);
        assert_eq!(x.ncols(), 1);
        let ax = a.matmul(&x).unwrap();
        let residual_sq: f32 = (0..3)
            .map(|i| (ax.get(i, 0).unwrap() - b.get(i, 0).unwrap()).powi(2))
            .sum();
        assert!(residual_sq < 5.0, "residual {residual_sq} too large");
    }

    #[test]
    fn qr_scratch_matches_standard_and_reuses_buffers() {
        let a = Matrix::from_slice(3, 2, &[1.0_f32, 1.0, 1.0, 2.0, 1.0, 3.0]).unwrap();
        let b = Matrix::from_slice(3, 1, &[6.0_f32, 5.0, 7.0]).unwrap();

        let x_ref = solve_linear_qr(&a, &b).unwrap();

        let mut scratch = QrScratch::new();
        let x1 = solve_linear_qr_scratch(&a, &b, &mut scratch).unwrap();
        // Buffers are now sized; capture capacities.
        let cap_b  = scratch.bvec.capacity();
        let cap_hh = scratch.hh_buf.capacity();
        let cap_x  = scratch.x_data.capacity();

        // Second call with identical problem must not reallocate.
        let x2 = solve_linear_qr_scratch(&a, &b, &mut scratch).unwrap();
        assert_eq!(scratch.bvec.capacity(),   cap_b,  "bvec reallocated");
        assert_eq!(scratch.hh_buf.capacity(), cap_hh, "hh_buf reallocated");
        assert_eq!(scratch.x_data.capacity(), cap_x,  "x_data reallocated");

        // Both calls must produce the same result as the standard solver.
        use approx::assert_abs_diff_eq;
        for i in 0..2 {
            assert_abs_diff_eq!(x1.get_raw(i, 0), x_ref.get_raw(i, 0), epsilon = 1e-5);
            assert_abs_diff_eq!(x2.get_raw(i, 0), x_ref.get_raw(i, 0), epsilon = 1e-5);
        }
    }
}
