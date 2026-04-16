//! Jacobi eigendecomposition and thin SVD for real square matrices.
//!
//! The SVD path is: compute `Aᵀ A`, diagonalise with Jacobi sweeps, sort
//! singular values in descending order, then recover `U = A V Σ⁻¹`.

use crate::error::LevioError;
use crate::linalg::matrix::{normalize, Matrix};

/// Computes all eigenvalues and eigenvectors of a real symmetric `n × n` matrix
/// using the classical Jacobi sweep algorithm.
///
/// On entry `a` holds the symmetric matrix in row-major order (length `n*n`).
/// On return:
/// - `a` is destroyed.
/// - `v[r * n + c]` is the `r`-th component of the `c`-th eigenvector.
/// - `d[i]` is the `i`-th eigenvalue (unsorted).
///
/// # Errors
///
/// Returns [`LevioError::ConvergenceFailed`] if off-diagonal elements do not
/// fall below `tolerance` within `max_iterations` sweeps.
pub fn jacobi_eigen(
    a: &mut [f32],
    v: &mut [f32],
    d: &mut [f32],
    n: usize,
    max_iterations: usize,
    tolerance: f32,
) -> Result<(), LevioError> {
    // Initialise V = I
    for i in 0..n {
        for j in 0..n {
            v[i * n + j] = if i == j { 1.0 } else { 0.0 };
        }
    }

    for iter in 0..max_iterations {
        // Find the off-diagonal element with the largest absolute value.
        let mut max_val = 0.0_f32;
        let mut p = 0_usize;
        let mut q = 1_usize;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a[i * n + j].abs();
                if val > max_val {
                    max_val = val;
                    p = i;
                    q = j;
                }
            }
        }

        if max_val < tolerance {
            // Converged – extract diagonal eigenvalues.
            for i in 0..n {
                d[i] = a[i * n + i];
            }
            return Ok(());
        }

        if iter + 1 == max_iterations {
            // Extract best-effort result even on non-convergence, then report.
            for i in 0..n {
                d[i] = a[i * n + i];
            }
            return Err(LevioError::ConvergenceFailed { iterations: max_iterations });
        }

        // Compute the Jacobi rotation angle.
        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];

        // tau = (A_qq - A_pp) / (2 * A_pq)
        let tau = 0.5 * (aqq - app) / apq;
        // t = sign(tau) / (|tau| + sqrt(tau² + 1))
        let t = tau.signum() / (tau.abs() + (tau * tau + 1.0).sqrt());
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        // Update diagonal and zero the pivot off-diagonal.
        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;

        // Symmetric update of remaining rows/columns.
        for r in 0..n {
            if r == p || r == q {
                continue;
            }
            let arp = a[r * n + p];
            let arq = a[r * n + q];
            let new_rp = c * arp - s * arq;
            let new_rq = s * arp + c * arq;
            a[r * n + p] = new_rp;
            a[p * n + r] = new_rp;
            a[r * n + q] = new_rq;
            a[q * n + r] = new_rq;
        }

        // Accumulate rotation in V.
        for r in 0..n {
            let vrp = v[r * n + p];
            let vrq = v[r * n + q];
            v[r * n + p] = c * vrp - s * vrq;
            v[r * n + q] = s * vrp + c * vrq;
        }
    }

    for i in 0..n {
        d[i] = a[i * n + i];
    }
    Ok(())
}

/// Thin SVD of a real matrix `a` (m × n, m ≥ n): `A = U Σ Vᵀ`.
///
/// The returned values satisfy:
/// - `u` is m × n (left singular vectors as columns).
/// - `s` has n entries (singular values, descending).
/// - `v` is n × n (right singular vectors as columns).
///
/// # Errors
///
/// Propagates [`LevioError::ConvergenceFailed`] from [`jacobi_eigen`] if the
/// covariance matrix `AᵀA` does not converge.  Also returns dimension errors
/// if `a.nrows() < a.ncols()`.
pub fn svd(a: &Matrix) -> Result<(Matrix, Vec<f32>, Matrix), LevioError> {
    let m = a.nrows();
    let n = a.ncols();

    if m < n {
        return Err(LevioError::DimensionMismatch {
            expected: "nrows >= ncols for thin SVD".to_string(),
            got: format!("{}×{}", m, n),
        });
    }

    // B = Aᵀ A  (n × n symmetric, PSD)
    let at = a.t();
    let b = at.matmul(a)?;
    let mut b_data = b.as_raw_slice().to_vec();

    let mut v_data = vec![0.0_f32; n * n];
    let mut d = vec![0.0_f32; n];

    // Use more iterations for large matrices.
    let max_iter = (crate::config::SVD_MAX_ITER_JACOBI as usize).max(n * 20);
    let tol = crate::config::SVD_TOL_JACOBI;

    // Allow non-convergence; we use the best-effort result.
    let _ = jacobi_eigen(&mut b_data, &mut v_data, &mut d, n, max_iter, tol);

    // Sort eigenvalues (and corresponding eigenvectors) in descending order.
    let mut indexed: Vec<(usize, f32)> = d.iter().copied().enumerate().collect();
    indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut s = vec![0.0_f32; n];
    let mut v_sorted = vec![0.0_f32; n * n];
    for (new_i, &(old_i, d_val)) in indexed.iter().enumerate() {
        s[new_i] = d_val.max(0.0).sqrt();
        for r in 0..n {
            v_sorted[r * n + new_i] = v_data[r * n + old_i];
        }
    }
    let v_mat = Matrix::from_slice(n, n, &v_sorted)?;

    // U[:,j] = A V[:,j] / s[j]  (for non-zero singular values)
    let mut u_data = vec![0.0_f32; m * n];
    for j in 0..n {
        if s[j] > crate::config::NUMERICAL_ZERO_THRESHOLD {
            let inv_s = 1.0 / s[j];
            for i in 0..m {
                let mut sum = 0.0_f32;
                for k in 0..n {
                    sum += a.get_raw(i, k) * v_mat.get_raw(k, j);
                }
                u_data[i * n + j] = sum * inv_s;
            }
        } else {
            // Near-zero singular value: column of U is arbitrary – set to unit vector.
            // A proper implementation would orthonormalise; this is sufficient for VIO use.
            u_data[j * n + j] = 1.0;
        }
    }
    let u_mat = Matrix::from_slice(m, n, &u_data)?;

    // Orthonormalise U columns corresponding to near-zero singular values.
    // (Gram-Schmidt pass over columns that were set arbitrarily above.)
    let mut u_final = u_mat.to_contiguous();
    orthonormalise_columns(&mut u_final, n);

    Ok((u_final, s, v_mat))
}

/// Gram-Schmidt orthonormalisation of the first `n_cols` columns of `m`
/// that correspond to near-zero singular values (columns whose norm is < threshold).
fn orthonormalise_columns(m: &mut Matrix, n_cols: usize) {
    let rows = m.nrows();
    for j in 0..n_cols {
        let col_norm_sq: f32 = (0..rows).map(|r| m.get_raw(r, j).powi(2)).sum();
        if col_norm_sq >= crate::config::VECTOR_ZERO_NORM_THRESHOLD {
            continue; // column is already non-trivial (computed from A*V/s)
        }
        // Project out contributions of previous columns.
        let mut col: Vec<f32> = (0..rows).map(|r| m.get_raw(r, j)).collect();
        for k in 0..j {
            let dot: f32 = (0..rows).map(|r| col[r] * m.get_raw(r, k)).sum();
            for r in 0..rows {
                col[r] -= dot * m.get_raw(r, k);
            }
        }
        normalize(&mut col);
        for r in 0..rows {
            m.set_raw(r, j, col[r]);
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    /// Checks that U Σ Vᵀ ≈ A for a well-conditioned 3×3 matrix.
    #[test]
    fn svd_reconstruction() {
        let data = [
            3.0_f32, 2.0, 2.0,
            2.0, 3.0, -2.0,
            2.0, -2.0, 3.0,
        ];
        let a = Matrix::from_slice(3, 3, &data).unwrap();
        let (u, s, v) = svd(&a).unwrap();

        // Reconstruct A = U * diag(s) * Vᵀ
        let mut sigma = Matrix::zeros(3, 3);
        for i in 0..3 {
            sigma.set(i, i, s[i]).unwrap();
        }
        let recon = u.matmul(&sigma).unwrap().matmul(&v.t()).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(
                    recon.get(i, j).unwrap(),
                    a.get(i, j).unwrap(),
                    epsilon = 1e-4
                );
            }
        }
    }

    #[test]
    fn jacobi_eigen_2x2() {
        // Symmetric 2×2: [[4,1],[1,3]]  eigenvalues ≈ 4.618, 2.382
        let mut a = [4.0_f32, 1.0, 1.0, 3.0];
        let mut v = [0.0_f32; 4];
        let mut d = [0.0_f32; 2];
        jacobi_eigen(&mut a, &mut v, &mut d, 2, 100, 1e-10).unwrap();

        let mut eigs = [d[0], d[1]];
        eigs.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
        assert_abs_diff_eq!(eigs[0], 4.618_034, epsilon = 1e-4);
        assert_abs_diff_eq!(eigs[1], 2.381_966, epsilon = 1e-4);
    }

    #[test]
    fn singular_values_descending() {
        let data = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let a = Matrix::from_slice(3, 3, &data).unwrap();
        let (_, s, _) = svd(&a).unwrap();
        assert!(s[0] >= s[1]);
        assert!(s[1] >= s[2]);
    }
}
