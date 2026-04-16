//! Heap-allocated, row-major 2-D floating-point matrix.

use crate::config;
use crate::error::LevioError;
use std::fmt;

/// A heap-allocated, row-major 2-D matrix of `f32` values.
///
/// Transposition is represented lazily via a flag so that `t()` is zero-copy.
/// Physical storage always uses the original `(phys_rows × phys_cols)` layout;
/// logical dimensions account for the transpose flag.
#[derive(Clone, PartialEq)]
pub struct Matrix {
    phys_rows: usize,
    phys_cols: usize,
    transposed: bool,
    data: Vec<f32>,
}

impl Matrix {
    // ── Constructors ──────────────────────────────────────────────────────────

    /// Creates a zero-initialised `rows × cols` matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            phys_rows: rows,
            phys_cols: cols,
            transposed: false,
            data: vec![0.0_f32; rows * cols],
        }
    }

    /// Creates an `n × n` identity matrix.
    #[must_use]
    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Constructs a matrix from a row-major slice.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError::DimensionMismatch`] if `data.len() != rows * cols`.
    pub fn from_slice(rows: usize, cols: usize, data: &[f32]) -> Result<Self, LevioError> {
        let expected = rows * cols;
        if data.len() != expected {
            return Err(LevioError::DimensionMismatch {
                expected: format!("{expected} elements ({rows}×{cols})"),
                got: format!("{} elements", data.len()),
            });
        }
        Ok(Self {
            phys_rows: rows,
            phys_cols: cols,
            transposed: false,
            data: data.to_vec(),
        })
    }

    // ── Dimensions ────────────────────────────────────────────────────────────

    /// Returns the logical number of rows (respects the transpose flag).
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        if self.transposed { self.phys_cols } else { self.phys_rows }
    }

    /// Returns the logical number of columns (respects the transpose flag).
    #[inline]
    #[must_use]
    pub fn ncols(&self) -> usize {
        if self.transposed { self.phys_rows } else { self.phys_cols }
    }

    // ── Element Access ────────────────────────────────────────────────────────

    /// Returns the element at logical `(row, col)`.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError::IndexOutOfBounds`] if the indices are out of range.
    pub fn get(&self, row: usize, col: usize) -> Result<f32, LevioError> {
        self.check_bounds(row, col)?;
        Ok(self.get_raw(row, col))
    }

    /// Sets the element at logical `(row, col)`.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError::IndexOutOfBounds`] if the indices are out of range.
    pub fn set(&mut self, row: usize, col: usize, value: f32) -> Result<(), LevioError> {
        self.check_bounds(row, col)?;
        self.set_raw(row, col, value);
        Ok(())
    }

    // ── Views & Copies ────────────────────────────────────────────────────────

    /// Returns a logically transposed view of this matrix.
    ///
    /// The data buffer is cloned; only the `transposed` flag is flipped so
    /// element access through [`get_raw`](Self::get_raw) is remapped without
    /// permuting elements.  Use [`to_contiguous`](Self::to_contiguous) to
    /// materialise the result into a fresh row-major layout.
    #[must_use]
    pub fn t(&self) -> Self {
        Self {
            phys_rows: self.phys_rows,
            phys_cols: self.phys_cols,
            transposed: !self.transposed,
            data: self.data.clone(),
        }
    }

    /// Materialises a logically-transposed matrix into a new contiguous row-major layout.
    ///
    /// If `self.transposed == false`, the data is already contiguous so this
    /// returns a clone without any element-by-element copying.
    #[must_use]
    pub fn to_contiguous(&self) -> Self {
        if self.transposed {
            let r = self.nrows();
            let c = self.ncols();
            let mut out = Self::zeros(r, c);
            for i in 0..r {
                for j in 0..c {
                    out.set_raw(i, j, self.get_raw(i, j));
                }
            }
            return out;
        }
        self.clone()
    }

    // ── In-Place Operations ───────────────────────────────────────────────────

    /// Multiplies every element by `scalar`.
    pub fn scale(&mut self, scalar: f32) {
        for v in &mut self.data {
            *v *= scalar;
        }
    }

    /// Sets every element to `value`.
    pub fn fill(&mut self, value: f32) {
        for v in &mut self.data {
            *v = value;
        }
    }

    // ── Norms & Scalar Quantities ─────────────────────────────────────────────

    /// Computes the Frobenius norm √(∑ aᵢⱼ²).
    #[must_use]
    pub fn frobenius_norm(&self) -> f32 {
        self.data.iter().map(|v| v * v).sum::<f32>().sqrt()
    }

    /// Computes the matrix determinant.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError::UnsupportedSize`] for any shape other than 2×2 or 3×3.
    pub fn determinant(&self) -> Result<f32, LevioError> {
        match (self.nrows(), self.ncols()) {
            (2, 2) => {
                let a = self.get_raw(0, 0);
                let b = self.get_raw(0, 1);
                let c = self.get_raw(1, 0);
                let d = self.get_raw(1, 1);
                Ok(a * d - b * c)
            }
            (3, 3) => {
                let a = self.get_raw(0, 0);
                let b = self.get_raw(0, 1);
                let c = self.get_raw(0, 2);
                let d = self.get_raw(1, 0);
                let e = self.get_raw(1, 1);
                let f = self.get_raw(1, 2);
                let g = self.get_raw(2, 0);
                let h = self.get_raw(2, 1);
                let i = self.get_raw(2, 2);
                Ok(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g))
            }
            (r, c) => Err(LevioError::UnsupportedSize { nrows: r, ncols: c }),
        }
    }

    // ── Matrix Arithmetic ─────────────────────────────────────────────────────

    /// Computes the matrix product `self × rhs`.
    ///
    /// Uses an i-k-j loop order with direct buffer access when both matrices
    /// are in contiguous row-major layout (the common case).  Falls back to the
    /// general `get_raw` path when either matrix carries a transpose flag.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError::DimensionMismatch`] if `self.ncols() != rhs.nrows()`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, LevioError> {
        if self.ncols() != rhs.nrows() {
            return Err(LevioError::DimensionMismatch {
                expected: format!("rhs.nrows == {}", self.ncols()),
                got: format!("{}", rhs.nrows()),
            });
        }
        let m = self.nrows();
        let k = self.ncols();
        let n = rhs.ncols();
        let mut out = Self::zeros(m, n);

        if !self.transposed && !rhs.transposed {
            // Fast path: A (m×k) × B (k×n), both row-major.
            // i-k-j loop order keeps all three inner accesses stride-1.
            let a = &self.data;
            let b = &rhs.data;
            let c = &mut out.data;
            for i in 0..m {
                for l in 0..k {
                    let a_il = a[i * k + l];
                    for j in 0..n {
                        c[i * n + j] += a_il * b[l * n + j];
                    }
                }
            }
        } else if !self.transposed && rhs.transposed {
            // Fast path: A (m×k) × Bᵀ where B is physically n×k (row-major).
            // result[i][j] = dot(row i of A, row j of B) — both rows are stride-1.
            // Covers: u·Wᵀ, V·Uᵀ, B·Aᵀ in SVD/essential/EPnP.
            let a = &self.data;
            let b = &rhs.data;      // physical layout: n rows × k cols
            let bk = rhs.phys_cols; // = k (original cols, now inner dimension)
            let c = &mut out.data;
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0_f32;
                    for l in 0..k {
                        sum += a[i * k + l] * b[j * bk + l];
                    }
                    c[i * n + j] = sum;
                }
            }
        } else {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0_f32;
                    for l in 0..k {
                        sum += self.get_raw(i, l) * rhs.get_raw(l, j);
                    }
                    out.set_raw(i, j, sum);
                }
            }
        }
        Ok(out)
    }

    /// Computes `Aᵀ A` directly, exploiting the symmetry of the result.
    ///
    /// Equivalent to `self.t().matmul(self)` but:
    /// - avoids allocating a transposed copy of `self`
    /// - only computes the upper triangle then mirrors it (~half the work)
    #[must_use]
    pub fn ata(&self) -> Self {
        let n = self.ncols();
        let data = self.ata_inner();
        Self { phys_rows: n, phys_cols: n, transposed: false, data }
    }

    /// Like [`ata`](Self::ata) but returns the underlying `Vec<f32>` directly.
    ///
    /// Used by callers (Jacobi SVD, EPnP) that need a mutable flat buffer to
    /// pass to in-place linear algebra routines, saving one extra clone.
    pub(crate) fn ata_data(&self) -> Vec<f32> {
        self.ata_inner()
    }

    #[inline]
    fn ata_inner(&self) -> Vec<f32> {
        let m = self.nrows();
        let n = self.ncols();
        let mut data = vec![0.0_f32; n * n];
        if self.transposed {
            for i in 0..n {
                for j in i..n {
                    let s: f32 = (0..m).map(|k| self.get_raw(k, i) * self.get_raw(k, j)).sum();
                    data[i * n + j] = s;
                    data[j * n + i] = s;
                }
            }
        } else {
            // Fast path: logical layout matches physical (row-major), so direct
            // slice indexing replaces two get_raw branches per inner iteration.
            let nc = self.phys_cols; // == n when !transposed
            for i in 0..n {
                for j in i..n {
                    let mut s = 0.0_f32;
                    for k in 0..m {
                        s += self.data[k * nc + i] * self.data[k * nc + j];
                    }
                    data[i * n + j] = s;
                    data[j * n + i] = s;
                }
            }
        }
        data
    }

    /// Multiplies `self` (m×n) by column vector `b` (n), returning an m-vector.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError::DimensionMismatch`] if `b.len() != self.ncols()`.
    pub fn matvec(&self, b: &[f32]) -> Result<Vec<f32>, LevioError> {
        if b.len() != self.ncols() {
            return Err(LevioError::DimensionMismatch {
                expected: format!("b.len == {}", self.ncols()),
                got: format!("{}", b.len()),
            });
        }
        let m = self.nrows();
        let k = self.ncols();
        let mut out = vec![0.0_f32; m];
        if self.transposed {
            for i in 0..m {
                let mut sum = 0.0_f32;
                for j in 0..k {
                    sum += self.get_raw(i, j) * b[j];
                }
                out[i] = sum;
            }
        } else {
            // Fast path: direct slice access, no get_raw branch per element.
            let data = &self.data;
            for i in 0..m {
                let mut sum = 0.0_f32;
                for j in 0..k {
                    sum += data[i * k + j] * b[j];
                }
                out[i] = sum;
            }
        }
        Ok(out)
    }

    /// Computes the inverse of a 3×3 matrix using cofactor expansion.
    ///
    /// # Errors
    ///
    /// - [`LevioError::UnsupportedSize`] if the matrix is not 3×3.
    /// - [`LevioError::SingularMatrix`] if the determinant is below `NUMERICAL_ZERO_THRESHOLD`.
    pub fn inv3x3(&self) -> Result<Self, LevioError> {
        if self.nrows() != 3 || self.ncols() != 3 {
            return Err(LevioError::UnsupportedSize {
                nrows: self.nrows(),
                ncols: self.ncols(),
            });
        }

        let a = self.get_raw(0, 0);
        let b = self.get_raw(0, 1);
        let c = self.get_raw(0, 2);
        let d = self.get_raw(1, 0);
        let e = self.get_raw(1, 1);
        let f = self.get_raw(1, 2);
        let g = self.get_raw(2, 0);
        let h = self.get_raw(2, 1);
        let i = self.get_raw(2, 2);

        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);

        if det.abs() < config::NUMERICAL_ZERO_THRESHOLD {
            return Err(LevioError::SingularMatrix);
        }

        let inv_det = 1.0 / det;
        let data = [
            (e * i - f * h) * inv_det,  (c * h - b * i) * inv_det,  (b * f - c * e) * inv_det,
            (f * g - d * i) * inv_det,  (a * i - c * g) * inv_det,  (c * d - a * f) * inv_det,
            (d * h - e * g) * inv_det,  (b * g - a * h) * inv_det,  (a * e - b * d) * inv_det,
        ];
        Self::from_slice(3, 3, &data)
    }

    // ── Raw Data Access ───────────────────────────────────────────────────────

    /// Returns the underlying physical data buffer (row-major, pre-transpose).
    ///
    /// Note: if `self.transposed == true` this slice is NOT in logical row-major order.
    /// Use [`to_contiguous`](Self::to_contiguous) to get a logically ordered copy.
    #[must_use]
    pub fn as_raw_slice(&self) -> &[f32] {
        &self.data
    }

    /// Returns a mutable reference to the underlying physical data buffer.
    #[must_use]
    pub fn as_raw_slice_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    // ── Private Helpers ───────────────────────────────────────────────────────

    /// Unchecked element access at logical `(row, col)`.
    ///
    /// Physical indexing when transposed:
    /// logical(r,c) → physical(c,r) → `data[c * phys_cols + r]`
    #[inline]
    pub(crate) fn get_raw(&self, row: usize, col: usize) -> f32 {
        if self.transposed {
            self.data[col * self.phys_cols + row]
        } else {
            self.data[row * self.phys_cols + col]
        }
    }

    #[inline]
    pub(crate) fn set_raw(&mut self, row: usize, col: usize, value: f32) {
        if self.transposed {
            self.data[col * self.phys_cols + row] = value;
        } else {
            self.data[row * self.phys_cols + col] = value;
        }
    }

    fn check_bounds(&self, row: usize, col: usize) -> Result<(), LevioError> {
        let nr = self.nrows();
        let nc = self.ncols();
        if row >= nr || col >= nc {
            Err(LevioError::IndexOutOfBounds { row, col, nrows: nr, ncols: nc })
        } else {
            Ok(())
        }
    }
}

impl fmt::Debug for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Matrix({}×{}{})",
            self.nrows(),
            self.ncols(),
            if self.transposed { "ᵀ" } else { "" }
        )
    }
}

impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in 0..self.nrows() {
            write!(f, "[")?;
            for c in 0..self.ncols() {
                if c > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{:8.4}", self.get_raw(r, c))?;
            }
            writeln!(f, "]")?;
        }
        Ok(())
    }
}

// ── Free Functions ────────────────────────────────────────────────────────────

/// Computes the dot product of two equal-length slices.
///
/// # Errors
///
/// Returns [`LevioError::DimensionMismatch`] if `a.len() != b.len()`.
pub fn dot(a: &[f32], b: &[f32]) -> Result<f32, LevioError> {
    if a.len() != b.len() {
        return Err(LevioError::DimensionMismatch {
            expected: format!("{} elements", a.len()),
            got: format!("{} elements", b.len()),
        });
    }
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum())
}

/// Normalises slice `v` to unit length in-place.
///
/// No-op if the squared norm is below [`config::VECTOR_ZERO_NORM_THRESHOLD`].
pub fn normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq < config::VECTOR_ZERO_NORM_THRESHOLD {
        return;
    }
    let inv = 1.0 / norm_sq.sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn zeros_and_eye() {
        let z = Matrix::zeros(3, 3);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(z.get_raw(i, j), 0.0);
            }
        }
        let id = Matrix::eye(3);
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(id.get_raw(i, j), if i == j { 1.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn transpose_view() {
        let m = Matrix::from_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let mt = m.t();
        assert_eq!(mt.nrows(), 3);
        assert_eq!(mt.ncols(), 2);
        // m[0][1] == 2.0 should equal mt[1][0]
        assert_abs_diff_eq!(mt.get(1, 0).unwrap(), 2.0, epsilon = 1e-6);
        assert_abs_diff_eq!(mt.get(2, 1).unwrap(), 6.0, epsilon = 1e-6);
    }

    #[test]
    fn matmul_identity() {
        let a = Matrix::from_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let id = Matrix::eye(2);
        let c = a.matmul(&id).unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert_abs_diff_eq!(c.get(i, j).unwrap(), a.get(i, j).unwrap(), epsilon = 1e-6);
            }
        }
    }

    #[test]
    fn matmul_2x2() {
        // [[1,2],[3,4]] * [[5,6],[7,8]] = [[19,22],[43,50]]
        let a = Matrix::from_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Matrix::from_slice(2, 2, &[5.0, 6.0, 7.0, 8.0]).unwrap();
        let c = a.matmul(&b).unwrap();
        assert_abs_diff_eq!(c.get(0, 0).unwrap(), 19.0, epsilon = 1e-5);
        assert_abs_diff_eq!(c.get(0, 1).unwrap(), 22.0, epsilon = 1e-5);
        assert_abs_diff_eq!(c.get(1, 0).unwrap(), 43.0, epsilon = 1e-5);
        assert_abs_diff_eq!(c.get(1, 1).unwrap(), 50.0, epsilon = 1e-5);
    }

    #[test]
    fn inv3x3_identity() {
        let id = Matrix::eye(3);
        let inv = id.inv3x3().unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(
                    inv.get(i, j).unwrap(),
                    if i == j { 1.0 } else { 0.0 },
                    epsilon = 1e-6
                );
            }
        }
    }

    #[test]
    fn inv3x3_roundtrip() {
        let data = [2.0_f32, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
        let m = Matrix::from_slice(3, 3, &data).unwrap();
        let inv = m.inv3x3().unwrap();
        let prod = m.matmul(&inv).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(
                    prod.get(i, j).unwrap(),
                    if i == j { 1.0 } else { 0.0 },
                    epsilon = 1e-5
                );
            }
        }
    }

    #[test]
    fn determinant_3x3() {
        // det([[1,2,3],[4,5,6],[7,8,9]]) = 0  (singular)
        let m = Matrix::from_slice(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();
        assert_abs_diff_eq!(m.determinant().unwrap(), 0.0, epsilon = 1e-4);
    }

    #[test]
    fn frobenius_norm() {
        let m = Matrix::from_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        // sqrt(1+4+9+16) = sqrt(30)
        assert_abs_diff_eq!(m.frobenius_norm(), 30.0_f32.sqrt(), epsilon = 1e-5);
    }

    #[test]
    fn normalize_vec() {
        let mut v = vec![3.0_f32, 4.0];
        normalize(&mut v);
        assert_abs_diff_eq!(v[0], 0.6, epsilon = 1e-6);
        assert_abs_diff_eq!(v[1], 0.8, epsilon = 1e-6);
    }

    #[test]
    fn dot_product() {
        let a = [1.0_f32, 2.0, 3.0];
        let b = [4.0_f32, 5.0, 6.0];
        assert_abs_diff_eq!(dot(&a, &b).unwrap(), 32.0, epsilon = 1e-6);
    }
}
