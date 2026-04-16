//! Linear algebra primitives for the LEVIO pipeline.
//!
//! Provides a heap-allocated dynamic [`matrix::Matrix`] type, a Jacobi
//! [`svd`] decomposition, and direct linear system solvers behind
//! static-dispatch traits for zero-overhead abstraction.

pub mod matrix;
pub mod solver;
pub mod svd;

pub use matrix::{dot, normalize, Matrix};
pub use solver::{solve_linear_gaussian, solve_linear_qr};

use crate::error::LevioError;
use crate::linalg::matrix::Matrix as Mat;

// ── Solver Traits ─────────────────────────────────────────────────────────────

/// Static-dispatch interface for square linear system solvers (`A x = b`).
pub trait SquareSolver {
    /// Solves `A x = b` for `x`.
    ///
    /// `a` (row-major, length `n*n`) is modified in-place during elimination.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if `A` is singular or dimensions are inconsistent.
    fn solve_square(a: &mut [f32], b: &[f32], x: &mut [f32], n: usize) -> Result<(), LevioError>;
}

/// Static-dispatch interface for overdetermined least-squares solvers (`A x ≈ b`).
pub trait LeastSquaresSolver {
    /// Solves `A x ≈ b` (m ≥ n) in a least-squares sense.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the system is singular or dimensions are inconsistent.
    fn solve_ls(a: &Mat, b: &Mat) -> Result<Mat, LevioError>;
}

// ── Concrete solver types ─────────────────────────────────────────────────────

/// Gaussian elimination with partial pivoting (square systems).
///
/// Zero-size type; all mutable state is passed explicitly via slice arguments.
pub struct GaussianSolver;

impl SquareSolver for GaussianSolver {
    #[inline]
    fn solve_square(a: &mut [f32], b: &[f32], x: &mut [f32], n: usize) -> Result<(), LevioError> {
        solve_linear_gaussian(a, b, x, n)
    }
}

/// Householder QR decomposition for (overdetermined) least-squares systems.
///
/// Zero-size type; all mutable state is passed explicitly via matrix arguments.
pub struct QrSolver;

impl LeastSquaresSolver for QrSolver {
    #[inline]
    fn solve_ls(a: &Mat, b: &Mat) -> Result<Mat, LevioError> {
        solve_linear_qr(a, b)
    }
}
