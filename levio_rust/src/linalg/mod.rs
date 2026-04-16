//! Linear algebra primitives for the LEVIO pipeline.
//!
//! Provides a heap-allocated dynamic [`matrix::Matrix`] type, a Jacobi
//! [`svd`] decomposition, and direct linear system solvers.

pub mod matrix;
pub mod solver;
pub mod svd;

pub use matrix::{dot, normalize, Matrix};
