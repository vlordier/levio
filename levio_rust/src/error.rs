//! Error types for the LEVIO library.

#[cfg(not(feature = "std"))]
use alloc::string::String;
use thiserror::Error;

/// All errors that can arise within the LEVIO VIO pipeline.
#[derive(Debug, Error, PartialEq, Clone)]
pub enum LevioError {
    /// A matrix operation received incompatible dimensions.
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch {
        /// Human-readable description of the expected size/shape.
        expected: String,
        /// Human-readable description of the actual size/shape received.
        got: String,
    },

    /// A matrix inverse or solve operation encountered a numerically singular matrix.
    #[error("singular or near-singular matrix")]
    SingularMatrix,

    /// A RANSAC routine did not find enough inliers to produce a valid solution.
    #[error("RANSAC failed: insufficient inliers ({inliers} / {needed})")]
    RansacFailed {
        /// Number of inliers found in the best hypothesis.
        inliers: usize,
        /// Minimum inliers required for a valid solution.
        needed: usize,
    },

    /// Fewer correspondences were provided than the algorithm requires.
    #[error("insufficient correspondences: need {needed}, got {got}")]
    InsufficientCorrespondences {
        /// Minimum number of correspondences required.
        needed: usize,
        /// Number of correspondences provided.
        got: usize,
    },

    /// An index exceeded the valid range of a matrix or buffer.
    #[error("index out of bounds: ({row}, {col}) in a {nrows}×{ncols} matrix")]
    IndexOutOfBounds {
        /// Row index that was out of range.
        row: usize,
        /// Column index that was out of range.
        col: usize,
        /// Number of rows in the matrix.
        nrows: usize,
        /// Number of columns in the matrix.
        ncols: usize,
    },

    /// An operation is not defined for the given matrix shape.
    #[error("unsupported matrix size {nrows}×{ncols} for this operation")]
    UnsupportedSize {
        /// Number of rows.
        nrows: usize,
        /// Number of columns.
        ncols: usize,
    },

    /// An iterative algorithm did not converge within the allowed iteration budget.
    #[error("convergence failure after {iterations} iterations")]
    ConvergenceFailed {
        /// Number of iterations performed before giving up.
        iterations: usize,
    },

    /// An image pixel access would fall outside the image boundary.
    #[error("pixel access out of image bounds: ({x}, {y}) in {w}×{h}")]
    PixelOutOfBounds {
        /// Pixel x coordinate.
        x: i32,
        /// Pixel y coordinate.
        y: i32,
        /// Image width.
        w: u16,
        /// Image height.
        h: u16,
    },

    /// The work memory buffer is too small for the requested allocation.
    #[error("work memory exhausted: requested {requested} bytes, available {available}")]
    WorkMemoryExhausted {
        /// Bytes requested.
        requested: usize,
        /// Bytes actually available.
        available: usize,
    },

    /// A triangulated point has negative depth (behind one or both cameras).
    #[error("triangulated point is behind the camera (negative depth)")]
    NegativeDepth,
}
