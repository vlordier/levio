//! IMU preintegration and windowed pose-graph optimizer.

pub mod imu_preintegration;
pub mod pose_graph_optimizer;

pub use imu_preintegration::ImuPreintegrator;
pub use pose_graph_optimizer::PoseGraphOptimizer;

use crate::error::LevioError;
use crate::optimizer::imu_preintegration::ImuFactorWithBias;
use crate::pose_graph::PoseGraph;
use crate::types::ImuMeasurement;

// ── Traits ────────────────────────────────────────────────────────────────────

/// Static-dispatch interface for windowed pose-graph optimizers.
///
/// `&mut self` allows implementations to reuse pre-allocated scratch buffers
/// (e.g. QR solver working memory) across calls without exposing them to the caller.
pub trait Optimizer {
    /// Runs one optimization pass on `graph`, returning the total weighted cost.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the underlying linear sub-problem cannot be solved.
    fn optimize(&mut self, graph: &mut PoseGraph) -> Result<f32, LevioError>;
}

/// Static-dispatch interface for IMU preintegrators.
///
/// Implementations accumulate measurements between two keyframes and expose
/// an `extract_and_reset` method to consume the accumulated factor.
pub trait Preintegrator {
    /// Integrates a batch of IMU measurements into the accumulated factor.
    fn process(&mut self, measurements: &[ImuMeasurement]);
    /// Returns the accumulated [`ImuFactorWithBias`] and resets for the next interval.
    fn extract_and_reset(&mut self) -> ImuFactorWithBias;
    /// Discards the current accumulated state without returning it.
    fn reset(&mut self);
}
