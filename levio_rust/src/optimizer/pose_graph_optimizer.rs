//! Windowed Gauss-Newton / Levenberg–Marquardt pose-graph optimizer.
//!
//! Jointly optimizes a sliding window of keyframe poses, 3-D landmarks,
//! reprojection residuals, and IMU preintegration factors.
//! Follows the formulation in the LEVIO paper (Section III-E).

#[cfg(not(feature = "std"))]
use crate::math::FloatExt as _;
use crate::config;
use crate::error::LevioError;
use crate::linalg::matrix::Matrix;
use crate::linalg::solver::{solve_linear_qr_scratch, QrScratch};
use crate::optimizer::imu_preintegration::{mat3_mul, mat3_vec, ImuFactorWithBias};
use crate::pose_graph::PoseGraph;
use crate::types::{CameraIntrinsics, Point2D, Point3D, Pose};

// ── Residual types ────────────────────────────────────────────────────────────

/// Reprojection residual: measured pixel − projected pixel.
#[derive(Debug, Clone, Copy)]
struct ReprojResidual {
    /// Residual in x (pixels).
    rx: f32,
    /// Residual in y (pixels).
    ry: f32,
}

// ── Optimizer ────────────────────────────────────────────────────────────────

/// Windowed Gauss-Newton / LM pose-graph optimizer.
#[derive(Debug, Clone)]
pub struct PoseGraphOptimizer {
    k: CameraIntrinsics,
    max_iters: u32,
    damping: f32,
    /// Reusable scratch buffers for the QR linear solve.
    qr_scratch: QrScratch,
    /// Scratch storage for the damped Hessian — avoids `h.clone()` each LM iteration.
    h_damped_data: Vec<f32>,
}

impl PoseGraphOptimizer {
    /// Creates a new optimizer with camera intrinsics and tuning parameters.
    #[must_use]
    pub fn new(k: CameraIntrinsics) -> Self {
        Self {
            k,
            max_iters: config::OPTIMIZER_MAX_ITERS,
            damping: config::LM_DAMPING,
            qr_scratch: QrScratch::new(),
            h_damped_data: Vec::new(),
        }
    }

    /// Sets the maximum number of Gauss-Newton iterations.
    pub fn set_max_iters(&mut self, iters: u32) {
        self.max_iters = iters;
    }

    /// Runs the optimizer on `graph`, updating keyframe poses and world points in-place.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the linear sub-problem cannot be solved.
    pub fn optimize(&mut self, graph: &mut PoseGraph) -> Result<f32, LevioError> {
        let n_poses = graph.keyframe_poses.len();
        let n_pts = graph.world_points.len();
        let state_dim = n_poses * config::POSE_DOF + n_pts * config::LANDMARK_DOF;

        // Allocate H and g once; zero-fill at the start of each iteration.
        let mut h = Matrix::zeros(state_dim, state_dim);
        let mut g = Matrix::zeros(state_dim, 1);
        let mut total_cost = 0.0_f32;

        for _iter in 0..self.max_iters {
            // Reset accumulators for this iteration.
            for v in h.as_raw_slice_mut() { *v = 0.0; }
            for v in g.as_raw_slice_mut() { *v = 0.0; }
            total_cost = self.fill_normal_equations(graph, &mut h, &mut g);

            // Damped normal equations: (H + λ I) δ = g
            // Build h_damped in the pre-allocated scratch Vec, then wrap zero-copy.
            let n = g.nrows();
            let n2 = n * n;
            if self.h_damped_data.len() < n2 { self.h_damped_data.resize(n2, 0.0); }
            self.h_damped_data[..n2].copy_from_slice(h.as_raw_slice());
            for i in 0..n {
                self.h_damped_data[i * n + i] *= 1.0 + self.damping;
            }
            // Truncate to exactly n2 elements: if state_dim shrank since the last call
            // (e.g. after keyframe eviction), the scratch Vec would be too large and
            // Matrix::from_vec would reject it.
            self.h_damped_data.truncate(n2);
            // Take the scratch Vec out temporarily so Matrix can own it without copying.
            let damped_vec = core::mem::take(&mut self.h_damped_data);
            let h_damped = Matrix::from_vec(n, n, damped_vec)?;

            // Solve for update Δ (QrScratch reuses r_data/bvec/hh_buf/x_data).
            let delta = solve_linear_qr_scratch(&h_damped, &g, &mut self.qr_scratch)?;
            // Restore the scratch buffer from h_damped (it was modified in-place by QR).
            self.h_damped_data = h_damped.into_data();

            // Apply update to poses and landmarks.
            self.apply_update(graph, &delta);

            // Check convergence.
            let update_norm: f32 = delta.as_raw_slice().iter().map(|v| v * v).sum::<f32>().sqrt();
            if update_norm < config::OPTIMIZER_CONVERGENCE_THRESHOLD {
                break;
            }
        }

        Ok(total_cost)
    }

    // ── Normal equations ──────────────────────────────────────────────────────

    fn fill_normal_equations(
        &self,
        graph: &PoseGraph,
        h: &mut Matrix,
        g: &mut Matrix,
    ) -> f32 {
        let n_poses = graph.keyframe_poses.len();
        let n_pts = graph.world_points.len();
        let mut total_cost = 0.0_f32;

        // Reprojection terms.
        for obs in &graph.observations {
            let pose_idx = usize::from(obs.pose_id);
            let wp_idx = usize::from(obs.wp_id);
            if pose_idx >= n_poses || wp_idx >= n_pts {
                continue;
            }
            let pose = &graph.keyframe_poses[pose_idx];
            let wp = &graph.world_points[wp_idx];
            let ip = &obs.keypoint;

            let (res, j_pose, j_point) =
                compute_reprojection_jacobian(wp, ip, pose, &self.k);
            let res_vec = [res.rx, res.ry];

            // Huber-robust weight.
            let e_norm = (res.rx * res.rx + res.ry * res.ry).sqrt();
            let w = huber_weight(e_norm, config::HUBER_DELTA);
            total_cost += w * (res.rx * res.rx + res.ry * res.ry);

            // Accumulate into H and g.
            let pose_offset = pose_idx * config::POSE_DOF;
            let pt_offset = n_poses * config::POSE_DOF + wp_idx * config::LANDMARK_DOF;
            accumulate_hessian(
                h, g,
                &j_pose, &j_point,
                &res_vec, w,
                pose_offset, pt_offset,
            );
        }

        // IMU factor terms (regularise pose estimates).
        for (i, factor) in graph.imu_factors.iter().enumerate() {
            if i + 1 >= n_poses {
                break;
            }
            let pose_offset_i = i * config::POSE_DOF;
            let pose_offset_j = (i + 1) * config::POSE_DOF;
            add_imu_regularisation(
                h, g,
                factor,
                &graph.keyframe_poses[i],
                &graph.keyframe_poses[i + 1],
                pose_offset_i, pose_offset_j,
            );
            total_cost += imu_factor_cost(factor, &graph.keyframe_poses[i], &graph.keyframe_poses[i + 1]);
        }

        total_cost
    }

    // ── Update application ────────────────────────────────────────────────────

    fn apply_update(&self, graph: &mut PoseGraph, delta: &Matrix) {
        let n_poses = graph.keyframe_poses.len();

        for (i, pose) in graph.keyframe_poses.iter_mut().enumerate() {
            let off = i * config::POSE_DOF;
            if off + config::POSE_DOF > delta.nrows() {
                break;
            }
            let dt = [
                delta.get_raw(off, 0),
                delta.get_raw(off + 1, 0),
                delta.get_raw(off + 2, 0),
            ];
            let dtheta = [
                delta.get_raw(off + 3, 0),
                delta.get_raw(off + 4, 0),
                delta.get_raw(off + 5, 0),
            ];
            apply_pose_update(pose, &dt, &dtheta);
        }

        for (j, pt) in graph.world_points.iter_mut().enumerate() {
            let off = n_poses * config::POSE_DOF + j * config::LANDMARK_DOF;
            if off + config::LANDMARK_DOF > delta.nrows() {
                break;
            }
            pt.x += delta.get_raw(off, 0);
            pt.y += delta.get_raw(off + 1, 0);
            pt.z += delta.get_raw(off + 2, 0);
        }
    }
}

// ── Per-residual Jacobians ────────────────────────────────────────────────────

/// Returns the reprojection residual and its Jacobians w.r.t.
/// pose (2×POSE_DOF) and point (2×LANDMARK_DOF).
#[inline]
fn compute_reprojection_jacobian(
    wp: &Point3D,
    ip: &Point2D,
    pose: &Pose,
    k: &CameraIntrinsics,
) -> (ReprojResidual, [[f32; config::POSE_DOF]; 2], [[f32; config::LANDMARK_DOF]; 2]) {
    let x = pose[0] * wp.x + pose[1] * wp.y + pose[2] * wp.z + pose[3];
    let y = pose[4] * wp.x + pose[5] * wp.y + pose[6] * wp.z + pose[7];
    let z = pose[8] * wp.x + pose[9] * wp.y + pose[10] * wp.z + pose[11];

    let z_inv = if z.abs() > config::NUMERICAL_ZERO_THRESHOLD { 1.0 / z } else { 0.0 };
    let z_inv2 = z_inv * z_inv;

    let px = k.fx * x * z_inv + k.cx;
    let py = k.fy * y * z_inv + k.cy;

    let res = ReprojResidual {
        rx: f32::from(ip.x) - px,
        ry: f32::from(ip.y) - py,
    };

    // Jacobian of pixel coords w.r.t. camera-frame point [x, y, z].
    // d(px)/d(xyz) = [fx/z, 0, -fx*x/z^2]
    // d(py)/d(xyz) = [0, fy/z, -fy*y/z^2]
    let dpx_dx = [k.fx * z_inv, 0.0, -k.fx * x * z_inv2];
    let dpy_dy = [0.0, k.fy * z_inv, -k.fy * y * z_inv2];

    // Jacobian of camera-frame point w.r.t. world point (= rotation matrix R).
    let r = [
        [pose[0], pose[1], pose[2]],
        [pose[4], pose[5], pose[6]],
        [pose[8], pose[9], pose[10]],
    ];

    // J_point (2×3): chain rule d(proj)/d(wp).
    // dpx_dx[1] = 0 and dpy_dy[0] = 0 are eliminated at compile time.
    let j_pt = [
        [
            dpx_dx[0] * r[0][0] + dpx_dx[2] * r[2][0],
            dpx_dx[0] * r[0][1] + dpx_dx[2] * r[2][1],
            dpx_dx[0] * r[0][2] + dpx_dx[2] * r[2][2],
        ],
        [
            dpy_dy[1] * r[1][0] + dpy_dy[2] * r[2][0],
            dpy_dy[1] * r[1][1] + dpy_dy[2] * r[2][1],
            dpy_dy[1] * r[1][2] + dpy_dy[2] * r[2][2],
        ],
    ];

    // J_pose (2×6): [d/dt | d/dtheta]
    // d(proj)/d(t)     = J_proj * I
    // d(proj)/d(theta) = J_proj * [-[x_cam]×]  (cross-product form, no array alloc)
    let j_pose_row = |proj_row: &[f32; config::LANDMARK_DOF]| -> [f32; config::POSE_DOF] {
        [
            proj_row[0],
            proj_row[1],
            proj_row[2],
            proj_row[2] * y - proj_row[1] * z,
            proj_row[0] * z - proj_row[2] * x,
            proj_row[1] * x - proj_row[0] * y,
        ]
    };

    let j_pose = [j_pose_row(&dpx_dx), j_pose_row(&dpy_dy)];

    (res, j_pose, j_pt)
}

/// # Safety
/// Caller must guarantee `pose_off + POSE_DOF - 1 < h.nrows()` and
/// `pt_off + LANDMARK_DOF - 1 < h.nrows()`.
/// `build_normal_equations` ensures this via the prior `pose_idx < n_poses` /
/// `wp_idx < n_pts` guards and the `state_dim` invariant.
#[inline]
fn accumulate_hessian(
    h: &mut Matrix,
    g: &mut Matrix,
    j_pose: &[[f32; config::POSE_DOF]; 2],
    j_pt: &[[f32; config::LANDMARK_DOF]; 2],
    residual: &[f32; 2],
    weight: f32,
    pose_off: usize,
    pt_off: usize,
) {
    // H += Jᵀ W J,  g += Jᵀ W r  (bounds already checked by caller)
    // Pose block (POSE_DOF × POSE_DOF).
    for i in 0..config::POSE_DOF {
        for j in 0..config::POSE_DOF {
            let val = h.get_raw(pose_off + i, pose_off + j)
                + weight * (j_pose[0][i] * j_pose[0][j] + j_pose[1][i] * j_pose[1][j]);
            h.set_raw(pose_off + i, pose_off + j, val);
        }
        let gv = g.get_raw(pose_off + i, 0)
            + weight * (j_pose[0][i] * residual[0] + j_pose[1][i] * residual[1]);
        g.set_raw(pose_off + i, 0, gv);
    }

    // Point block (LANDMARK_DOF × LANDMARK_DOF).
    for i in 0..config::LANDMARK_DOF {
        for j in 0..config::LANDMARK_DOF {
            let val = h.get_raw(pt_off + i, pt_off + j)
                + weight * (j_pt[0][i] * j_pt[0][j] + j_pt[1][i] * j_pt[1][j]);
            h.set_raw(pt_off + i, pt_off + j, val);
        }
        let gv = g.get_raw(pt_off + i, 0)
            + weight * (j_pt[0][i] * residual[0] + j_pt[1][i] * residual[1]);
        g.set_raw(pt_off + i, 0, gv);
    }

    // Off-diagonal pose–point block.
    for i in 0..config::POSE_DOF {
        for j in 0..config::LANDMARK_DOF {
            let v1 = h.get_raw(pose_off + i, pt_off + j)
                + weight * (j_pose[0][i] * j_pt[0][j] + j_pose[1][i] * j_pt[1][j]);
            h.set_raw(pose_off + i, pt_off + j, v1);
            h.set_raw(pt_off + j, pose_off + i, v1);
        }
    }
}

/// Returns `[rx, ry, rz]`: the IMU position residual `(p_j − p_i) − Δp`.
///
/// Shared by [`add_imu_regularisation`] and [`imu_factor_cost`] to avoid
/// duplicating the residual formula.
#[inline]
fn imu_position_residual(factor: &ImuFactorWithBias, pose_i: &Pose, pose_j: &Pose) -> [f32; 3] {
    let dp = factor.base.dp;
    [
        (pose_j[3]  - pose_i[3])  - dp.x,
        (pose_j[7]  - pose_i[7])  - dp.y,
        (pose_j[11] - pose_i[11]) - dp.z,
    ]
}

// Bounds are guaranteed by build_normal_equations:
//   off_i = i * POSE_DOF, off_j = (i+1) * POSE_DOF, both + 2 < state_dim.
// get_raw/set_raw bypass the checked API to avoid 12 redundant bounds checks
// per IMU factor per optimizer iteration.
#[inline]
fn add_imu_regularisation(
    h: &mut Matrix,
    g: &mut Matrix,
    factor: &ImuFactorWithBias,
    pose_i: &Pose,
    pose_j: &Pose,
    off_i: usize,
    off_j: usize,
) {
    let [rx, ry, rz] = imu_position_residual(factor, pose_i, pose_j);
    let w = config::IMU_POSITION_WEIGHT;

    // Diagonal contribution to translation DOFs.
    for k in 0..3 {
        let (ri, rj) = match k { 0 => (rx, -rx), 1 => (ry, -ry), _ => (rz, -rz) };
        h.set_raw(off_i + k, off_i + k, h.get_raw(off_i + k, off_i + k) + w);
        h.set_raw(off_j + k, off_j + k, h.get_raw(off_j + k, off_j + k) + w);
        g.set_raw(off_i + k, 0, g.get_raw(off_i + k, 0) + w * ri);
        g.set_raw(off_j + k, 0, g.get_raw(off_j + k, 0) + w * rj);
    }
}

fn imu_factor_cost(factor: &ImuFactorWithBias, pose_i: &Pose, pose_j: &Pose) -> f32 {
    let [rx, ry, rz] = imu_position_residual(factor, pose_i, pose_j);
    let w = config::IMU_POSITION_WEIGHT;
    w * (rx * rx + ry * ry + rz * rz)
}

// ── Pose update (SE3 retraction) ──────────────────────────────────────────────

fn apply_pose_update(pose: &mut Pose, dt: &[f32; 3], dtheta: &[f32; 3]) {
    use crate::optimizer::imu_preintegration::exp_so3;

    let d_rot = exp_so3(*dtheta);
    let r_old = [
        pose[0], pose[1], pose[2],
        pose[4], pose[5], pose[6],
        pose[8], pose[9], pose[10],
    ];
    let r_new = mat3_mul(&d_rot, &r_old);

    pose[0] = r_new[0]; pose[1] = r_new[1]; pose[2] = r_new[2];
    pose[4] = r_new[3]; pose[5] = r_new[4]; pose[6] = r_new[5];
    pose[8] = r_new[6]; pose[9] = r_new[7]; pose[10] = r_new[8];

    let t_old = [pose[3], pose[7], pose[11]];
    let d_t_world = mat3_vec(&d_rot, *dt);
    pose[3]  = t_old[0] + d_t_world[0];
    pose[7]  = t_old[1] + d_t_world[1];
    pose[11] = t_old[2] + d_t_world[2];
}

// ── Trait impls ───────────────────────────────────────────────────────────────

impl super::Optimizer for PoseGraphOptimizer {
    #[inline]
    fn optimize(&mut self, graph: &mut PoseGraph) -> Result<f32, LevioError> {
        PoseGraphOptimizer::optimize(self, graph)
    }
}

// ── Robust loss ───────────────────────────────────────────────────────────────

#[inline]
fn huber_weight(e: f32, delta: f32) -> f32 {
    if e <= delta { 1.0 } else { delta / e }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::identity_pose;
    use approx::assert_abs_diff_eq;

    #[test]
    fn huber_weight_at_threshold() {
        assert_abs_diff_eq!(huber_weight(1.0, 1.0), 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(huber_weight(2.0, 1.0), 0.5, epsilon = 1e-6);
    }

    #[test]
    fn apply_pose_update_zero_is_identity() {
        let mut pose = identity_pose();
        apply_pose_update(&mut pose, &[0.0; 3], &[0.0; 3]);
        let expected = identity_pose();
        for (a, b) in pose.iter().zip(expected.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-6);
        }
    }

    #[test]
    fn apply_pose_update_translation() {
        let mut pose = identity_pose();
        apply_pose_update(&mut pose, &[1.0, 0.0, 0.0], &[0.0; 3]);
        assert_abs_diff_eq!(pose[3], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(pose[7], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn optimizer_trait_static_dispatch() {
        use crate::optimizer::Optimizer;
        use crate::pose_graph::PoseGraph;
        use crate::types::{CameraIntrinsics, OrbFeatures};

        fn run<O: Optimizer>(opt: &mut O, graph: &mut PoseGraph) -> f32 {
            opt.optimize(graph).unwrap_or(0.0)
        }

        let k = CameraIntrinsics::default();
        let mut opt = PoseGraphOptimizer::new(k);
        let mut graph = PoseGraph::new();
        graph.add_first_keyframe(&OrbFeatures::default());
        let cost = run(&mut opt, &mut graph);
        // Empty graph: cost should be zero (no residuals).
        assert_abs_diff_eq!(cost, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn imu_position_weight_matches_formula() {
        // Verify that the precomputed constant equals the expected value.
        let expected = config::IMU_WEIGHT_SCALE
            / (config::ACCEL_NOISE_DENSITY * config::ACCEL_NOISE_DENSITY);
        assert_abs_diff_eq!(config::IMU_POSITION_WEIGHT, expected, epsilon = 1e-6);
    }
}
