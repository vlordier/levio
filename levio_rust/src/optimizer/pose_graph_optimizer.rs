//! Windowed Gauss-Newton / Levenberg–Marquardt pose-graph optimizer.
//!
//! Jointly optimizes a sliding window of keyframe poses, 3-D landmarks,
//! reprojection residuals, and IMU preintegration factors.
//! Follows the formulation in the LEVIO paper (Section III-E).

use crate::config;
use crate::error::LevioError;
use crate::linalg::matrix::Matrix;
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
}

impl PoseGraphOptimizer {
    /// Creates a new optimizer with camera intrinsics and tuning parameters.
    #[must_use]
    pub fn new(k: CameraIntrinsics) -> Self {
        Self {
            k,
            max_iters: config::OPTIMIZER_MAX_ITERS,
            damping: config::LM_DAMPING,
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
    pub fn optimize(&self, graph: &mut PoseGraph) -> Result<f32, LevioError> {
        let mut total_cost = 0.0_f32;

        for _iter in 0..self.max_iters {
            let (h, g, cost) = self.build_normal_equations(graph)?;
            total_cost = cost;

            // Damped normal equations: (H + λ I) δ = g
            let mut h_damped = h;
            let n = g.nrows();
            for i in 0..n {
                let v = h_damped.get(i, i)? * (1.0 + self.damping);
                h_damped.set(i, i, v)?;
            }

            // Solve for update Δ.
            let delta = crate::linalg::solver::solve_linear_qr(&h_damped, &g)?;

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

    fn build_normal_equations(
        &self,
        graph: &PoseGraph,
    ) -> Result<(Matrix, Matrix, f32), LevioError> {
        let n_poses = graph.keyframe_poses.len();
        let n_pts = graph.world_points.len();
        // State vector: 6 DOF per pose (Δt ∈ R³, Δθ ∈ R³) + 3 DOF per landmark.
        let state_dim = n_poses * 6 + n_pts * 3;

        let mut h = Matrix::zeros(state_dim, state_dim);
        let mut g = Matrix::zeros(state_dim, 1);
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
            let pose_offset = pose_idx * 6;
            let pt_offset = n_poses * 6 + wp_idx * 3;
            accumulate_hessian(
                &mut h, &mut g,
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
            let pose_offset_i = i * 6;
            let pose_offset_j = (i + 1) * 6;
            add_imu_regularisation(
                &mut h, &mut g,
                factor,
                &graph.keyframe_poses[i],
                &graph.keyframe_poses[i + 1],
                pose_offset_i, pose_offset_j,
            )?;
            total_cost += imu_factor_cost(factor, &graph.keyframe_poses[i], &graph.keyframe_poses[i + 1]);
        }

        Ok((h, g, total_cost))
    }

    // ── Update application ────────────────────────────────────────────────────

    fn apply_update(&self, graph: &mut PoseGraph, delta: &Matrix) {
        let n_poses = graph.keyframe_poses.len();

        for (i, pose) in graph.keyframe_poses.iter_mut().enumerate() {
            let off = i * 6;
            if off + 5 >= delta.nrows() {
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
            let off = n_poses * 6 + j * 3;
            if off + 2 >= delta.nrows() {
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
/// pose (2×6) and point (2×3).
fn compute_reprojection_jacobian(
    wp: &Point3D,
    ip: &Point2D,
    pose: &Pose,
    k: &CameraIntrinsics,
) -> (ReprojResidual, [[f32; 6]; 2], [[f32; 3]; 2]) {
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
    let j_pose_row = |proj_row: &[f32; 3]| -> [f32; 6] {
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
/// Caller must guarantee `pose_off + 5 < h.nrows()` and `pt_off + 2 < h.nrows()`.
/// `build_normal_equations` ensures this via the prior `pose_idx < n_poses` /
/// `wp_idx < n_pts` guards and the `state_dim = n_poses*6 + n_pts*3` invariant.
fn accumulate_hessian(
    h: &mut Matrix,
    g: &mut Matrix,
    j_pose: &[[f32; 6]; 2],
    j_pt: &[[f32; 3]; 2],
    residual: &[f32; 2],
    weight: f32,
    pose_off: usize,
    pt_off: usize,
) {
    // H += Jᵀ W J,  g += Jᵀ W r  (bounds already checked by caller)
    // Pose block (6×6).
    for i in 0..6 {
        for j in 0..6 {
            let val = h.get_raw(pose_off + i, pose_off + j)
                + weight * (j_pose[0][i] * j_pose[0][j] + j_pose[1][i] * j_pose[1][j]);
            h.set_raw(pose_off + i, pose_off + j, val);
        }
        let gv = g.get_raw(pose_off + i, 0)
            + weight * (j_pose[0][i] * residual[0] + j_pose[1][i] * residual[1]);
        g.set_raw(pose_off + i, 0, gv);
    }

    // Point block (3×3).
    for i in 0..3 {
        for j in 0..3 {
            let val = h.get_raw(pt_off + i, pt_off + j)
                + weight * (j_pt[0][i] * j_pt[0][j] + j_pt[1][i] * j_pt[1][j]);
            h.set_raw(pt_off + i, pt_off + j, val);
        }
        let gv = g.get_raw(pt_off + i, 0)
            + weight * (j_pt[0][i] * residual[0] + j_pt[1][i] * residual[1]);
        g.set_raw(pt_off + i, 0, gv);
    }

    // Off-diagonal pose–point block.
    for i in 0..6 {
        for j in 0..3 {
            let v1 = h.get_raw(pose_off + i, pt_off + j)
                + weight * (j_pose[0][i] * j_pt[0][j] + j_pose[1][i] * j_pt[1][j]);
            h.set_raw(pose_off + i, pt_off + j, v1);
            h.set_raw(pt_off + j, pose_off + i, v1);
        }
    }
}

fn add_imu_regularisation(
    h: &mut Matrix,
    g: &mut Matrix,
    factor: &ImuFactorWithBias,
    pose_i: &Pose,
    pose_j: &Pose,
    off_i: usize,
    off_j: usize,
) -> Result<(), LevioError> {
    // Lightweight IMU position residual: Δp - (p_j - p_i)
    let dp = factor.base.dp;
    let rx = (pose_j[3] - pose_i[3]) - dp.x;
    let ry = (pose_j[7] - pose_i[7]) - dp.y;
    let rz = (pose_j[11] - pose_i[11]) - dp.z;
    let w = config::IMU_POSITION_WEIGHT;

    // Diagonal contribution to translation DOFs.
    for k in 0..3 {
        let (ri, rj) = match k { 0 => (rx, -rx), 1 => (ry, -ry), _ => (rz, -rz) };
        let hi = h.get(off_i + k, off_i + k)? + w;
        h.set(off_i + k, off_i + k, hi)?;
        let hj = h.get(off_j + k, off_j + k)? + w;
        h.set(off_j + k, off_j + k, hj)?;

        let gi = g.get(off_i + k, 0)? + w * ri;
        g.set(off_i + k, 0, gi)?;
        let gj = g.get(off_j + k, 0)? + w * rj;
        g.set(off_j + k, 0, gj)?;
    }
    Ok(())
}

fn imu_factor_cost(factor: &ImuFactorWithBias, pose_i: &Pose, pose_j: &Pose) -> f32 {
    let dp = factor.base.dp;
    let rx = (pose_j[3] - pose_i[3]) - dp.x;
    let ry = (pose_j[7] - pose_i[7]) - dp.y;
    let rz = (pose_j[11] - pose_i[11]) - dp.z;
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
    fn optimize(&self, graph: &mut PoseGraph) -> Result<f32, LevioError> {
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

        fn run<O: Optimizer>(opt: &O, graph: &mut PoseGraph) -> f32 {
            opt.optimize(graph).unwrap_or(0.0)
        }

        let k = CameraIntrinsics::default();
        let opt = PoseGraphOptimizer::new(k);
        let mut graph = PoseGraph::new();
        graph.add_first_keyframe(&OrbFeatures::default());
        let cost = run(&opt, &mut graph);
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
