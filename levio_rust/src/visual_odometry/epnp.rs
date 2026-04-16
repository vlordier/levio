//! EPnP (Efficient Perspective-n-Point) pose estimation with RANSAC.
//!
//! Implements the algorithm by Lepetit, Moreno-Noguer & Fua (2009) following
//! the same structure as the C GAP9 port.  Supports single-core execution;
//! the multi-core path from `orb_gap.c` is left for future work.

use crate::config;
use crate::error::LevioError;
use crate::linalg::matrix::Matrix;
use crate::linalg::svd;

// ── Module-level constants ─────────────────────────────────────────────────────

/// Number of EPnP control points (one centroid + 3 principal-axis points).
const EPNP_CTRL_PTS: usize = 4;
/// Degrees of freedom in the EPnP null-space basis (control_pts × 3 coordinates).
const EPNP_DOF: usize = EPNP_CTRL_PTS * 3;
use crate::types::{CameraIntrinsics, FeatureMatch, OrbFeatures, Point2D, Point3D, Pose};

/// Pose estimate returned by the EPnP RANSAC solver.
#[derive(Debug, Clone)]
pub struct EpnpResult {
    /// Estimated camera pose (4×4 SE(3), world→camera).
    pub pose: Pose,
    /// Mean reprojection error over inlier correspondences (pixels).
    pub reprojection_error: f32,
    /// Number of inlier correspondences.
    pub inlier_count: usize,
    /// Per-match inlier mask.
    pub inlier_mask: Vec<bool>,
}

/// Estimates camera pose from 3-D/2-D correspondences using RANSAC + EPnP.
///
/// `world_pts[i]` corresponds to the pixel `image_pts[i]`.
///
/// # Errors
///
/// - [`LevioError::InsufficientCorrespondences`] if fewer than 6 points are given.
/// - [`LevioError::RansacFailed`] if no hypothesis achieves [`config::MIN_MATCHES_EPNP`] inliers.
pub fn ransac_epnp(
    world_pts: &[Point3D],
    image_pts: &[Point2D],
    k: &CameraIntrinsics,
    iters: u16,
    rng_seed: u32,
) -> Result<EpnpResult, LevioError> {
    let n = world_pts.len();
    if n < config::EPNP_SAMPLE_SIZE {
        return Err(LevioError::InsufficientCorrespondences { needed: config::EPNP_SAMPLE_SIZE, got: n });
    }
    if image_pts.len() != n {
        return Err(LevioError::DimensionMismatch {
            expected: format!("{n} image points"),
            got: format!("{}", image_pts.len()),
        });
    }

    let mut rng = SimpleRng::new(rng_seed);
    let thresh_sq = config::EPNP_INLIER_THRESHOLD_SQ;

    // Pre-allocate all per-iteration buffers once to avoid heap churn in the
    // hot RANSAC loop (64 iters × 3 Vecs = 192+ allocations eliminated).
    let mut pool: Vec<usize> = (0..n).collect();
    let mut s_world = Vec::with_capacity(config::EPNP_SAMPLE_SIZE);
    let mut s_img   = Vec::with_capacity(config::EPNP_SAMPLE_SIZE);
    let mut mask      = vec![false; n];
    let mut best_mask = vec![false; n];
    let mut best_pose = crate::types::identity_pose();
    let mut best_err  = f32::MAX;
    let mut best_inliers = 0_usize;
    let mut found_any = false;

    for _ in 0..iters {
        // Fisher-Yates partial shuffle: reset pool then shuffle first EPNP_SAMPLE_SIZE slots.
        for (i, v) in pool.iter_mut().enumerate() { *v = i; }
        for slot in 0..config::EPNP_SAMPLE_SIZE {
            let remaining = n - slot;
            let idx = slot + rng.next_usize() % remaining;
            pool.swap(slot, idx);
        }

        s_world.clear();
        s_world.extend(pool[..config::EPNP_SAMPLE_SIZE].iter().map(|&i| world_pts[i]));
        s_img.clear();
        s_img.extend(pool[..config::EPNP_SAMPLE_SIZE].iter().map(|&i| image_pts[i]));

        let pose = match epnp_solve(&s_world, &s_img, k) {
            Ok(p) => p,
            Err(_) => continue,
        };

        // Score: fill mask in-place.
        for ((m, wp), ip) in mask.iter_mut().zip(world_pts.iter()).zip(image_pts.iter()) {
            *m = reprojection_error_sq(wp, ip, &pose, k) < thresh_sq;
        }
        let inliers = mask.iter().filter(|&&b| b).count();

        if !found_any || inliers > best_inliers {
            best_inliers = inliers;
            best_pose    = pose;
            best_err     = mean_reprojection_error(world_pts, image_pts, &pose, k, &mask);
            best_mask.copy_from_slice(&mask);
            found_any = true;
        }
    }

    if !found_any {
        return Err(LevioError::RansacFailed {
            inliers: 0,
            needed: usize::from(config::MIN_MATCHES_EPNP),
        });
    }

    if best_inliers < usize::from(config::MIN_MATCHES_EPNP) {
        return Err(LevioError::RansacFailed {
            inliers: best_inliers,
            needed: usize::from(config::MIN_MATCHES_EPNP),
        });
    }

    Ok(EpnpResult {
        pose: best_pose,
        reprojection_error: best_err,
        inlier_count: best_inliers,
        inlier_mask: best_mask,
    })
}

// ── Core EPnP solver ──────────────────────────────────────────────────────────

/// Solves EPnP for a minimal set of correspondences, returning a 4×4 SE(3) pose.
///
/// # Errors
///
/// Propagates numerical failures from linear algebra routines.
fn epnp_solve(
    world_pts: &[Point3D],
    image_pts: &[Point2D],
    k: &CameraIntrinsics,
) -> Result<Pose, LevioError> {
    let n = world_pts.len();

    // ── Step 1: Control points ───────────────────────────────────────────────
    //
    // c₀ = centroid, c₁..c₃ = principal axes scaled by sqrt(eigenvalue).

    let (centroid, ctrl) = compute_control_points(world_pts);

    // ── Step 2: Barycentric coordinates ─────────────────────────────────────

    let alphas = compute_barycentrics(world_pts, &centroid, &ctrl)?;

    // ── Step 3: Build 2n×12 DLT matrix M ────────────────────────────────────

    let m = build_m_matrix(image_pts, &alphas, k, n)?;

    // ── Step 4: Null space of MᵀM ────────────────────────────────────────────

    let mut mtm_data = m.ata_data(); // AᵀA in one pass, no transpose allocation
    let mut v_dof = vec![0.0_f32; EPNP_DOF * EPNP_DOF];
    let mut d_dof = vec![0.0_f32; EPNP_DOF];
    let max_iter = EPNP_DOF * config::SVD_JACOBI_N_FACTOR;
    let _ = svd::jacobi_eigen(&mut mtm_data, &mut v_dof, &mut d_dof, EPNP_DOF, max_iter, config::SVD_TOL_JACOBI);

    // Eigenvector for smallest eigenvalue = null vector.
    let min_idx = d_dof.iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map_or(EPNP_DOF - 1, |(i, _)| i);

    // Camera control points: [x,y,z] for each of EPNP_CTRL_PTS control points.
    let mut c_cam = [[0.0_f32; 3]; EPNP_CTRL_PTS];
    for j in 0..EPNP_CTRL_PTS {
        for coord in 0..3 {
            c_cam[j][coord] = v_dof[(j * 3 + coord) * EPNP_DOF + min_idx];
        }
    }

    // Ensure positive depth (points in front of camera).
    let depth_sum: f32 = world_pts.iter().zip(alphas.iter()).map(|(_, alpha)| {
        (0..EPNP_CTRL_PTS).map(|j| alpha[j] * c_cam[j][2]).sum::<f32>()
    }).sum();
    if depth_sum < 0.0 {
        for row in &mut c_cam {
            for v in row.iter_mut() {
                *v = -(*v);
            }
        }
    }

    // ── Step 5: Recover R, t ─────────────────────────────────────────────────

    recover_pose_from_control_points(&ctrl, &c_cam)
}

// ── Helper: control points ────────────────────────────────────────────────────

fn compute_control_points(
    pts: &[Point3D],
) -> ([f32; 3], [[f32; 3]; 3]) {
    // Single-pass centroid; multiply by inv_n avoids three separate passes
    // and replaces the per-component division with a single reciprocal.
    let (mut sx, mut sy, mut sz) = (0.0_f32, 0.0, 0.0);
    for p in pts { sx += p.x; sy += p.y; sz += p.z; }
    let inv_n = 1.0 / pts.len() as f32;
    let centroid = [sx * inv_n, sy * inv_n, sz * inv_n];
    let (cx, cy, cz) = (centroid[0], centroid[1], centroid[2]);

    // Symmetric 3×3 covariance matrix: compute upper triangle and mirror,
    // halving the number of multiplications (6 instead of 9 per point).
    let mut cov = [0.0_f32; 9];
    for p in pts {
        let d = [p.x - cx, p.y - cy, p.z - cz];
        for i in 0..3 {
            for j in i..3 {
                let v = d[i] * d[j];
                cov[i * 3 + j] += v;
                if i != j { cov[j * 3 + i] += v; }
            }
        }
    }
    for v in &mut cov { *v *= inv_n; }

    let mut cov_copy = cov;
    let mut vecs = [0.0_f32; 9];
    let mut vals = [0.0_f32; 3];
    let max_iter_cov = (config::SVD_MAX_ITER_JACOBI as usize).max(3 * config::SVD_JACOBI_N_FACTOR);
    let _ = svd::jacobi_eigen(&mut cov_copy, &mut vecs, &mut vals, 3, max_iter_cov, config::SVD_TOL_JACOBI);

    // Sort descending.
    let mut idx = [0_usize, 1, 2];
    idx.sort_unstable_by(|&a, &b| vals[b].partial_cmp(&vals[a]).unwrap_or(std::cmp::Ordering::Equal));

    let mut ctrl = [[0.0_f32; 3]; 3];
    for (i, &k) in idx.iter().enumerate() {
        let scale = vals[k].max(0.0).sqrt();
        ctrl[i] = [
            vecs[k] * scale,
            vecs[3 + k] * scale,
            vecs[6 + k] * scale,
        ];
    }

    (centroid, ctrl)
}

fn compute_barycentrics(
    pts: &[Point3D],
    centroid: &[f32; 3],
    ctrl: &[[f32; 3]; 3],
) -> Result<Vec<[f32; 4]>, LevioError> {
    // Matrix of control axes (3×3): columns are ctrl[0], ctrl[1], ctrl[2].
    // Invert once and apply to every point RHS, saving n-1 Gaussian eliminations.
    let dc = [
        ctrl[0][0], ctrl[1][0], ctrl[2][0],
        ctrl[0][1], ctrl[1][1], ctrl[2][1],
        ctrl[0][2], ctrl[1][2], ctrl[2][2],
    ];
    let dc_inv = mat3_inv_arr(&dc).ok_or(LevioError::SingularMatrix)?;

    let mut alphas = Vec::with_capacity(pts.len());
    for p in pts {
        let rhs = [p.x - centroid[0], p.y - centroid[1], p.z - centroid[2]];
        // alpha_inner = dc_inv * rhs  (9 muls + 6 adds, no allocation)
        let a = [
            dc_inv[0]*rhs[0] + dc_inv[1]*rhs[1] + dc_inv[2]*rhs[2],
            dc_inv[3]*rhs[0] + dc_inv[4]*rhs[1] + dc_inv[5]*rhs[2],
            dc_inv[6]*rhs[0] + dc_inv[7]*rhs[1] + dc_inv[8]*rhs[2],
        ];
        alphas.push([1.0 - a[0] - a[1] - a[2], a[0], a[1], a[2]]);
    }
    Ok(alphas)
}

fn build_m_matrix(
    image_pts: &[Point2D],
    alphas: &[[f32; 4]],
    k: &CameraIntrinsics,
    n: usize,
) -> Result<Matrix, LevioError> {
    let mut m_data = vec![0.0_f32; 2 * n * EPNP_DOF];
    for i in 0..n {
        let uc = (f32::from(image_pts[i].x) - k.cx) / k.fx;
        let vc = (f32::from(image_pts[i].y) - k.cy) / k.fy;
        for j in 0..EPNP_CTRL_PTS {
            let a = alphas[i][j];
            // Row 2i:   [α, 0, -α*uc] per control point
            m_data[(2 * i) * EPNP_DOF + j * 3]     =  a;
            m_data[(2 * i) * EPNP_DOF + j * 3 + 1] =  0.0;
            m_data[(2 * i) * EPNP_DOF + j * 3 + 2] = -a * uc;
            // Row 2i+1: [0, α, -α*vc]
            m_data[(2 * i + 1) * EPNP_DOF + j * 3]     =  0.0;
            m_data[(2 * i + 1) * EPNP_DOF + j * 3 + 1] =  a;
            m_data[(2 * i + 1) * EPNP_DOF + j * 3 + 2] = -a * vc;
        }
    }
    Matrix::from_slice(2 * n, EPNP_DOF, &m_data)
}

fn recover_pose_from_control_points(
    ctrl_world: &[[f32; 3]; 3],
    ctrl_cam: &[[f32; 3]; 4],
) -> Result<Pose, LevioError> {
    // c_cam[j] = R * (centroid + ctrl_world[j-1]) + t  for j=1,2,3
    // Δc_cam[j] = R * ctrl_world[j-1]
    // Build 3×3 systems: [ctrl_world[0]|ctrl_world[1]|ctrl_world[2]] * Rᵀ = [Δc_cam[0]|Δc_cam[1]|Δc_cam[2]]
    let mut a_data = [0.0_f32; 9];
    let mut b_data = [0.0_f32; 9];
    for j in 0..3 {
        a_data[j]     = ctrl_world[j][0];
        a_data[3 + j] = ctrl_world[j][1];
        a_data[6 + j] = ctrl_world[j][2];
        b_data[j]     = ctrl_cam[j + 1][0] - ctrl_cam[0][0];
        b_data[3 + j] = ctrl_cam[j + 1][1] - ctrl_cam[0][1];
        b_data[6 + j] = ctrl_cam[j + 1][2] - ctrl_cam[0][2];
    }

    let a_mat = Matrix::from_slice(3, 3, &a_data)?;
    let b_mat = Matrix::from_slice(3, 3, &b_data)?;

    // R = B * A⁻¹  via SVD: R = U Vᵀ of H = B Aᵀ.
    let at = a_mat.t();
    let h = b_mat.matmul(&at)?;
    let (u, _, v) = svd::svd(&h)?;
    let mut r = v.matmul(&u.t())?;

    // Ensure proper rotation (det = +1).
    let det = r.determinant()?;
    if det < 0.0 {
        for i in 0..3 {
            r.set(i, 2, -r.get_raw(i, 2)).expect("3×3 set always valid");
        }
    }

    // t = c_cam[0] - R * centroid_world
    // (centroid_world = [0,0,0] in the control point frame; ctrl_cam[0] = R*centroid + t)
    let t = ctrl_cam[0]; // c0 in camera frame IS t (since we centred the world points)

    Ok([
        r.get_raw(0, 0), r.get_raw(0, 1), r.get_raw(0, 2), t[0],
        r.get_raw(1, 0), r.get_raw(1, 1), r.get_raw(1, 2), t[1],
        r.get_raw(2, 0), r.get_raw(2, 1), r.get_raw(2, 2), t[2],
        0.0, 0.0, 0.0, 1.0,
    ])
}

// ── Reprojection error helpers ────────────────────────────────────────────────

/// Computes the squared reprojection error (pixels²) for a single point.
#[must_use]
pub fn reprojection_error_sq(
    wp: &Point3D,
    ip: &Point2D,
    pose: &Pose,
    k: &CameraIntrinsics,
) -> f32 {
    let x = pose[0] * wp.x + pose[1] * wp.y + pose[2] * wp.z + pose[3];
    let y = pose[4] * wp.x + pose[5] * wp.y + pose[6] * wp.z + pose[7];
    let z = pose[8] * wp.x + pose[9] * wp.y + pose[10] * wp.z + pose[11];

    if z <= 0.0 {
        return config::BEHIND_CAMERA_PENALTY;
    }

    let px = k.fx * x / z + k.cx;
    let py = k.fy * y / z + k.cy;
    let dx = px - f32::from(ip.x);
    let dy = py - f32::from(ip.y);
    dx * dx + dy * dy
}

fn mean_reprojection_error(
    world_pts: &[Point3D],
    image_pts: &[Point2D],
    pose: &Pose,
    k: &CameraIntrinsics,
    mask: &[bool],
) -> f32 {
    let mut sum = 0.0_f32;
    let mut count = 0_usize;
    for ((wp, ip), &inlier) in world_pts.iter().zip(image_pts.iter()).zip(mask.iter()) {
        if inlier {
            sum += reprojection_error_sq(wp, ip, pose, k).sqrt();
            count += 1;
        }
    }
    if count == 0 { f32::MAX } else { sum / count as f32 }
}

// ── Convenience wrapper using feature matches ─────────────────────────────────

/// Runs EPnP RANSAC given world points indexed by feature matches.
///
/// `world_ids[i]` is the world point index corresponding to feature
/// `query.keypoints[matches[i].feat_idx0]`.
///
/// # Errors
///
/// Propagates from [`ransac_epnp`].
pub fn ransac_epnp_from_matches(
    query: &OrbFeatures,
    matches: &[FeatureMatch],
    world_pts: &[Point3D],
    world_ids: &[i16],
    k: &CameraIntrinsics,
) -> Result<EpnpResult, LevioError> {
    let mut w3d = Vec::new();
    let mut i2d = Vec::new();
    for m in matches {
        let qi = usize::from(m.feat_idx0);
        if qi >= world_ids.len() {
            continue;
        }
        let wid = world_ids[qi];
        if wid < 0 || wid as usize >= world_pts.len() {
            continue;
        }
        w3d.push(world_pts[wid as usize]);
        i2d.push(query.keypoints[qi]);
    }
    ransac_epnp(&w3d, &i2d, k, config::EPNP_ITERS, config::EPNP_RNG_SEED)
}

// ── Small math helpers ────────────────────────────────────────────────────────

/// Inverts a 3×3 row-major matrix using the cofactor formula.
///
/// Returns `None` if the determinant is below [`crate::config::NUMERICAL_ZERO_THRESHOLD`].
fn mat3_inv_arr(m: &[f32; 9]) -> Option<[f32; 9]> {
    let det = m[0] * (m[4]*m[8] - m[5]*m[7])
            - m[1] * (m[3]*m[8] - m[5]*m[6])
            + m[2] * (m[3]*m[7] - m[4]*m[6]);
    if det.abs() < crate::config::NUMERICAL_ZERO_THRESHOLD {
        return None;
    }
    let id = 1.0 / det;
    Some([
        (m[4]*m[8] - m[5]*m[7]) * id,  (m[2]*m[7] - m[1]*m[8]) * id,  (m[1]*m[5] - m[2]*m[4]) * id,
        (m[5]*m[6] - m[3]*m[8]) * id,  (m[0]*m[8] - m[2]*m[6]) * id,  (m[2]*m[3] - m[0]*m[5]) * id,
        (m[3]*m[7] - m[4]*m[6]) * id,  (m[1]*m[6] - m[0]*m[7]) * id,  (m[0]*m[4] - m[1]*m[3]) * id,
    ])
}

use super::SimpleRng;

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use crate::types::identity_pose;

    #[test]
    fn reprojection_error_at_identity() {
        let k = CameraIntrinsics::default();
        let pose = identity_pose();
        // Point directly in front: world (0,0,5) → pixel (cx, cy)
        let wp = Point3D::new(0.0, 0.0, 5.0);
        let ip = Point2D::new(k.cx.round() as u16, k.cy.round() as u16);
        let err = reprojection_error_sq(&wp, &ip, &pose, &k);
        assert_abs_diff_eq!(err, 0.0, epsilon = 1.0);
    }

    #[test]
    fn ransac_rejects_insufficient_points() {
        let k = CameraIntrinsics::default();
        let pts3 = vec![Point3D::new(0.0, 0.0, 5.0); 3];
        let pts2 = vec![Point2D::new(78, 62); 3];
        let result = ransac_epnp(&pts3, &pts2, &k, 10, 42);
        assert!(result.is_err());
    }
}
