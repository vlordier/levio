//! Linear (DLT) triangulation of 3-D landmarks from two camera views.
//!
//! Given two camera projection matrices P₁, P₂ and corresponding normalised
//! image coordinates, recovers the 3-D point in world coordinates using the
//! Direct Linear Transform (DLT).

#[cfg(not(feature = "std"))]
use alloc::{format, vec::Vec};
use crate::config;
use crate::error::LevioError;
use crate::linalg::svd;
use crate::types::{CameraIntrinsics, Point2D, Point3D, Pose};

/// DLT system size: 4 equations from 2 image points × 2 homogeneous coordinates.
const DLT_N: usize = 4;

/// Triangulates a single 3-D point from two normalised image correspondences.
///
/// `pose1` and `pose2` are 4×4 row-major SE(3) poses transforming world
/// coordinates to camera coordinates (`P = K [R|t]`).  The function forms the
/// 4×4 DLT system, solves it via SVD, and returns the dehomogenised world point.
///
/// # Errors
///
/// Returns [`LevioError`] if the SVD fails or if the point is behind both cameras.
pub fn triangulate_point(
    pt1: Point2D,
    pt2: Point2D,
    pose1: &Pose,
    pose2: &Pose,
    k: &CameraIntrinsics,
) -> Result<Point3D, LevioError> {
    let u1 = (f32::from(pt1.x) - k.cx) / k.fx;
    let v1 = (f32::from(pt1.y) - k.cy) / k.fy;
    let u2 = (f32::from(pt2.x) - k.cx) / k.fx;
    let v2 = (f32::from(pt2.y) - k.cy) / k.fy;

    // Build 4×4 DLT matrix A x = 0.
    // Row 0: u1 * P1[2,:] - P1[0,:]   where P[row, col] = pose[row*4 + col]
    // Row 1: v1 * P1[2,:] - P1[1,:]
    // Row 2: u2 * P2[2,:] - P2[0,:]
    // Row 3: v2 * P2[2,:] - P2[1,:]
    // Direct pose indexing avoids two 3×4 Matrix heap allocations.
    let mut a_data = [0.0_f32; DLT_N * DLT_N];
    for j in 0..DLT_N {
        a_data[j]              = u1 * pose1[8 + j] - pose1[j];
        a_data[DLT_N + j]      = v1 * pose1[8 + j] - pose1[4 + j];
        a_data[2 * DLT_N + j]  = u2 * pose2[8 + j] - pose2[j];
        a_data[3 * DLT_N + j]  = v2 * pose2[8 + j] - pose2[4 + j];
    }

    // Null space of A via Jacobi eigen on AᵀA — fully stack-based, no heap allocations.
    // AᵀA[i,j] = Σ_k A[k,i] · A[k,j]  (upper-triangle computed, then mirrored).
    let mut ata = [0.0_f32; DLT_N * DLT_N];
    for k in 0..DLT_N {
        for i in 0..DLT_N {
            for j in i..DLT_N {
                let v = a_data[k * DLT_N + i] * a_data[k * DLT_N + j];
                ata[i * DLT_N + j] += v;
                if i != j {
                    ata[j * DLT_N + i] += v;
                }
            }
        }
    }

    let mut v_buf = [0.0_f32; DLT_N * DLT_N];
    let mut d_buf = [0.0_f32; DLT_N];
    let max_iter = DLT_N * config::SVD_JACOBI_N_FACTOR;
    let _ = svd::jacobi_eigen(&mut ata, &mut v_buf, &mut d_buf, DLT_N, max_iter, config::SVD_TOL_JACOBI);

    // Column of V for the smallest eigenvalue is the null vector (homogeneous world point).
    let min_idx = d_buf
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map_or(DLT_N - 1, |(i, _)| i);

    let x = v_buf[min_idx];
    let y = v_buf[DLT_N + min_idx];
    let z = v_buf[2 * DLT_N + min_idx];
    let w = v_buf[3 * DLT_N + min_idx];

    if w.abs() < config::NUMERICAL_ZERO_THRESHOLD {
        return Err(LevioError::SingularMatrix);
    }

    let xw = x / w;
    let yw = y / w;
    let zw = z / w;

    // Cheirality: the reconstructed point must be in front of both cameras.
    let z1 = pose1[8] * xw + pose1[9] * yw + pose1[10] * zw + pose1[11];
    let z2 = pose2[8] * xw + pose2[9] * yw + pose2[10] * zw + pose2[11];
    if z1 <= 0.0 || z2 <= 0.0 {
        return Err(LevioError::NegativeDepth);
    }

    Ok(Point3D::new(xw, yw, zw))
}

/// Triangulates multiple 3-D landmarks in batch.
///
/// # Errors
///
/// Returns the first [`LevioError`] encountered; successful points before the
/// failure are discarded.
pub fn triangulate_batch(
    pts1: &[Point2D],
    pts2: &[Point2D],
    pose1: &Pose,
    pose2: &Pose,
    k: &CameraIntrinsics,
) -> Result<Vec<Point3D>, LevioError> {
    if pts1.len() != pts2.len() {
        return Err(LevioError::DimensionMismatch {
            expected: format!("{} points in pts2", pts1.len()),
            got: format!("{}", pts2.len()),
        });
    }
    pts1.iter()
        .zip(pts2.iter())
        .map(|(&p1, &p2)| triangulate_point(p1, p2, pose1, pose2, k))
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use crate::types::identity_pose;

    /// Projects a 3-D point through K[R|t] and returns pixel coordinates.
    fn project(p: &Point3D, pose: &Pose, k: &CameraIntrinsics) -> (f32, f32) {
        let x = pose[0] * p.x + pose[1] * p.y + pose[2] * p.z + pose[3];
        let y = pose[4] * p.x + pose[5] * p.y + pose[6] * p.z + pose[7];
        let z = pose[8] * p.x + pose[9] * p.y + pose[10] * p.z + pose[11];
        (k.fx * x / z + k.cx, k.fy * y / z + k.cy)
    }

    #[test]
    fn dlt_n_is_4() {
        // DLT_N is the only module-level constant; verify its value explicitly.
        assert_eq!(super::DLT_N, 4);
    }

    #[test]
    fn triangulate_batch_dimension_mismatch_returns_error() {
        let k = CameraIntrinsics::default();
        let pose = identity_pose();
        let pts1 = vec![Point2D::new(78, 62)];
        let pts2 = vec![Point2D::new(78, 62), Point2D::new(80, 64)];
        assert!(triangulate_batch(&pts1, &pts2, &pose, &pose, &k).is_err());
    }

    #[test]
    fn triangulate_batch_empty_succeeds() {
        let k = CameraIntrinsics::default();
        let pose = identity_pose();
        let result = triangulate_batch(&[], &[], &pose, &pose, &k).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn triangulate_batch_recovers_multiple_points() {
        let k = CameraIntrinsics::default();
        let pose1 = identity_pose();
        let pose2: Pose = [
            1.0, 0.0, 0.0, -1.0,
            0.0, 1.0, 0.0,  0.0,
            0.0, 0.0, 1.0,  0.0,
            0.0, 0.0, 0.0,  1.0,
        ];
        let worlds = [Point3D::new(0.0, 0.0, 5.0), Point3D::new(0.5, -0.3, 4.0)];
        let (pts1, pts2): (Vec<_>, Vec<_>) = worlds
            .iter()
            .map(|w| {
                let (u1, v1) = project(w, &pose1, &k);
                let (u2, v2) = project(w, &pose2, &k);
                (
                    Point2D::new(u1.round() as u16, v1.round() as u16),
                    Point2D::new(u2.round() as u16, v2.round() as u16),
                )
            })
            .unzip();
        let results = triangulate_batch(&pts1, &pts2, &pose1, &pose2, &k).unwrap();
        assert_eq!(results.len(), 2);
        for (r, w) in results.iter().zip(worlds.iter()) {
            assert_abs_diff_eq!(r.z, w.z, epsilon = 0.2);
        }
    }

    #[test]
    fn triangulate_known_point() {
        let k = CameraIntrinsics::default();

        // Camera 1: identity pose (looking along +Z).
        let pose1 = identity_pose();

        // Camera 2: translated 1 m to the right (baseline).
        let pose2: Pose = [
            1.0, 0.0, 0.0, -1.0,
            0.0, 1.0, 0.0,  0.0,
            0.0, 0.0, 1.0,  0.0,
            0.0, 0.0, 0.0,  1.0,
        ];

        let world = Point3D::new(0.5, 0.2, 5.0);

        let (u1, v1) = project(&world, &pose1, &k);
        let (u2, v2) = project(&world, &pose2, &k);

        let pt1 = Point2D::new(u1.round() as u16, v1.round() as u16);
        let pt2 = Point2D::new(u2.round() as u16, v2.round() as u16);

        let result = triangulate_point(pt1, pt2, &pose1, &pose2, &k).unwrap();

        assert_abs_diff_eq!(result.x, world.x, epsilon = 0.05);
        assert_abs_diff_eq!(result.y, world.y, epsilon = 0.05);
        assert_abs_diff_eq!(result.z, world.z, epsilon = 0.2);
    }
}
