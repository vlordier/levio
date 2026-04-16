//! Linear (DLT) triangulation of 3-D landmarks from two camera views.
//!
//! Given two camera projection matrices P₁, P₂ and corresponding normalised
//! image coordinates, recovers the 3-D point in world coordinates using the
//! Direct Linear Transform (DLT).

use crate::error::LevioError;
use crate::linalg::matrix::Matrix;
use crate::linalg::svd;
use crate::types::{CameraIntrinsics, Point2D, Point3D, Pose};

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
    let p1 = pose_to_projection(pose1);
    let p2 = pose_to_projection(pose2);

    let u1 = (f32::from(pt1.x) - k.cx) / k.fx;
    let v1 = (f32::from(pt1.y) - k.cy) / k.fy;
    let u2 = (f32::from(pt2.x) - k.cx) / k.fx;
    let v2 = (f32::from(pt2.y) - k.cy) / k.fy;

    // Build 4×4 DLT matrix A x = 0.
    // Row 0: u1 * P1[2,:] - P1[0,:]
    // Row 1: v1 * P1[2,:] - P1[1,:]
    // Row 2: u2 * P2[2,:] - P2[0,:]
    // Row 3: v2 * P2[2,:] - P2[1,:]
    let mut a_data = [0.0_f32; 16];
    for j in 0..4 {
        a_data[j]      = u1 * p1.get_raw(2, j) - p1.get_raw(0, j);
        a_data[4 + j]  = v1 * p1.get_raw(2, j) - p1.get_raw(1, j);
        a_data[8 + j]  = u2 * p2.get_raw(2, j) - p2.get_raw(0, j);
        a_data[12 + j] = v2 * p2.get_raw(2, j) - p2.get_raw(1, j);
    }
    let a = Matrix::from_slice(4, 4, &a_data)?;

    // Null space of A = last column of V in A = U Σ Vᵀ.
    let (_, _, v) = svd::svd(&a)?;

    // Last right singular vector (smallest singular value, column index 3).
    let x = v.get_raw(0, 3);
    let y = v.get_raw(1, 3);
    let z = v.get_raw(2, 3);
    let w = v.get_raw(3, 3);

    if w.abs() < crate::config::NUMERICAL_ZERO_THRESHOLD {
        return Err(LevioError::SingularMatrix);
    }

    Ok(Point3D::new(x / w, y / w, z / w))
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

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Extracts the bare 3×4 `[R | t]` matrix from an SE(3) pose (no K applied).
///
/// The DLT constraint rows are formed with *normalised* image coordinates
/// `u_n = (u_px - cx) / fx`, so the projection matrix must NOT include K.
fn pose_to_projection(pose: &Pose) -> Matrix {
    let rt_data = [
        pose[0], pose[1], pose[2],  pose[3],
        pose[4], pose[5], pose[6],  pose[7],
        pose[8], pose[9], pose[10], pose[11],
    ];
    Matrix::from_slice(3, 4, &rt_data).expect("3×4 slice always valid")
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
