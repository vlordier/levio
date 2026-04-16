//! Essential matrix estimation via the 8-point algorithm with RANSAC.
//!
//! Used during the bootstrap phase when no 3-D map is available.
//! Scale is recovered from IMU velocity as in the reference C implementation.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
use crate::config;
use crate::error::LevioError;
use crate::linalg::matrix::Matrix;
use crate::linalg::svd;
use crate::types::{CameraIntrinsics, FeatureMatch, OrbFeatures, Point2Df, Pose};

/// Result of essential-matrix estimation.
#[derive(Debug, Clone)]
pub struct EssentialResult {
    /// Recovered rotation matrix R (3×3 row-major, in the essential result).
    pub r: [f32; 9],
    /// Unit translation vector t (ambiguous sign resolved during triangulation).
    pub t: [f32; 3],
    /// Number of inlier correspondences supporting this hypothesis.
    pub inlier_count: usize,
    /// Inlier mask: `true` for each match index that is an inlier.
    pub inlier_mask: Vec<bool>,
}

/// Estimates the essential matrix from feature matches using RANSAC + 8-point.
///
/// Returns the best `(R, t)` decomposition with the most inliers.
///
/// # Errors
///
/// - [`LevioError::InsufficientCorrespondences`] if fewer than
///   [`config::MIN_MATCHES_ESSENTIAL`] matches are provided.
/// - [`LevioError::RansacFailed`] if no hypothesis achieves ≥ 8 inliers.
pub fn estimate_essential_ransac(
    query: &OrbFeatures,
    train: &OrbFeatures,
    matches: &[FeatureMatch],
    k: &CameraIntrinsics,
    rng_seed: u32,
) -> Result<EssentialResult, LevioError> {
    let n = matches.len();
    let min_needed = usize::from(config::MIN_MATCHES_ESSENTIAL);

    if n < min_needed {
        return Err(LevioError::InsufficientCorrespondences {
            needed: min_needed,
            got: n,
        });
    }

    // Normalised bearing vectors.
    let pts1: Vec<Point2Df> = matches
        .iter()
        .map(|m| k.normalise(query.keypoints[usize::from(m.feat_idx0)]))
        .collect();
    let pts2: Vec<Point2Df> = matches
        .iter()
        .map(|m| k.normalise(train.keypoints[usize::from(m.feat_idx1)]))
        .collect();

    let mut rng = SimpleRng::new(rng_seed);
    let thr = config::SAMPSON_PIXEL_THRESHOLD / k.fx;
    let threshold_sq = thr * thr;

    // Pre-allocate all per-iteration buffers once to avoid heap churn in the
    // hot RANSAC loop (640 iters × 2 Vecs = 1280+ allocations eliminated).
    let mut pool: Vec<usize> = (0..n).collect();
    let mut mask      = vec![false; n];
    let mut best_mask = vec![false; n];
    let mut best_r = [0.0_f32; 9];
    let mut best_t = [0.0_f32; 3];
    let mut best_inliers = 0_usize;
    let mut found_any = false;

    for _ in 0..config::ESSENTIAL_ITERS {
        // Fisher-Yates partial shuffle into a fixed-size sample array.
        for (i, v) in pool.iter_mut().enumerate() { *v = i; }
        let mut sample = [0_usize; config::ESSENTIAL_SAMPLE_SIZE];
        for (slot, s) in sample.iter_mut().enumerate() {
            let remaining = n - slot;
            let idx = slot + rng.next_usize() % remaining;
            pool.swap(slot, idx);
            *s = pool[slot];
        }

        let e = match eight_point(&pts1, &pts2, &sample) {
            Ok(e) => e,
            Err(_) => continue,
        };

        // Score hypothesis: fill mask in-place, avoiding a per-iteration Vec allocation.
        let e_arr = mat3_to_arr(&e);
        for ((m, p1), p2) in mask.iter_mut().zip(pts1.iter()).zip(pts2.iter()) {
            *m = sampson_distance_sq(&e_arr, p1, p2) < threshold_sq;
        }
        let inliers = mask.iter().filter(|&&b| b).count();

        if !found_any || inliers > best_inliers {
            if let Ok((r, t)) = recover_rt(&e, &pts1, &pts2, &mask) {
                best_inliers = inliers;
                best_r = r;
                best_t = t;
                best_mask.copy_from_slice(&mask);
                found_any = true;
            }
        }
    }

    if found_any {
        Ok(EssentialResult { r: best_r, t: best_t, inlier_count: best_inliers, inlier_mask: best_mask })
    } else {
        Err(LevioError::RansacFailed { inliers: 0, needed: config::ESSENTIAL_SAMPLE_SIZE })
    }
}

// ── 8-point algorithm ─────────────────────────────────────────────────────────

fn eight_point(
    pts1: &[Point2Df],
    pts2: &[Point2Df],
    indices: &[usize; 8],
) -> Result<Matrix, LevioError> {
    // Build 8×9 system Af = 0 where f = vec(E).
    let mut a_data = [0.0_f32; 72]; // 8 × 9
    for (row, &i) in indices.iter().enumerate() {
        let p1 = pts1[i];
        let p2 = pts2[i];
        // Epipolar constraint: p2ᵀ E p1 = 0
        // Row: [x2*x1, x2*y1, x2, y2*x1, y2*y1, y2, x1, y1, 1]
        let (x1, y1) = (p1.x, p1.y);
        let (x2, y2) = (p2.x, p2.y);
        a_data[row * 9] = x2 * x1;
        a_data[row * 9 + 1] = x2 * y1;
        a_data[row * 9 + 2] = x2;
        a_data[row * 9 + 3] = y2 * x1;
        a_data[row * 9 + 4] = y2 * y1;
        a_data[row * 9 + 5] = y2;
        a_data[row * 9 + 6] = x1;
        a_data[row * 9 + 7] = y1;
        a_data[row * 9 + 8] = 1.0;
    }
    // Null space of A: use AᵀA (9×9) since A is 8×9 (m < n, thin SVD unsupported).
    // Compute AᵀA inline from the stack a_data — eliminates two heap allocs
    // (Matrix::from_slice for A and ata() for AᵀA) × 640 RANSAC iterations.
    let mut ata_data = [0.0_f32; 9 * 9]; // 81 f32s = 324 bytes on stack
    for i in 0..9 {
        for j in i..9 {
            let mut s = 0.0_f32;
            for r in 0..8_usize {
                s += a_data[r * 9 + i] * a_data[r * 9 + j];
            }
            ata_data[i * 9 + j] = s;
            ata_data[j * 9 + i] = s;
        }
    }
    let ata = Matrix::from_slice(9, 9, &ata_data)?;
    let (_, _, v) = svd::svd(&ata)?;

    // f = last column of V (smallest singular value); use a stack array to avoid allocation.
    let mut f_data = [0.0_f32; 9];
    for (i, slot) in f_data.iter_mut().enumerate() { *slot = v.get_raw(i, 8); }
    let f = Matrix::from_slice(3, 3, &f_data)?;

    // Enforce rank-2 constraint: zero the smallest singular value of F.
    let (u_f, mut s_f, v_f) = svd::svd(&f)?;
    s_f[2] = 0.0;
    let mut sigma = Matrix::zeros(3, 3);
    for i in 0..3 {
        sigma.set_raw(i, i, s_f[i]);
    }
    // matmul_at avoids cloning v_f.data (× 640 RANSAC iterations per bootstrap).
    u_f.matmul(&sigma)?.matmul_at(&v_f)
}

// ── R, t recovery from E ──────────────────────────────────────────────────────

fn recover_rt(
    e: &Matrix,
    pts1: &[Point2Df],
    pts2: &[Point2Df],
    mask: &[bool],
) -> Result<([f32; 9], [f32; 3]), LevioError> {
    // E = U diag(1,1,0) Vᵀ  (up to scale)
    let (u, _, v) = svd::svd(e)?;

    // W = [[0,-1,0],[1,0,0],[0,0,1]]
    let w_data = [0.0_f32, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let w = Matrix::from_slice(3, 3, &w_data)?;

    // Four candidate (R, t) combinations.
    // matmul_at avoids three Vec clones per recover_rt call × 640 RANSAC iters.
    let r1 = u.matmul(&w)?.matmul_at(&v)?;
    let r2 = u.matmul_at(&w)?.matmul_at(&v)?;
    let t1 = [u.get_raw(0, 2), u.get_raw(1, 2), u.get_raw(2, 2)];
    let t2 = [-t1[0], -t1[1], -t1[2]];

    let candidates: [([f32; 9], [f32; 3]); 4] = [
        (mat3_to_arr(&r1), t1),
        (mat3_to_arr(&r1), t2),
        (mat3_to_arr(&r2), t1),
        (mat3_to_arr(&r2), t2),
    ];

    // Choose the candidate with the most inlier points in front of both cameras.
    let mut best_r = candidates[0].0;
    let mut best_t = candidates[0].1;
    let mut best_count = 0_usize;

    for (r, t) in &candidates {
        let count = count_positive_depth(pts1, pts2, r, t, mask);
        if count > best_count {
            best_count = count;
            best_r = *r;
            best_t = *t;
        }
    }

    // Enforce proper rotation (det = +1).
    let det = det3(&best_r);
    if det < 0.0 {
        for v in &mut best_r {
            *v = -(*v);
        }
    }

    Ok((best_r, best_t))
}

fn count_positive_depth(
    pts1: &[Point2Df],
    pts2: &[Point2Df],
    r: &[f32; 9],
    t: &[f32; 3],
    mask: &[bool],
) -> usize {
    pts1.iter()
        .zip(pts2.iter())
        .zip(mask.iter())
        .filter(|&(_, &inlier)| inlier)
        .filter(|&((&p1, _p2), _)| {
            // Cheirality: z-component of the point in the first camera frame.
            // The second camera is at the world origin so its z is always 1 > 0.
            r[6] * p1.x + r[7] * p1.y + r[8] + t[2] > 0.0
        })
        .count()
}

// ── Sampson distance ──────────────────────────────────────────────────────────

/// Sampson distance: `(p2ᵀ E p1)² / (‖E p1‖² + ‖Eᵀ p2‖²)`.
///
/// Takes E as a flat row-major `[f32; 9]` so the caller can extract it once
/// for the whole batch rather than going through `Matrix::get_raw` per call.
fn sampson_distance_sq(e: &[f32; 9], p1: &Point2Df, p2: &Point2Df) -> f32 {
    // E p1 (column-vector form)
    let ep1 = [
        e[0] * p1.x + e[1] * p1.y + e[2],
        e[3] * p1.x + e[4] * p1.y + e[5],
        e[6] * p1.x + e[7] * p1.y + e[8],
    ];
    // Eᵀ p2
    let etp2 = [
        e[0] * p2.x + e[3] * p2.y + e[6],
        e[1] * p2.x + e[4] * p2.y + e[7],
        e[2] * p2.x + e[5] * p2.y + e[8],
    ];
    let numerator = p2.x * ep1[0] + p2.y * ep1[1] + ep1[2];
    let denom = ep1[0] * ep1[0] + ep1[1] * ep1[1] + etp2[0] * etp2[0] + etp2[1] * etp2[1];
    if denom < crate::config::NUMERICAL_ZERO_THRESHOLD {
        return f32::MAX;
    }
    (numerator * numerator) / denom
}

// ── Pose construction ─────────────────────────────────────────────────────────

/// Builds a 4×4 SE(3) pose from a 3×3 rotation matrix and a translation vector.
#[must_use]
pub fn rt_to_pose(r: &[f32; 9], t: &[f32; 3]) -> Pose {
    [
        r[0], r[1], r[2], t[0],
        r[3], r[4], r[5], t[1],
        r[6], r[7], r[8], t[2],
        0.0,  0.0,  0.0,  1.0,
    ]
}

// ── Small helpers ─────────────────────────────────────────────────────────────

fn mat3_to_arr(m: &Matrix) -> [f32; 9] {
    [
        m.get_raw(0, 0), m.get_raw(0, 1), m.get_raw(0, 2),
        m.get_raw(1, 0), m.get_raw(1, 1), m.get_raw(1, 2),
        m.get_raw(2, 0), m.get_raw(2, 1), m.get_raw(2, 2),
    ]
}

fn det3(m: &[f32; 9]) -> f32 {
    m[0] * (m[4] * m[8] - m[5] * m[7])
    - m[1] * (m[3] * m[8] - m[5] * m[6])
    + m[2] * (m[3] * m[7] - m[4] * m[6])
}

use super::SimpleRng;

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_to_pose_identity() {
        let r = [1.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let t = [0.0_f32; 3];
        let pose = rt_to_pose(&r, &t);
        let expected = crate::types::identity_pose();
        for (a, b) in pose.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-6, "pose mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn sampson_zero_for_perfect_correspondence() {
        // With E = skew(t) R and a perfectly matched pair, Sampson ≈ 0.
        // Use a pure translation (E = [[0,-t_z,t_y],[t_z,0,-t_x],[-t_y,t_x,0]])
        // with t = (1,0,0): E = [[0,0,0],[0,0,-1],[0,1,0]]
        // E = [[0,0,0],[0,0,-1],[0,1,0]]  (pure x-translation)
        let e_arr: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];
        // p1=(0,0), p2=(0,0): E·p1 = last column = [0,-1,0]; p2ᵀ·(E p1) = 0
        let p1 = Point2Df::new(0.0, 0.0);
        let p2 = Point2Df::new(0.0, 0.0);
        let d = sampson_distance_sq(&e_arr, &p1, &p2);
        assert!(d < 1e-6, "Sampson distance should be ~0 for a consistent pair, got {d}");
    }
}
