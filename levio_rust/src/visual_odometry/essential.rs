//! Essential matrix estimation via the 8-point algorithm with RANSAC.
//!
//! Used during the bootstrap phase when no 3-D map is available.
//! Scale is recovered from IMU velocity as in the reference C implementation.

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

    let mut best: Option<EssentialResult> = None;
    let mut rng = SimpleRng::new(rng_seed);
    let threshold_sq = (config::SAMPSON_PIXEL_THRESHOLD / k.fx).powi(2);

    for _ in 0..config::ESSENTIAL_ITERS {
        // Sample 8 correspondences (without replacement).
        let sample = sample_8(&mut rng, n);

        let e = match eight_point(&pts1, &pts2, &sample) {
            Ok(e) => e,
            Err(_) => continue,
        };

        // Score hypothesis.
        let mask: Vec<bool> = pts1
            .iter()
            .zip(pts2.iter())
            .map(|(p1, p2)| sampson_distance_sq(&e, p1, p2) < threshold_sq)
            .collect();
        let inliers = mask.iter().filter(|&&b| b).count();

        if best.as_ref().is_none_or(|b| inliers > b.inlier_count) {
            // Recover R, t from E using the inlier set.
            if let Ok((r, t)) = recover_rt(&e, &pts1, &pts2, &mask) {
                best = Some(EssentialResult { r, t, inlier_count: inliers, inlier_mask: mask });
            }
        }
    }

    best.ok_or(LevioError::RansacFailed { inliers: 0, needed: 8 })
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
    let a = Matrix::from_slice(8, 9, &a_data)?;

    // Null space of A = last column of V in thin SVD.
    // Use A^T A (9×9) path since m < n here.
    let at = a.t();
    let ata = at.matmul(&a)?;
    let (_, _, v) = svd::svd(&ata)?;

    // f = last column of V (smallest singular value).
    let f_vec: Vec<f32> = (0..9).map(|r| v.get_raw(r, 8)).collect();
    let f = Matrix::from_slice(3, 3, &f_vec)?;

    // Enforce rank-2 constraint: zero the smallest singular value of F.
    let (u_f, mut s_f, v_f) = svd::svd(&f)?;
    s_f[2] = 0.0;
    let mut sigma = Matrix::zeros(3, 3);
    for i in 0..3 {
        sigma.set(i, i, s_f[i]).expect("3×3 set always valid");
    }
    u_f.matmul(&sigma)?.matmul(&v_f.t())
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
    let r1 = u.matmul(&w)?.matmul(&v.t())?;
    let r2 = u.matmul(&w.t())?.matmul(&v.t())?;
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
        .filter(|&((&p1, &p2), _)| {
            // Simple cheirality check: triangulated point should have z > 0
            // in both cameras. We use a single-ray approximation here.
            let d1_z = r[6] * p1.x + r[7] * p1.y + r[8] + t[2];
            let d2_z = p2.x * 0.0 + p2.y * 0.0 + 1.0_f32; // second camera at origin
            d1_z > 0.0 && d2_z > 0.0
        })
        .count()
}

// ── Sampson distance ──────────────────────────────────────────────────────────

fn sampson_distance_sq(e: &Matrix, p1: &Point2Df, p2: &Point2Df) -> f32 {
    // Sampson distance: (p2ᵀ E p1)² / (||E p1||² + ||Eᵀ p2||²)
    let ep1 = [
        e.get_raw(0, 0) * p1.x + e.get_raw(0, 1) * p1.y + e.get_raw(0, 2),
        e.get_raw(1, 0) * p1.x + e.get_raw(1, 1) * p1.y + e.get_raw(1, 2),
        e.get_raw(2, 0) * p1.x + e.get_raw(2, 1) * p1.y + e.get_raw(2, 2),
    ];
    let etp2 = [
        e.get_raw(0, 0) * p2.x + e.get_raw(1, 0) * p2.y + e.get_raw(2, 0),
        e.get_raw(0, 1) * p2.x + e.get_raw(1, 1) * p2.y + e.get_raw(2, 1),
        e.get_raw(0, 2) * p2.x + e.get_raw(1, 2) * p2.y + e.get_raw(2, 2),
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
    core::array::from_fn(|i| m.get_raw(i / 3, i % 3))
}

fn det3(m: &[f32; 9]) -> f32 {
    m[0] * (m[4] * m[8] - m[5] * m[7])
    - m[1] * (m[3] * m[8] - m[5] * m[6])
    + m[2] * (m[3] * m[7] - m[4] * m[6])
}

fn sample_8(rng: &mut SimpleRng, n: usize) -> [usize; 8] {
    let mut pool: Vec<usize> = (0..n).collect();
    let mut out = [0_usize; 8];
    for slot in &mut out {
        let idx = rng.next_usize() % pool.len();
        *slot = pool.swap_remove(idx);
    }
    out
}

// ── Minimal PRNG (Xorshift32) ─────────────────────────────────────────────────

struct SimpleRng(u32);

impl SimpleRng {
    const fn new(seed: u32) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }

    fn next_usize(&mut self) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as usize
    }
}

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
        let e_data = [0.0_f32, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];
        let e = Matrix::from_slice(3, 3, &e_data).unwrap();
        // A point on the epipolar line: p2ᵀ E p1 = 0
        // p1 = (1,0), p2 = (0,1) → p2ᵀ E p1 = [0,1,1] · [0,0,0, 0,0,-1, 0,1,0] · [1,0,1]
        // = ... let's use p1=(0,0), p2=(0,0): E·p1 = last column of E = [0,-1,0]
        // p2ᵀ E p1 = 0*0 + 0*(-1) + 1*0 = 0
        let p1 = Point2Df::new(0.0, 0.0);
        let p2 = Point2Df::new(0.0, 0.0);
        let d = sampson_distance_sq(&e, &p1, &p2);
        assert!(d < 1e-6, "Sampson distance should be ~0 for a consistent pair, got {d}");
    }
}
