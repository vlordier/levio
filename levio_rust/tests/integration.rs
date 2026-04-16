//! Integration tests for the LEVIO Rust implementation.
//!
//! These tests exercise full pipeline stages: ORB detection → matching →
//! triangulation → IMU preintegration → pose graph.

use approx::assert_abs_diff_eq;
use levio::{
    config,
    features::{matcher::BfMatcher, orb::OrbDetector},
    linalg::{
        matrix::Matrix,
        solver::{solve_linear_gaussian, solve_linear_qr},
        svd,
    },
    optimizer::imu_preintegration::{exp_so3, mat3_mul, ImuPreintegrator},
    pose_graph::PoseGraph,
    types::{
        CameraIntrinsics, ImageData, ImuBias, ImuMeasurement, OrbFeatures,
        Point2D, Point3D, identity_pose,
    },
    visual_odometry::{
        epnp::reprojection_error_sq,
        triangulation::triangulate_point,
    },
};

// ── Linear Algebra ────────────────────────────────────────────────────────────

#[test]
fn linalg_svd_factorisation_holds() {
    let data = [4.0_f32, 3.0, 0.0, -5.0, 2.0, 1.0, 0.0, -1.0, 3.0];
    let a = Matrix::from_slice(3, 3, &data).unwrap();
    let (u, s, v) = svd::svd(&a).unwrap();

    let mut sigma = Matrix::zeros(3, 3);
    for i in 0..3 {
        sigma.set(i, i, s[i]).unwrap();
    }
    let recon = u.matmul(&sigma).unwrap().matmul(&v.t()).unwrap();

    for i in 0..3 {
        for j in 0..3 {
            assert_abs_diff_eq!(
                recon.get(i, j).unwrap(),
                a.get(i, j).unwrap(),
                epsilon = 1e-3
            );
        }
    }
}

#[test]
fn linalg_u_is_orthogonal() {
    let data = [1.0_f32, 2.0, 3.0, 0.0, 4.0, 5.0, 1.0, 0.0, 6.0];
    let a = Matrix::from_slice(3, 3, &data).unwrap();
    let (u, _, _) = svd::svd(&a).unwrap();
    let utu = u.t().matmul(&u).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert_abs_diff_eq!(
                utu.get(i, j).unwrap(),
                if i == j { 1.0 } else { 0.0 },
                epsilon = 1e-4
            );
        }
    }
}

#[test]
fn linalg_gaussian_solve_3x3() {
    let mut a = [2.0_f32, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0];
    let b = [8.0_f32, -11.0, -3.0];
    let mut x = [0.0_f32; 3];
    solve_linear_gaussian(&mut a, &b, &mut x, 3).unwrap();
    // Known solution: x=2, y=3, z=-1
    assert_abs_diff_eq!(x[0], 2.0, epsilon = 1e-4);
    assert_abs_diff_eq!(x[1], 3.0, epsilon = 1e-4);
    assert_abs_diff_eq!(x[2], -1.0, epsilon = 1e-4);
}

#[test]
fn linalg_qr_solve_square() {
    let a = Matrix::from_slice(3, 3, &[1.0_f32, 2.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 4.0]).unwrap();
    let b = Matrix::from_slice(3, 1, &[5.0_f32, 6.0, 8.0]).unwrap();
    let x = solve_linear_qr(&a, &b).unwrap();
    // Verify Ax ≈ b
    let ax = a.matmul(&x).unwrap();
    for i in 0..3 {
        assert_abs_diff_eq!(ax.get(i, 0).unwrap(), b.get(i, 0).unwrap(), epsilon = 1e-4);
    }
}

// ── SO(3) / IMU ───────────────────────────────────────────────────────────────

#[test]
fn imu_exp_so3_full_rotation() {
    // 90° rotation around z-axis: ω = [0, 0, π/2]
    let r = exp_so3([0.0, 0.0, std::f32::consts::FRAC_PI_2]);
    // R_z(π/2) = [[0,-1,0],[1,0,0],[0,0,1]]
    // Flat row-major indices:  0  1  2  3  4  5  6  7  8
    assert_abs_diff_eq!(r[0],  0.0, epsilon = 1e-5);  // R[0,0]
    assert_abs_diff_eq!(r[1], -1.0, epsilon = 1e-5);  // R[0,1]
    assert_abs_diff_eq!(r[3],  1.0, epsilon = 1e-5);  // R[1,0]
    assert_abs_diff_eq!(r[4],  0.0, epsilon = 1e-5);  // R[1,1]
    assert_abs_diff_eq!(r[8],  1.0, epsilon = 1e-5);  // R[2,2]
}

#[test]
fn imu_mat3_mul_inverse() {
    let r = exp_so3([0.2_f32, 0.3, 0.1]);
    let rt = {
        let mut m = [0.0_f32; 9];
        for i in 0..3 { for j in 0..3 { m[j * 3 + i] = r[i * 3 + j]; } }
        m
    };
    let identity = mat3_mul(&r, &rt);
    for i in 0..3 {
        for j in 0..3 {
            assert_abs_diff_eq!(identity[i * 3 + j], if i == j { 1.0 } else { 0.0 }, epsilon = 1e-5);
        }
    }
}

#[test]
fn imu_preintegration_gravity_compensation() {
    // When accelerometer reads gravity in z and we integrate for 1 s,
    // Δv_z should equal gravity (in the body frame, no rotation).
    let g = config::GRAVITY_MAGNITUDE;
    let steps = 201_u32;
    let measurements: Vec<ImuMeasurement> = (0..steps)
        .map(|i| ImuMeasurement {
            timestamp: i as f32 * 0.005,
            acc: Point3D::new(0.0, 0.0, g),
            gyro: Point3D::new(0.0, 0.0, 0.0),
        })
        .collect();
    let mut integrator = ImuPreintegrator::new(ImuBias::default());
    integrator.process(&measurements);
    let factor = integrator.extract_and_reset();
    assert_abs_diff_eq!(factor.base.dv.z, g, epsilon = 0.1);
    assert_abs_diff_eq!(factor.base.dt, 1.0, epsilon = 0.02);
}

#[test]
fn imu_bias_correction_reduces_drift() {
    // With a known gyro bias, preintegration with correct bias cancellation
    // should yield near-zero rotation accumulation.
    let bias_gyro_z = 0.05_f32;
    let bias = ImuBias { gyro: Point3D::new(0.0, 0.0, bias_gyro_z), ..Default::default() };
    let measurements: Vec<ImuMeasurement> = (0..200)
        .map(|i| ImuMeasurement {
            timestamp: i as f32 * 0.005,
            acc: Point3D::new(0.0, 0.0, config::GRAVITY_MAGNITUDE),
            gyro: Point3D::new(0.0, 0.0, bias_gyro_z),
        })
        .collect();

    let mut integ_biased = ImuPreintegrator::new(ImuBias::default());
    integ_biased.process(&measurements);
    let f_biased = integ_biased.extract_and_reset();

    let mut integ_corrected = ImuPreintegrator::new(bias);
    integ_corrected.process(&measurements);
    let f_corrected = integ_corrected.extract_and_reset();

    // Corrected ΔR should be closer to identity than biased.
    let dr_b = f_biased.base.dr;
    let dr_c = f_corrected.base.dr;
    let off_diag_biased = (dr_b[1].powi(2) + dr_b[3].powi(2)).sqrt();
    let off_diag_corrected = (dr_c[1].powi(2) + dr_c[3].powi(2)).sqrt();
    assert!(
        off_diag_corrected < off_diag_biased,
        "bias-corrected rotation should be closer to identity: {off_diag_corrected} vs {off_diag_biased}"
    );
}

// ── Features ──────────────────────────────────────────────────────────────────

#[test]
fn orb_detect_keypoint_descriptor_count_matches() {
    let img = synthetic_image(config::IMG_WIDTH, config::IMG_HEIGHT);
    let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
    let feats = det.detect(&img).unwrap();
    assert_eq!(
        feats.keypoints.len(),
        feats.descriptors.len(),
        "keypoint and descriptor counts must agree"
    );
}

#[test]
fn bf_matcher_finds_self_matches() {
    let img = synthetic_image(config::IMG_WIDTH, config::IMG_HEIGHT);
    let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
    let feats = det.detect(&img).unwrap();

    if feats.is_empty() {
        return; // Nothing to match on a featureless image.
    }

    let matcher = BfMatcher::new();
    let matches = matcher.match_features(&feats, &feats, None);
    // Every query should match itself (distance 0).
    let zero_dist_matches = matches.iter().filter(|m| m.score == 0).count();
    assert!(
        zero_dist_matches > 0,
        "self-matching should produce at least one zero-distance match"
    );
}

// ── Triangulation ─────────────────────────────────────────────────────────────

#[test]
fn triangulation_depth_positive() {
    let k = CameraIntrinsics::default();
    let pose1 = identity_pose();
    let pose2: [f32; 16] = [
        1.0, 0.0, 0.0, -0.5,
        0.0, 1.0, 0.0,  0.0,
        0.0, 0.0, 1.0,  0.0,
        0.0, 0.0, 0.0,  1.0,
    ];

    let world = Point3D::new(0.0, 0.0, 3.0);
    let project = |p: &Point3D, pose: &[f32; 16]| {
        let x = pose[0]*p.x + pose[1]*p.y + pose[2]*p.z + pose[3];
        let y = pose[4]*p.x + pose[5]*p.y + pose[6]*p.z + pose[7];
        let z = pose[8]*p.x + pose[9]*p.y + pose[10]*p.z + pose[11];
        Point2D::new((k.fx * x/z + k.cx) as u16, (k.fy * y/z + k.cy) as u16)
    };

    let pt1 = project(&world, &pose1);
    let pt2 = project(&world, &pose2);
    let result = triangulate_point(pt1, pt2, &pose1, &pose2, &k).unwrap();
    assert!(result.z > 0.0, "triangulated point must be in front of camera, z={}", result.z);
    assert_abs_diff_eq!(result.z, 3.0, epsilon = 0.3);
}

// ── Reprojection ──────────────────────────────────────────────────────────────

#[test]
fn reprojection_error_at_origin_is_zero() {
    let k = CameraIntrinsics::default();
    let pose = identity_pose();
    // Point on principal axis, 10 m away.
    let wp = Point3D::new(0.0, 0.0, 10.0);
    let ip = Point2D::new(k.cx as u16, k.cy as u16);
    let err = reprojection_error_sq(&wp, &ip, &pose, &k);
    assert!(err < 2.0, "reprojection error at principal point should be < 2 px², got {err}");
}

// ── Pose Graph ────────────────────────────────────────────────────────────────

#[test]
fn pose_graph_window_management() {
    let mut graph = PoseGraph::new();
    let feats = OrbFeatures::default();
    graph.add_first_keyframe(&feats);
    let max = usize::from(config::MAX_KEYFRAMES);

    for _ in 0..max + 2 {
        graph.add_keyframe(
            identity_pose(),
            Point3D::default(),
            levio::optimizer::imu_preintegration::ImuFactorWithBias::identity(),
            vec![],
        );
    }
    assert!(
        graph.num_keyframes() <= max,
        "pose graph must not exceed MAX_KEYFRAMES"
    );
}

#[test]
fn pose_graph_add_and_age_world_points() {
    let mut graph = PoseGraph::new();
    graph.add_world_point(Point3D::new(1.0, 2.0, 3.0), [0x12345678_u32; 8]);
    assert_eq!(graph.world_points.len(), 1);
    assert_eq!(graph.world_point_ages[0], 0);

    graph.age_world_points();
    assert_eq!(graph.world_point_ages[0], 1);
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn synthetic_image(w: u16, h: u16) -> ImageData {
    // Checkerboard pattern produces FAST-detectable corners.
    let pixels: Vec<u8> = (0..usize::from(h))
        .flat_map(|y| {
            (0..usize::from(w)).map(move |x| {
                if (x / 8 + y / 8) % 2 == 0 { 210_u8 } else { 40_u8 }
            })
        })
        .collect();
    ImageData::new(w, h, pixels).unwrap()
}
