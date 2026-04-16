//! System-wide configuration constants.
//!
//! These mirror the tunable parameters in `config.h` of the GAP9 C implementation.
//! Default values target the EuRoC MAV dataset at 160×120 resolution.

// ── Camera Intrinsics ────────────────────────────────────────────────────────

/// Camera focal length along the x-axis (pixels).
pub const CAMERA_FX: f32 = 114.66;
/// Camera focal length along the y-axis (pixels).
pub const CAMERA_FY: f32 = 114.32;
/// Camera principal point x-coordinate (pixels).
pub const CAMERA_CX: f32 = 77.8;
/// Camera principal point y-coordinate (pixels).
pub const CAMERA_CY: f32 = 62.09;

// ── Image Dimensions ─────────────────────────────────────────────────────────

/// Image width in pixels.
pub const IMG_WIDTH: u16 = 160;
/// Image height in pixels.
pub const IMG_HEIGHT: u16 = 120;
/// Total number of pixels per frame.
pub const IMG_SIZE: u32 = IMG_WIDTH as u32 * IMG_HEIGHT as u32;

// ── Camera / Frame Rate ───────────────────────────────────────────────────────

/// Camera frame rate (Hz).
pub const CAMERA_FPS: f32 = 20.0;

// ── IMU Configuration ─────────────────────────────────────────────────────────

/// IMU sampling period at 200 Hz (seconds).
pub const IMU_SAMPLING_PERIOD: f32 = 0.005;

/// IMU-to-camera extrinsic rotation matrix row 0, column 0.
pub const IMU_TO_CAM_R00: f32 = 0.014_865_54;
/// IMU-to-camera extrinsic rotation matrix row 0, column 1.
pub const IMU_TO_CAM_R01: f32 = 0.999_557_25;
/// IMU-to-camera extrinsic rotation matrix row 0, column 2.
pub const IMU_TO_CAM_R02: f32 = -0.025_774_44;
/// IMU-to-camera extrinsic rotation matrix row 1, column 0.
pub const IMU_TO_CAM_R10: f32 = -0.999_880_9;
/// IMU-to-camera extrinsic rotation matrix row 1, column 1.
pub const IMU_TO_CAM_R11: f32 = 0.014_967_21;
/// IMU-to-camera extrinsic rotation matrix row 1, column 2.
pub const IMU_TO_CAM_R12: f32 = 0.003_756_19;
/// IMU-to-camera extrinsic rotation matrix row 2, column 0.
pub const IMU_TO_CAM_R20: f32 = 0.004_140_3;
/// IMU-to-camera extrinsic rotation matrix row 2, column 1.
pub const IMU_TO_CAM_R21: f32 = 0.025_715_53;
/// IMU-to-camera extrinsic rotation matrix row 2, column 2.
pub const IMU_TO_CAM_R22: f32 = 0.999_660_73;

// ── Processing Configuration ──────────────────────────────────────────────────

/// Number of cluster cores available for parallel feature detection.
pub const NB_CORES: u8 = 8;

/// L1 scratch-pad memory budget in bytes (embedded target).
pub const L1_WORK_MEMORY_SIZE: usize = 110_000;

// ── ORB Feature Detection ─────────────────────────────────────────────────────

/// FAST corner-detection intensity threshold.
pub const FAST_THRESHOLD: u8 = 20;
/// Harris corner-response threshold (only corners above this are kept).
pub const HARRIS_THRESHOLD: i32 = 5000;
/// Scale factor applied to the Harris response to keep det/trace arithmetic in integers.
/// The Harris formula `det - k·trace²` is computed as `HARRIS_SCORE_SCALE·det - HARRIS_K_INT·trace²`.
pub const HARRIS_SCORE_SCALE: i64 = 100;
/// Harris k parameter multiplied by `HARRIS_SCORE_SCALE` (k = 0.04 → k × 100 = 4).
pub const HARRIS_K_INT: i64 = 4;
/// Spatial patch size for distributed feature detection.
pub const PATCH_SIZE: u16 = 8;
/// Maximum features to retain per spatial patch.
pub const FEATURES_PER_PATCH: u16 = 4;

/// ORB descriptor window radius (31×31 patch, radius 15).
pub const ORB_PATCH_RADIUS: u8 = 15;
/// Harris corner-response computation block size (7×7).
pub const HARRIS_BLOCK_SIZE: u8 = 7;
/// Pixel border kept clear during FAST detection (ORB_PATCH_RADIUS + 3).
pub const ORB_FAST_DETECT_BORDER: u8 = ORB_PATCH_RADIUS + 3;
/// Maximum absolute pixel offset appearing in the 256-pair BRIEF pattern.
pub const BRIEF_MAX_OFFSET: u8 = 13;

// ── Feature Matching ──────────────────────────────────────────────────────────

/// Maximum Hamming distance for a match to be accepted (256-bit descriptor).
pub const HAMMING_THRESHOLD: u16 = 35;
/// Maximum allowed inter-frame feature displacement in pixels.
pub const MAX_FLOW: u16 = 200;

// ── Pose Graph Dimensions ─────────────────────────────────────────────────────

/// Maximum number of keypoints per frame.
pub const MAX_KEYPOINTS: u16 = 704;
/// Maximum number of 3-D world features in the map.
pub const MAX_WORLD_FEATURES: u16 = 1000;
/// Sliding window size (number of keyframes).
pub const MAX_KEYFRAMES: u8 = 8;
/// Maximum number of landmark observations across all keyframes.
pub const MAX_OBSERVATIONS: u32 = 200 * 12;

// ── RANSAC Iterations ─────────────────────────────────────────────────────────

/// Number of RANSAC iterations for EPnP pose estimation.
pub const EPNP_ITERS: u16 = 64;
/// Number of RANSAC iterations for essential matrix estimation.
pub const ESSENTIAL_ITERS: u16 = 640;
/// Number of point correspondences sampled per EPnP hypothesis.
pub const EPNP_SAMPLE_SIZE: usize = 6;
/// Number of point correspondences sampled per 8-point essential-matrix hypothesis.
pub const ESSENTIAL_SAMPLE_SIZE: usize = 8;
/// Default RNG seed for RANSAC-based estimators (deterministic across runs).
pub const EPNP_RNG_SEED: u32 = 42;

// ── Visual Odometry Thresholds ────────────────────────────────────────────────

/// Minimum number of inlier matches to attempt EPnP.
pub const MIN_MATCHES_EPNP: u16 = 25;
/// Minimum number of inlier matches for essential matrix estimation (8 + 2 margin).
pub const MIN_MATCHES_ESSENTIAL: u16 = 10;
/// Maximum age (in keyframes) before a world point is discarded.
pub const MAX_WORLD_POINT_AGE: u8 = 15;
/// Squared reprojection error threshold (pixels²) for inlier classification.
pub const REPROJECTION_ERROR_SQ: f32 = 2.0;
/// Parallax threshold for keyframe selection (normalised image coordinates).
pub const KEYFRAME_PARALLAX_THRESHOLD: f32 = 0.05;
/// Sampson distance threshold for essential matrix inlier test (pixels).
pub const SAMPSON_PIXEL_THRESHOLD: f32 = 0.7;
/// Squared EPnP inlier reprojection threshold (pixels²) = sqrt(2)² = 2.
pub const EPNP_INLIER_THRESHOLD_SQ: f32 = 2.0;
/// Minimum translation scale to accept a relative pose solution.
pub const MIN_TRANSLATION_SCALE: f32 = 0.01;
/// Penalty weight applied to world points projected behind the camera.
pub const BEHIND_CAMERA_PENALTY: f32 = 1e3;

// ── Optimizer Parameters ──────────────────────────────────────────────────────

/// Residual update weight for the pose-graph optimizer.
pub const UPDATE_WEIGHT: f32 = 1.0;
/// Huber loss transition point (pixels).
pub const HUBER_DELTA: f32 = 1.0;
/// Levenberg–Marquardt damping factor.
pub const LM_DAMPING: f32 = 1e-4;
/// Maximum Gauss-Newton / LM iterations per optimisation call.
pub const OPTIMIZER_MAX_ITERS: u32 = 8;
/// Update-vector norm below which the optimizer is considered converged.
pub const OPTIMIZER_CONVERGENCE_THRESHOLD: f32 = 1e-6;

// ── IMU Noise Parameters ──────────────────────────────────────────────────────

/// Gyroscope noise density (rad/s/√Hz).
pub const GYRO_NOISE_DENSITY: f32 = 0.02;
/// Accelerometer noise density (m/s²/√Hz).
pub const ACCEL_NOISE_DENSITY: f32 = 0.1;
/// Gravity direction uncertainty (m/s²).
pub const GRAVITY_UNCERTAINTY: f32 = 1.0;
/// Global scale factor applied to IMU information matrix.
pub const IMU_WEIGHT_SCALE: f32 = 1.0;
/// Gyroscope bias random-walk noise (rad/s).
pub const GYRO_BIAS_RANDOM_WALK_NOISE: f32 = 2.0e-5;
/// Accelerometer bias random-walk noise (m/s²).
pub const ACCEL_BIAS_RANDOM_WALK_NOISE: f32 = 3.0e-4;

// ── Gravity ────────────────────────────────────────────────────────────────────

/// Standard gravity magnitude (m/s²).
pub const GRAVITY_MAGNITUDE: f32 = 9.81;

/// Initial gravity estimate in body frame, x-component (m/s²).
pub const GRAVITY_INIT_X: f32 = 1.697_8;
/// Initial gravity estimate in body frame, y-component (m/s²).
pub const GRAVITY_INIT_Y: f32 = 9.058_0;
/// Initial gravity estimate in body frame, z-component (m/s²).
pub const GRAVITY_INIT_Z: f32 = 3.362_4;

// ── IMU Integration ───────────────────────────────────────────────────────────

/// Maximum plausible inter-sample time interval (seconds); larger gaps are rejected.
pub const IMU_MAX_DT: f32 = 1.0;

// ── Numerical Tolerances ───────────────────────────────────────────────────────

/// Maximum iterations for Jacobi SVD.
pub const SVD_MAX_ITER_JACOBI: u32 = 10;
/// Per-dimension iteration multiplier used to scale Jacobi SVD max-iterations.
pub const SVD_JACOBI_N_FACTOR: usize = 20;
/// Convergence tolerance for Jacobi SVD off-diagonal elements.
pub const SVD_TOL_JACOBI: f32 = 1e-12;
/// Maximum iterations for the inverse power method.
pub const MAX_ITER_INV_POWER: u32 = 15;
/// Convergence tolerance for the inverse power method.
pub const TOL_INV_POWER: f32 = 1e-10;
/// Values below this threshold are treated as numerical zero.
pub const NUMERICAL_ZERO_THRESHOLD: f32 = 1e-12;
/// Squared vector norms below this threshold indicate the zero vector.
pub const VECTOR_ZERO_NORM_THRESHOLD: f32 = 1e-26;

// ── Precomputed factors ────────────────────────────────────────────────────────

/// IMU position factor information weight: `IMU_WEIGHT_SCALE / σ_a²` (s⁴/m²).
///
/// Precomputed to avoid repeating the division in every optimizer iteration.
pub const IMU_POSITION_WEIGHT: f32 = IMU_WEIGHT_SCALE / (ACCEL_NOISE_DENSITY * ACCEL_NOISE_DENSITY);

// ── Fixed rotation constants ───────────────────────────────────────────────────

/// 3×3 identity rotation matrix (row-major, C: `float[9]`).
pub const IDENTITY_MAT3: [f32; 9] = [
    1.0, 0.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 0.0, 1.0,
];

// ── Descriptor Layout ──────────────────────────────────────────────────────────

/// Number of `u32` words in a 256-bit ORB/BRIEF descriptor (256 / 32 = 8).
pub const ORB_DESCRIPTOR_WORDS: usize = 8;

// ── Solver Stack Budget ────────────────────────────────────────────────────────

/// Maximum `n` for which `solve_linear_gaussian` uses a stack buffer instead of heap.
pub const GAUSSIAN_STACK_SOLVE_N: usize = 16;

// ── Optimizer State Dimensions ─────────────────────────────────────────────────

/// Degrees of freedom per keyframe pose in the optimizer (3 translation + 3 rotation).
///
/// C equivalent: `POSE_DOF` used when sizing Jacobian blocks.
pub const POSE_DOF: usize = 6;

/// Degrees of freedom per 3-D landmark in the optimizer (x, y, z).
///
/// C equivalent: `LANDMARK_DOF` used when sizing Jacobian blocks.
pub const LANDMARK_DOF: usize = 3;

// ── SVD Stack Budget ───────────────────────────────────────────────────────────

/// Maximum matrix dimension `n` for which the SVD sort step uses a stack buffer.
///
/// All matrices processed by the VIO pipeline are well under this limit.
/// Exceeding it triggers a `debug_assert` panic in debug builds.
pub const MAX_SVD_DIM: usize = 16;
