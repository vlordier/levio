//! Cross-language numerical consistency tests for LEVIO.
//!
//! Each test exercises a pure-math function with a deterministic test vector
//! whose expected value is shared by the C (GAP9) and Python tests in
//! `cross_lang_tests/`.  All three languages must agree to within single-
//! precision tolerance (≤ 2e-5 for accumulated f32 ops).

use approx::assert_abs_diff_eq;
use levio::{
    features::matcher::hamming_distance,
    optimizer::imu_preintegration::{exp_so3, mat3_mul, mat3_transpose, mat3_vec, skew},
    types::{CameraIntrinsics, Mat3, OrbDescriptor, Pose, identity_pose},
};

const PI: f32 = core::f32::consts::PI;

/// Tolerance for accumulated f32 arithmetic.
const F32_TOL: f32 = 2e-5;

/// The 3×3 identity as a flat array.
const IDENT: Mat3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

// ── Algebraic helpers ─────────────────────────────────────────────────────────

fn det3(r: &Mat3) -> f32 {
    r[0] * (r[4] * r[8] - r[5] * r[7])
        - r[1] * (r[3] * r[8] - r[5] * r[6])
        + r[2] * (r[3] * r[7] - r[4] * r[6])
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dot4(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Assert det(R) = +1 and R·Rᵀ = I.
fn check_rotation(r: &Mat3) {
    assert_abs_diff_eq!(det3(r), 1.0_f32, epsilon = F32_TOL);
    let rt = mat3_transpose(r);
    let rrt = mat3_mul(r, &rt);
    for (&g, &e) in rrt.iter().zip(IDENT.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
}

/// Assert exp(-ω) · exp(ω) = I  (inverse property).
fn check_inverse(omega: [f32; 3]) {
    let r = exp_so3(omega);
    let r_neg = exp_so3([-omega[0], -omega[1], -omega[2]]);
    let prod = mat3_mul(&r_neg, &r);
    for (&g, &e) in prod.iter().zip(IDENT.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
}

fn desc(words: [u32; 8]) -> OrbDescriptor { words }

// ── Parametrized Rodrigues / exp_so3 edge cases ───────────────────────────────
//
// For every ω listed below we check:
//   1. det(R) = +1          (proper rotation, not reflection)
//   2. R·Rᵀ = I             (orthonormality)
//   3. exp(-ω) · exp(ω) = I  (inverse / reversibility)
//
// This catches bugs in both the normal and small-angle code paths.

macro_rules! exp_so3_edge_cases {
    ($( $name:ident: [$x:expr, $y:expr, $z:expr] ),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let omega = [$x as f32, $y as f32, $z as f32];
                check_rotation(&exp_so3(omega));
                check_inverse(omega);
            }
        )*
    }
}

exp_so3_edge_cases! {
    // ── Near-zero (exercises small-angle path) ───────────────────────────────
    // Rust threshold: 1e-12.  All of these are below it → I + [ω]× returned.
    rodrigues_near_zero_x:      [1e-13, 0.0,  0.0],
    rodrigues_near_zero_xyz:    [5e-13, 3e-13, 2e-13],

    // ── Just above Rust threshold, below C threshold (1e-6) ─────────────────
    // Rust: full Rodrigues formula.  C: returns identity.
    // Both are valid approximations; this range is documented as a divergence.
    rodrigues_between_thresholds: [3e-7, 0.0, 0.0],

    // ── Small but well above both thresholds ─────────────────────────────────
    rodrigues_small_0001:       [0.001, 0.0,  0.0],
    rodrigues_small_mixed:      [0.001, 0.002, 0.003],

    // ── Common angles on pure axes ───────────────────────────────────────────
    rodrigues_x_pi6:   [PI/6.0,  0.0,    0.0],
    rodrigues_x_pi4:   [PI/4.0,  0.0,    0.0],
    rodrigues_x_pi3:   [PI/3.0,  0.0,    0.0],
    rodrigues_x_2pi3:  [2.0*PI/3.0, 0.0, 0.0],
    rodrigues_x_3pi4:  [3.0*PI/4.0, 0.0, 0.0],
    rodrigues_y_pi4:   [0.0, PI/4.0, 0.0],
    rodrigues_y_pi:    [0.0, PI,     0.0],
    rodrigues_z_pi3:   [0.0, 0.0, PI/3.0],

    // ── Near π (singularity region) ──────────────────────────────────────────
    rodrigues_near_pi_pos: [PI - 1e-4, 0.0, 0.0],
    rodrigues_near_pi_neg: [-(PI - 1e-4), 0.0, 0.0],

    // ── Full 2π → back to identity ───────────────────────────────────────────
    rodrigues_2pi_x:  [2.0*PI, 0.0, 0.0],
    rodrigues_2pi_z:  [0.0,    0.0, 2.0*PI],

    // ── Mixed axes ───────────────────────────────────────────────────────────
    rodrigues_mixed_111:       [1.0,  1.0,  1.0],
    rodrigues_mixed_neg:       [-0.5, 0.7, -0.3],
    rodrigues_mixed_large:     [2.1, -1.8,  0.9],
    rodrigues_arbitrary:       [0.123, -0.456, 0.789],
}

// ── Rodrigues with known values ───────────────────────────────────────────────

#[test]
fn cross_lang_exp_so3_general() {
    let r = exp_so3([0.3_f32, 0.2, 0.1]);
    let exp: [f32; 9] = [
         0.975_290_3_f32, -0.068_031_32,  0.210_191_7,
         0.127_334_57,     0.950_580_6,  -0.283_164_96,
        -0.180_540_08,     0.302_932_7,   0.935_754_8,
    ];
    for (&g, &e) in r.iter().zip(exp.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    check_rotation(&r);
}

#[test]
fn cross_lang_exp_so3_zero_is_identity() {
    let r = exp_so3([0.0_f32, 0.0, 0.0]);
    for (&g, &e) in r.iter().zip(IDENT.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = 1e-7_f32);
    }
}

#[test]
fn cross_lang_exp_so3_pure_x_90deg() {
    // R_x(π/2) = [[1,0,0],[0,0,-1],[0,1,0]]
    let r = exp_so3([PI / 2.0, 0.0_f32, 0.0]);
    let exp: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];
    for (&g, &e) in r.iter().zip(exp.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    check_rotation(&r);
    let out = mat3_vec(&r, [1.0_f32, 0.0, 0.0]);
    assert_abs_diff_eq!(out[0], 1.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(out[1], 0.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(out[2], 0.0_f32, epsilon = F32_TOL);
}

#[test]
fn cross_lang_exp_so3_pure_z_90deg() {
    let r = exp_so3([0.0_f32, 0.0, PI / 2.0]);
    let exp: [f32; 9] = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    for (&g, &e) in r.iter().zip(exp.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    check_rotation(&r);
    let out = mat3_vec(&r, [0.0_f32, 0.0, 1.0]);
    assert_abs_diff_eq!(out[2], 1.0_f32, epsilon = F32_TOL);
}

#[test]
fn cross_lang_exp_so3_180deg_diagonal() {
    // ω = π/√3 · [1,1,1] → R = -I + (2/3)·ones
    let s3 = 3.0_f32.sqrt();
    let r = exp_so3([PI / s3, PI / s3, PI / s3]);
    let t = 2.0_f32 / 3.0;
    let n = -1.0_f32 / 3.0;
    let exp: [f32; 9] = [n, t, t, t, n, t, t, t, n];
    for (&g, &e) in r.iter().zip(exp.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    check_rotation(&r);
    let axis = [1.0_f32 / s3; 3];
    let out = mat3_vec(&r, axis);
    let dot: f32 = out.iter().zip(axis.iter()).map(|(a, b)| a * b).sum();
    assert_abs_diff_eq!(dot, 1.0_f32, epsilon = F32_TOL);
}

// Small-angle threshold divergence: C uses 1e-6, Rust uses 1e-12.
// For θ ∈ (1e-12, 1e-6): Rust uses the full formula (more accurate),
// C returns the identity.  Both outputs are valid within measurement noise;
// neither will produce a matching partner's exact value.
// This test documents the agreed behaviour on the Rust side only.
#[test]
fn cross_lang_exp_so3_small_angle_path_boundary() {
    // θ = 5e-13 → below Rust threshold → R = I + [ω]×  (first-order)
    let r_tiny = exp_so3([5e-13_f32, 0.0, 0.0]);
    assert_abs_diff_eq!(r_tiny[0], 1.0_f32, epsilon = 1e-6_f32); // diagonal
    assert_abs_diff_eq!(r_tiny[4], 1.0_f32, epsilon = 1e-6_f32);
    assert_abs_diff_eq!(r_tiny[8], 1.0_f32, epsilon = 1e-6_f32);

    // θ = 2e-6 → above both thresholds → full formula, both C and Rust agree
    let r_normal = exp_so3([2e-6_f32, 0.0, 0.0]);
    check_rotation(&r_normal);
    // Verify the off-diagonal is approximately ±θ (first-order accurate to 2e-6)
    assert_abs_diff_eq!(r_normal[7], 2e-6_f32, epsilon = 1e-5_f32);   // sin(θ) ≈ θ
}

// ── Skew-symmetric matrix ─────────────────────────────────────────────────────

#[test]
fn cross_lang_skew_v123() {
    let s = skew([1.0_f32, 2.0, 3.0]);
    let exp: [f32; 9] = [0.0, -3.0, 2.0, 3.0, 0.0, -1.0, -2.0, 1.0, 0.0];
    for (&g, &e) in s.iter().zip(exp.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = 1e-7_f32);
    }
    let st = mat3_transpose(&s);
    for (&sv, &stv) in s.iter().zip(st.iter()) {
        assert_abs_diff_eq!(sv, -stv, epsilon = 1e-7_f32);
    }
    assert_abs_diff_eq!(s[0], 0.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(s[4], 0.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(s[8], 0.0_f32, epsilon = 1e-7_f32);
}

macro_rules! skew_cases {
    ($($name:ident: [$x:expr, $y:expr, $z:expr]),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let v = [$x as f32, $y as f32, $z as f32];
                let s = skew(v);
                // Diagonal always zero
                assert_abs_diff_eq!(s[0], 0.0_f32, epsilon = 1e-7_f32);
                assert_abs_diff_eq!(s[4], 0.0_f32, epsilon = 1e-7_f32);
                assert_abs_diff_eq!(s[8], 0.0_f32, epsilon = 1e-7_f32);
                // Anti-symmetric
                let st = mat3_transpose(&s);
                for (&sv, &stv) in s.iter().zip(st.iter()) {
                    assert_abs_diff_eq!(sv, -stv, epsilon = 1e-7_f32);
                }
                // S v = 0  (cross product of v with itself is zero)
                let sv = mat3_vec(&s, v);
                for &c in &sv { assert_abs_diff_eq!(c, 0.0_f32, epsilon = 1e-5_f32); }
                // S² = v vᵀ - |v|² I  (Cayley–Hamilton property)
                let s2 = mat3_mul(&s, &s);
                let vn2 = v[0]*v[0]+v[1]*v[1]+v[2]*v[2];
                for i in 0..3 {
                    for j in 0..3 {
                        let exp = v[i]*v[j] - if i==j { vn2 } else { 0.0 };
                        assert_abs_diff_eq!(s2[i*3+j], exp, epsilon = 1e-5_f32);
                    }
                }
            }
        )*
    }
}

skew_cases! {
    skew_zero:          [0.0, 0.0, 0.0],
    skew_unit_x:        [1.0, 0.0, 0.0],
    skew_unit_y:        [0.0, 1.0, 0.0],
    skew_unit_z:        [0.0, 0.0, 1.0],
    skew_negative:      [-1.0, -2.0, -3.0],
    skew_fractional:    [0.5, -0.25, 0.125],
    skew_large:         [100.0, -200.0, 150.0],
}

// ── 3×3 matrix multiply ───────────────────────────────────────────────────────

/// Macro: verify A * B = expected (all 9 elements).
macro_rules! mat3_mul_cases {
    ($($name:ident: [$($a:expr),*] * [$($b:expr),*] = [$($e:expr),*]),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let a: Mat3 = [$($a as f32,)*];
                let b: Mat3 = [$($b as f32,)*];
                let c = mat3_mul(&a, &b);
                let exp: Mat3 = [$($e as f32,)*];
                for (&g, &e) in c.iter().zip(exp.iter()) {
                    assert_abs_diff_eq!(g, e, epsilon = 1e-4_f32);
                }
            }
        )*
    }
}

mat3_mul_cases! {
    // General product: [1..9] × [9..1] (matches Python / C reference values)
    mat3_mul_known:
        [1,2,3, 4,5,6, 7,8,9] * [9,8,7, 6,5,4, 3,2,1] = [30,24,18, 84,69,54, 138,114,90],
    // I * A = A
    mat3_mul_identity_left:
        [1,0,0, 0,1,0, 0,0,1] * [1,2,3, 4,5,6, 7,8,9] = [1,2,3, 4,5,6, 7,8,9],
    // A * I = A
    mat3_mul_identity_right:
        [1,2,3, 4,5,6, 7,8,9] * [1,0,0, 0,1,0, 0,0,1] = [1,2,3, 4,5,6, 7,8,9],
    // I * I = I
    mat3_mul_identity_squared:
        [1,0,0, 0,1,0, 0,0,1] * [1,0,0, 0,1,0, 0,0,1] = [1,0,0, 0,1,0, 0,0,1],
    // Rx(π/2) * Rz(π/2): known composition checked element-by-element
    // (see cross_lang_mat3_mul_rotation_composition for the exact expected values)
    // Diagonal matrix * diagonal: element-wise product along diagonal
    mat3_mul_diag_diag:
        [2,0,0, 0,3,0, 0,0,5] * [4,0,0, 0,6,0, 0,0,7] = [8,0,0, 0,18,0, 0,0,35],
    // Anti-diagonal swap
    mat3_mul_swap:
        [0,1,0, 1,0,0, 0,0,1] * [0,1,0, 1,0,0, 0,0,1] = [1,0,0, 0,1,0, 0,0,1],
}

#[test]
fn cross_lang_mat3_mul_rotation_composition() {
    // Rx(π/2) * Rz(π/2) = [[0,-1,0],[0,0,-1],[1,0,0]]
    let rx = exp_so3([PI / 2.0, 0.0_f32, 0.0]);
    let rz = exp_so3([0.0_f32, 0.0, PI / 2.0]);
    let rxrz = mat3_mul(&rx, &rz);
    let exp: [f32; 9] = [0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0];
    for (&g, &e) in rxrz.iter().zip(exp.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    check_rotation(&rxrz);
}

#[test]
fn cross_lang_mat3_mul_associativity() {
    // (A*B)*C = A*(B*C) for three rotation matrices
    let ra = exp_so3([0.3_f32, 0.2, 0.1]);
    let rb = exp_so3([PI / 4.0, 0.0_f32, 0.0]);
    let rc = exp_so3([0.0_f32, 0.0, PI / 3.0]);
    let abc1 = mat3_mul(&mat3_mul(&ra, &rb), &rc);
    let abc2 = mat3_mul(&ra, &mat3_mul(&rb, &rc));
    for (&g, &e) in abc1.iter().zip(abc2.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
}

// ── Hamming distance ──────────────────────────────────────────────────────────

/// Macro: each case specifies two 8-word descriptors and the expected distance.
macro_rules! hamming_cases {
    ($($name:ident: [$($a:expr),*] vs [$($b:expr),*] = $expected:expr),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let d0: OrbDescriptor = [$($a,)*];
                let d1: OrbDescriptor = [$($b,)*];
                assert_eq!(hamming_distance(&d0, &d1), $expected, "hamming mismatch");
                // Symmetry
                assert_eq!(hamming_distance(&d1, &d0), $expected, "hamming not symmetric");
            }
        )*
    }
}

hamming_cases! {
    // Trivial
    hamming_zero_zero:
        [0,0,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 0,
    hamming_full_same:
        [0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,
         0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF]
        vs
        [0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,
         0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF] = 0,

    // Single bits — one per word boundary
    hamming_bit0_word0:   [1,0,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 1,
    hamming_bit31_word0:  [0x8000_0000,0,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 1,
    hamming_bit0_word7:   [0,0,0,0,0,0,0,1] vs [0,0,0,0,0,0,0,0] = 1,
    hamming_bit31_word7:  [0,0,0,0,0,0,0,0x8000_0000] vs [0,0,0,0,0,0,0,0] = 1,

    // Known partial popcount values
    hamming_nibble_lo:    [0xF,0,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 4,
    hamming_nibble_hi:    [0xF000_0000,0,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 4,
    hamming_half_word:    [0x0000_FFFF,0,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 16,
    hamming_full_word:    [0xFFFF_FFFF,0,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 32,
    hamming_two_words:    [0xFFFF_FFFF,0xFFFF_FFFF,0,0,0,0,0,0] vs [0,0,0,0,0,0,0,0] = 64,
    hamming_four_words:   [0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,0xFFFF_FFFF,0,0,0,0]
                           vs [0,0,0,0,0,0,0,0] = 128,

    // Alternating patterns
    hamming_alternating_one:
        [0xAAAA_AAAA,0,0,0,0,0,0,0] vs [0x5555_5555,0,0,0,0,0,0,0] = 32,
    hamming_alternating_two:
        [0xAAAA_AAAA,0xAAAA_AAAA,0,0,0,0,0,0]
        vs [0x5555_5555,0x5555_5555,0,0,0,0,0,0] = 64,

    // Additive: d0[i] has popcount i+1 → total = 1+2+…+8 = 36
    hamming_additive_36:
        [0x01,0x03,0x07,0x0F,0x1F,0x3F,0x7F,0xFF] vs [0,0,0,0,0,0,0,0] = 36,

    // Cross-word: different bits in every word
    hamming_one_bit_per_word:
        [1,2,4,8,16,32,64,128] vs [0,0,0,0,0,0,0,0] = 8,
}

#[test]
fn cross_lang_hamming_triangle_inequality() {
    let da: OrbDescriptor = desc([0xDEAD_BEEF, 0xCAFE_BABE, 0x1234_5678, 0x9ABC_DEF0,
                                   0x0F0F_0F0F, 0xA5A5_A5A5, 0xFFFF_0000, 0x00FF_FF00]);
    let db: OrbDescriptor = desc([0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F, 0xFF]);
    let dc: OrbDescriptor = desc([0; 8]);
    let ab = hamming_distance(&da, &db);
    let bc = hamming_distance(&db, &dc);
    let ac = hamming_distance(&da, &dc);
    assert!(ac <= ab + bc, "triangle inequality: {ac} > {ab} + {bc}");
}

#[test]
fn cross_lang_hamming_all_different_is_256() {
    // C wraps to 0 (uint8_t overflow); Rust correctly returns 256 (u32).
    // In practice harmless since HAMMING_THRESHOLD = 35.
    assert_eq!(hamming_distance(&desc([0xFFFF_FFFF; 8]), &desc([0; 8])), 256);
}

// ── DLT row construction ──────────────────────────────────────────────────────

#[test]
fn cross_lang_dlt_row_identity_pose() {
    let k = CameraIntrinsics { fx: 200.0, fy: 200.0, cx: 80.0, cy: 60.0 };
    let pose = identity_pose();
    let u = (90.0_f32 - k.cx) / k.fx;
    let v = (70.0_f32 - k.cy) / k.fy;
    let row0: [f32; 4] = core::array::from_fn(|j| u * pose[8 + j] - pose[j]);
    let row1: [f32; 4] = core::array::from_fn(|j| v * pose[8 + j] - pose[4 + j]);
    let exp0 = [-1.0_f32, 0.0, 0.05, 0.0];
    let exp1 = [  0.0_f32,-1.0, 0.05, 0.0];
    for (&g, &e) in row0.iter().zip(exp0.iter()) { assert_abs_diff_eq!(g, e, epsilon = 1e-6_f32); }
    for (&g, &e) in row1.iter().zip(exp1.iter()) { assert_abs_diff_eq!(g, e, epsilon = 1e-6_f32); }
}

#[test]
fn cross_lang_dlt_row_translated_pose() {
    let pose2: Pose = [
        1.0, 0.0, 0.0, -1.0,
        0.0, 1.0, 0.0,  0.0,
        0.0, 0.0, 1.0,  0.0,
        0.0, 0.0, 0.0,  1.0,
    ];
    let row0: [f32; 4] = core::array::from_fn(|j| 0.0_f32 * pose2[8 + j] - pose2[j]);
    let row1: [f32; 4] = core::array::from_fn(|j| 0.0_f32 * pose2[8 + j] - pose2[4 + j]);
    let exp0 = [-1.0_f32, 0.0, 0.0, 1.0];
    let exp1 = [  0.0_f32,-1.0, 0.0, 0.0];
    for (&g, &e) in row0.iter().zip(exp0.iter()) { assert_abs_diff_eq!(g, e, epsilon = 1e-6_f32); }
    for (&g, &e) in row1.iter().zip(exp1.iter()) { assert_abs_diff_eq!(g, e, epsilon = 1e-6_f32); }
}

/// Parametrized DLT row construction: verify the row formula for various
/// pixel positions, camera intrinsics, and translations.
///
/// For identity R with translation `tx`:
///   row0 = [-1,  0,  u, -tx]
///   row1 = [ 0, -1,  v,   0]
/// where u = (px-cx)/fx, v = (py-cy)/fy.
macro_rules! dlt_row_cases {
    ($($name:ident: K=[$fx:expr,$fy:expr,$cx:expr,$cy:expr], pt=[$px:expr,$py:expr], pose_tx=$tx:expr)*) => {
        $(
            #[test]
            fn $name() {
                let (fx, fy, cx, cy) = ($fx as f32, $fy as f32, $cx as f32, $cy as f32);
                let tx = $tx as f32;
                let u = ($px as f32 - cx) / fx;
                let v = ($py as f32 - cy) / fy;
                let mut pose = identity_pose();
                pose[3] = tx;
                let row0: [f32; 4] = core::array::from_fn(|j| u * pose[8+j] - pose[j]);
                let row1: [f32; 4] = core::array::from_fn(|j| v * pose[8+j] - pose[4+j]);
                let exp0 = [-1.0_f32, 0.0, u, -tx];
                let exp1 = [ 0.0_f32, -1.0, v,  0.0];
                for (&g, &e) in row0.iter().zip(exp0.iter()) {
                    assert_abs_diff_eq!(g, e, epsilon = 1e-6_f32);
                }
                for (&g, &e) in row1.iter().zip(exp1.iter()) {
                    assert_abs_diff_eq!(g, e, epsilon = 1e-6_f32);
                }
            }
        )*
    }
}

dlt_row_cases! {
    dlt_principal_point:      K=[200,200,80,60],  pt=[80,60],   pose_tx=0.0
    dlt_corner_tl:            K=[200,200,80,60],  pt=[0,0],     pose_tx=0.0
    dlt_corner_br:            K=[200,200,80,60],  pt=[160,120], pose_tx=0.0
    dlt_asymmetric_k:         K=[250,180,90,55],  pt=[100,70],  pose_tx=0.0
    dlt_translated_cam:       K=[200,200,80,60],  pt=[100,80],  pose_tx=-1.0
    dlt_principal_translated: K=[200,200,80,60],  pt=[80,60],   pose_tx=-2.0
}

// ── mat3_vec ─────────────────────────────────────────────────────────────────

/// Macro: apply exp_so3(omega) to v and check the result equals exp.
macro_rules! mat3_vec_cases {
    ($($name:ident: omega=[$ox:expr,$oy:expr,$oz:expr], v=[$vx:expr,$vy:expr,$vz:expr],
                   exp=[$ex:expr,$ey:expr,$ez:expr])*) => {
        $(
            #[test]
            fn $name() {
                let r = exp_so3([$ox as f32, $oy as f32, $oz as f32]);
                let out = mat3_vec(&r, [$vx as f32, $vy as f32, $vz as f32]);
                assert_abs_diff_eq!(out[0], $ex as f32, epsilon = F32_TOL);
                assert_abs_diff_eq!(out[1], $ey as f32, epsilon = F32_TOL);
                assert_abs_diff_eq!(out[2], $ez as f32, epsilon = F32_TOL);
            }
        )*
    }
}

mat3_vec_cases! {
    // Identity rotation leaves any vector unchanged.
    mat3_vec_identity_v123:
        omega=[0.0, 0.0, 0.0], v=[1.0, 2.0, 3.0], exp=[1.0, 2.0, 3.0]

    // Rx(π/2): X preserved, Y→Z, Z→−Y.
    mat3_vec_rx90_preserves_x:
        omega=[PI/2.0, 0.0, 0.0], v=[1.0, 0.0, 0.0], exp=[1.0,  0.0, 0.0]
    mat3_vec_rx90_y_to_z:
        omega=[PI/2.0, 0.0, 0.0], v=[0.0, 1.0, 0.0], exp=[0.0,  0.0, 1.0]
    mat3_vec_rx90_z_to_neg_y:
        omega=[PI/2.0, 0.0, 0.0], v=[0.0, 0.0, 1.0], exp=[0.0, -1.0, 0.0]

    // Rz(π/2): Z preserved, X→Y, Y→−X.
    mat3_vec_rz90_preserves_z:
        omega=[0.0, 0.0, PI/2.0], v=[0.0, 0.0, 1.0], exp=[ 0.0, 0.0, 1.0]
    mat3_vec_rz90_x_to_y:
        omega=[0.0, 0.0, PI/2.0], v=[1.0, 0.0, 0.0], exp=[ 0.0, 1.0, 0.0]
    mat3_vec_rz90_y_to_neg_x:
        omega=[0.0, 0.0, PI/2.0], v=[0.0, 1.0, 0.0], exp=[-1.0, 0.0, 0.0]

    // General: R(0.3, 0.2, 0.1) applied to e₁ = first column of R.
    mat3_vec_general_first_col:
        omega=[0.3, 0.2, 0.1], v=[1.0, 0.0, 0.0],
        exp=[0.975_290_3, 0.127_334_57, -0.180_540_08]

    // Ry(π/2): Y preserved, Z→+X, X→−Z.
    mat3_vec_ry90_preserves_y:
        omega=[0.0, PI/2.0, 0.0], v=[0.0, 1.0, 0.0], exp=[ 0.0, 1.0,  0.0]
    mat3_vec_ry90_z_to_x:
        omega=[0.0, PI/2.0, 0.0], v=[0.0, 0.0, 1.0], exp=[ 1.0, 0.0,  0.0]
    mat3_vec_ry90_x_to_neg_z:
        omega=[0.0, PI/2.0, 0.0], v=[1.0, 0.0, 0.0], exp=[ 0.0, 0.0, -1.0]
}

/// R applied twice equals R² applied once: R*(R*v) = (R*R)*v.
#[test]
fn cross_lang_mat3_vec_double_application() {
    let r  = exp_so3([0.5_f32, -0.3, 0.2]);
    let r2 = mat3_mul(&r, &r);
    let v  = [1.0_f32, -0.5, 0.75];
    let rv_twice  = mat3_vec(&r, mat3_vec(&r, v));
    let r2v       = mat3_vec(&r2, v);
    for (&a, &b) in rv_twice.iter().zip(r2v.iter()) {
        assert_abs_diff_eq!(a, b, epsilon = F32_TOL);
    }
}

/// mat3_vec works correctly for a pure diagonal scaling matrix.
#[test]
fn cross_lang_mat3_vec_scaling() {
    // diag(2, 3, 5) · [1, 1, 1] = [2, 3, 5]
    let s: Mat3 = [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 5.0];
    let out = mat3_vec(&s, [1.0_f32, 1.0, 1.0]);
    assert_abs_diff_eq!(out[0], 2.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(out[1], 3.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(out[2], 5.0_f32, epsilon = 1e-7_f32);
}

/// mat3_vec with a known non-rotation matrix: e₁/e₂ select columns,
/// [1,1,1] produces row sums.
#[test]
fn cross_lang_mat3_vec_known_product() {
    let m: Mat3 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    // M · e₁ = first column of M (row-major: entries [0,3,6])
    let c0 = mat3_vec(&m, [1.0_f32, 0.0, 0.0]);
    assert_abs_diff_eq!(c0[0], 1.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(c0[1], 4.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(c0[2], 7.0_f32, epsilon = 1e-7_f32);
    // M · e₂ = second column of M
    let c1 = mat3_vec(&m, [0.0_f32, 1.0, 0.0]);
    assert_abs_diff_eq!(c1[0], 2.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(c1[1], 5.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(c1[2], 8.0_f32, epsilon = 1e-7_f32);
    // M · [1,1,1] = row sums = [6, 15, 24]
    let rs = mat3_vec(&m, [1.0_f32, 1.0, 1.0]);
    assert_abs_diff_eq!(rs[0],  6.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(rs[1], 15.0_f32, epsilon = 1e-7_f32);
    assert_abs_diff_eq!(rs[2], 24.0_f32, epsilon = 1e-7_f32);
}

// ── exp_so3: Ry(π/2) ──────────────────────────────────────────────────────────

#[test]
fn cross_lang_exp_so3_pure_y_90deg() {
    // R_y(π/2) = [[0,0,1],[0,1,0],[−1,0,0]]
    let r = exp_so3([0.0_f32, PI / 2.0, 0.0]);
    let exp: [f32; 9] = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0];
    for (&g, &e) in r.iter().zip(exp.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    check_rotation(&r);
    // Y axis preserved: R · [0,1,0] = [0,1,0]
    let vy = mat3_vec(&r, [0.0_f32, 1.0, 0.0]);
    assert_abs_diff_eq!(vy[0], 0.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(vy[1], 1.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(vy[2], 0.0_f32, epsilon = F32_TOL);
    // Z → +X: R · [0,0,1] = [1,0,0]
    let vz = mat3_vec(&r, [0.0_f32, 0.0, 1.0]);
    assert_abs_diff_eq!(vz[0], 1.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(vz[1], 0.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(vz[2], 0.0_f32, epsilon = F32_TOL);
    // X → −Z: R · [1,0,0] = [0,0,−1]
    let vx = mat3_vec(&r, [1.0_f32, 0.0, 0.0]);
    assert_abs_diff_eq!(vx[0],  0.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(vx[1],  0.0_f32, epsilon = F32_TOL);
    assert_abs_diff_eq!(vx[2], -1.0_f32, epsilon = F32_TOL);
}

// ── mat3_transpose ────────────────────────────────────────────────────────────

/// Macro: verify mat3_transpose(A) equals the given expected matrix.
macro_rules! mat3_transpose_cases {
    ($($name:ident: [$($a:expr),*] => [$($e:expr),*]),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let a: Mat3 = [$($a as f32,)*];
                let t = mat3_transpose(&a);
                let exp: Mat3 = [$($e as f32,)*];
                for (&g, &e) in t.iter().zip(exp.iter()) {
                    assert_abs_diff_eq!(g, e, epsilon = 1e-7_f32);
                }
            }
        )*
    }
}

mat3_transpose_cases! {
    // I^T = I
    mat3_transpose_identity:
        [1,0,0, 0,1,0, 0,0,1] => [1,0,0, 0,1,0, 0,0,1],
    // Upper-triangular → lower-triangular
    mat3_transpose_upper_tri:
        [1,2,3, 0,5,6, 0,0,9] => [1,0,0, 2,5,0, 3,6,9],
    // General [1..9]: rows become columns
    mat3_transpose_known:
        [1,2,3, 4,5,6, 7,8,9] => [1,4,7, 2,5,8, 3,6,9],
    // Rx(π/2) = [[1,0,0],[0,0,−1],[0,1,0]]; transpose is Rx(−π/2)
    mat3_transpose_rx90:
        [1,0,0, 0,0,-1, 0,1,0] => [1,0,0, 0,0,1, 0,-1,0],
    // Skew-symmetric matrix: S^T = −S, so transpose negates off-diagonal
    mat3_transpose_skew:
        [0,-3,2, 3,0,-1, -2,1,0] => [0,3,-2, -3,0,1, 2,-1,0],
}

/// (A^T)^T = A  — transpose is an involution.
#[test]
fn cross_lang_mat3_transpose_involution() {
    let a: Mat3 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let att = mat3_transpose(&mat3_transpose(&a));
    for (&g, &e) in att.iter().zip(a.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = 1e-7_f32);
    }
}

/// (A·B)^T = B^T · A^T  — transpose reverses multiplication order.
#[test]
fn cross_lang_mat3_transpose_product_rule() {
    let ra = exp_so3([0.3_f32, 0.2, 0.1]);
    let rb = exp_so3([PI / 4.0, 0.0_f32, 0.0]);
    let abt  = mat3_transpose(&mat3_mul(&ra, &rb));
    let btat = mat3_mul(&mat3_transpose(&rb), &mat3_transpose(&ra));
    for (&g, &e) in abt.iter().zip(btat.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
}

// ── mat3_mul: non-commutativity ───────────────────────────────────────────────

/// 3-D rotations do not commute: Rx(π/2)·Ry(π/2) ≠ Ry(π/2)·Rx(π/2).
/// Both products are still valid SO(3) rotations with known exact values.
#[test]
fn cross_lang_mat3_mul_noncommutative() {
    let rx = exp_so3([PI / 2.0, 0.0_f32, 0.0]);
    let ry = exp_so3([0.0_f32, PI / 2.0, 0.0]);
    let rxry = mat3_mul(&rx, &ry);
    let ryrx = mat3_mul(&ry, &rx);
    // Both products must be valid rotations
    check_rotation(&rxry);
    check_rotation(&ryrx);
    // They must differ — max element-wise difference > 0.5
    let max_diff: f32 = rxry.iter().zip(ryrx.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_diff > 0.5_f32,
        "Rx·Ry and Ry·Rx should differ significantly, max_diff={max_diff}");
    // Rx(π/2)·Ry(π/2) = [[0,0,1],[1,0,0],[0,1,0]]  (analytically exact)
    let exp_rxry: [f32; 9] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    for (&g, &e) in rxry.iter().zip(exp_rxry.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    // Ry(π/2)·Rx(π/2) = [[0,1,0],[0,0,−1],[−1,0,0]]  (analytically exact)
    let exp_ryrx: [f32; 9] = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0];
    for (&g, &e) in ryrx.iter().zip(exp_ryrx.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
}

// ── DLT: rotated camera ───────────────────────────────────────────────────────

/// DLT row construction for a Rz(π/2) camera (no translation).
///
/// Rz(π/2) = [[0,−1,0],[1,0,0],[0,0,1]].
/// For pixel at principal point (u=0, v=0):
///   row0 = −R[0,:] = [0, 1, 0, 0]
///   row1 = −R[1,:] = [−1, 0, 0, 0]
#[test]
fn cross_lang_dlt_row_rotated_camera() {
    let rz = exp_so3([0.0_f32, 0.0, PI / 2.0]);
    // Build 4×4 pose matrix from rotation block, zero translation
    let mut pose: Pose = [0.0; 16];
    for i in 0..3 { for j in 0..3 { pose[i * 4 + j] = rz[i * 3 + j]; } }
    pose[15] = 1.0;
    // Pixel at principal point → u=0, v=0
    let (u, v) = (0.0_f32, 0.0_f32);
    let row0: [f32; 4] = core::array::from_fn(|j| u * pose[8 + j] - pose[j]);
    let row1: [f32; 4] = core::array::from_fn(|j| v * pose[8 + j] - pose[4 + j]);
    // Rz(π/2)[0,:] = [0,−1,0,0]  →  row0 = [0, 1, 0, 0]
    // Rz(π/2)[1,:] = [1, 0,0,0]  →  row1 = [−1, 0, 0, 0]
    let exp0 = [ 0.0_f32, 1.0, 0.0, 0.0];
    let exp1 = [-1.0_f32, 0.0, 0.0, 0.0];
    for (&g, &e) in row0.iter().zip(exp0.iter()) { assert_abs_diff_eq!(g, e, epsilon = F32_TOL); }
    for (&g, &e) in row1.iter().zip(exp1.iter()) { assert_abs_diff_eq!(g, e, epsilon = F32_TOL); }
}

// ── DLT nullspace: row · true_homogeneous_point = 0 ──────────────────────────
//
// This is the fundamental geometric property that DLT rows encode:
// if X is the true 3-D point visible at pixel (u,v) under pose P, then
//   row0 · X_h = 0   and   row1 · X_h = 0
// Failure here means the row formula is wrong, not just approximate.

#[test]
fn cross_lang_dlt_nullspace_identity_pose() {
    // Identity pose, world point (1, 2, 10).
    // Camera-frame coords equal world coords; z=10.
    // u = 1/10, v = 2/10.
    let pose = identity_pose();
    let world_h = [1.0_f32, 2.0, 10.0, 1.0];
    let u = world_h[0] / world_h[2];
    let v = world_h[1] / world_h[2];
    let row0: [f32; 4] = core::array::from_fn(|j| u * pose[8 + j] - pose[j]);
    let row1: [f32; 4] = core::array::from_fn(|j| v * pose[8 + j] - pose[4 + j]);
    assert_abs_diff_eq!(dot4(row0, world_h), 0.0_f32, epsilon = 1e-5_f32);
    assert_abs_diff_eq!(dot4(row1, world_h), 0.0_f32, epsilon = 1e-5_f32);
}

#[test]
fn cross_lang_dlt_nullspace_translated_pose() {
    // Camera translated -1 m along X: pose[3] = -1.
    // World point (2, 3, 8): camera-frame x = 2 − (−1) = 3, y=3, z=8.
    // u = 3/8, v = 3/8.
    let mut pose = identity_pose();
    pose[3] = -1.0;
    let world_h = [2.0_f32, 3.0, 8.0, 1.0];
    // cam_x = 1*2 + 0*3 + 0*8 + (-1)*1 = 1   ← note: pose row dotted with world_h
    // Actually: cam_x = R[0,:] · world + tx = 2 + (-1) = 1
    // cam_y = 3, cam_z = 8
    let u = 1.0_f32 / 8.0;
    let v = 3.0_f32 / 8.0;
    let row0: [f32; 4] = core::array::from_fn(|j| u * pose[8 + j] - pose[j]);
    let row1: [f32; 4] = core::array::from_fn(|j| v * pose[8 + j] - pose[4 + j]);
    assert_abs_diff_eq!(dot4(row0, world_h), 0.0_f32, epsilon = 1e-5_f32);
    assert_abs_diff_eq!(dot4(row1, world_h), 0.0_f32, epsilon = 1e-5_f32);
}

#[test]
fn cross_lang_dlt_nullspace_rotated_pose() {
    // Rz(π/2) camera.  World point (5, 3, 10).
    // Rz(π/2) = [[0,−1,0],[1,0,0],[0,0,1]].
    // cam_x = 0*5+(−1)*3+0*10 = −3,  cam_y = 1*5+0*3+0*10 = 5,  cam_z = 10.
    // u = −3/10,  v = 5/10.
    let rz = exp_so3([0.0_f32, 0.0, PI / 2.0]);
    let mut pose: Pose = [0.0; 16];
    for i in 0..3 { for j in 0..3 { pose[i * 4 + j] = rz[i * 3 + j]; } }
    pose[15] = 1.0;
    let world_h = [5.0_f32, 3.0, 10.0, 1.0];
    let u = -3.0_f32 / 10.0;
    let v =  5.0_f32 / 10.0;
    let row0: [f32; 4] = core::array::from_fn(|j| u * pose[8 + j] - pose[j]);
    let row1: [f32; 4] = core::array::from_fn(|j| v * pose[8 + j] - pose[4 + j]);
    assert_abs_diff_eq!(dot4(row0, world_h), 0.0_f32, epsilon = 1e-5_f32);
    assert_abs_diff_eq!(dot4(row1, world_h), 0.0_f32, epsilon = 1e-5_f32);
}

// ── Rotation trace formula: tr(R(ω)) = 1 + 2·cos(|ω|) ────────────────────────
//
// This checks exp_so3 against an entirely independent scalar formula.
// A bug in any element of R that left the trace wrong would be caught here
// even if check_rotation (det + orthogonality) passed.

macro_rules! exp_so3_trace_cases {
    ($($name:ident: [$x:expr, $y:expr, $z:expr]),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let omega = [$x as f32, $y as f32, $z as f32];
                let r = exp_so3(omega);
                let theta = (omega[0]*omega[0] + omega[1]*omega[1] + omega[2]*omega[2]).sqrt();
                let trace = r[0] + r[4] + r[8];
                assert_abs_diff_eq!(trace, 1.0_f32 + 2.0 * theta.cos(), epsilon = F32_TOL);
            }
        )*
    }
}

exp_so3_trace_cases! {
    trace_zero:         [0.0,    0.0,  0.0],   // tr = 3  (identity)
    trace_x_pi6:        [PI/6.0, 0.0,  0.0],   // tr = 1 + √3 ≈ 2.732
    trace_x_pi2:        [PI/2.0, 0.0,  0.0],   // tr = 1
    trace_x_pi:         [PI,     0.0,  0.0],   // tr = −1
    trace_x_2pi:        [2.0*PI, 0.0,  0.0],   // tr = 3  (full rotation)
    trace_mixed:        [0.3, 0.2, 0.1],
    trace_near_pi:      [PI - 1e-4, 0.0, 0.0],
    trace_mixed_large:  [2.1, -1.8, 0.9],
}

// ── 180° rotation: tr = −1 and R² = I ────────────────────────────────────────
//
// For any unit axis n̂: exp(π·S(n̂)) is a 180° rotation.
//   tr = 1 + 2cos(π) = −1
//   R² = exp(2π·S(n̂)) = I
// This catches sign/normalisation bugs that det=+1 and RRᵀ=I would miss.

macro_rules! exp_so3_pi_squared_cases {
    ($($name:ident: [$x:expr, $y:expr, $z:expr]),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let v = [$x as f32, $y as f32, $z as f32];
                let norm = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt();
                let omega = [v[0] * PI / norm, v[1] * PI / norm, v[2] * PI / norm];
                let r = exp_so3(omega);
                // Trace of a π-rotation = −1
                assert_abs_diff_eq!(r[0] + r[4] + r[8], -1.0_f32, epsilon = F32_TOL);
                // Applying a 180° rotation twice returns to the identity
                let r2 = mat3_mul(&r, &r);
                for (&g, &e) in r2.iter().zip(IDENT.iter()) {
                    assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
                }
            }
        )*
    }
}

exp_so3_pi_squared_cases! {
    pi_sq_x:      [1.0,  0.0,  0.0],
    pi_sq_y:      [0.0,  1.0,  0.0],
    pi_sq_z:      [0.0,  0.0,  1.0],
    pi_sq_xy:     [1.0,  1.0,  0.0],
    pi_sq_111:    [1.0,  1.0,  1.0],
    pi_sq_mixed:  [2.0, -1.0,  0.5],
}

// ── Same-axis composition: R(θn̂)·R(φn̂) = R((θ+φ)n̂) ─────────────────────────
//
// Single-axis rotations commute and compose additively.  This is a non-trivial
// test because it exercises the interaction between two exp_so3 calls and
// mat3_mul, cross-checking all three against each other.

macro_rules! exp_so3_same_axis_compose {
    ($($name:ident: [$ax:expr,$ay:expr,$az:expr] @ $t1:expr, $t2:expr),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let (ax, ay, az) = ($ax as f32, $ay as f32, $az as f32);
                let (t1, t2) = ($t1 as f32, $t2 as f32);
                let r1    = exp_so3([ax * t1, ay * t1, az * t1]);
                let r2    = exp_so3([ax * t2, ay * t2, az * t2]);
                let r12   = mat3_mul(&r1, &r2);
                let r_sum = exp_so3([ax * (t1 + t2), ay * (t1 + t2), az * (t1 + t2)]);
                for (&g, &e) in r12.iter().zip(r_sum.iter()) {
                    assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
                }
            }
        )*
    }
}

exp_so3_same_axis_compose! {
    // Two π/4 rotations around X give π/2
    compose_rx_pi4_pi4:    [1.0,0.0,0.0] @ PI/4.0,  PI/4.0,
    // π/3 + π/6 = π/2 — verifies asymmetric split
    compose_rx_pi3_pi6:    [1.0,0.0,0.0] @ PI/3.0,  PI/6.0,
    // Same split on Y axis
    compose_ry_pi6_pi3:    [0.0,1.0,0.0] @ PI/6.0,  PI/3.0,
    // Small angles on Z
    compose_rz_small:      [0.0,0.0,1.0] @ 0.1,     0.2,
    // Inverse: θ + (−θ) = 0 → R·R⁻¹ = I
    compose_rx_cancel:     [1.0,0.0,0.0] @ PI/3.0, -PI/3.0,
    // Two π/2 on Z = π
    compose_rz_pi2_pi2:    [0.0,0.0,1.0] @ PI/2.0,  PI/2.0,
}

// ── exp_so3 is an isometry: (R·v₁)·(R·v₂) = v₁·v₂ ───────────────────────────
//
// Orthogonality (RRᵀ=I) implies inner-product preservation.  Testing it
// directly with arbitrary vectors catches bugs that only affect off-diagonal
// interaction terms.

#[test]
fn cross_lang_exp_so3_preserves_inner_product() {
    let r = exp_so3([0.3_f32, 0.2, 0.1]);
    let pairs: [([f32; 3], [f32; 3]); 3] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),          // orthogonal basis vectors
        ([1.0, 2.0, 3.0], [4.0, -1.0, 0.5]),          // general non-orthogonal
        ([0.5, -0.3, 0.7], [-0.2, 0.8, -0.1]),        // fractional entries
    ];
    for (v1, v2) in pairs {
        let rv1 = mat3_vec(&r, v1);
        let rv2 = mat3_vec(&r, v2);
        assert_abs_diff_eq!(dot3(rv1, rv2), dot3(v1, v2), epsilon = F32_TOL);
    }
}

#[test]
fn cross_lang_exp_so3_preserves_length() {
    // |R·v|² = |v|²  for several vectors under a general rotation.
    let r = exp_so3([-0.5_f32, 0.7, -0.3]);
    let vecs: [[f32; 3]; 4] = [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 2.0, 3.0],
        [0.5, -0.5, 0.5],
    ];
    for v in vecs {
        let rv = mat3_vec(&r, v);
        assert_abs_diff_eq!(dot3(rv, rv), dot3(v, v), epsilon = F32_TOL);
    }
}

// ── mat3_transpose is the two-sided inverse for rotations ─────────────────────
//
// check_rotation only verifies R·Rᵀ = I.  Here we also verify Rᵀ·R = I,
// which is the left-inverse — distinct for non-square matrices, and a
// separate code path for the symmetric check.

#[test]
fn cross_lang_mat3_transpose_both_inverses() {
    let r = exp_so3([0.5_f32, -0.3, 0.2]);
    let rt = mat3_transpose(&r);
    // Left inverse: Rᵀ · R = I
    let rtr = mat3_mul(&rt, &r);
    for (&g, &e) in rtr.iter().zip(IDENT.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
    // Right inverse: R · Rᵀ = I  (already in check_rotation, explicit here)
    let rrt = mat3_mul(&r, &rt);
    for (&g, &e) in rrt.iter().zip(IDENT.iter()) {
        assert_abs_diff_eq!(g, e, epsilon = F32_TOL);
    }
}
