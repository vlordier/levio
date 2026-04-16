//! IMU preintegration with analytical bias-correction Jacobians.
//!
//! Uses trapezoidal integration of gyroscope and accelerometer measurements
//! to produce compact `(Δp, Δv, ΔR)` factors with first-order bias Jacobians.
//! The formulation follows the C port and the LEVIO paper (Section III-D).

#[cfg(not(feature = "std"))]
use crate::math::FloatExt as _;
use crate::config;
use crate::types::{ImuBias, ImuMeasurement, Mat3, Point3D, Vec3};

// ── SO(3) utilities ───────────────────────────────────────────────────────────

/// Computes the exponential map Exp(ω) → R ∈ SO(3) for a rotation vector ω.
///
/// For `‖ω‖ < ε` the small-angle approximation `I + [ω]×` is used.
#[must_use]
#[inline]
pub fn exp_so3(omega: Vec3) -> Mat3 {
    let theta_sq = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
    let theta = theta_sq.sqrt();

    if theta < config::NUMERICAL_ZERO_THRESHOLD {
        // I + [ω]×
        return [
            1.0,       -omega[2],  omega[1],
            omega[2],   1.0,      -omega[0],
           -omega[1],   omega[0],  1.0,
        ];
    }

    let sin_t = theta.sin();
    let cos_t = theta.cos();
    let inv_t = 1.0 / theta;
    let kx = omega[0] * inv_t;
    let ky = omega[1] * inv_t;
    let kz = omega[2] * inv_t;

    // Rodrigues: R = cos θ I + (1-cos θ) k kᵀ + sin θ [k]×
    // CSE: precompute shared sub-expressions to avoid 6 redundant products.
    let omc = 1.0 - cos_t;
    let kxy = omc * kx * ky;
    let kxz = omc * kx * kz;
    let kyz = omc * ky * kz;
    let skx = sin_t * kx;
    let sky = sin_t * ky;
    let skz = sin_t * kz;
    [
        cos_t + omc * kx * kx,  kxy - skz,               kxz + sky,
        kxy + skz,               cos_t + omc * ky * ky,   kyz - skx,
        kxz - sky,               kyz + skx,               cos_t + omc * kz * kz,
    ]
}

/// Multiplies two 3×3 rotation matrices (row-major).
#[must_use]
#[inline]
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    [
        a[0]*b[0] + a[1]*b[3] + a[2]*b[6],
        a[0]*b[1] + a[1]*b[4] + a[2]*b[7],
        a[0]*b[2] + a[1]*b[5] + a[2]*b[8],
        a[3]*b[0] + a[4]*b[3] + a[5]*b[6],
        a[3]*b[1] + a[4]*b[4] + a[5]*b[7],
        a[3]*b[2] + a[4]*b[5] + a[5]*b[8],
        a[6]*b[0] + a[7]*b[3] + a[8]*b[6],
        a[6]*b[1] + a[7]*b[4] + a[8]*b[7],
        a[6]*b[2] + a[7]*b[5] + a[8]*b[8],
    ]
}

/// Applies a 3×3 rotation matrix to a 3-vector.
#[must_use]
#[inline]
pub fn mat3_vec(r: &Mat3, v: Vec3) -> Vec3 {
    [
        r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
        r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
        r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
    ]
}

/// Returns the transpose of a 3×3 row-major matrix.
#[must_use]
#[inline]
pub fn mat3_transpose(m: &Mat3) -> Mat3 {
    [
        m[0], m[3], m[6],
        m[1], m[4], m[7],
        m[2], m[5], m[8],
    ]
}

/// Computes the 3×3 skew-symmetric (cross-product) matrix of a vector.
#[must_use]
#[inline]
#[rustfmt::skip]
pub fn skew(v: Vec3) -> Mat3 {
    [  0.0, -v[2],  v[1],
      v[2],   0.0, -v[0],
     -v[1],  v[0],   0.0 ]
}

// ── Preintegration factor ─────────────────────────────────────────────────────

/// A preintegrated IMU factor between two keyframes.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct ImuFactor {
    /// Integrated time interval (s).
    pub dt: f32,
    /// Integrated position delta Δp (m).
    pub dp: Point3D,
    /// Integrated velocity delta Δv (m/s).
    pub dv: Point3D,
    /// Integrated rotation delta ΔR (3×3 row-major).
    pub dr: Mat3,
}

impl Default for ImuFactor {
    /// Returns the identity factor: zero increments, identity rotation, zero time.
    fn default() -> Self {
        Self {
            dt: 0.0,
            dp: Point3D::default(),
            dv: Point3D::default(),
            dr: config::IDENTITY_MAT3,
        }
    }
}

/// Extended factor including first-order bias-correction Jacobians.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ImuFactorWithBias {
    /// Core preintegrated factor.
    pub base: ImuFactor,
    /// ∂ΔR / ∂δbg (3×3, row-major).
    pub j_r_bg: Mat3,
    /// ∂Δp / ∂δbg (3×3, row-major).
    pub j_p_bg: Mat3,
    /// ∂Δp / ∂δba (3×3, row-major).
    pub j_p_ba: Mat3,
    /// ∂Δv / ∂δbg (3×3, row-major).
    pub j_v_bg: Mat3,
    /// ∂Δv / ∂δba (3×3, row-major).
    pub j_v_ba: Mat3,
}

impl Default for ImuFactorWithBias {
    /// Returns the identity factor (delegates to [`ImuFactorWithBias::identity`]).
    fn default() -> Self {
        Self::identity()
    }
}

impl ImuFactorWithBias {
    /// Returns a zero-initialised factor (identity rotation, zero increments).
    #[must_use]
    pub fn identity() -> Self {
        Self {
            base: ImuFactor::default(),
            j_r_bg: [0.0; 9],
            j_p_bg: [0.0; 9],
            j_p_ba: [0.0; 9],
            j_v_bg: [0.0; 9],
            j_v_ba: [0.0; 9],
        }
    }
}

// ── ImuPreintegrator ──────────────────────────────────────────────────────────

/// Stateful IMU preintegrator; call [`process`] for each batch of measurements
/// between keyframes, then [`extract_and_reset`] to obtain the accumulated factor.
#[derive(Debug, Clone)]
pub struct ImuPreintegrator {
    bias: ImuBias,
    factor: ImuFactorWithBias,
    prev_measurement: Option<ImuMeasurement>,
}

impl ImuPreintegrator {
    /// Creates a new preintegrator with the provided initial bias.
    #[must_use]
    pub fn new(bias: ImuBias) -> Self {
        Self {
            bias,
            factor: ImuFactorWithBias::identity(),
            prev_measurement: None,
        }
    }

    /// Returns the current bias estimate.
    #[must_use]
    pub fn bias(&self) -> ImuBias {
        self.bias
    }

    /// Updates the bias and resets the preintegration state.
    pub fn set_bias(&mut self, bias: ImuBias) {
        self.bias = bias;
        self.reset();
    }

    /// Resets the accumulated factor (e.g. after a new keyframe is inserted).
    pub fn reset(&mut self) {
        self.factor = ImuFactorWithBias::identity();
        self.prev_measurement = None;
    }

    /// Integrates a batch of IMU measurements using trapezoidal integration.
    pub fn process(&mut self, measurements: &[ImuMeasurement]) {
        for &meas in measurements {
            self.integrate_step(meas);
        }
    }

    /// Returns the accumulated factor and resets for the next keyframe interval.
    pub fn extract_and_reset(&mut self) -> ImuFactorWithBias {
        let factor = self.factor;
        self.reset();
        factor
    }

    /// Returns the current accumulated position delta and elapsed time without resetting.
    #[must_use]
    pub fn current_dp_dt(&self) -> (Point3D, f32) {
        (self.factor.base.dp, self.factor.base.dt)
    }

    // ── Internal integration step ─────────────────────────────────────────────

    fn integrate_step(&mut self, meas: ImuMeasurement) {
        let Some(prev) = self.prev_measurement else {
            self.prev_measurement = Some(meas);
            return;
        };

        let dt = meas.timestamp - prev.timestamp;
        if dt <= 0.0 || dt > config::IMU_MAX_DT {
            // Reject implausible intervals.
            self.prev_measurement = Some(meas);
            return;
        }

        let bg: Vec3 = [self.bias.gyro.x, self.bias.gyro.y, self.bias.gyro.z];
        let ba: Vec3 = [self.bias.acc.x, self.bias.acc.y, self.bias.acc.z];

        // Trapezoidal midpoint for gyroscope (bias-corrected).
        // 0.5*(a+b) - bias ≡ 0.5*((a-bias)+(b-bias)) but with one fewer subtraction per axis.
        let omega: Vec3 = [
            0.5 * (prev.gyro.x + meas.gyro.x) - bg[0],
            0.5 * (prev.gyro.y + meas.gyro.y) - bg[1],
            0.5 * (prev.gyro.z + meas.gyro.z) - bg[2],
        ];

        // Trapezoidal midpoint for accelerometer (bias-corrected).
        let acc: Vec3 = [
            0.5 * (prev.acc.x + meas.acc.x) - ba[0],
            0.5 * (prev.acc.y + meas.acc.y) - ba[1],
            0.5 * (prev.acc.z + meas.acc.z) - ba[2],
        ];

        // Half-angle rotation: exp(ω·dt/2).  Since exp(ω·t) is additive along the
        // same axis, d_rot = exp(ω·dt) = half_rot² = mat3_mul(half_rot, half_rot).
        // This replaces two exp_so3 calls (each costing sqrt+sin+cos) with one,
        // at the cost of one extra mat3_mul (27 FMAs).
        let half_dt = dt * 0.5;
        let half_rot = exp_so3([omega[0] * half_dt, omega[1] * half_dt, omega[2] * half_dt]);
        let d_rot = mat3_mul(&half_rot, &half_rot);
        let r_prev = self.factor.base.dr;
        let r_new = mat3_mul(&r_prev, &d_rot);

        // Mid-point rotation reuses the already-computed half_rot.
        let r_mid = mat3_mul(&r_prev, &half_rot);
        let acc_world = mat3_vec(&r_mid, acc);

        // Update Δp, Δv.
        let dv = self.factor.base.dv;
        let new_dv = Point3D::new(
            dv.x + acc_world[0] * dt,
            dv.y + acc_world[1] * dt,
            dv.z + acc_world[2] * dt,
        );
        let dp = self.factor.base.dp;
        let new_dp = Point3D::new(
            dp.x + dv.x * dt + 0.5 * acc_world[0] * dt * dt,
            dp.y + dv.y * dt + 0.5 * acc_world[1] * dt * dt,
            dp.z + dv.z * dt + 0.5 * acc_world[2] * dt * dt,
        );

        // Update bias Jacobians (first-order linearisation).
        let sk_acc   = skew(acc);
        let sk_omega = skew(omega); // hoisted — constant for this integration step
        let dt_sq_half = 0.5 * dt * dt;

        // J_v_ba += -R_prev * dt
        // J_p_ba += -R_prev * dt^2/2
        // J_v_bg += -R_prev * [acc]× * J_r_bg * dt   (simplified: ≈ -R * sk_acc * dt)
        // J_p_bg += J_v_bg * dt
        // J_r_bg += dR * (-[omega]× * dt)
        for row in 0..3 {
            // r_row is constant across the inner col loop — hoist it.
            let r_row = [r_prev[row * 3], r_prev[row * 3 + 1], r_prev[row * 3 + 2]];
            let d_row = [d_rot[row * 3], d_rot[row * 3 + 1], d_rot[row * 3 + 2]];

            for col in 0..3 {
                self.factor.j_v_ba[row * 3 + col] += -r_row[col] * dt;
                self.factor.j_p_ba[row * 3 + col] += -r_row[col] * dt_sq_half;

                // J_v_bg contribution: -R * sk_acc[:,col] * dt
                let jvbg_update = -(r_row[0] * sk_acc[col]
                    + r_row[1] * sk_acc[3 + col]
                    + r_row[2] * sk_acc[6 + col]) * dt;
                self.factor.j_v_bg[row * 3 + col] += jvbg_update;
                self.factor.j_p_bg[row * 3 + col] += self.factor.j_v_bg[row * 3 + col] * dt;

                // J_r_bg: dR * (-sk_omega[:,col]) * dt
                let jrbg_update = -(d_row[0] * sk_omega[col]
                    + d_row[1] * sk_omega[3 + col]
                    + d_row[2] * sk_omega[6 + col]) * dt;
                self.factor.j_r_bg[row * 3 + col] += jrbg_update;
            }
        }

        self.factor.base.dt += dt;
        self.factor.base.dr = r_new;
        self.factor.base.dv = new_dv;
        self.factor.base.dp = new_dp;

        self.prev_measurement = Some(meas);
    }
}

// ── Trait impls ───────────────────────────────────────────────────────────────

impl super::Preintegrator for ImuPreintegrator {
    #[inline]
    fn process(&mut self, measurements: &[ImuMeasurement]) {
        ImuPreintegrator::process(self, measurements);
    }

    #[inline]
    fn extract_and_reset(&mut self) -> ImuFactorWithBias {
        ImuPreintegrator::extract_and_reset(self)
    }

    #[inline]
    fn reset(&mut self) {
        ImuPreintegrator::reset(self);
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn make_meas(t: f32, ax: f32, ay: f32, az: f32, gx: f32, gy: f32, gz: f32) -> ImuMeasurement {
        ImuMeasurement {
            timestamp: t,
            acc: Point3D::new(ax, ay, az),
            gyro: Point3D::new(gx, gy, gz),
        }
    }

    #[test]
    fn exp_so3_small_angle_is_near_identity() {
        let eps = 1e-6_f32;
        let r = exp_so3([eps, 0.0, 0.0]);
        // Should be ≈ I
        assert_abs_diff_eq!(r[0], 1.0, epsilon = 1e-4);
        assert_abs_diff_eq!(r[4], 1.0, epsilon = 1e-4);
        assert_abs_diff_eq!(r[8], 1.0, epsilon = 1e-4);
    }

    #[test]
    fn exp_so3_rotation_is_orthogonal() {
        let r = exp_so3([0.3_f32, 0.2, 0.1]);
        let rt = mat3_transpose(&r);
        let rrt = mat3_mul(&r, &rt);
        for i in 0..3 {
            for j in 0..3 {
                assert_abs_diff_eq!(rrt[i * 3 + j], if i == j { 1.0 } else { 0.0 }, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn mat3_transpose_involution() {
        // Transposing twice should return the original matrix.
        let m: Mat3 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let tt = mat3_transpose(&mat3_transpose(&m));
        for (a, b) in m.iter().zip(tt.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-7);
        }
    }

    #[test]
    fn mat3_transpose_swaps_off_diagonal() {
        let m: Mat3 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mt = mat3_transpose(&m);
        // m[1] = 2 (row0,col1) should become mt[3] (row1,col0)
        assert_abs_diff_eq!(m[1], mt[3], epsilon = 1e-7);
        assert_abs_diff_eq!(m[2], mt[6], epsilon = 1e-7);
        assert_abs_diff_eq!(m[5], mt[7], epsilon = 1e-7);
    }

    #[test]
    fn identity_factor_uses_config_identity() {
        let f = ImuFactorWithBias::identity();
        for (a, b) in f.base.dr.iter().zip(config::IDENTITY_MAT3.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-7);
        }
    }

    #[test]
    fn imu_factor_default_equals_identity_rotation() {
        let f = ImuFactor::default();
        for (a, b) in f.dr.iter().zip(config::IDENTITY_MAT3.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-7);
        }
        assert_abs_diff_eq!(f.dt, 0.0, epsilon = 1e-7);
    }

    #[test]
    fn imu_factor_with_bias_default_equals_identity() {
        let f = ImuFactorWithBias::default();
        let g = ImuFactorWithBias::identity();
        for (a, b) in f.base.dr.iter().zip(g.base.dr.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-7);
        }
        assert_eq!(f.j_r_bg, g.j_r_bg);
    }

    #[test]
    fn vec3_type_used_in_exp_so3() {
        use crate::types::Vec3;
        // Compile-time check: exp_so3 accepts Vec3 = [f32; 3].
        let omega: Vec3 = [0.0, 0.0, 0.0];
        let r = exp_so3(omega);
        for (a, b) in r.iter().zip(config::IDENTITY_MAT3.iter()) {
            assert_abs_diff_eq!(a, b, epsilon = 1e-5);
        }
    }

    #[test]
    fn preintegrator_trait_dispatch() {
        use super::super::Preintegrator;

        fn run<P: Preintegrator>(p: &mut P, meas: &[ImuMeasurement]) -> ImuFactorWithBias {
            p.process(meas);
            p.extract_and_reset()
        }

        let mut integ = ImuPreintegrator::new(ImuBias::default());
        let measurements: Vec<ImuMeasurement> = (0..5)
            .map(|i| make_meas(i as f32 * 0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            .collect();
        let factor = run(&mut integ, &measurements);
        assert_abs_diff_eq!(factor.base.dp.x, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn nonzero_acc_bias_reduces_integrated_displacement() {
        // With a +x bias equal to the acceleration, net acc should be zero → no displacement.
        use crate::types::ImuBias;
        let acc_bias = 2.0_f32;
        let bias = ImuBias {
            acc: Point3D::new(acc_bias, 0.0, 0.0),
            gyro: Point3D::default(),
        };
        let mut integrator = ImuPreintegrator::new(bias);
        let steps = 201_u32;
        let measurements: Vec<ImuMeasurement> = (0..steps)
            .map(|i| make_meas(i as f32 * 0.005, acc_bias, 0.0, 0.0, 0.0, 0.0, 0.0))
            .collect();
        integrator.process(&measurements);
        let factor = integrator.extract_and_reset();
        // Net acceleration = 2.0 - 2.0 = 0 → should stay near rest.
        assert_abs_diff_eq!(factor.base.dp.x, 0.0, epsilon = 0.05);
        assert_abs_diff_eq!(factor.base.dv.x, 0.0, epsilon = 0.05);
    }

    #[test]
    fn preintegrator_reset_clears_accumulated_state() {
        let mut integrator = ImuPreintegrator::new(ImuBias::default());
        let measurements: Vec<ImuMeasurement> = (0..10)
            .map(|i| make_meas(i as f32 * 0.005, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            .collect();
        integrator.process(&measurements);
        integrator.reset();
        // After reset, extracted factor should be identity.
        let factor = integrator.extract_and_reset();
        assert_abs_diff_eq!(factor.base.dt, 0.0, epsilon = 1e-7);
        assert_abs_diff_eq!(factor.base.dp.x, 0.0, epsilon = 1e-7);
    }

    #[test]
    fn zero_gyro_zero_acc_stays_at_rest() {
        let mut integrator = ImuPreintegrator::new(ImuBias::default());
        let measurements: Vec<ImuMeasurement> = (0..10)
            .map(|i| make_meas(i as f32 * 0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            .collect();
        integrator.process(&measurements);
        let factor = integrator.extract_and_reset();
        assert_abs_diff_eq!(factor.base.dp.x, 0.0, epsilon = 1e-6);
        assert_abs_diff_eq!(factor.base.dv.z, 0.0, epsilon = 1e-6);
    }

    #[test]
    fn constant_acceleration_integration() {
        // Pure +x acceleration of 2 m/s² for 1 second (200 steps at 5 ms).
        let mut integrator = ImuPreintegrator::new(ImuBias::default());
        let steps = 201_u32;
        let measurements: Vec<ImuMeasurement> = (0..steps)
            .map(|i| make_meas(i as f32 * 0.005, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            .collect();
        integrator.process(&measurements);
        let factor = integrator.extract_and_reset();
        // Δp_x ≈ ½ a t² = 0.5 * 2 * 1² = 1.0 m
        assert_abs_diff_eq!(factor.base.dp.x, 1.0, epsilon = 0.05);
        // Δv_x ≈ a * t = 2 m/s
        assert_abs_diff_eq!(factor.base.dv.x, 2.0, epsilon = 0.05);
    }
}
