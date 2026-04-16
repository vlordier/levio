//! Heap-allocation profiling for LEVIO hot-path operations.
//!
//! Uses a counting GlobalAlloc wrapper to measure bytes allocated per call,
//! distinguishing cold (first call / setup) from warm (steady-state) paths.
//!
//! Run:  cargo run --example alloc_bench --release

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, Ordering};

// ── Counting allocator ────────────────────────────────────────────────────────

static LIVE_BYTES: AtomicI64 = AtomicI64::new(0);
static ALLOC_COUNT: AtomicI64 = AtomicI64::new(0);
static ALLOC_BYTES: AtomicI64 = AtomicI64::new(0);
static ENABLED: AtomicI64 = AtomicI64::new(0);

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = System.alloc(layout);
        if !ptr.is_null() && ENABLED.load(Ordering::Relaxed) != 0 {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size() as i64, Ordering::Relaxed);
            LIVE_BYTES.fetch_add(layout.size() as i64, Ordering::Relaxed);
        }
        ptr
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE_BYTES.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = System.realloc(ptr, layout, new_size);
        if !new_ptr.is_null() && ENABLED.load(Ordering::Relaxed) != 0 {
            let delta = new_size as i64 - layout.size() as i64;
            if delta > 0 {
                ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
                ALLOC_BYTES.fetch_add(delta, Ordering::Relaxed);
                LIVE_BYTES.fetch_add(delta, Ordering::Relaxed);
            }
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn reset() {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
}
fn enable()  { ENABLED.store(1, Ordering::SeqCst); }
fn disable() { ENABLED.store(0, Ordering::SeqCst); }
fn snapshot() -> (i64, i64) {
    (ALLOC_COUNT.load(Ordering::SeqCst), ALLOC_BYTES.load(Ordering::SeqCst))
}

fn report(label: &str, cold: (i64, i64), warm: (i64, i64)) {
    println!(
        "  {:<38}  cold: {:>3} allocs / {:>7} B   warm: {:>3} allocs / {:>7} B",
        label, cold.0, cold.1, warm.0, warm.1,
    );
}

// ── Subjects ──────────────────────────────────────────────────────────────────

use levio::{
    config,
    features::{matcher::BfMatcher, orb::OrbDetector},
    linalg::{solver::solve_linear_gaussian, svd},
    optimizer::imu_preintegration::{exp_so3, mat3_mul, skew, ImuPreintegrator},
    types::{
        CameraIntrinsics, ImuBias, ImuMeasurement, ImageData, OrbFeatures, Point2D, Point3D,
    },
    visual_odometry::triangulation::triangulate_point,
};

fn measure_imu_preintegrate() {
    let measurements: Vec<ImuMeasurement> = (0..200)
        .map(|i| ImuMeasurement {
            timestamp: i as f32 * config::IMU_SAMPLING_PERIOD,
            acc: Point3D::new(0.0, 0.0, config::GRAVITY_MAGNITUDE),
            gyro: Point3D::new(0.01, 0.0, 0.0),
        })
        .collect();

    // cold
    reset(); enable();
    let mut integ = ImuPreintegrator::new(ImuBias::default());
    integ.process(&measurements);
    let _ = integ.extract_and_reset();
    let cold = snapshot(); disable();

    // warm
    reset(); enable();
    let mut integ2 = ImuPreintegrator::new(ImuBias::default());
    integ2.process(&measurements);
    let _ = integ2.extract_and_reset();
    let warm = snapshot(); disable();

    report("imu_preintegrate (200 steps)", cold, warm);
}

fn measure_orb_detect() {
    let w = config::IMG_WIDTH;
    let h = config::IMG_HEIGHT;
    let pixels: Vec<u8> = (0..usize::from(h))
        .flat_map(|y| (0..usize::from(w)).map(move |x| if (x + y) % 4 < 2 { 200 } else { 50 }))
        .collect();
    let img = ImageData::new(w, h, pixels).unwrap();

    // cold: new() + first detect
    reset(); enable();
    let mut det = OrbDetector::new(w, h);
    let _ = det.detect(&img).unwrap();
    let cold = snapshot(); disable();

    // warm: subsequent detect on pre-allocated detector
    reset(); enable();
    let _ = det.detect(&img).unwrap();
    let warm = snapshot(); disable();

    report("orb_detect (160×120)", cold, warm);
}

fn measure_bf_match() {
    let n = 200_usize;
    let mk_feats = |offset: u16| OrbFeatures {
        keypoints: (0..n).map(|i| Point2D::new(i as u16 + offset, i as u16 + offset)).collect(),
        descriptors: (0..n).map(|i| {
            let v = i as u32;
            [v, v >> 1, v >> 2, v >> 3, v >> 4, v >> 5, v >> 6, v >> 7]
        }).collect(),
    };
    let query = mk_feats(0);
    let train = mk_feats(2);
    let mut out = Vec::new();

    // cold: new matcher + first match (scratch grows)
    let mut matcher = BfMatcher::new();
    reset(); enable();
    matcher.match_cross_check_into(&query, &train, &mut out);
    let cold = snapshot(); disable();

    // warm: second match (scratch already sized)
    out.clear();
    reset(); enable();
    matcher.match_cross_check_into(&query, &train, &mut out);
    let warm = snapshot(); disable();

    report("bf_match (200×200)", cold, warm);
}

fn measure_triangulate() {
    let k = CameraIntrinsics { fx: 200.0, fy: 200.0, cx: 80.0, cy: 60.0 };
    let pose1 = levio::types::identity_pose();
    let pose2: levio::types::Pose = [
        1.0, 0.0, 0.0, -1.0,
        0.0, 1.0, 0.0,  0.0,
        0.0, 0.0, 1.0,  0.0,
        0.0, 0.0, 0.0,  1.0,
    ];
    let world = Point3D::new(0.5, 0.2, 5.0);
    let project = |pose: &levio::types::Pose| {
        let x = pose[0]*world.x + pose[1]*world.y + pose[2]*world.z + pose[3];
        let y = pose[4]*world.x + pose[5]*world.y + pose[6]*world.z + pose[7];
        let z = pose[8]*world.x + pose[9]*world.y + pose[10]*world.z + pose[11];
        Point2D::new((k.fx * x / z + k.cx).round() as u16,
                     (k.fy * y / z + k.cy).round() as u16)
    };
    let pt1 = project(&pose1);
    let pt2 = project(&pose2);

    // cold = warm (no state)
    reset(); enable();
    let _ = triangulate_point(pt1, pt2, &pose1, &pose2, &k);
    let cold = snapshot(); disable();

    reset(); enable();
    let _ = triangulate_point(pt1, pt2, &pose1, &pose2, &k);
    let warm = snapshot(); disable();

    report("triangulate_point", cold, warm);
}

fn measure_svd() {
    let data = [3.0_f32, 2.0, 2.0, 2.0, 3.0, -2.0, 2.0, -2.0, 3.0];
    use levio::linalg::matrix::Matrix;
    let a = Matrix::from_slice(3, 3, &data).unwrap();

    reset(); enable();
    let _ = svd::svd(&a).unwrap();
    let cold = snapshot(); disable();

    reset(); enable();
    let _ = svd::svd(&a).unwrap();
    let warm = snapshot(); disable();

    report("svd_3x3", cold, warm);
}

fn measure_gaussian() {
    reset(); enable();
    let mut a = [2.0_f32, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0];
    let b = [8.0_f32, -11.0, -3.0];
    let mut x = [0.0_f32; 3];
    let _ = solve_linear_gaussian(&mut a, &b, &mut x, 3);
    let cold = snapshot(); disable();

    reset(); enable();
    let mut a2 = [2.0_f32, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0];
    let _ = solve_linear_gaussian(&mut a2, &b, &mut x, 3);
    let warm = snapshot(); disable();

    report("solver/gaussian_3x3", cold, warm);
}

fn measure_primitives() {
    let ops: &[(&str, Box<dyn Fn()>)] = &[
        ("exp_so3",  Box::new(|| { let _ = std::hint::black_box(exp_so3([0.1, 0.2, 0.3])); })),
        ("mat3_mul", Box::new(|| {
            let a = [1.0_f32,2.0,3.0,4.0,5.0,6.0,7.0,8.0,9.0];
            let b = [9.0_f32,8.0,7.0,6.0,5.0,4.0,3.0,2.0,1.0];
            let _ = std::hint::black_box(mat3_mul(&a, &b));
        })),
        ("skew",     Box::new(|| { let _ = std::hint::black_box(skew([0.1, 0.2, 0.3])); })),
    ];
    for (name, f) in ops {
        reset(); enable(); f(); let cold = snapshot(); disable();
        reset(); enable(); f(); let warm = snapshot(); disable();
        report(name, cold, warm);
    }
}

// ── main ──────────────────────────────────────────────────────────────────────

fn main() {
    println!("\nLEVIO heap-allocation profile (--release build)");
    println!("{}", "=".repeat(80));
    println!(
        "  {:<38}  {:^28}   {:^28}",
        "operation", "cold (first call)", "warm (steady-state)"
    );
    println!("{}", "-".repeat(80));

    println!("\n[primitives — expect 0 allocs everywhere]");
    measure_primitives();

    println!("\n[pipeline — warm path should be 0 allocs except SVD]");
    measure_imu_preintegrate();
    measure_triangulate();
    measure_svd();
    measure_gaussian();

    println!("\n[detector / matcher — cold includes pre-alloc, warm = 0]");
    measure_orb_detect();
    measure_bf_match();

    println!();
}
