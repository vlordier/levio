//! Criterion benchmarks for the LEVIO Rust implementation.
//!
//! Run with: `cargo bench`
//! HTML report generated in `target/criterion/`.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use levio::{
    config,
    features::{matcher::BfMatcher, orb::OrbDetector},
    linalg::{
        matrix::Matrix,
        solver::solve_linear_gaussian,
        svd,
    },
    optimizer::imu_preintegration::{exp_so3, mat3_mul, mat3_transpose, mat3_vec, skew, ImuPreintegrator},
    types::{CameraIntrinsics, ImageData, ImuBias, ImuMeasurement, Point2D, Point3D},
    visual_odometry::triangulation::triangulate_point,
};

// ── Matrix benchmarks ─────────────────────────────────────────────────────────

fn bench_matmul(c: &mut Criterion) {
    let mut g = c.benchmark_group("matrix");
    for n in [3_usize, 8, 12, 32] {
        let data: Vec<f32> = (0..n * n).map(|i| (i as f32) * 0.01).collect();
        let a = Matrix::from_slice(n, n, &data).unwrap();
        let b = a.clone();
        g.bench_with_input(BenchmarkId::new("matmul", n), &n, |bench, _| {
            bench.iter(|| black_box(a.matmul(black_box(&b)).unwrap()));
        });
    }
    g.finish();
}

fn bench_inv3x3(c: &mut Criterion) {
    let data = [2.0_f32, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
    let m = Matrix::from_slice(3, 3, &data).unwrap();
    c.bench_function("matrix/inv3x3", |b| {
        b.iter(|| black_box(m.inv3x3().unwrap()));
    });
}

// ── SVD / Jacobi benchmarks ───────────────────────────────────────────────────

fn bench_jacobi_eigen(c: &mut Criterion) {
    let mut g = c.benchmark_group("svd");
    for n in [3_usize, 9, 12] {
        let size = n * n;
        let data: Vec<f32> = (0..size)
            .map(|i| {
                let r = i / n;
                let col = i % n;
                if r == col { (r + 1) as f32 } else { 0.1_f32 }
            })
            .collect();
        g.bench_with_input(BenchmarkId::new("jacobi_eigen", n), &n, |bench, &sz| {
            bench.iter(|| {
                let mut a = data.clone();
                let mut v = vec![0.0_f32; sz * sz];
                let mut d = vec![0.0_f32; sz];
                let _ = svd::jacobi_eigen(
                    black_box(&mut a),
                    black_box(&mut v),
                    black_box(&mut d),
                    sz,
                    100,
                    1e-10,
                );
            });
        });
    }
    g.finish();
}

fn bench_svd_3x3(c: &mut Criterion) {
    let data = [3.0_f32, 2.0, 2.0, 2.0, 3.0, -2.0, 2.0, -2.0, 3.0];
    let a = Matrix::from_slice(3, 3, &data).unwrap();
    c.bench_function("svd/thin_3x3", |b| {
        b.iter(|| black_box(svd::svd(black_box(&a)).unwrap()));
    });
}

// ── Solver benchmarks ─────────────────────────────────────────────────────────

fn bench_gaussian_3x3(c: &mut Criterion) {
    c.bench_function("solver/gaussian_3x3", |b| {
        b.iter(|| {
            let mut a = [2.0_f32, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0];
            let bv = [8.0_f32, -11.0, -3.0];
            let mut x = [0.0_f32; 3];
            let _ = solve_linear_gaussian(
                black_box(&mut a),
                black_box(&bv),
                black_box(&mut x),
                3,
            );
        });
    });
}

// ── Feature detection benchmarks ─────────────────────────────────────────────

fn bench_orb_detect(c: &mut Criterion) {
    let w = config::IMG_WIDTH;
    let h = config::IMG_HEIGHT;
    // Synthetic checkerboard image.
    let pixels: Vec<u8> = (0..usize::from(h))
        .flat_map(|y| {
            (0..usize::from(w)).map(move |x| {
                if (x + y) % 4 < 2 { 200_u8 } else { 50_u8 }
            })
        })
        .collect();
    let img = ImageData::new(w, h, pixels).unwrap();
    let mut det = OrbDetector::new(w, h);

    c.bench_function("features/orb_detect", |b| {
        b.iter(|| black_box(det.detect(black_box(&img)).unwrap()));
    });
}

fn bench_hamming_distance(c: &mut Criterion) {
    use levio::features::matcher::hamming_distance;
    let a = [0xDEAD_BEEF_u32; 8];
    let b = [0xCAFE_BABE_u32; 8];
    c.bench_function("features/hamming_256", |b_bench| {
        b_bench.iter(|| black_box(hamming_distance(black_box(&a), black_box(&b))));
    });
}

// ── IMU preintegration benchmark ──────────────────────────────────────────────

fn bench_imu_preintegration(c: &mut Criterion) {
    let measurements: Vec<ImuMeasurement> = (0..200)
        .map(|i| ImuMeasurement {
            timestamp: i as f32 * config::IMU_SAMPLING_PERIOD,
            acc: Point3D::new(0.0, 0.0, config::GRAVITY_MAGNITUDE),
            gyro: Point3D::new(0.01, 0.0, 0.0),
        })
        .collect();

    c.bench_function("optimizer/imu_preintegrate_200_steps", |b| {
        b.iter(|| {
            let mut integrator = ImuPreintegrator::new(ImuBias::default());
            integrator.process(black_box(&measurements));
            black_box(integrator.extract_and_reset())
        });
    });
}

fn bench_exp_so3(c: &mut Criterion) {
    let mut g = c.benchmark_group("optimizer/so3");

    // Normal path (θ > threshold)
    g.bench_function("exp_so3_normal", |b| {
        b.iter(|| black_box(exp_so3(black_box([0.1_f32, 0.2, 0.3]))));
    });

    // Small-angle path (θ < 1e-12)
    g.bench_function("exp_so3_small_angle", |b| {
        b.iter(|| black_box(exp_so3(black_box([1e-14_f32, 0.0, 0.0]))));
    });

    // Near-π (stress the cos/sin near singularity)
    g.bench_function("exp_so3_near_pi", |b| {
        let pi: f32 = core::f32::consts::PI;
        b.iter(|| black_box(exp_so3(black_box([pi - 1e-4, 0.0_f32, 0.0]))));
    });

    g.bench_function("skew", |b| {
        b.iter(|| black_box(skew(black_box([0.1_f32, 0.2, 0.3]))));
    });

    g.bench_function("mat3_mul", |b| {
        let a = black_box([1.0_f32,2.0,3.0, 4.0,5.0,6.0, 7.0,8.0,9.0]);
        let bb = black_box([9.0_f32,8.0,7.0, 6.0,5.0,4.0, 3.0,2.0,1.0]);
        b.iter(|| black_box(mat3_mul(black_box(&a), black_box(&bb))));
    });

    g.bench_function("mat3_vec", |b| {
        let r = exp_so3([0.1_f32, 0.2, 0.3]);
        let v = [1.0_f32, -0.5, 0.75];
        b.iter(|| black_box(mat3_vec(black_box(&r), black_box(v))));
    });

    g.bench_function("mat3_transpose", |b| {
        let r = exp_so3([0.1_f32, 0.2, 0.3]);
        b.iter(|| black_box(mat3_transpose(black_box(&r))));
    });

    g.finish();
}

fn bench_triangulate(c: &mut Criterion) {
    let k = CameraIntrinsics { fx: 200.0, fy: 200.0, cx: 80.0, cy: 60.0 };
    let pose1 = levio::types::identity_pose();
    let pose2: levio::types::Pose = [
        1.0, 0.0, 0.0, -1.0,
        0.0, 1.0, 0.0,  0.0,
        0.0, 0.0, 1.0,  0.0,
        0.0, 0.0, 0.0,  1.0,
    ];

    // Project a known 3-D point to get realistic pixel coordinates.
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

    c.bench_function("visual_odometry/triangulate_point", |b| {
        b.iter(|| {
            black_box(triangulate_point(
                black_box(pt1),
                black_box(pt2),
                black_box(&pose1),
                black_box(&pose2),
                black_box(&k),
            ))
        });
    });
}

// ── BF matcher benchmark ──────────────────────────────────────────────────────

fn bench_bf_matcher(c: &mut Criterion) {
    use levio::types::{OrbFeatures, Point2D};

    let n = 200_usize;
    let mk_feats = |offset: u16| {
        let keypoints: Vec<Point2D> = (0..n)
            .map(|i| Point2D::new(i as u16 * 1 + offset, i as u16 + offset))
            .collect();
        let descriptors: Vec<[u32; 8]> = (0..n)
            .map(|i| {
                let v = i as u32;
                [v, v >> 1, v >> 2, v >> 3, v >> 4, v >> 5, v >> 6, v >> 7]
            })
            .collect();
        OrbFeatures { keypoints, descriptors }
    };

    let query = mk_feats(0);
    let train = mk_feats(2);
    let matcher = BfMatcher::new();

    c.bench_function("features/bf_match_200x200", |b| {
        b.iter(|| {
            black_box(matcher.match_features(black_box(&query), black_box(&train), None))
        });
    });
}

// ── Registration ─────────────────────────────────────────────────────────────

criterion_group!(
    benches,
    bench_matmul,
    bench_inv3x3,
    bench_jacobi_eigen,
    bench_svd_3x3,
    bench_gaussian_3x3,
    bench_orb_detect,
    bench_hamming_distance,
    bench_imu_preintegration,
    bench_exp_so3,
    bench_bf_matcher,
    bench_triangulate,
);
criterion_main!(benches);
