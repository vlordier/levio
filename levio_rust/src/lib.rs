//! LEVIO – Lightweight Embedded Visual Inertial Odometry
//!
//! A Rust port of the LEVIO VIO system published in IEEE Sensors Journal (2026).
//! Fuses monocular vision with IMU measurements to recover metric-scale 6-DOF camera poses.
//!
//! # Architecture
//!
//! The pipeline mirrors the reference C implementation:
//! 1. [`features`] – ORB detection (FAST + Harris + BRIEF) and brute-force Hamming matching.
//! 2. [`visual_odometry`] – EPnP RANSAC pose estimation and 8-point essential matrix bootstrap.
//! 3. [`optimizer`] – IMU preintegration and windowed Gauss-Newton pose graph optimization.
//!
//! All public APIs return [`error::LevioError`] on failure. The crate is
//! `#![forbid(unsafe_code)]` and compiled with `#![deny(clippy::all, clippy::pedantic)]`.
//!
//! # `no_std` support
//!
//! Disable the default `std` feature for bare-metal targets:
//! ```text
//! cargo build --target riscv32imafc-unknown-none-elf --no-default-features
//! ```
//! A global allocator must be provided by the firmware crate (e.g. backed by
//! GAP9's 1.5 MB L2 SRAM).

// Bare-metal no_std when the "std" feature is disabled.
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![deny(
    clippy::all,
    clippy::pedantic,
    missing_docs,
    rust_2018_idioms
)]
#![allow(
    clippy::module_name_repetitions,
    // Cast truncation/precision loss appear in image-processing pixel arithmetic.
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    // `must_use_candidate` would require #[must_use] on every getter; we add it selectively.
    clippy::must_use_candidate,
    // Allow many-argument functions in algorithm implementations (EPnP, optimizer, etc.).
    clippy::too_many_arguments,
    clippy::too_many_lines,
    // Allow single-letter variable names common in linear algebra (a, b, r, t …).
    clippy::similar_names,
    // Determinant and inverse routines conventionally use a..i for the 9 matrix entries.
    clippy::many_single_char_names,
    // Doc-markdown: reference identifiers without backticks are common in algorithm docs.
    clippy::doc_markdown,
    // Copy types passed by reference: acceptable in generated/algorithm code.
    clippy::trivially_copy_pass_by_ref,
    // usize → i32/i64 casts are bounded by image dimensions (< 2^31 guaranteed).
    clippy::cast_possible_wrap,
    // let..else is not always clearer than early-return patterns.
    clippy::manual_let_else,
    // map_or simplification is subjective.
    // Range-indexed loops in linear-algebra code use the index for multiple arrays.
    clippy::needless_range_loop,
    // Suggest using `writeln!` in Display impls - handled explicitly.
    clippy::unused_self,
    // Format string can use inline captures but older style is explicit.
    clippy::uninlined_format_args,
)]

// Heap allocation via the alloc crate on bare-metal targets.
// On hosted builds (feature = "std") alloc is provided transitively by std.
#[cfg(not(feature = "std"))]
extern crate alloc;

// Float intrinsics (sqrt, etc.) are in std on hosted builds.
// On no_std bare-metal targets they must be provided by libm; this trait
// re-exposes them under the same names so call sites are unchanged.
#[cfg(not(feature = "std"))]
pub(crate) mod math {
    pub(crate) trait FloatExt {
        fn sqrt(self) -> f32;
        fn sin(self) -> f32;
        fn cos(self) -> f32;
    }
    impl FloatExt for f32 {
        #[inline(always)]
        fn sqrt(self) -> f32 { libm::sqrtf(self) }
        #[inline(always)]
        fn sin(self) -> f32 { libm::sinf(self) }
        #[inline(always)]
        fn cos(self) -> f32 { libm::cosf(self) }
    }
}

pub mod config;
pub mod error;
pub mod features;
pub mod linalg;
pub mod optimizer;
pub mod pose_graph;
pub mod types;
pub mod visual_odometry;
