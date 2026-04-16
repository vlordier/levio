//! Core geometric and sensor types used throughout the LEVIO pipeline.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
#[cfg(not(feature = "std"))]
use crate::math::FloatExt as _;
use crate::config;

// ── 2-D / 3-D Geometry ────────────────────────────────────────────────────────

/// Integer 2-D pixel coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(C)]
pub struct Point2D {
    /// Horizontal pixel coordinate.
    pub x: u16,
    /// Vertical pixel coordinate.
    pub y: u16,
}

impl Point2D {
    /// Constructs a new [`Point2D`].
    #[inline]
    #[must_use]
    pub const fn new(x: u16, y: u16) -> Self {
        Self { x, y }
    }
}

/// Sub-pixel-precision 2-D point in image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Point2Df {
    /// Horizontal coordinate.
    pub x: f32,
    /// Vertical coordinate.
    pub y: f32,
}

impl Point2Df {
    /// Constructs a new [`Point2Df`].
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

/// 3-D point in Cartesian coordinates (float).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct Point3D {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Z coordinate.
    pub z: f32,
}

impl Point3D {
    /// Constructs a new [`Point3D`].
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Euclidean distance to another point.
    #[inline]
    #[must_use]
    pub fn distance_to(&self, other: &Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    /// Returns the point as a `[f32; 3]` array `[x, y, z]`.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

// ── IMU ───────────────────────────────────────────────────────────────────────

/// A single IMU sample with timestamp and 3-D inertial measurements.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct ImuMeasurement {
    /// Sample timestamp (seconds).
    pub timestamp: f32,
    /// Accelerometer reading (m/s²) in body frame.
    pub acc: Point3D,
    /// Gyroscope reading (rad/s) in body frame.
    pub gyro: Point3D,
}

// ── ORB Feature Types ─────────────────────────────────────────────────────────

/// 256-bit ORB/BRIEF descriptor packed as [`config::ORB_DESCRIPTOR_WORDS`] `u32` words.
pub type OrbDescriptor = [u32; config::ORB_DESCRIPTOR_WORDS];

/// A set of ORB keypoints and their descriptors for a single frame.
#[derive(Debug, Clone, Default)]
pub struct OrbFeatures {
    /// Pixel coordinates of detected keypoints.
    pub keypoints: Vec<Point2D>,
    /// BRIEF descriptors, one per keypoint.
    pub descriptors: Vec<OrbDescriptor>,
}

impl OrbFeatures {
    /// Returns the number of detected features.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.keypoints.len()
    }

    /// Returns `true` if no features were detected.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keypoints.is_empty()
    }
}

/// A match between a feature in one frame and a feature in another frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct FeatureMatch {
    /// Index into the first frame's keypoint list.
    pub feat_idx0: u16,
    /// Index into the second frame's keypoint list.
    pub feat_idx1: u16,
    /// Hamming distance between the two descriptors (lower = better).
    pub score: u8,
}

// ── Image ─────────────────────────────────────────────────────────────────────

/// A greyscale image with pixel data stored row-major.
#[derive(Debug, Clone)]
pub struct ImageData {
    /// Image width in pixels.
    pub width: u16,
    /// Image height in pixels.
    pub height: u16,
    /// Row-major pixel buffer; `pixels[y * width + x]`.
    pub pixels: Vec<u8>,
}

impl ImageData {
    /// Constructs a new [`ImageData`] from a pixel buffer.
    ///
    /// Returns `None` if `pixels.len() != width * height`.
    #[must_use]
    pub fn new(width: u16, height: u16, pixels: Vec<u8>) -> Option<Self> {
        if pixels.len() != usize::from(width) * usize::from(height) {
            return None;
        }
        Some(Self { width, height, pixels })
    }

    /// Returns the pixel value at `(x, y)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get_pixel(&self, x: u16, y: u16) -> Option<u8> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = usize::from(y) * usize::from(self.width) + usize::from(x);
        self.pixels.get(idx).copied()
    }
}

// ── Vec3 / Point3D conversion tests ───────────────────────────────────────────

#[cfg(test)]
mod vec3_tests {
    use super::*;

    #[test]
    fn point3d_into_vec3_roundtrip() {
        let p = Point3D::new(1.0, -2.5, 0.75);
        let v: Vec3 = p.into();
        assert_eq!(v, [1.0_f32, -2.5, 0.75]);
    }

    #[test]
    fn vec3_into_point3d_roundtrip() {
        let v: Vec3 = [3.0, 0.0, -1.0];
        let p: Point3D = v.into();
        assert_eq!(p, Point3D::new(3.0, 0.0, -1.0));
    }

    #[test]
    fn point3d_vec3_roundtrip() {
        let p = Point3D::new(0.1, 0.2, 0.3);
        let recovered: Point3D = Vec3::from(p).into();
        assert_eq!(p, recovered);
    }
}

// ── Rotation / Pose ───────────────────────────────────────────────────────────

/// 3×3 row-major rotation matrix (`float[9]` in C).
///
/// Stored as `[r00, r01, r02, r10, r11, r12, r20, r21, r22]`.
pub type Mat3 = [f32; 9];

/// 3-element `f32` vector (`float[3]` in C).
///
/// Used for translation vectors, 3-D coordinates, and bias estimates.
pub type Vec3 = [f32; 3];

impl From<Point3D> for Vec3 {
    #[inline]
    fn from(p: Point3D) -> Self {
        [p.x, p.y, p.z]
    }
}

impl From<Vec3> for Point3D {
    #[inline]
    fn from(v: Vec3) -> Self {
        Point3D::new(v[0], v[1], v[2])
    }
}

/// A 4×4 row-major SE(3) transformation matrix `[R | t; 0 0 0 1]`.
pub type Pose = [f32; 16];

/// Returns the 4×4 identity pose.
#[must_use]
pub const fn identity_pose() -> Pose {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

// ── Camera Intrinsics ─────────────────────────────────────────────────────────

/// Pinhole camera intrinsic parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct CameraIntrinsics {
    /// Focal length x (pixels).
    pub fx: f32,
    /// Focal length y (pixels).
    pub fy: f32,
    /// Principal point x (pixels).
    pub cx: f32,
    /// Principal point y (pixels).
    pub cy: f32,
}

impl CameraIntrinsics {
    /// Constructs a [`CameraIntrinsics`] from explicit values.
    #[inline]
    #[must_use]
    pub const fn new(fx: f32, fy: f32, cx: f32, cy: f32) -> Self {
        Self { fx, fy, cx, cy }
    }

    /// Normalises a pixel point to the normalised image plane.
    #[inline]
    #[must_use]
    pub fn normalise(&self, pt: Point2D) -> Point2Df {
        Point2Df {
            x: (f32::from(pt.x) - self.cx) / self.fx,
            y: (f32::from(pt.y) - self.cy) / self.fy,
        }
    }

    /// Projects a normalised point back to pixel coordinates.
    #[inline]
    #[must_use]
    pub fn project(&self, pt: Point2Df) -> Point2Df {
        Point2Df {
            x: pt.x * self.fx + self.cx,
            y: pt.y * self.fy + self.cy,
        }
    }
}

impl Default for CameraIntrinsics {
    fn default() -> Self {
        Self::new(
            config::CAMERA_FX,
            config::CAMERA_FY,
            config::CAMERA_CX,
            config::CAMERA_CY,
        )
    }
}

// ── IMU Bias ──────────────────────────────────────────────────────────────────

/// Sentinel `i16` value stored in `prev_wp_ids` to indicate no world-point association.
pub const NO_WP_ID: i16 = -1;

/// Accelerometer and gyroscope bias estimates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct ImuBias {
    /// Accelerometer bias (m/s²).
    pub acc: Point3D,
    /// Gyroscope bias (rad/s).
    pub gyro: Point3D,
}
