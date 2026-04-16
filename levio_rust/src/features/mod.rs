//! Feature detection and matching for the LEVIO front-end.
//!
//! Implements the ORB pipeline used in the C GAP9 port:
//! - [`orb`] — FAST corner detection with Harris scoring, Gaussian blur, BRIEF descriptors.
//! - [`matcher`] — Brute-force Hamming-distance matching with spatial-flow filtering.

pub mod matcher;
pub mod orb;

pub use matcher::BfMatcher;
pub use orb::OrbDetector;

use crate::error::LevioError;
use crate::types::{FeatureMatch, ImageData};

// ── Traits ────────────────────────────────────────────────────────────────────

/// Static-dispatch interface for single-frame feature detectors.
///
/// Implementations must be stateless or hold only pre-computed read-only state
/// (e.g. precomputed circle offsets). `detect` must not write to any shared
/// mutable state — realtime-safe by contract.
pub trait FeatureDetector {
    /// The feature set produced by this detector.
    type Features;
    /// Detects features in `img` and returns the result.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the image is incompatible with this detector.
    fn detect(&self, img: &ImageData) -> Result<Self::Features, LevioError>;
}

/// Static-dispatch interface for descriptor matchers.
///
/// Both methods must operate without any shared mutable state.
/// `match_features_into` is the realtime-safe variant: it appends into a
/// caller-supplied buffer, avoiding heap allocation when the buffer has
/// sufficient capacity.
pub trait DescriptorMatcher {
    /// The feature set this matcher operates on.
    type Features;

    /// Returns the best match per query descriptor as a fresh `Vec`.
    fn match_features(
        &self,
        query: &Self::Features,
        train: &Self::Features,
        max_flow: Option<u16>,
    ) -> Vec<FeatureMatch>;

    /// Realtime-safe variant: appends matches into the pre-allocated `out` buffer.
    ///
    /// The caller must clear `out` before calling if fresh results are desired.
    /// No heap allocation occurs as long as `out.capacity()` is sufficient.
    fn match_features_into(
        &self,
        query: &Self::Features,
        train: &Self::Features,
        max_flow: Option<u16>,
        out: &mut Vec<FeatureMatch>,
    );
}
