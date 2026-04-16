//! Feature detection and matching for the LEVIO front-end.
//!
//! Implements the ORB pipeline used in the C GAP9 port:
//! - [`orb`] — FAST corner detection with Harris scoring, Gaussian blur, BRIEF descriptors.
//! - [`matcher`] — Brute-force Hamming-distance matching with spatial-flow filtering.

pub mod matcher;
pub mod orb;

pub use matcher::BfMatcher;
pub use orb::OrbDetector;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use crate::error::LevioError;
use crate::types::{FeatureMatch, ImageData};

// ── Traits ────────────────────────────────────────────────────────────────────

/// Static-dispatch interface for single-frame feature detectors.
///
/// Implementations may hold pre-allocated scratch buffers (`&mut self`)
/// that are reused across calls to avoid per-frame heap allocation.
/// Realtime-safe by contract: no allocation inside the hot path once the
/// detector has been constructed.
pub trait FeatureDetector {
    /// The feature set produced by this detector.
    type Features: Default;

    /// Detects features in `img` and returns the result.
    ///
    /// `&mut self` allows implementations to reuse internal scratch buffers.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the image is incompatible with this detector.
    fn detect(&mut self, img: &ImageData) -> Result<Self::Features, LevioError>;

    /// Realtime-safe variant: writes detected features into `out`, reusing its
    /// existing `Vec` allocations.  No heap allocation occurs on warm frames.
    ///
    /// The default implementation calls [`detect`] and overwrites `out`.
    /// Implementations should override this for true zero-allocation behaviour.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the image is incompatible with this detector.
    fn detect_into(&mut self, img: &ImageData, out: &mut Self::Features) -> Result<(), LevioError> {
        *out = self.detect(img)?;
        Ok(())
    }
}

/// Static-dispatch interface for descriptor matchers.
///
/// Implementors must provide only [`match_features_into`]; [`match_features`]
/// has a default implementation that delegates to it.
/// `match_features_into` is the realtime-safe variant: it appends into a
/// caller-supplied buffer, avoiding heap allocation when the buffer has
/// sufficient capacity.
pub trait DescriptorMatcher {
    /// The feature set this matcher operates on.
    type Features;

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

    /// Returns the best match per query descriptor as a fresh `Vec`.
    ///
    /// Default implementation delegates to [`match_features_into`];
    /// implementors only need to provide that method.
    fn match_features(
        &self,
        query: &Self::Features,
        train: &Self::Features,
        max_flow: Option<u16>,
    ) -> Vec<FeatureMatch> {
        let mut out = Vec::new();
        self.match_features_into(query, train, max_flow, &mut out);
        out
    }
}
