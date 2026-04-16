//! Feature detection and matching for the LEVIO front-end.
//!
//! Implements the ORB pipeline used in the C GAP9 port:
//! - [`orb`] — FAST corner detection with Harris scoring, Gaussian blur, BRIEF descriptors.
//! - [`matcher`] — Brute-force Hamming-distance matching with spatial-flow filtering.

pub mod matcher;
pub mod orb;

pub use matcher::BfMatcher;
pub use orb::OrbDetector;
