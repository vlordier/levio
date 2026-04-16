//! Brute-force Hamming-distance descriptor matcher.
//!
//! Matches each descriptor in one set to its nearest neighbour in another
//! set, filtering by [`config::HAMMING_THRESHOLD`] and an optional
//! spatial-flow constraint ([`config::MAX_FLOW`]).

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
use crate::config;
use crate::types::{FeatureMatch, OrbDescriptor, OrbFeatures, Point2D};

// ── Hamming distance ──────────────────────────────────────────────────────────

/// Computes the Hamming distance (number of differing bits) between two
/// 256-bit ORB descriptors packed as `[u32; 8]`.
///
/// Fully unrolled to let the compiler see all 8 XOR+popcount operations at once
/// and potentially emit a single SIMD instruction.
#[inline]
#[must_use]
pub fn hamming_distance(a: &OrbDescriptor, b: &OrbDescriptor) -> u32 {
    (a[0] ^ b[0]).count_ones()
        + (a[1] ^ b[1]).count_ones()
        + (a[2] ^ b[2]).count_ones()
        + (a[3] ^ b[3]).count_ones()
        + (a[4] ^ b[4]).count_ones()
        + (a[5] ^ b[5]).count_ones()
        + (a[6] ^ b[6]).count_ones()
        + (a[7] ^ b[7]).count_ones()
}

// ── BfMatcher ────────────────────────────────────────────────────────────────

/// Brute-force matcher.
///
/// Matches every descriptor in `query` against every descriptor in `train`,
/// returning only the best match per query descriptor (nearest-neighbour).
///
/// Scratch buffers (`forward_scratch`, `reverse_scratch`) are allocated on
/// first use and reused on subsequent calls — zero allocs on the warm path.
#[derive(Debug, Clone, Default)]
pub struct BfMatcher {
    /// Scratch buffer for forward-pass matches (reused by `match_cross_check_into`).
    forward_scratch: Vec<FeatureMatch>,
    /// Scratch buffer for reverse lookup (reused by `match_cross_check_into`).
    reverse_scratch: Vec<Option<u16>>,
}

impl BfMatcher {
    /// Creates a new [`BfMatcher`] with empty scratch buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Matches `query` features against `train` features, appending results into `out`.
    ///
    /// Realtime-safe: no heap allocation when `out` has sufficient capacity.
    /// The caller should clear `out` before calling if fresh results are desired.
    ///
    /// Applies two filters:
    /// 1. **Hamming threshold**: only matches with distance ≤ [`config::HAMMING_THRESHOLD`]
    ///    are accepted.
    /// 2. **Flow constraint**: if `max_flow` is `Some(limit)`, the Euclidean pixel
    ///    distance between the matched keypoints must be ≤ `limit`.
    pub fn match_features_into(
        &self,
        query: &OrbFeatures,
        train: &OrbFeatures,
        max_flow: Option<u16>,
        out: &mut Vec<FeatureMatch>,
    ) {
        for (qi, (q_desc, q_kp)) in query.descriptors.iter().zip(query.keypoints.iter()).enumerate() {
            let mut best_dist = u32::from(config::HAMMING_THRESHOLD) + 1;
            let mut best_idx: Option<usize> = None;

            for (ti, t_desc) in train.descriptors.iter().enumerate() {
                // Optional spatial-flow rejection.
                if let Some(mf) = max_flow {
                    let t_kp = &train.keypoints[ti];
                    if pixel_distance_sq(q_kp, t_kp) > u32::from(mf) * u32::from(mf) {
                        continue;
                    }
                }

                let dist = hamming_distance(q_desc, t_desc);
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = Some(ti);
                    if best_dist == 0 {
                        break; // perfect match — can't improve further
                    }
                }
            }

            if let Some(ti) = best_idx {
                debug_assert!(u16::try_from(qi).is_ok(), "query index exceeds u16::MAX");
                debug_assert!(u16::try_from(ti).is_ok(), "train index exceeds u16::MAX");
                out.push(FeatureMatch {
                    feat_idx0: qi as u16,
                    feat_idx1: ti as u16,
                    score: best_dist.min(u32::from(u8::MAX)) as u8,
                });
            }
        }
    }

    /// Matches `query` features against `train` features, returning a fresh `Vec`.
    ///
    /// Convenience wrapper around [`BfMatcher::match_features_into`].
    #[must_use]
    pub fn match_features(
        &self,
        query: &OrbFeatures,
        train: &OrbFeatures,
        max_flow: Option<u16>,
    ) -> Vec<FeatureMatch> {
        let mut out = Vec::new();
        self.match_features_into(query, train, max_flow, &mut out);
        out
    }

    /// Cross-checks matches: keeps only pairs where `query→train` and
    /// `train→query` are each other's nearest neighbour.
    ///
    /// Writes results into `out`. Reuses `self.forward_scratch` and
    /// `self.reverse_scratch` — zero allocs on the warm path.
    pub fn match_cross_check_into(
        &mut self,
        query: &OrbFeatures,
        train: &OrbFeatures,
        out: &mut Vec<FeatureMatch>,
    ) {
        // Temporarily take forward_scratch out of self to satisfy the borrow checker:
        // match_features_into needs &self while also writing into &mut fwd.
        let mut fwd = core::mem::take(&mut self.forward_scratch);
        fwd.clear();
        self.match_features_into(query, train, Some(config::MAX_FLOW), &mut fwd);

        // Grow reverse scratch if needed, then reset to None.
        let nt = train.descriptors.len();
        if self.reverse_scratch.len() < nt {
            self.reverse_scratch.resize(nt, None);
        }
        for s in &mut self.reverse_scratch[..nt] { *s = None; }
        for m in &fwd {
            self.reverse_scratch[usize::from(m.feat_idx1)] = Some(m.feat_idx0);
        }

        out.clear();
        for m in &fwd {
            if self.reverse_scratch[usize::from(m.feat_idx1)] == Some(m.feat_idx0) {
                out.push(*m);
            }
        }

        self.forward_scratch = fwd; // return scratch buffer
    }

    /// Cross-checks matches, returning a fresh `Vec`.
    ///
    /// Convenience wrapper around [`BfMatcher::match_cross_check_into`].
    #[must_use]
    pub fn match_cross_check(
        &mut self,
        query: &OrbFeatures,
        train: &OrbFeatures,
    ) -> Vec<FeatureMatch> {
        let mut out = Vec::new();
        self.match_cross_check_into(query, train, &mut out);
        out
    }
}

// ── Trait impls ───────────────────────────────────────────────────────────────

impl super::DescriptorMatcher for BfMatcher {
    type Features = OrbFeatures;

    // `match_features` is provided by the trait default (calls `match_features_into`).

    #[inline]
    fn match_features_into(
        &self,
        query: &OrbFeatures,
        train: &OrbFeatures,
        max_flow: Option<u16>,
        out: &mut Vec<FeatureMatch>,
    ) {
        BfMatcher::match_features_into(self, query, train, max_flow, out);
    }
}

// ── Helper ────────────────────────────────────────────────────────────────────

#[inline]
fn pixel_distance_sq(a: &Point2D, b: &Point2D) -> u32 {
    // Use abs_diff (u16 → u16) then widen to u32 before squaring.
    // Direct i32 subtraction risks overflow: 65535² > i32::MAX.
    // u16::abs_diff stays in [0, 65535]; u32 square ≤ 4_294_836_225 < u32::MAX.
    // saturating_add handles the extreme case where both axes are near u16::MAX.
    let dx = u32::from(a.x.abs_diff(b.x));
    let dy = u32::from(a.y.abs_diff(b.y));
    (dx * dx).saturating_add(dy * dy)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::OrbFeatures;

    fn make_features(kps: &[(u16, u16)], descs: &[OrbDescriptor]) -> OrbFeatures {
        OrbFeatures {
            keypoints: kps.iter().map(|&(x, y)| Point2D::new(x, y)).collect(),
            descriptors: descs.to_vec(),
        }
    }

    #[test]
    fn hamming_distance_identical() {
        let d: OrbDescriptor = [0xDEAD_BEEF; 8];
        assert_eq!(hamming_distance(&d, &d), 0);
    }

    #[test]
    fn hamming_distance_all_different() {
        let a: OrbDescriptor = [0x0000_0000; 8];
        let b: OrbDescriptor = [0xFFFF_FFFF; 8];
        assert_eq!(hamming_distance(&a, &b), 256);
    }

    #[test]
    fn match_identical_descriptors() {
        let d: OrbDescriptor = [0xA5A5_A5A5; 8];
        let q = make_features(&[(10, 10)], &[d]);
        let t = make_features(&[(12, 12)], &[d]);
        let matcher = BfMatcher::new();
        let matches = matcher.match_features(&q, &t, None);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].score, 0);
    }

    #[test]
    fn match_rejects_above_threshold() {
        // Distance = 256 bits → well above threshold.
        let a: OrbDescriptor = [0x0000_0000; 8];
        let b: OrbDescriptor = [0xFFFF_FFFF; 8];
        let q = make_features(&[(10, 10)], &[a]);
        let t = make_features(&[(10, 10)], &[b]);
        let matcher = BfMatcher::new();
        let matches = matcher.match_features(&q, &t, None);
        assert!(matches.is_empty(), "distance 256 should exceed HAMMING_THRESHOLD={}", config::HAMMING_THRESHOLD);
    }

    #[test]
    fn flow_filter_rejects_distant_keypoints() {
        let d: OrbDescriptor = [0x1234_5678; 8];
        let q = make_features(&[(0, 0)], &[d]);
        let t = make_features(&[(250, 250)], &[d]);
        let matcher = BfMatcher::new();
        // MAX_FLOW = 200 pixels; distance here is >200.
        let matches = matcher.match_features(&q, &t, Some(config::MAX_FLOW));
        assert!(matches.is_empty(), "large spatial displacement should be filtered");
    }

    #[test]
    fn cross_check_consistency() {
        let d0: OrbDescriptor = [0xAAAA_AAAA; 8];
        let d1: OrbDescriptor = [0xBBBB_BBBB; 8];
        // Two identical pairs – cross-check should retain both.
        let q = make_features(&[(10, 10), (20, 20)], &[d0, d1]);
        let t = make_features(&[(11, 11), (21, 21)], &[d0, d1]);
        let mut matcher = BfMatcher::new();
        let matches = matcher.match_cross_check(&q, &t);
        assert_eq!(matches.len(), 2);
    }

    // ── Trait impl tests ──────────────────────────────────────────────────────

    #[test]
    fn match_features_into_equals_match_features() {
        let d0: OrbDescriptor = [0x1111_1111; 8];
        let d1: OrbDescriptor = [0x2222_2222; 8];
        let q = make_features(&[(10, 10), (20, 20)], &[d0, d1]);
        let t = make_features(&[(12, 12), (22, 22)], &[d0, d1]);
        let matcher = BfMatcher::new();

        let via_fn = matcher.match_features(&q, &t, None);

        let mut buf = Vec::with_capacity(4);
        matcher.match_features_into(&q, &t, None, &mut buf);

        assert_eq!(via_fn.len(), buf.len());
        for (a, b) in via_fn.iter().zip(buf.iter()) {
            assert_eq!(a.feat_idx0, b.feat_idx0);
            assert_eq!(a.feat_idx1, b.feat_idx1);
            assert_eq!(a.score, b.score);
        }
    }

    #[test]
    fn match_features_into_reuses_buffer() {
        let d: OrbDescriptor = [0xDEAD_BEEF; 8];
        let q = make_features(&[(10, 10)], &[d]);
        let t = make_features(&[(11, 11)], &[d]);
        let matcher = BfMatcher::new();

        let mut buf: Vec<crate::types::FeatureMatch> = Vec::with_capacity(8);
        // First call.
        matcher.match_features_into(&q, &t, None, &mut buf);
        assert_eq!(buf.len(), 1);
        // Clear and reuse — capacity must remain unchanged (no realloc).
        let cap_before = buf.capacity();
        buf.clear();
        matcher.match_features_into(&q, &t, None, &mut buf);
        assert_eq!(buf.len(), 1);
        assert_eq!(buf.capacity(), cap_before, "buffer should not reallocate");
    }

    #[test]
    fn trait_dispatch_produces_same_result_as_inherent() {
        use crate::features::DescriptorMatcher;
        let d: OrbDescriptor = [0x5A5A_5A5A; 8];
        let q = make_features(&[(10, 10)], &[d]);
        let t = make_features(&[(10, 10)], &[d]);
        let matcher = BfMatcher::new();

        // Call through trait object-style (static dispatch via generic).
        fn run<M: DescriptorMatcher<Features = OrbFeatures>>(
            m: &M,
            q: &OrbFeatures,
            t: &OrbFeatures,
        ) -> Vec<crate::types::FeatureMatch> {
            m.match_features(q, t, None)
        }

        let via_trait = run(&matcher, &q, &t);
        let via_inherent = matcher.match_features(&q, &t, None);
        assert_eq!(via_trait.len(), via_inherent.len());
    }
}
