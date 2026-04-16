//! ORB feature detector: FAST corners + Harris scoring + BRIEF descriptors.
//!
//! The descriptor bit-pattern is the 256-pair table from the OpenCV ORB
//! implementation (identical to `orb_bit_pattern.h` in the C port).

#[cfg(not(feature = "std"))]
use alloc::{format, vec, vec::Vec};
use crate::config;
use crate::error::LevioError;
use crate::types::{ImageData, OrbDescriptor, OrbFeatures, Point2D};

// ── BRIEF pattern ─────────────────────────────────────────────────────────────

/// OpenCV ORB BRIEF pattern for 31×31 patches.
/// Each entry `(x1, y1, x2, y2)` is one comparison: bit = (I[y+y1, x+x1] < I[y+y2, x+x2]).
const BRIEF_PATTERN: [(i8, i8, i8, i8); 256] = [
    (8,-3,9,5),(4,2,7,-12),(-11,9,-8,2),(7,-12,12,-13),(2,-13,2,12),(1,-7,1,6),
    (-2,-10,-2,-4),(-13,-13,-11,-8),(-13,-3,-12,-9),(10,4,11,9),(-13,-8,-8,-9),
    (-11,7,-9,12),(7,7,12,6),(-4,-5,-3,0),(-13,2,-12,-3),(-9,0,-7,5),
    (12,-6,12,-1),(-3,6,-2,12),(-6,-13,-4,-8),(11,-13,12,-8),(4,7,5,1),
    (5,-3,10,-3),(3,-7,6,12),(-8,-7,-6,-2),(-2,11,-1,-10),(-13,12,-8,10),
    (-7,3,-5,-3),(-4,2,-3,7),(-10,-12,-6,11),(5,-12,6,-7),(5,-6,7,-1),
    (1,0,4,-5),(9,11,11,-13),(4,7,4,12),(2,-1,4,4),(-4,-12,-2,7),
    (-8,-5,-7,-10),(4,11,9,12),(0,-8,1,-13),(-13,-2,-8,2),(-3,-2,-2,3),
    (-6,9,-4,-9),(8,12,10,7),(0,9,1,3),(7,-5,11,-10),(-13,-6,-11,0),
    (10,7,12,1),(-6,-3,-6,12),(10,-9,12,-4),(-13,8,-8,-12),(-13,0,-8,-4),
    (3,3,7,8),(5,7,10,-7),(-1,7,1,-12),(3,-10,5,6),(2,-4,3,-10),
    (-13,0,-13,5),(-13,-7,-12,12),(-13,3,-11,8),(-7,12,-4,7),(6,-10,12,8),
    (-9,-1,-7,-6),(-2,-5,0,12),(-12,5,-7,5),(3,-10,8,-13),(-7,-7,-4,5),
    (-3,-2,-1,-7),(2,9,5,-11),(-11,-13,-5,-13),(-1,6,0,-1),(5,-3,5,2),
    (-4,-13,-4,12),(-9,-6,-9,6),(-12,-10,-8,-4),(10,2,12,-3),(7,12,12,12),
    (-7,-13,-6,5),(-4,9,-3,4),(7,-1,12,2),(-7,6,-5,1),(-13,11,-12,5),
    (-3,7,-2,-6),(7,-8,12,-7),(-13,-7,-11,-12),(1,-3,12,12),(2,-6,3,0),
    (-4,3,-2,-13),(-1,-13,1,9),(7,1,8,-6),(1,-1,3,12),(9,1,12,6),
    (-1,-9,-1,3),(-13,-13,-10,5),(7,7,10,12),(12,-5,12,9),(6,3,7,11),
    (5,-13,6,10),(2,-12,2,3),(3,8,4,-6),(2,6,12,-13),(9,-12,10,3),
    (-8,4,-7,9),(-11,12,-4,-6),(1,12,2,-8),(6,-9,7,-4),(2,3,3,-2),
    (6,3,11,0),(3,-3,8,-8),(7,8,9,3),(-11,-5,-6,-4),(-10,11,-5,10),
    (-5,-8,-3,12),(-10,5,-9,0),(8,-1,12,-6),(4,-6,6,-11),(-10,12,-8,7),
    (4,-2,6,7),(-2,0,-2,12),(-5,-8,-5,2),(7,-6,10,12),(-9,-13,-8,-8),
    (-5,-13,-5,-2),(8,-8,9,-13),(-9,-11,-9,0),(1,-8,1,-2),(7,-4,9,1),
    (-2,1,-1,-4),(11,-6,12,-11),(-12,-9,-6,4),(3,7,7,12),(5,5,10,8),
    (0,-4,2,8),(-9,12,-5,-13),(0,7,2,12),(-1,2,1,7),(5,11,7,-9),
    (3,5,6,-8),(-13,-4,-8,9),(-5,9,-3,-3),(-4,-7,-3,-12),(6,5,8,0),
    (-7,6,-6,12),(-13,6,-5,-2),(1,-10,3,10),(4,1,8,-4),(-2,-2,2,-13),
    (2,-12,12,12),(-2,-13,0,-6),(4,1,9,3),(-6,-10,-3,-5),(-3,-13,-1,1),
    (7,5,12,-11),(4,-2,5,-7),(-13,9,-9,-5),(7,1,8,6),(7,-8,7,6),
    (-7,-4,-7,1),(-8,11,-7,-8),(-13,6,-12,-8),(2,4,3,9),(10,-5,12,3),
    (-6,-5,-6,7),(8,-3,9,-8),(2,-12,2,8),(-11,-2,-10,3),(-12,-13,-7,-9),
    (-11,0,-10,-5),(5,-3,11,8),(-2,-13,-1,12),(-1,-8,0,9),(-13,-11,-12,-5),
    (-10,-2,-10,11),(-3,9,-2,-13),(2,-3,3,2),(-9,-13,-4,0),(-4,6,-3,-10),
    (-4,12,-2,-7),(-6,-11,-4,9),(6,-3,6,11),(-13,11,-5,5),(11,11,12,6),
    (7,-5,12,-2),(-1,12,0,7),(-4,-8,-3,-2),(-7,1,-6,7),(-13,-12,-8,-13),
    (-7,-2,-6,-8),(-8,5,-6,-9),(-5,-1,-4,5),(-13,7,-8,10),(1,5,5,-13),
    (1,0,10,-13),(9,12,10,-1),(5,-8,10,-9),(-1,11,1,-13),(-9,-3,-6,2),
    (-1,-10,1,12),(-13,1,-8,-10),(8,-11,10,-6),(2,-13,3,-6),(7,-13,12,-9),
    (-10,-10,-5,-7),(-10,-8,-8,-13),(4,-6,8,5),(3,12,8,-13),(-4,2,-3,-3),
    (5,-13,10,-12),(4,-13,5,-1),(-9,9,-4,3),(0,3,3,-9),(-12,1,-6,1),
    (3,2,4,-8),(-10,-10,-10,9),(8,-13,12,12),(-8,-12,-6,-5),(2,2,3,7),
    (10,6,11,-8),(6,8,8,-12),(-7,10,-6,5),(-3,-9,-3,9),(-1,-13,-1,5),
    (-3,-7,-3,4),(-8,-2,-8,3),(4,2,12,12),(2,-5,3,11),(6,-9,11,-13),
    (3,-1,7,12),(11,-1,12,4),(-3,0,-3,6),(4,-11,4,12),(2,-4,2,1),
    (-10,-6,-8,1),(-13,7,-11,1),(-13,12,-11,-13),(6,0,11,-13),(0,-1,1,4),
    (-13,3,-9,-2),(-9,8,-6,-3),(-13,-6,-8,-2),(5,-9,8,10),(2,7,3,-9),
    (-1,-6,-1,-1),(9,5,11,-2),(11,-3,12,-8),(3,0,3,5),(-1,4,0,10),
    (3,-6,4,5),(-13,0,-10,5),(5,8,12,11),(8,9,9,-6),(7,-4,8,-12),
    (-10,4,-10,9),(7,3,12,4),(9,-7,10,-2),(7,0,12,-2),(-1,-6,0,-11),
];

// ── FAST circle offsets ───────────────────────────────────────────────────────

/// Relative (dx, dy) positions for the 16-pixel Bresenham circle (radius 3)
/// used in FAST corner detection.
const FAST_CIRCLE: [(i16, i16); 16] = [
    (0, -3), (1, -3), (2, -2), (3, -1),
    (3,  0), (3,  1), (2,  2), (1,  3),
    (0,  3),(-1,  3),(-2,  2),(-3,  1),
    (-3, 0),(-3, -1),(-2, -2),(-1, -3),
];

// ── OrbDetector ──────────────────────────────────────────────────────────────

/// ORB detector with pre-allocated scratch buffers for zero per-frame heap allocation.
///
/// Call [`OrbDetector::detect`] per frame to obtain keypoints and descriptors.
/// All intermediate buffers (`candidates`, Gaussian blur temp/output, Harris scored list)
/// are allocated once in [`OrbDetector::new`] and reused on every call.
#[derive(Debug, Clone)]
pub struct OrbDetector {
    /// Pre-computed linear offsets for the FAST circle at the configured image width.
    fast_linear_offsets: [i32; 16],
    image_width: u16,
    image_height: u16,
    /// Scratch buffer: FAST candidate keypoints (reused per frame).
    candidates_buf: Vec<Point2D>,
    /// Scratch buffer: horizontal pass of separable Gaussian blur (u16 per pixel).
    blur_temp: Vec<u16>,
    /// Scratch buffer: final Gaussian-blurred image (u8 per pixel).
    blur_out: Vec<u8>,
    /// Scratch buffer: (keypoint, Harris score, bin) triples for sorting.
    scored_buf: Vec<(Point2D, i64, usize)>,
}

impl OrbDetector {
    /// Creates a new [`OrbDetector`] configured for `image_width × image_height`.
    ///
    /// All internal scratch buffers are pre-allocated here so that
    /// [`detect`][Self::detect] performs zero heap allocation per frame.
    #[must_use]
    pub fn new(image_width: u16, image_height: u16) -> Self {
        let w = i32::from(image_width);
        let mut offsets = [0_i32; 16];
        for (i, &(dx, dy)) in FAST_CIRCLE.iter().enumerate() {
            offsets[i] = i32::from(dy) * w + i32::from(dx);
        }
        let n_pixels = usize::from(image_width) * usize::from(image_height);
        let max_kp = usize::from(config::MAX_KEYPOINTS);
        Self {
            fast_linear_offsets: offsets,
            image_width,
            image_height,
            candidates_buf: Vec::with_capacity(max_kp),
            blur_temp: vec![0_u16; n_pixels],
            blur_out: vec![0_u8; n_pixels],
            scored_buf: Vec::with_capacity(max_kp),
        }
    }

    /// Runs the full ORB pipeline on `img` and returns detected [`OrbFeatures`].
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the image dimensions do not match the detector.
    pub fn detect(&mut self, img: &ImageData) -> Result<OrbFeatures, LevioError> {
        let mut out = OrbFeatures::default();
        self.detect_into(img, &mut out)?;
        Ok(out)
    }

    /// Runs the full ORB pipeline on `img`, writing results into `out`.
    ///
    /// Clears and reuses the `Vec` storage inside `out`, so no heap allocation
    /// occurs after the first frame when `out` has been populated once before.
    /// All internal scratch buffers are also reused — zero per-frame allocation
    /// once both the detector and `out` are warm.
    ///
    /// # Errors
    ///
    /// Returns [`LevioError`] if the image dimensions do not match the detector.
    pub fn detect_into(&mut self, img: &ImageData, out: &mut OrbFeatures) -> Result<(), LevioError> {
        if img.width != self.image_width || img.height != self.image_height {
            return Err(LevioError::DimensionMismatch {
                expected: format!("{}×{}", self.image_width, self.image_height),
                got: format!("{}×{}", img.width, img.height),
            });
        }

        // Step 1: FAST keypoints → self.candidates_buf.
        let n_candidates = self.fast_detect(img);

        // Step 2: Gaussian blur into self.blur_out.
        self.gaussian_blur_into(img);

        // Step 3: Harris scoring into out.keypoints (reuses its Vec storage).
        out.keypoints.clear();
        self.harris_select_into(img, n_candidates, &mut out.keypoints);

        // Step 4: BRIEF descriptors from the blurred pixel buffer.
        out.descriptors.clear();
        out.descriptors.extend(
            out.keypoints.iter().map(|kp| brief_descriptor(&self.blur_out, self.image_width, kp)),
        );
        Ok(())
    }

    // ── FAST detection ────────────────────────────────────────────────────────

    /// Runs FAST-9 detection; writes candidates into `self.candidates_buf`.
    /// Returns the number of candidates found.
    fn fast_detect(&mut self, img: &ImageData) -> usize {
        self.candidates_buf.clear();
        let w = usize::from(img.width);
        let h = usize::from(img.height);
        let border = usize::from(config::ORB_FAST_DETECT_BORDER);

        for y in border..(h - border) {
            for x in border..(w - border) {
                let base = (y * w + x) as i32;
                let center = img.pixels[y * w + x];
                let lo = center.saturating_sub(config::FAST_THRESHOLD);
                let hi = center.saturating_add(config::FAST_THRESHOLD);

                // Quick rejection: test compass points 0, 4, 8, 12.
                let pix = |off: i32| img.pixels[(base + off) as usize];
                let out = |p: u8| p > hi || p < lo;
                let n = out(pix(self.fast_linear_offsets[0])) as u8
                    + out(pix(self.fast_linear_offsets[4])) as u8
                    + out(pix(self.fast_linear_offsets[8])) as u8
                    + out(pix(self.fast_linear_offsets[12])) as u8;
                if n < 3 {
                    continue;
                }

                if self.is_fast_corner(img, x, y, lo, hi) {
                    // x < w = usize::from(img.width) ≤ u16::MAX, same for y.
                    debug_assert!(u16::try_from(x).is_ok() && u16::try_from(y).is_ok());
                    self.candidates_buf.push(Point2D::new(x as u16, y as u16));
                }
            }
        }
        self.candidates_buf.len()
    }

    fn is_fast_corner(
        &self,
        img: &ImageData,
        x: usize,
        y: usize,
        lo: u8,
        hi: u8,
    ) -> bool {
        let w = usize::from(img.width);
        let base = (y * w + x) as i32;

        let mut bright = 0u16;
        let mut dark = 0u16;
        for (i, &off) in self.fast_linear_offsets.iter().enumerate() {
            let p = img.pixels[(base + off) as usize];
            if p > hi { bright |= 1 << i; }
            else if p < lo { dark |= 1 << i; }
        }
        has_9_consecutive(bright) || has_9_consecutive(dark)
    }

    // ── Gaussian blur ─────────────────────────────────────────────────────────

    /// Separable 3×3 Gaussian blur `[1,2,1]ᵀ[1,2,1] / 16` written in-place
    /// into `self.blur_temp` (intermediate) and `self.blur_out` (final u8 result).
    /// No heap allocation — both buffers are pre-allocated in `new`.
    fn gaussian_blur_into(&mut self, img: &ImageData) {
        let w = usize::from(img.width);
        let h = usize::from(img.height);
        let src = &img.pixels;
        let temp = &mut self.blur_temp;
        let out  = &mut self.blur_out;

        // Pass 1 – horizontal.
        for y in 0..h {
            let row = y * w;
            temp[row]         = u16::from(src[row]) * 4;
            temp[row + w - 1] = u16::from(src[row + w - 1]) * 4;
            for x in 1..(w - 1) {
                temp[row + x] = u16::from(src[row + x - 1])
                    + u16::from(src[row + x]) * 2
                    + u16::from(src[row + x + 1]);
            }
        }

        // Pass 2 – vertical.
        for x in 0..w {
            out[x]               = src[x];
            out[(h - 1) * w + x] = src[(h - 1) * w + x];
        }
        for y in 1..(h - 1) {
            let row = y * w;
            out[row]         = src[row];
            out[row + w - 1] = src[row + w - 1];
            for x in 1..(w - 1) {
                let v = u32::from(temp[(y - 1) * w + x])
                    + u32::from(temp[y * w + x]) * 2
                    + u32::from(temp[(y + 1) * w + x]);
                out[row + x] = (v >> 4) as u8;
            }
        }
    }

    // ── Harris scoring and patch-based selection ──────────────────────────────

    /// Scores and spatially selects the best keypoints from `self.candidates_buf[..n]`,
    /// appending results into `out` (caller must `clear()` beforehand).
    ///
    /// Uses `self.scored_buf` as a scratch sort buffer; writes into the provided
    /// output buffer so callers can reuse existing `Vec` storage (zero alloc when warm).
    fn harris_select_into(&mut self, img: &ImageData, n: usize, out: &mut Vec<Point2D>) {
        let w = usize::from(img.width);
        let h = usize::from(img.height);
        let patch = usize::from(config::PATCH_SIZE);
        let fpp   = usize::from(config::FEATURES_PER_PATCH);
        let cols  = usize::from(img.width).div_ceil(patch);
        let max_kp = usize::from(config::MAX_KEYPOINTS);

        self.scored_buf.clear();
        for &kp in &self.candidates_buf[..n] {
            let score = harris_response(
                &img.pixels,
                usize::from(kp.x),
                usize::from(kp.y),
                w,
                h,
            );
            if score >= i64::from(config::HARRIS_THRESHOLD) {
                let bin = usize::from(kp.y) / patch * cols + usize::from(kp.x) / patch;
                self.scored_buf.push((kp, score, bin));
            }
        }

        // Sort by (bin asc, score desc) so per-bin groups are contiguous, best-first.
        self.scored_buf.sort_unstable_by(|(_, sa, ba), (_, sb, bb)| {
            ba.cmp(bb).then_with(|| sb.cmp(sa))
        });

        // Linear pass: take up to `fpp` keypoints per bin.
        let mut current_bin = usize::MAX;
        let mut bin_count = 0_usize;
        for &(kp, _, bin) in &self.scored_buf {
            if bin != current_bin {
                current_bin = bin;
                bin_count = 0;
            }
            if bin_count < fpp {
                out.push(kp);
                bin_count += 1;
                if out.len() >= max_kp {
                    break;
                }
            }
        }
    }
}

// ── FAST bitmask helper ────────────────────────────────────────────────────────

/// Returns `true` if `mask` (16-bit circular ring) contains ≥ 9 consecutive set bits.
#[inline]
fn has_9_consecutive(mask: u16) -> bool {
    let m = u32::from(mask) | (u32::from(mask) << 16);
    let run = m & (m >> 1) & (m >> 2) & (m >> 3) & (m >> 4)
                & (m >> 5) & (m >> 6) & (m >> 7) & (m >> 8);
    run & 0xFFFF != 0
}

// ── Harris response ────────────────────────────────────────────────────────────

/// Computes the Harris corner response at `(x, y)` from a raw pixel slice.
///
/// Taking `pixels: &[u8]` instead of `&ImageData` avoids a fat-pointer indirection
/// and lets the caller pass either the original or blurred pixel buffer.
#[inline]
fn harris_response(pixels: &[u8], x: usize, y: usize, w: usize, h: usize) -> i64 {
    let hb = usize::from(config::HARRIS_BLOCK_SIZE) / 2;
    if x < hb + 1 || y < hb + 1 || x + hb + 1 >= w || y + hb + 1 >= h {
        return 0;
    }

    let mut ixx: i32 = 0;
    let mut iyy: i32 = 0;
    let mut ixy: i32 = 0;

    for dy in 0..usize::from(config::HARRIS_BLOCK_SIZE) {
        let cy = y - hb + dy;
        for dx in 0..usize::from(config::HARRIS_BLOCK_SIZE) {
            let cx = x - hb + dx;
            let ix = i32::from(pixels[cy * w + cx + 1])
                - i32::from(pixels[cy * w + cx - 1]);
            let iy = i32::from(pixels[(cy + 1) * w + cx])
                - i32::from(pixels[(cy - 1) * w + cx]);
            ixx += ix * ix;
            iyy += iy * iy;
            ixy += ix * iy;
        }
    }

    let ixx = i64::from(ixx);
    let iyy = i64::from(iyy);
    let ixy = i64::from(ixy);
    let det = ixx * iyy - ixy * ixy;
    let trace = ixx + iyy;
    config::HARRIS_SCORE_SCALE * det - config::HARRIS_K_INT * trace * trace
}

// ── BRIEF descriptor ──────────────────────────────────────────────────────────

/// Computes a 256-bit BRIEF descriptor from a raw pixel buffer.
///
/// `pixels` is the (blurred) image in row-major order; `width` is the row stride.
/// FAST detection uses `ORB_FAST_DETECT_BORDER ≥ BRIEF_MAX_OFFSET`, so all
/// accesses are guaranteed in-bounds for any keypoint produced by this pipeline.
#[inline]
fn brief_descriptor(pixels: &[u8], width: u16, kp: &Point2D) -> OrbDescriptor {
    let bmo = usize::from(config::BRIEF_MAX_OFFSET);
    debug_assert!(
        usize::from(kp.x) >= bmo && usize::from(kp.x) + bmo < usize::from(width),
        "keypoint x={} too close to image border for BRIEF (width={width})",
        kp.x,
    );
    // Note: height is not passed in; the FAST border (ORB_FAST_DETECT_BORDER ≥ BRIEF_MAX_OFFSET)
    // guarantees kp.y is always at least BRIEF_MAX_OFFSET from the top and bottom edges.

    let w = usize::from(width);
    let cx = usize::from(kp.x);
    let cy = usize::from(kp.y);
    let mut desc = [0_u32; config::ORB_DESCRIPTOR_WORDS];
    let bits_per_word = u32::BITS as usize;

    for (bit_idx, &(x1, y1, x2, y2)) in BRIEF_PATTERN.iter().enumerate() {
        let py1 = (cy as i32 + i32::from(y1)) as usize;
        let px1 = (cx as i32 + i32::from(x1)) as usize;
        let py2 = (cy as i32 + i32::from(y2)) as usize;
        let px2 = (cx as i32 + i32::from(x2)) as usize;

        if pixels[py1 * w + px1] < pixels[py2 * w + px2] {
            desc[bit_idx / bits_per_word] |= 1 << (bit_idx % bits_per_word);
        }
    }
    desc
}

// ── Trait impls ───────────────────────────────────────────────────────────────

impl super::FeatureDetector for OrbDetector {
    type Features = crate::types::OrbFeatures;

    #[inline]
    fn detect(&mut self, img: &ImageData) -> Result<Self::Features, crate::error::LevioError> {
        OrbDetector::detect(self, img)
    }

    #[inline]
    fn detect_into(&mut self, img: &ImageData, out: &mut Self::Features) -> Result<(), crate::error::LevioError> {
        OrbDetector::detect_into(self, img, out)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_checkerboard(w: u16, h: u16) -> ImageData {
        let pixels: Vec<u8> = (0..usize::from(h))
            .flat_map(|y| {
                (0..usize::from(w)).map(move |x| {
                    if (x + y) % 2 == 0 { 200_u8 } else { 50_u8 }
                })
            })
            .collect();
        ImageData::new(w, h, pixels).unwrap()
    }

    #[test]
    fn detector_runs_without_error() {
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        let feats = det.detect(&img).unwrap();
        assert_eq!(feats.keypoints.len(), feats.descriptors.len());
    }

    #[test]
    fn gaussian_blur_preserves_size() {
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        det.gaussian_blur_into(&img);
        assert_eq!(det.blur_out.len(), usize::from(img.width) * usize::from(img.height));
    }

    #[test]
    fn brief_descriptor_returns_nonzero_for_textured_patch() {
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let kp = Point2D::new(80, 60);
        let d = brief_descriptor(&img.pixels, img.width, &kp);
        let nonzero = d.iter().any(|&w| w != 0);
        assert!(nonzero, "descriptor should have non-zero bits on a textured image");
    }

    #[test]
    fn descriptor_has_correct_word_count() {
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let kp = Point2D::new(80, 60);
        let d = brief_descriptor(&img.pixels, img.width, &kp);
        assert_eq!(d.len(), config::ORB_DESCRIPTOR_WORDS);
    }

    // ── Trait impl tests ──────────────────────────────────────────────────────

    #[test]
    fn feature_detector_trait_matches_inherent() {
        use crate::features::FeatureDetector;
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);

        // Call through the trait.
        let via_trait = <OrbDetector as FeatureDetector>::detect(&mut det, &img).unwrap();
        // Call through the inherent method.
        let via_inherent = det.detect(&img).unwrap();

        assert_eq!(via_trait.keypoints.len(), via_inherent.keypoints.len());
        assert_eq!(via_trait.descriptors.len(), via_inherent.descriptors.len());
    }

    #[test]
    fn feature_detector_static_dispatch() {
        use crate::features::FeatureDetector;
        use crate::types::OrbFeatures;

        fn run_detector<D: FeatureDetector<Features = OrbFeatures>>(
            d: &mut D,
            img: &ImageData,
        ) -> OrbFeatures {
            d.detect(img).expect("detection should succeed")
        }

        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        let feats = run_detector(&mut det, &img);
        assert_eq!(feats.keypoints.len(), feats.descriptors.len());
    }

    #[test]
    fn harris_select_flat_sort_respects_features_per_patch() {
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        let feats = det.detect(&img).unwrap();

        let patch = usize::from(config::PATCH_SIZE);
        let fpp = usize::from(config::FEATURES_PER_PATCH);
        let cols = usize::from(config::IMG_WIDTH).div_ceil(patch);

        let mut bin_counts = std::collections::HashMap::new();
        for kp in &feats.keypoints {
            let bin = usize::from(kp.y) / patch * cols + usize::from(kp.x) / patch;
            *bin_counts.entry(bin).or_insert(0_usize) += 1;
        }
        for (&bin, &count) in &bin_counts {
            assert!(
                count <= fpp,
                "bin {bin} has {count} features, max allowed is {fpp}"
            );
        }
    }

    #[test]
    fn dimension_mismatch_returns_error() {
        let img = make_checkerboard(80, 60); // wrong size
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        assert!(det.detect(&img).is_err());
    }

    #[test]
    fn scratch_buffers_reused_across_frames() {
        // Two consecutive calls must both succeed (buffers cleared & reused correctly).
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        let f1 = det.detect(&img).unwrap();
        let f2 = det.detect(&img).unwrap();
        assert_eq!(f1.keypoints.len(), f2.keypoints.len());
        assert_eq!(f1.descriptors.len(), f2.descriptors.len());
    }

    #[test]
    fn detect_into_reuses_output_buffers() {
        use crate::features::FeatureDetector;
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut out = crate::types::OrbFeatures::default();

        // Warm up: first call populates out and allocates its Vecs.
        det.detect_into(&img, &mut out).unwrap();
        let cap_kp   = out.keypoints.capacity();
        let cap_desc = out.descriptors.capacity();
        assert_eq!(out.keypoints.len(), out.descriptors.len());

        // Second call reuses the existing Vec storage (capacity must not shrink).
        det.detect_into(&img, &mut out).unwrap();
        assert_eq!(out.keypoints.len(), out.descriptors.len());
        assert!(out.keypoints.capacity() >= cap_kp,   "keypoints buffer should not shrink");
        assert!(out.descriptors.capacity() >= cap_desc, "descriptors buffer should not shrink");
    }

    #[test]
    fn detect_into_matches_detect() {
        let img = make_checkerboard(config::IMG_WIDTH, config::IMG_HEIGHT);
        let mut det = OrbDetector::new(config::IMG_WIDTH, config::IMG_HEIGHT);
        let via_detect = det.detect(&img).unwrap();
        let mut out = crate::types::OrbFeatures::default();
        det.detect_into(&img, &mut out).unwrap();
        assert_eq!(via_detect.keypoints.len(), out.keypoints.len());
        assert_eq!(via_detect.descriptors.len(), out.descriptors.len());
    }
}
