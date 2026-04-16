//! Visual odometry algorithms: EPnP pose estimation, essential-matrix bootstrap,
//! and linear triangulation.

pub mod epnp;
pub mod essential;
pub mod triangulation;

// ── Xorshift32 PRNG (shared by RANSAC-based estimators) ──────────────────────

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct SimpleRng(u32);

impl SimpleRng {
    pub(crate) const fn new(seed: u32) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }

    pub(crate) fn next_usize(&mut self) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0 as usize
    }
}
