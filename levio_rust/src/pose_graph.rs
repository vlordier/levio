//! Pose graph data structures: keyframes, 3-D landmarks, observations, and IMU factors.
//!
//! Mirrors `pose_graph.h` and `vio_definitions.h` from the C GAP9 port, using
//! idiomatic Rust `Vec`-backed storage rather than fixed-size L2 arrays.

use crate::optimizer::imu_preintegration::ImuFactorWithBias;
use crate::types::{OrbDescriptor, OrbFeatures, Point2D, Point3D, Pose};

// ── Observation ────────────────────────────────────────────────────────────────

/// A 2-D observation of a 3-D world point in a specific keyframe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct Observation {
    /// Pixel coordinate of the observation.
    pub keypoint: Point2D,
    /// Index into the world-point list.
    pub wp_id: u16,
    /// Index into the keyframe list.
    pub pose_id: u16,
}

// ── PoseGraph ─────────────────────────────────────────────────────────────────

/// The sliding-window pose graph maintained across keyframes.
#[derive(Debug, Clone, Default)]
pub struct PoseGraph {
    /// SE(3) poses for each keyframe in the sliding window (world→camera).
    pub keyframe_poses: Vec<Pose>,
    /// Per-keyframe body-frame velocities (m/s).
    pub keyframe_velocities: Vec<Point3D>,
    /// Number of observations associated with each keyframe.
    pub keyframe_obs_counts: Vec<u16>,

    /// 3-D world points (landmarks) in the map.
    pub world_points: Vec<Point3D>,
    /// ORB descriptors for each world point.
    pub world_descriptors: Vec<OrbDescriptor>,
    /// Age of each world point in keyframes (incremented when not observed).
    pub world_point_ages: Vec<u8>,
    /// World-point IDs associated with the previous frame's keypoints.
    pub prev_wp_ids: Vec<i16>,

    /// 2-D/3-D observations used for reprojection residuals.
    pub observations: Vec<Observation>,
    /// IMU preintegration factors between consecutive keyframes.
    pub imu_factors: Vec<ImuFactorWithBias>,

    /// Statistics.
    pub stats: PoseGraphStats,
}

/// Running statistics for the pose graph.
#[derive(Debug, Clone, Default)]
pub struct PoseGraphStats {
    /// Total number of keyframes processed since initialisation.
    pub total_keyframes: u32,
    /// Total number of frames processed since initialisation.
    pub total_frames: u32,
    /// Total number of landmarks ever added to the map.
    pub total_features: u32,
    /// Total number of observations ever recorded.
    pub total_observations: u32,
}

impl PoseGraph {
    /// Creates a new empty pose graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of keyframes currently in the sliding window.
    #[must_use]
    pub fn num_keyframes(&self) -> usize {
        self.keyframe_poses.len()
    }

    /// Returns `true` if the pose graph has been initialised (≥ 1 keyframe).
    #[must_use]
    pub fn is_initialised(&self) -> bool {
        !self.keyframe_poses.is_empty()
    }

    /// Adds the first keyframe to the graph (origin pose = identity).
    pub fn add_first_keyframe(&mut self, features: &OrbFeatures) {
        self.keyframe_poses.push(crate::types::identity_pose());
        self.keyframe_velocities.push(Point3D::default());
        self.keyframe_obs_counts.push(0);

        // Store keypoints as "previous" for the next frame.
        self.prev_wp_ids = vec![crate::types::NO_WP_ID; features.len()];
        self.stats.total_keyframes += 1;
        self.stats.total_frames += 1;
    }

    /// Inserts a new keyframe with the given pose and associated feature data.
    ///
    /// Evicts the oldest keyframe if the window is full ([`crate::config::MAX_KEYFRAMES`]).
    pub fn add_keyframe(
        &mut self,
        pose: Pose,
        velocity: Point3D,
        imu_factor: ImuFactorWithBias,
        new_observations: Vec<Observation>,
    ) {
        let max_kf = usize::from(crate::config::MAX_KEYFRAMES);

        // Evict oldest keyframe if window is full.
        if self.keyframe_poses.len() >= max_kf {
            self.evict_oldest_keyframe();
        }

        self.keyframe_poses.push(pose);
        self.keyframe_velocities.push(velocity);
        debug_assert!(
            u16::try_from(new_observations.len()).is_ok(),
            "observation count exceeds u16::MAX"
        );
        self.keyframe_obs_counts.push(new_observations.len() as u16);
        self.imu_factors.push(imu_factor);

        let n_new = new_observations.len();
        debug_assert!(u32::try_from(n_new).is_ok(), "observation count exceeds u32::MAX");
        self.observations.extend(new_observations);
        self.stats.total_observations += n_new as u32;
        self.stats.total_keyframes += 1;
        self.stats.total_frames += 1;
    }

    /// Increments the age of all world points and removes stale ones.
    pub fn age_world_points(&mut self) {
        let max_age = crate::config::MAX_WORLD_POINT_AGE;
        let mut to_remove: Vec<usize> = Vec::new();
        for (i, age) in self.world_point_ages.iter_mut().enumerate() {
            *age = age.saturating_add(1);
            if *age > max_age {
                to_remove.push(i);
            }
        }
        // Remove in reverse order to preserve indices.
        for &idx in to_remove.iter().rev() {
            self.world_points.swap_remove(idx);
            self.world_descriptors.swap_remove(idx);
            self.world_point_ages.swap_remove(idx);
            // Invalidate observations referencing this point.
            debug_assert!(u16::try_from(idx).is_ok(), "world point index exceeds u16::MAX");
            let wp_id = idx as u16;
            self.observations.retain(|o| o.wp_id != wp_id);
        }
    }

    /// Adds a new 3-D landmark and returns its index.
    pub fn add_world_point(&mut self, pt: Point3D, desc: OrbDescriptor) -> usize {
        let idx = self.world_points.len();
        self.world_points.push(pt);
        self.world_descriptors.push(desc);
        self.world_point_ages.push(0);
        self.stats.total_features += 1;
        idx
    }

    // ── Private helpers ───────────────────────────────────────────────────────

    fn evict_oldest_keyframe(&mut self) {
        // Remove pose, velocity, obs count, and oldest IMU factor.
        if !self.keyframe_poses.is_empty() {
            self.keyframe_poses.remove(0);
            self.keyframe_velocities.remove(0);
            self.keyframe_obs_counts.remove(0);
        }
        if !self.imu_factors.is_empty() {
            self.imu_factors.remove(0);
        }
        // Remove observations referencing pose 0; re-index remaining.
        self.observations.retain(|o| o.pose_id > 0);
        for o in &mut self.observations {
            o.pose_id -= 1;
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::imu_preintegration::ImuFactorWithBias;
    use crate::types::{identity_pose, OrbFeatures};

    fn empty_imu_factor() -> ImuFactorWithBias {
        ImuFactorWithBias::identity()
    }

    #[test]
    fn add_first_keyframe() {
        let mut graph = PoseGraph::new();
        let feats = OrbFeatures::default();
        graph.add_first_keyframe(&feats);
        assert_eq!(graph.num_keyframes(), 1);
        assert!(graph.is_initialised());
    }

    #[test]
    fn window_eviction_caps_at_max_keyframes() {
        let mut graph = PoseGraph::new();
        let feats = OrbFeatures::default();
        graph.add_first_keyframe(&feats);
        let max = usize::from(crate::config::MAX_KEYFRAMES);
        for _ in 1..=max {
            graph.add_keyframe(
                identity_pose(),
                Point3D::default(),
                empty_imu_factor(),
                Vec::new(),
            );
        }
        assert!(
            graph.num_keyframes() <= max,
            "window exceeded MAX_KEYFRAMES: {}",
            graph.num_keyframes()
        );
    }

    #[test]
    fn world_point_ageing_removes_stale() {
        let mut graph = PoseGraph::new();
        graph.add_world_point(Point3D::new(1.0, 0.0, 5.0), [0; 8]);
        // Set age to max + 1.
        graph.world_point_ages[0] = crate::config::MAX_WORLD_POINT_AGE;
        graph.age_world_points();
        assert!(
            graph.world_points.is_empty(),
            "stale world point should have been evicted"
        );
    }
}
