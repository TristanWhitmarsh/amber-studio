//! CPU visibility and level-of-detail traversal.
//!
//! Projected voxel size in pixels: `px = s_xy × k / d` (perspective, `d` =
//! distance from the eye to the brick's nearest point) or `s_xy × k`
//! (orthographic). Starting from the coarsest level, a visible brick is split
//! into the overlapping bricks of the next finer level while `px > quality`.
//! The shader uses the same formula per sample, with `d` the distance to the
//! sample, so it never wants a finer level than the CPU requested.

use std::collections::HashSet;

use glam::{Mat4, Vec3, Vec4};

use crate::bricks::{BrickId, BrickLayout};

/// Six frustum planes (a, b, c, d) with inside where `n·p + d >= 0`.
#[derive(Clone, Debug)]
pub struct Frustum {
    planes: [Vec4; 6],
}

impl Frustum {
    /// From a view-projection matrix with wgpu's 0..1 depth range.
    pub fn from_view_proj(m: &Mat4) -> Self {
        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);
        let mut planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
        for p in &mut planes {
            let n = p.truncate().length();
            if n > 0.0 {
                *p /= n;
            }
        }
        Self { planes }
    }

    /// False if the box is certainly outside.
    pub fn intersects_aabb(&self, lo: Vec3, hi: Vec3) -> bool {
        for p in &self.planes {
            let n = p.truncate();
            // the box corner furthest along the plane normal
            let v = Vec3::new(
                if n.x >= 0.0 { hi.x } else { lo.x },
                if n.y >= 0.0 { hi.y } else { lo.y },
                if n.z >= 0.0 { hi.z } else { lo.z },
            );
            if n.dot(v) + p.w < 0.0 {
                return false;
            }
        }
        true
    }
}

/// Distance from a point to an AABB (0 inside).
pub fn distance_to_aabb(p: Vec3, lo: Vec3, hi: Vec3) -> f32 {
    let q = p.clamp(lo, hi);
    (p - q).length()
}

#[derive(Clone, Debug)]
pub struct LodView {
    pub eye: Vec3,
    pub view_proj: Mat4,
    /// Pixels per µm at distance 1 (perspective) or everywhere (orthographic).
    pub k: f32,
    pub ortho: bool,
    /// Wanted maximum projected voxel size in pixels (higher = coarser, faster).
    pub quality: f32,
    /// Optional clipping box (µm).
    pub clip: Option<(Vec3, Vec3)>,
}

impl LodView {
    /// Projected size (px) of a voxel of xy size `s` at distance `d`.
    pub fn projected_px(&self, s: f32, d: f32) -> f32 {
        if self.ortho {
            s * self.k
        } else {
            s * self.k / d.max(1e-6)
        }
    }
}

/// Voxel size used for LOD (the xy size).
pub fn lod_voxel(layout: &BrickLayout, level: usize) -> f32 {
    let v = layout.levels[level].voxel;
    v[0].max(v[1]) as f32
}

/// Result of a traversal.
#[derive(Clone, Debug, Default)]
pub struct Traversal {
    /// Visible bricks to have loaded, in priority order (coarse first, then near first).
    pub wanted: Vec<BrickId>,
    /// Finest level reached.
    pub finest_level: usize,
    /// True if the node budget cut the traversal short.
    pub truncated: bool,
}

/// Traverse from the coarsest level. `skip_split(id)` returns true for bricks
/// known to be empty for all active channels (empty-space skipping).
pub fn traverse(
    layout: &BrickLayout,
    view: &LodView,
    skip_split: &dyn Fn(BrickId) -> bool,
    max_nodes: usize,
) -> Traversal {
    let frustum = Frustum::from_view_proj(&view.view_proj);
    let visible = |id: BrickId| -> Option<f32> {
        let (mut lo, mut hi) = layout.world_aabb(id);
        if let Some((clo, chi)) = view.clip {
            lo = lo.max(clo);
            hi = hi.min(chi);
            if lo.cmpgt(hi).any() {
                return None;
            }
        }
        if !frustum.intersects_aabb(lo, hi) {
            return None;
        }
        Some(distance_to_aabb(view.eye, lo, hi))
    };

    let mut out = Traversal::default();
    let top = layout.coarsest();
    out.finest_level = top;
    let g = layout.levels[top].grid;
    let mut current: Vec<(BrickId, f32)> = Vec::new();
    for z in 0..g[2] {
        for y in 0..g[1] {
            for x in 0..g[0] {
                let id = BrickId::new(top, x, y, z);
                if let Some(d) = visible(id) {
                    current.push((id, d));
                }
            }
        }
    }
    let mut level = top;
    loop {
        current.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let s = lod_voxel(layout, level);
        let mut next: Vec<(BrickId, f32)> = Vec::new();
        let mut seen: HashSet<BrickId> = HashSet::new();
        for &(id, d) in &current {
            if out.wanted.len() >= max_nodes {
                out.truncated = true;
                return out;
            }
            out.wanted.push(id);
            out.finest_level = out.finest_level.min(level);
            if level > 0 && view.projected_px(s, d) > view.quality && !skip_split(id) {
                for c in layout.children(id) {
                    if seen.insert(c) {
                        if let Some(dc) = visible(c) {
                            next.push((c, dc));
                        }
                    }
                }
            }
        }
        if next.is_empty() || level == 0 {
            break;
        }
        current = next;
        level -= 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::Camera;
    use crate::data::LevelInfo;

    fn layout() -> BrickLayout {
        // 4 levels, xy halves each level, 1 µm voxels at level 0.
        let levels: Vec<LevelInfo> = (0..4)
            .map(|l| {
                let f = 1u64 << l;
                LevelInfo {
                    name: l.to_string(),
                    shape: [1024 / f, 1024 / f, 64],
                    voxel_size: [f as f64, f as f64, 16.0],
                }
            })
            .collect();
        BrickLayout::new(&levels, [64, 64, 16])
    }

    fn view(cam: &Camera, quality: f32) -> LodView {
        LodView {
            eye: cam.eye(),
            view_proj: cam.view_proj(1.0),
            k: cam.lod_k(1000.0),
            ortho: cam.ortho,
            quality,
            clip: None,
        }
    }

    #[test]
    fn frustum_culls_box_behind_camera() {
        let cam = Camera::for_volume(Vec3::new(1024.0, 1024.0, 1024.0));
        let f = Frustum::from_view_proj(&cam.view_proj(1.0));
        assert!(f.intersects_aabb(cam.target - Vec3::ONE, cam.target + Vec3::ONE));
        let behind = cam.eye() - cam.forward() * 1000.0;
        assert!(!f.intersects_aabb(behind - Vec3::ONE, behind + Vec3::ONE));
    }

    #[test]
    fn zooming_in_reaches_finer_levels() {
        let l = layout();
        let mut cam = Camera::for_volume(Vec3::new(1024.0, 1024.0, 1024.0));
        cam.distance *= 8.0;
        let far = traverse(&l, &view(&cam, 1.0), &|_| false, 100_000);
        cam.distance *= 0.05 / 8.0;
        let near = traverse(&l, &view(&cam, 1.0), &|_| false, 100_000);
        assert!(
            near.finest_level < far.finest_level,
            "{} vs {}",
            near.finest_level,
            far.finest_level
        );
        assert_eq!(near.finest_level, 0);
        // coarse first
        let levels: Vec<u8> = near.wanted.iter().map(|b| b.level).collect();
        assert!(levels.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn quality_factor_coarsens() {
        let l = layout();
        let mut cam = Camera::for_volume(Vec3::new(1024.0, 1024.0, 1024.0));
        cam.distance *= 0.3;
        let fine = traverse(&l, &view(&cam, 1.0), &|_| false, 100_000);
        let coarse = traverse(&l, &view(&cam, 4.0), &|_| false, 100_000);
        assert!(coarse.wanted.len() < fine.wanted.len());
    }

    #[test]
    fn looking_at_part_loads_part() {
        let l = layout();
        let mut cam = Camera::for_volume(Vec3::new(1024.0, 1024.0, 1024.0));
        cam.rotation = glam::Quat::from_rotation_x(std::f32::consts::PI);
        let all = traverse(&l, &view(&cam, 1000.0), &|_| false, 100_000);
        // Pan so only a corner of the volume is in view.
        cam.target = Vec3::new(0.0, 0.0, 512.0);
        cam.distance *= 0.4;
        let part = traverse(&l, &view(&cam, 1000.0), &|_| false, 100_000);
        assert!(part.wanted.len() < all.wanted.len());
    }

    #[test]
    fn empty_bricks_are_not_split() {
        let l = layout();
        let mut cam = Camera::for_volume(Vec3::new(1024.0, 1024.0, 1024.0));
        cam.distance *= 0.05;
        let t = traverse(&l, &view(&cam, 1.0), &|_| true, 100_000);
        assert!(t.wanted.iter().all(|b| b.level as usize == l.coarsest()));
    }

    #[test]
    fn node_budget_truncates() {
        let l = layout();
        let mut cam = Camera::for_volume(Vec3::new(1024.0, 1024.0, 1024.0));
        cam.distance *= 0.05;
        let t = traverse(&l, &view(&cam, 1.0), &|_| false, 10);
        assert!(t.truncated);
        assert_eq!(t.wanted.len(), 10);
    }
}
