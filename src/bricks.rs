//! Brick layout: every level is split into bricks of the same size (in voxels),
//! each stored with a border of `BORDER` voxels for seamless trilinear filtering.
//! Bricks are numbered level by level for the page table.

use glam::{DVec3, Vec3};

use crate::data::{LevelInfo, VoxelBox};

/// Border voxels on each side of a brick.
pub const BORDER: u32 = 1;
/// Maximum number of levels the renderer supports.
pub const MAX_LEVELS: usize = 16;

/// A brick: level and grid position.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BrickId {
    pub level: u8,
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl BrickId {
    pub fn new(level: usize, x: u32, y: u32, z: u32) -> Self {
        Self {
            level: level as u8,
            x,
            y,
            z,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LevelGrid {
    pub shape: [u64; 3],
    pub voxel: [f64; 3],
    /// Number of bricks per axis.
    pub grid: [u32; 3],
    /// First page-table index of this level.
    pub offset: u32,
}

#[derive(Clone, Debug)]
pub struct BrickLayout {
    /// Brick size in voxels (without border).
    pub brick: [u32; 3],
    pub levels: Vec<LevelGrid>,
    pub total: u32,
    /// World bounding box (µm): level 0's extent.
    pub world_max: DVec3,
}

impl BrickLayout {
    pub fn new(levels: &[LevelInfo], brick: [u32; 3]) -> Self {
        let mut out = Vec::new();
        let mut offset = 0u32;
        for l in levels.iter().take(MAX_LEVELS) {
            let grid = [
                l.shape[0].div_ceil(brick[0] as u64) as u32,
                l.shape[1].div_ceil(brick[1] as u64) as u32,
                l.shape[2].div_ceil(brick[2] as u64) as u32,
            ];
            out.push(LevelGrid {
                shape: l.shape,
                voxel: l.voxel_size,
                grid,
                offset,
            });
            offset += grid[0] * grid[1] * grid[2];
        }
        let e = levels[0].extent();
        Self {
            brick,
            levels: out,
            total: offset,
            world_max: DVec3::new(e[0], e[1], e[2]),
        }
    }

    pub fn coarsest(&self) -> usize {
        self.levels.len() - 1
    }

    /// Slot size in voxels including borders.
    pub fn slot_dims(&self) -> [u32; 3] {
        [
            self.brick[0] + 2 * BORDER,
            self.brick[1] + 2 * BORDER,
            self.brick[2] + 2 * BORDER,
        ]
    }

    pub fn page_index(&self, id: BrickId) -> u32 {
        let l = &self.levels[id.level as usize];
        l.offset + (id.z * l.grid[1] + id.y) * l.grid[0] + id.x
    }

    pub fn bricks_in_level(&self, level: usize) -> u32 {
        let g = self.levels[level].grid;
        g[0] * g[1] * g[2]
    }

    /// The voxel box to read for a brick: the brick plus its border.
    pub fn read_box(&self, id: BrickId) -> VoxelBox {
        let b = self.brick;
        VoxelBox {
            origin: [
                (id.x * b[0]) as i64 - BORDER as i64,
                (id.y * b[1]) as i64 - BORDER as i64,
                (id.z * b[2]) as i64 - BORDER as i64,
            ],
            size: [
                (b[0] + 2 * BORDER) as usize,
                (b[1] + 2 * BORDER) as usize,
                (b[2] + 2 * BORDER) as usize,
            ],
        }
    }

    /// World-space AABB (µm) of a brick, clipped to the volume.
    pub fn world_aabb(&self, id: BrickId) -> (Vec3, Vec3) {
        let l = &self.levels[id.level as usize];
        let b = self.brick;
        let idx = [id.x, id.y, id.z];
        let mut lo = [0f32; 3];
        let mut hi = [0f32; 3];
        let wm = [self.world_max.x, self.world_max.y, self.world_max.z];
        for a in 0..3 {
            let v0 = (idx[a] * b[a]) as f64 * l.voxel[a];
            let v1 = ((idx[a] + 1) * b[a]) as f64 * l.voxel[a];
            lo[a] = v0.min(wm[a]) as f32;
            hi[a] = v1.min(wm[a]) as f32;
        }
        (Vec3::from(lo), Vec3::from(hi))
    }

    /// Bricks of `level` overlapping a world AABB.
    pub fn bricks_overlapping(&self, level: usize, lo: Vec3, hi: Vec3) -> Vec<BrickId> {
        let l = &self.levels[level];
        let mut r = [[0u32; 2]; 3];
        let (lo, hi) = (lo.to_array(), hi.to_array());
        for a in 0..3 {
            let size = self.brick[a] as f64 * l.voxel[a];
            let eps = 1e-4 * size;
            let i0 = ((lo[a] as f64 + eps) / size).floor().max(0.0) as u32;
            let i1 = (((hi[a] as f64 - eps) / size).floor().max(0.0) as u32).min(l.grid[a] - 1);
            r[a] = [i0.min(l.grid[a] - 1), i1.max(i0.min(l.grid[a] - 1))];
        }
        let mut out = Vec::new();
        for z in r[2][0]..=r[2][1] {
            for y in r[1][0]..=r[1][1] {
                for x in r[0][0]..=r[0][1] {
                    out.push(BrickId::new(level, x, y, z));
                }
            }
        }
        out
    }

    /// The finer-level bricks covering `id`.
    pub fn children(&self, id: BrickId) -> Vec<BrickId> {
        if id.level == 0 {
            return Vec::new();
        }
        let (lo, hi) = self.world_aabb(id);
        self.bricks_overlapping(id.level as usize - 1, lo, hi)
    }
}

/// Choose the brick size (x, y, z voxels) from the volume and its chunk shape.
///
/// x = y: a size that lines up with the chunk tiling (divides the chunk, or the
/// chunk divides it), preferring 64, then 128, then 32. z: the chunk depth if it
/// is between 4 and 32, else 16; never deeper than the volume.
pub fn auto_brick(shape: [u64; 3], chunk: Option<[u64; 3]>) -> [u32; 3] {
    let aligned = |b: u64, c: u64| c > 0 && (c % b == 0 || b % c == 0);
    let xy = match chunk {
        Some(c) => [64u64, 128, 32]
            .into_iter()
            .find(|&b| aligned(b, c[0]) && aligned(b, c[1]))
            .or_else(|| {
                // Odd chunk sizes: a common divisor near 64.
                (32..=128u64)
                    .filter(|&b| c[0] % b == 0 && c[1] % b == 0)
                    .min_by_key(|&b| b.abs_diff(64))
            })
            .unwrap_or(64),
        None => 64,
    };
    let cz = chunk.map_or(1, |c| c[2]);
    let z = if (4..=32).contains(&cz) { cz } else { 16 };
    [xy as u32, xy as u32, z.min(shape[2]).max(1) as u32]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> BrickLayout {
        let levels = vec![
            LevelInfo {
                name: "0".into(),
                shape: [200, 100, 20],
                voxel_size: [1.0, 1.0, 5.0],
            },
            LevelInfo {
                name: "1".into(),
                shape: [100, 50, 20],
                voxel_size: [2.0, 2.0, 5.0],
            },
        ];
        BrickLayout::new(&levels, [64, 64, 16])
    }

    #[test]
    fn grid_and_offsets() {
        let l = layout();
        assert_eq!(l.levels[0].grid, [4, 2, 2]);
        assert_eq!(l.levels[1].grid, [2, 1, 2]);
        assert_eq!(l.levels[1].offset, 16);
        assert_eq!(l.total, 20);
        assert_eq!(l.page_index(BrickId::new(0, 3, 1, 1)), (2 + 1) * 4 + 3);
        assert_eq!(l.page_index(BrickId::new(1, 1, 0, 1)), 16 + 2 + 1);
    }

    #[test]
    fn read_box_has_border() {
        let l = layout();
        let b = l.read_box(BrickId::new(0, 1, 0, 1));
        assert_eq!(b.origin, [63, -1, 15]);
        assert_eq!(b.size, [66, 66, 18]);
    }

    #[test]
    fn edge_brick_aabb_is_clipped() {
        let l = layout();
        let (lo, hi) = l.world_aabb(BrickId::new(0, 3, 1, 1));
        assert_eq!(lo, Vec3::new(192.0, 64.0, 80.0));
        assert_eq!(hi, Vec3::new(200.0, 100.0, 100.0));
    }

    #[test]
    fn children_cover_parent() {
        let l = layout();
        let c = l.children(BrickId::new(1, 0, 0, 0));
        // level-1 brick 0 covers x 0..128 µm, y 0..100, z 0..80 -> level-0 x 0..1, y 0..1, z 0
        assert_eq!(c.len(), 4);
        assert!(c.contains(&BrickId::new(0, 1, 1, 0)));
        let c = l.children(BrickId::new(1, 1, 0, 1));
        // x 128..200 -> bricks 2,3 ; y 0..100 -> 0,1 ; z 80..100 -> 1
        assert_eq!(c.len(), 4);
        assert!(c.iter().all(|b| b.z == 1 && b.x >= 2));
    }

    #[test]
    fn auto_brick_follows_chunks() {
        let big = [20480, 24576, 200];
        // STPT: 2D tiles one section thick.
        assert_eq!(auto_brick(big, Some([4096, 4096, 1])), [64, 64, 16]);
        assert_eq!(auto_brick(big, Some([32, 32, 1])), [64, 64, 16]);
        // OME with 3D chunks.
        assert_eq!(auto_brick(big, Some([96, 96, 8])), [32, 32, 8]);
        assert_eq!(auto_brick(big, Some([1000, 1000, 64])), [50, 50, 16]);
        // Thin volume, unknown chunks.
        assert_eq!(auto_brick([500, 500, 5], None), [64, 64, 5]);
    }
}
