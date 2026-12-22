//! Adds coarser "derived" levels below a source's coarsest stored level.
//!
//! The coarsest level is pinned in GPU memory as a fallback, so it must be small.
//! The STPT test data's coarsest stored level (`l.32`, 640×768×200 voxels × 4
//! channels) would need ~790 MB as RGBA16F; derived levels box-average it down
//! until it fits [`DEFAULT_PIN_VOXELS`].

use std::sync::Arc;

use anyhow::Result;

use super::{ChannelInfo, Dtype, LevelInfo, SourceKind, VolumeSource, VoxelBox};

/// Target voxel count for the coarsest level (per channel).
pub const DEFAULT_PIN_VOXELS: u64 = 8 * 1024 * 1024;

pub struct DerivedPyramid {
    inner: Arc<dyn VolumeSource>,
    levels: Vec<LevelInfo>,
    /// Integer downsampling factor (x, y, z) of each derived level relative to the
    /// inner source's coarsest level.
    factors: Vec<[u64; 3]>,
    n_inner: usize,
}

/// Plan derived levels: returns (level infos, factors relative to `coarsest`).
pub fn plan_levels(coarsest: &LevelInfo, max_voxels: u64) -> Vec<(LevelInfo, [u64; 3])> {
    let mut out = Vec::new();
    let mut f = [1u64; 3];
    let mut cur = coarsest.clone();
    let mut k = 0;
    while cur.voxel_count() > max_voxels && cur.shape[0].max(cur.shape[1]) > 32 && k < 8 {
        k += 1;
        f[0] *= 2;
        f[1] *= 2;
        let new_xy = coarsest.voxel_size[0].max(coarsest.voxel_size[1]) * f[0] as f64;
        // Downsample z too, as long as z voxels stay no larger than xy voxels.
        if cur.shape[2] > 1 && coarsest.voxel_size[2] * (f[2] * 2) as f64 <= new_xy * 1.01 {
            f[2] *= 2;
        }
        cur = LevelInfo {
            name: format!("{} ÷{}", coarsest.name, f[0]),
            shape: [
                coarsest.shape[0].div_ceil(f[0]),
                coarsest.shape[1].div_ceil(f[1]),
                coarsest.shape[2].div_ceil(f[2]),
            ],
            voxel_size: [
                coarsest.voxel_size[0] * f[0] as f64,
                coarsest.voxel_size[1] * f[1] as f64,
                coarsest.voxel_size[2] * f[2] as f64,
            ],
        };
        out.push((cur.clone(), f));
    }
    out
}

impl DerivedPyramid {
    pub fn new(inner: Arc<dyn VolumeSource>, max_voxels: u64) -> Self {
        let mut levels = inner.levels().to_vec();
        let n_inner = levels.len();
        let plan = plan_levels(levels.last().expect("source without levels"), max_voxels);
        let mut factors = Vec::new();
        for (l, f) in plan {
            levels.push(l);
            factors.push(f);
        }
        if !factors.is_empty() {
            tracing::info!(
                "added {} derived level(s): {:?}",
                factors.len(),
                levels[n_inner..]
                    .iter()
                    .map(|l| l.shape)
                    .collect::<Vec<_>>()
            );
        }
        Self {
            inner,
            levels,
            factors,
            n_inner,
        }
    }

    pub fn inner(&self) -> &Arc<dyn VolumeSource> {
        &self.inner
    }

    /// Number of levels stored in the dataset (the rest are derived).
    pub fn stored_levels(&self) -> usize {
        self.n_inner
    }
}

/// Box-average `src` (size `ss`) by factor `f` into a box of size `ds`.
pub fn downsample(src: &[f32], ss: [usize; 3], f: [usize; 3], ds: [usize; 3]) -> Vec<f32> {
    let mut out = vec![0f32; ds[0] * ds[1] * ds[2]];
    let inv = 1.0 / (f[0] * f[1] * f[2]) as f32;
    for z in 0..ds[2] {
        for y in 0..ds[1] {
            for x in 0..ds[0] {
                let mut acc = 0f32;
                for dz in 0..f[2] {
                    let sz = z * f[2] + dz;
                    for dy in 0..f[1] {
                        let sy = y * f[1] + dy;
                        let row = (sz * ss[1] + sy) * ss[0];
                        for dx in 0..f[0] {
                            acc += src[row + x * f[0] + dx];
                        }
                    }
                }
                out[(z * ds[1] + y) * ds[0] + x] = acc * inv;
            }
        }
    }
    out
}

impl VolumeSource for DerivedPyramid {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn kind(&self) -> SourceKind {
        self.inner.kind()
    }
    fn channels(&self) -> &[ChannelInfo] {
        self.inner.channels()
    }
    fn levels(&self) -> &[LevelInfo] {
        &self.levels
    }
    fn dtype(&self) -> Dtype {
        self.inner.dtype()
    }
    fn info_lines(&self) -> Vec<(String, String)> {
        self.inner.info_lines()
    }
    fn chunk_shape(&self, level: usize) -> Option<[u64; 3]> {
        (level < self.n_inner)
            .then(|| self.inner.chunk_shape(level))
            .flatten()
    }

    fn read_box(&self, channel: usize, level: usize, bx: VoxelBox) -> Result<Vec<f32>> {
        Ok(self.read_box_multi(&[channel], level, bx)?.remove(0))
    }

    fn read_box_multi(
        &self,
        channels: &[usize],
        level: usize,
        bx: VoxelBox,
    ) -> Result<Vec<Vec<f32>>> {
        if level < self.n_inner {
            return self.inner.read_box_multi(channels, level, bx);
        }
        let f = self.factors[level - self.n_inner];
        let fu = [f[0] as usize, f[1] as usize, f[2] as usize];
        let sbx = VoxelBox {
            origin: [
                bx.origin[0] * f[0] as i64,
                bx.origin[1] * f[1] as i64,
                bx.origin[2] * f[2] as i64,
            ],
            size: [bx.size[0] * fu[0], bx.size[1] * fu[1], bx.size[2] * fu[2]],
        };
        let src = self.inner.read_box_multi(channels, self.n_inner - 1, sbx)?;
        Ok(src
            .iter()
            .map(|s| downsample(s, sbx.size, fu, bx.size))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_for_stpt_like_data() {
        // l.32 of the STPT test data.
        let l = LevelInfo {
            name: "l.32".into(),
            shape: [640, 768, 200],
            voxel_size: [17.92, 17.92, 20.0],
        };
        let p = plan_levels(&l, DEFAULT_PIN_VOXELS);
        assert_eq!(p.len(), 2);
        // first step: xy only (z would become 40 µm > 35.84 µm)
        assert_eq!(p[0].1, [2, 2, 1]);
        assert_eq!(p[0].0.shape, [320, 384, 200]);
        // second: z too
        assert_eq!(p[1].1, [4, 4, 2]);
        assert_eq!(p[1].0.shape, [160, 192, 100]);
        assert!(p[1].0.voxel_count() <= DEFAULT_PIN_VOXELS);
    }

    #[test]
    fn plan_small_volume_adds_nothing() {
        let l = LevelInfo {
            name: "0".into(),
            shape: [64, 64, 32],
            voxel_size: [1.0, 1.0, 4.0],
        };
        assert!(plan_levels(&l, DEFAULT_PIN_VOXELS).is_empty());
    }

    #[test]
    fn downsample_average() {
        let src: Vec<f32> = (0..16).map(|v| v as f32).collect(); // 4x4x1
        let d = downsample(&src, [4, 4, 1], [2, 2, 1], [2, 2, 1]);
        assert_eq!(d, vec![2.5, 4.5, 10.5, 12.5]);
    }
}
