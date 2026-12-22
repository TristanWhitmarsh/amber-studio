//! Data access: the [`VolumeSource`] trait and its implementations.
//!
//! The rest of the application only sees channels, resolution levels (shape in
//! voxels and voxel size in µm, x/y/z order) and "read this voxel box of this
//! channel at this level".

pub mod blosc_partial;
pub mod chunk_cache;
pub mod derived;
pub mod ome;
pub mod open;
pub mod stpt;
pub mod synth;
pub mod zarr_array;

use std::path::Path;

pub use open::{open_volume, resolve_dataset};

/// Element type of the stored data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    U8,
    U16,
    U32,
    I8,
    I16,
    I32,
    F32,
    F64,
}

impl Dtype {
    /// Parse a Zarr v2 dtype string (`"<u2"`, `"|u1"`, ...) or a v3 data type name (`"uint16"`).
    pub fn parse(s: &str) -> Option<Dtype> {
        let t = s.trim_start_matches(['<', '>', '|', '=']);
        Some(match t {
            "u1" | "uint8" => Dtype::U8,
            "u2" | "uint16" => Dtype::U16,
            "u4" | "uint32" => Dtype::U32,
            "i1" | "int8" => Dtype::I8,
            "i2" | "int16" => Dtype::I16,
            "i4" | "int32" => Dtype::I32,
            "f4" | "float32" => Dtype::F32,
            "f8" | "float64" => Dtype::F64,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Dtype::U8 => "uint8",
            Dtype::U16 => "uint16",
            Dtype::U32 => "uint32",
            Dtype::I8 => "int8",
            Dtype::I16 => "int16",
            Dtype::I32 => "int32",
            Dtype::F32 => "float32",
            Dtype::F64 => "float64",
        }
    }

    /// The natural value range used to normalise data to `[0, 1]` before upload.
    /// `None` for floating point types (the range then comes from the data).
    pub fn natural_range(self) -> Option<(f64, f64)> {
        match self {
            Dtype::U8 => Some((0.0, 255.0)),
            Dtype::U16 => Some((0.0, 65535.0)),
            Dtype::U32 => Some((0.0, u32::MAX as f64)),
            Dtype::I8 => Some((i8::MIN as f64, i8::MAX as f64)),
            Dtype::I16 => Some((i16::MIN as f64, i16::MAX as f64)),
            Dtype::I32 => Some((i32::MIN as f64, i32::MAX as f64)),
            Dtype::F32 | Dtype::F64 => None,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Dtype::F32 | Dtype::F64)
    }
}

/// One channel of the dataset as described by the metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelInfo {
    pub name: String,
    /// Default colour from the metadata (linear 0..1 RGB), if any.
    pub color: Option<[f32; 3]>,
    /// Default display window in raw data units, if any.
    pub window: Option<(f64, f64)>,
    /// Value range for the window slider (OME `window.min`/`max`), if any.
    pub range: Option<(f64, f64)>,
    /// Default visibility from the metadata, if any.
    pub active: Option<bool>,
}

/// One resolution level. Index 0 is the finest.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelInfo {
    /// Human-readable name (e.g. the Zarr path `l.4`).
    pub name: String,
    /// Shape in voxels, x/y/z order.
    pub shape: [u64; 3],
    /// Voxel size in µm, x/y/z order.
    pub voxel_size: [f64; 3],
}

impl LevelInfo {
    /// Physical extent in µm.
    pub fn extent(&self) -> [f64; 3] {
        [
            self.shape[0] as f64 * self.voxel_size[0],
            self.shape[1] as f64 * self.voxel_size[1],
            self.shape[2] as f64 * self.voxel_size[2],
        ]
    }

    pub fn voxel_count(&self) -> u64 {
        self.shape[0] * self.shape[1] * self.shape[2]
    }
}

/// A box of voxels in x/y/z order. The origin may be negative and the box may
/// extend past the level's shape: readers clamp to the edge (repeat edge voxels).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxelBox {
    pub origin: [i64; 3],
    pub size: [usize; 3],
}

impl VoxelBox {
    pub fn len(&self) -> usize {
        self.size[0] * self.size[1] * self.size[2]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Short description of where the data comes from, shown in the UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceKind {
    OmeZarr { version: String },
    Stpt,
    Derived,
}

/// A multi-channel, multi-resolution 3D volume.
///
/// Implementations must be thread-safe: bricks are read concurrently from a
/// worker pool. All coordinates are x/y/z.
pub trait VolumeSource: Send + Sync {
    /// Dataset display name.
    fn name(&self) -> &str;
    fn kind(&self) -> SourceKind;
    fn channels(&self) -> &[ChannelInfo];
    /// Levels, finest first.
    fn levels(&self) -> &[LevelInfo];
    fn dtype(&self) -> Dtype;
    /// Read one channel of `bx` at `level` as `f32` in raw data units, x fastest.
    /// Voxels outside the level are clamped to the nearest edge voxel; missing
    /// chunks read as the fill value.
    fn read_box(&self, channel: usize, level: usize, bx: VoxelBox) -> anyhow::Result<Vec<f32>>;
    /// Several channels at once. Sources whose chunks hold all channels override
    /// this to decode each chunk once.
    fn read_box_multi(
        &self,
        channels: &[usize],
        level: usize,
        bx: VoxelBox,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        channels
            .iter()
            .map(|&c| self.read_box(c, level, bx))
            .collect()
    }
    /// Shape (x, y, z) of the smallest readable unit (chunk or inner chunk)
    /// at `level`, if the level is stored.
    fn chunk_shape(&self, _level: usize) -> Option<[u64; 3]> {
        None
    }
    /// Extra key/value lines for the "dataset info" display.
    fn info_lines(&self) -> Vec<(String, String)> {
        Vec::new()
    }
}

/// Clamp a box to `[0, shape)` per axis. Returns the clamped origin and size, or
/// `None` if the box is completely outside (it never is after clamping, because
/// clamping repeats edge voxels: the valid box is then a single edge slab).
pub fn clamp_box(bx: VoxelBox, shape: [u64; 3]) -> ([u64; 3], [usize; 3]) {
    let mut o = [0u64; 3];
    let mut s = [0usize; 3];
    for a in 0..3 {
        let n = shape[a] as i64;
        let lo = bx.origin[a].clamp(0, n - 1);
        let hi = (bx.origin[a] + bx.size[a] as i64).clamp(lo + 1, n);
        o[a] = lo as u64;
        s[a] = (hi - lo) as usize;
    }
    (o, s)
}

/// Expand data read for the clamped box (see [`clamp_box`]) to the requested box
/// by repeating edge voxels.
pub fn expand_clamped(
    data: &[f32],
    clamped_origin: [u64; 3],
    clamped_size: [usize; 3],
    bx: VoxelBox,
) -> Vec<f32> {
    if clamped_size == bx.size && (0..3).all(|a| clamped_origin[a] as i64 == bx.origin[a]) {
        return data.to_vec();
    }
    let mut out = vec![0.0f32; bx.len()];
    let map = |a: usize, i: usize| -> usize {
        let g = bx.origin[a] + i as i64;
        let l = g - clamped_origin[a] as i64;
        l.clamp(0, clamped_size[a] as i64 - 1) as usize
    };
    let xs: Vec<usize> = (0..bx.size[0]).map(|i| map(0, i)).collect();
    for z in 0..bx.size[2] {
        let sz = map(2, z);
        for y in 0..bx.size[1] {
            let sy = map(1, y);
            let src = (sz * clamped_size[1] + sy) * clamped_size[0];
            let dst = (z * bx.size[1] + y) * bx.size[0];
            for (x, &sx) in xs.iter().enumerate() {
                out[dst + x] = data[src + sx];
            }
        }
    }
    out
}

/// A display name for a dataset folder: the folder name, or the parent's name if
/// the folder is a generic name such as `mos`.
pub fn dataset_display_name(path: &Path) -> String {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.display().to_string());
    if matches!(name.as_str(), "mos" | "0" | "data.zarr") {
        if let Some(parent) = path.parent().and_then(|p| p.file_name()) {
            return format!("{}/{}", parent.to_string_lossy(), name);
        }
    }
    name
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_parse() {
        assert_eq!(Dtype::parse("<u2"), Some(Dtype::U16));
        assert_eq!(Dtype::parse("|u1"), Some(Dtype::U8));
        assert_eq!(Dtype::parse("float32"), Some(Dtype::F32));
        assert_eq!(Dtype::parse(">f4"), Some(Dtype::F32));
        assert_eq!(Dtype::parse("<c8"), None);
    }

    #[test]
    fn clamp_and_expand_edges() {
        // 3x2x1 volume, values = x + 10*y
        let shape = [3, 2, 1];
        let bx = VoxelBox {
            origin: [-1, -1, -1],
            size: [5, 4, 3],
        };
        let (o, s) = clamp_box(bx, shape);
        assert_eq!(o, [0, 0, 0]);
        assert_eq!(s, [3, 2, 1]);
        let data: Vec<f32> = (0..2)
            .flat_map(|y| (0..3).map(move |x| (x + 10 * y) as f32))
            .collect();
        let out = expand_clamped(&data, o, s, bx);
        assert_eq!(out.len(), 60);
        // corner (-1,-1,-1) repeats (0,0,0)
        assert_eq!(out[0], 0.0);
        // (x=4 -> clamp 2, y=3 -> clamp 1) at z=2
        assert_eq!(out[(2 * 4 + 3) * 5 + 4], 12.0);
        // interior (x=1 -> 0, y=2 -> 1)
        assert_eq!(out[(4 + 2) * 5 + 1], 10.0);
    }

    #[test]
    fn clamp_box_fully_outside() {
        let bx = VoxelBox {
            origin: [10, 0, 0],
            size: [4, 1, 1],
        };
        let (o, s) = clamp_box(bx, [5, 1, 1]);
        assert_eq!(o, [4, 0, 0]);
        assert_eq!(s, [1, 1, 1]);
    }
}
