//! Reader for the STPT (serial two-photon tomography) mosaic layout written by
//! `imaxt-mosaic`.
//!
//! Layout (see `docs/DATA_FORMAT.md`):
//!
//! ```text
//! <dataset>/mos/                 Zarr v2 group, .zattrs has "multiscale" (a JSON string)
//!   S001 … S200                  one array per physical section, dims (channel, z, y, x)
//!   l.2/S001 … l.32/S200         xy-downsampled pyramid levels
//!   channel                      1-D coordinate array with channel numbers
//! ```
//!
//! Volume z = physical section × optical slices per section + optical slice.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;

use super::chunk_cache::ChunkCache;
use super::zarr_array::{open_store, read_json, Sel, Store, ZArray};
use super::{
    clamp_box, dataset_display_name, expand_clamped, ChannelInfo, Dtype, LevelInfo, SourceKind,
    VolumeSource, VoxelBox,
};

/// Default section thickness when nothing in the metadata says otherwise.
pub const DEFAULT_SECTION_UM: f64 = 20.0;

/// Find the STPT mosaic group for a user-selected folder: the folder itself or
/// its `mos` subfolder.
pub fn detect(path: &Path) -> Option<PathBuf> {
    [path.join("mos"), path.to_path_buf()]
        .into_iter()
        .find(|cand| is_stpt_group(cand))
}

fn is_stpt_group(dir: &Path) -> bool {
    if !dir.join(".zgroup").is_file() {
        return false;
    }
    if let Some(m) = read_json(&dir.join(".zmetadata")) {
        if let Some(meta) = m.get("metadata").and_then(|v| v.as_object()) {
            return meta.keys().any(|k| {
                section_number(k.trim_end_matches("/.zarray")).is_some()
                    && k.ends_with("/.zarray")
                    && !k.contains("l.")
            });
        }
    }
    // Unconsolidated: look for S### folders with a .zarray.
    std::fs::read_dir(dir)
        .ok()
        .map(|rd| {
            rd.flatten().any(|e| {
                let n = e.file_name().to_string_lossy().to_string();
                section_number(&n).is_some() && e.path().join(".zarray").is_file()
            })
        })
        .unwrap_or(false)
}

/// "S012" -> Some(12)
pub fn section_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix('S')?;
    if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

/// Attribute that may be stored either as JSON or as a string containing JSON.
fn json_attr(v: Option<&Value>) -> Option<Value> {
    match v? {
        Value::String(s) => serde_json::from_str(s).ok(),
        other => Some(other.clone()),
    }
}

fn num(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Parse `_200x20um`-style hints from a folder name: (sections, thickness µm).
pub fn name_hint(name: &str) -> Option<(u32, f64)> {
    let lower = name.to_ascii_lowercase();
    let end = lower.rfind("um")?;
    let head = &lower[..end];
    let start = head.rfind(|c: char| !(c.is_ascii_digit() || c == 'x' || c == '.'))? + 1;
    let token = &head[start..];
    let (a, b) = token.split_once('x')?;
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// Dimension positions inside each section array.
#[derive(Clone, Debug, Default)]
struct Dims {
    channel: Option<usize>,
    z: Option<usize>,
    y: usize,
    x: usize,
    ndim: usize,
}

impl Dims {
    fn from_names(names: Option<&Vec<String>>, ndim: usize) -> Result<Dims> {
        match names {
            Some(n) => {
                let find = |s: &str| n.iter().position(|d| d == s);
                Ok(Dims {
                    channel: find("channel").or_else(|| find("c")),
                    z: find("z"),
                    y: find("y").ok_or_else(|| anyhow!("section arrays have no y dimension"))?,
                    x: find("x").ok_or_else(|| anyhow!("section arrays have no x dimension"))?,
                    ndim,
                })
            }
            None => match ndim {
                4 => Ok(Dims {
                    channel: Some(0),
                    z: Some(1),
                    y: 2,
                    x: 3,
                    ndim,
                }),
                3 => Ok(Dims {
                    channel: Some(0),
                    z: None,
                    y: 1,
                    x: 2,
                    ndim,
                }),
                _ => bail!("cannot infer the axis order of {ndim}-D section arrays"),
            },
        }
    }
}

pub struct StptSource {
    name: String,
    root: PathBuf,
    cache: Arc<ChunkCache>,
    channels: Vec<ChannelInfo>,
    /// Index into the channel dimension for each channel.
    channel_index: Vec<u64>,
    levels: Vec<LevelInfo>,
    /// `[level][section slot]`, `None` where a section is missing.
    arrays: Vec<Vec<Option<ZArray>>>,
    dims: Dims,
    optical: u64,
    dtype: Dtype,
    bscale: f64,
    bzero: f64,
    info: Vec<(String, String)>,
}

impl StptSource {
    pub fn open(group: &Path, cache: Arc<ChunkCache>) -> Result<StptSource> {
        let store: Store = open_store(group)?;
        let zattrs = read_json(&group.join(".zattrs")).unwrap_or(Value::Null);
        let consolidated = read_json(&group.join(".zmetadata"))
            .and_then(|m| m.get("metadata").cloned())
            .and_then(|m| m.as_object().cloned());

        let meta_for = |key: &str| -> Option<Value> {
            match &consolidated {
                Some(c) => c.get(key).cloned(),
                None => read_json(&group.join(key)),
            }
        };

        // ---- pyramid levels: (path, factor)
        let mut level_paths: Vec<(String, f64)> = Vec::new();
        if let Some(ms) = json_attr(zattrs.get("multiscale")) {
            if let Some(ds) = ms.get("datasets").and_then(|v| v.as_array()) {
                for d in ds {
                    let p = d
                        .get("path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let f = num(d.get("level")).unwrap_or(1.0);
                    level_paths.push((p, f));
                }
            }
        }
        if level_paths.is_empty() {
            level_paths.push((String::new(), 1.0));
            if let Ok(rd) = std::fs::read_dir(group) {
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().to_string();
                    if let Some(f) = n.strip_prefix("l.").and_then(|s| s.parse::<f64>().ok()) {
                        level_paths.push((n, f));
                    }
                }
            }
        }
        level_paths.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // ---- sections (from the finest level)
        let mut section_names: BTreeMap<u32, String> = BTreeMap::new();
        match &consolidated {
            Some(c) => {
                for k in c.keys() {
                    if let Some(name) = k.strip_suffix("/.zarray") {
                        if let Some(n) = section_number(name) {
                            section_names.insert(n, name.to_string());
                        }
                    }
                }
            }
            None => {
                for e in std::fs::read_dir(group)?.flatten() {
                    let n = e.file_name().to_string_lossy().to_string();
                    if let Some(num) = section_number(&n) {
                        if e.path().join(".zarray").is_file() {
                            section_names.insert(num, n);
                        }
                    }
                }
            }
        }
        if section_names.is_empty() {
            bail!(
                "no section arrays (S001, S002, ...) found in {}",
                group.display()
            );
        }
        let first_num = *section_names.keys().next().unwrap();
        let last_num = *section_names.keys().last().unwrap();
        let n_slots = (last_num - first_num + 1) as usize;

        // ---- open arrays per level
        let mut arrays: Vec<Vec<Option<ZArray>>> = Vec::new();
        let mut kept_levels: Vec<(String, f64)> = Vec::new();
        for (lp, f) in &level_paths {
            let mut row: Vec<Option<ZArray>> = (0..n_slots).map(|_| None).collect();
            let mut any = false;
            for (num, sname) in &section_names {
                let rel = if lp.is_empty() {
                    sname.clone()
                } else {
                    format!("{lp}/{sname}")
                };
                let meta = meta_for(&format!("{rel}/.zarray"));
                let attrs = meta_for(&format!("{rel}/.zattrs"));
                if meta.is_none() && consolidated.is_some() {
                    continue;
                }
                match ZArray::open(&store, group, &format!("/{rel}"), meta, attrs.as_ref()) {
                    Ok(a) => {
                        row[(num - first_num) as usize] = Some(a);
                        any = true;
                    }
                    Err(e) => tracing::warn!("skipping {rel}: {e:#}"),
                }
            }
            if any {
                arrays.push(row);
                kept_levels.push((lp.clone(), *f));
            }
        }
        if arrays.is_empty() {
            bail!("no readable section arrays in {}", group.display());
        }

        // ---- attributes of the first section
        let first_name = section_names.values().next().unwrap().clone();
        let sattrs = meta_for(&format!("{first_name}/.zattrs")).unwrap_or(Value::Null);
        let raw_meta = json_attr(sattrs.get("raw_meta")).unwrap_or(Value::Null);
        let first = arrays[0]
            .iter()
            .flatten()
            .next()
            .ok_or_else(|| anyhow!("no sections at the finest level"))?;
        let dims = Dims::from_names(first.dim_names.as_ref(), first.shape.len())?;
        let dtype = first.dtype;
        let n_ch = dims.channel.map(|c| first.shape[c]).unwrap_or(1);
        let optical = dims.z.map(|z| first.shape[z]).unwrap_or(1).max(1);

        // ---- spacing
        let mut info: Vec<(String, String)> = Vec::new();
        let scale = json_attr(sattrs.get("scale"));
        let (sx, sy, xy_src) = match &scale {
            Some(s) if num(s.get("x")).is_some() => (
                num(s.get("x")).unwrap(),
                num(s.get("y")).or(num(s.get("x"))).unwrap(),
                "section attribute `scale`",
            ),
            _ => match (num(raw_meta.get("xres")), num(raw_meta.get("yres"))) {
                (Some(x), Some(y)) => (x, y, "raw_meta xres/yres (raw tile resolution)"),
                _ => (1.0, 1.0, "unknown (assuming 1 µm)"),
            },
        };
        let dir_name = dataset_display_name(group.parent().unwrap_or(group));
        let (thickness, z_src) = if let Some(t) = num(sattrs.get("thickness")) {
            (t, "section attribute `thickness`".to_string())
        } else if let Some(t) = num(raw_meta.get("sectionres")) {
            (t, "raw_meta `sectionres`".to_string())
        } else if let Some((_, t)) = name_hint(&dir_name) {
            (t, format!("folder name `{dir_name}`"))
        } else {
            (
                DEFAULT_SECTION_UM,
                format!("default ({DEFAULT_SECTION_UM} µm)"),
            )
        };
        let sz = thickness / optical as f64;

        // ---- channels
        let mut channel_index: Vec<u64> = (0..n_ch).collect();
        let mut channel_numbers: Vec<i64> = (1..=n_ch as i64).collect();
        if meta_for("channel/.zarray").is_some() {
            if let Ok(carr) =
                ZArray::open(&store, group, "/channel", meta_for("channel/.zarray"), None)
            {
                if carr.shape.len() == 1 && carr.shape[0] == n_ch {
                    let mut out = vec![0f32; n_ch as usize];
                    let sel = [Sel::Axis {
                        out_axis: 0,
                        start: 0,
                        len: n_ch as usize,
                    }];
                    if carr.read_region(&cache, &sel, &mut out, [1, 0, 0]).is_ok() {
                        channel_numbers = out.iter().map(|v| *v as i64).collect();
                    }
                }
            }
        }
        let channels: Vec<ChannelInfo> = channel_numbers
            .iter()
            .map(|n| {
                let name = raw_meta
                    .get(format!("channel_{n}_name"))
                    .and_then(|v| v.as_str())
                    .map(|s| format!("{s} ({n})"))
                    .unwrap_or_else(|| format!("Channel {n}"));
                ChannelInfo {
                    name,
                    color: None,
                    window: None,
                    range: None,
                    active: None,
                }
            })
            .collect();
        channel_index.truncate(channels.len());

        // ---- levels
        let base_shape = level_shape(&arrays[0], &dims);
        let mut levels = Vec::new();
        for (i, (lp, _f)) in kept_levels.iter().enumerate() {
            let s = level_shape(&arrays[i], &dims);
            let fx = base_shape[0] as f64 / s[0] as f64;
            let fy = base_shape[1] as f64 / s[1] as f64;
            levels.push(LevelInfo {
                name: if lp.is_empty() {
                    "l.1".into()
                } else {
                    lp.clone()
                },
                shape: [s[0], s[1], n_slots as u64 * optical],
                voxel_size: [sx * fx, sy * fy, sz],
            });
        }

        let bscale = num(sattrs.get("bscale")).unwrap_or(1.0);
        let bzero = num(sattrs.get("bzero")).unwrap_or(0.0);

        info.push(("Layout".into(), "STPT mosaic (imaxt-mosaic)".into()));
        info.push((
            "Sections".into(),
            format!(
                "{} present, S{:03}–S{:03}",
                section_names.len(),
                first_num,
                last_num
            ),
        ));
        info.push(("Optical slices / section".into(), optical.to_string()));
        info.push(("xy spacing source".into(), xy_src.into()));
        info.push((
            "Section thickness".into(),
            format!("{thickness} µm ({z_src})"),
        ));
        if let Some(v) = raw_meta.get("Sample ID").and_then(|v| v.as_str()) {
            info.push(("Sample ID".into(), v.into()));
        }
        if let Some(v) = raw_meta.get("acqDate").and_then(|v| v.as_str()) {
            info.push(("Acquired".into(), v.into()));
        }

        tracing::info!(
            "STPT: {} sections, {} optical, {} channels, levels {:?}, voxel0 {:?}",
            section_names.len(),
            optical,
            channels.len(),
            levels.iter().map(|l| l.name.clone()).collect::<Vec<_>>(),
            levels[0].voxel_size
        );

        Ok(StptSource {
            name: dir_name,
            root: group.to_path_buf(),
            cache,
            channels,
            channel_index,
            levels,
            arrays,
            dims,
            optical,
            dtype,
            bscale,
            bzero,
            info,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
}

/// Largest (x, y) over the sections of one level.
fn level_shape(row: &[Option<ZArray>], dims: &Dims) -> [u64; 2] {
    let mut s = [0u64; 2];
    for a in row.iter().flatten() {
        s[0] = s[0].max(a.shape[dims.x]);
        s[1] = s[1].max(a.shape[dims.y]);
    }
    s
}

impl VolumeSource for StptSource {
    fn name(&self) -> &str {
        &self.name
    }
    fn kind(&self) -> SourceKind {
        SourceKind::Stpt
    }
    fn channels(&self) -> &[ChannelInfo] {
        &self.channels
    }
    fn levels(&self) -> &[LevelInfo] {
        &self.levels
    }
    fn dtype(&self) -> Dtype {
        self.dtype
    }
    fn info_lines(&self) -> Vec<(String, String)> {
        self.info.clone()
    }
    fn chunk_shape(&self, level: usize) -> Option<[u64; 3]> {
        // Each section is a separate array; the volume's z chunk is the
        // optical-slice chunk inside one section.
        let a = self.arrays.get(level)?.iter().flatten().next()?;
        let c = &a.read_chunks;
        Some([
            c[self.dims.x],
            c[self.dims.y],
            self.dims.z.map(|z| c[z]).unwrap_or(1),
        ])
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
        let lv = self
            .levels
            .get(level)
            .ok_or_else(|| anyhow!("level {level} out of range"))?;
        let (o, s) = clamp_box(bx, lv.shape);
        let plane = s[0] * s[1];
        let mut outs = Vec::with_capacity(channels.len());
        for &ch in channels {
            let cidx = *self
                .channel_index
                .get(ch)
                .ok_or_else(|| anyhow!("channel {ch} out of range"))?;
            let mut buf = vec![0f32; s[0] * s[1] * s[2]];
            for zi in 0..s[2] {
                let z = o[2] + zi as u64;
                let slot = (z / self.optical) as usize;
                let opt = z % self.optical;
                let Some(arr) = self.arrays[level].get(slot).and_then(|a| a.as_ref()) else {
                    continue; // missing section: zeros
                };
                // Sections can be smaller than the level shape: read the overlap.
                let ax = arr.shape[self.dims.x];
                let ay = arr.shape[self.dims.y];
                if o[0] >= ax || o[1] >= ay {
                    continue;
                }
                let wx = (s[0] as u64).min(ax - o[0]) as usize;
                let wy = (s[1] as u64).min(ay - o[1]) as usize;
                let mut sel = vec![Sel::Fixed(0); self.dims.ndim];
                if let Some(c) = self.dims.channel {
                    sel[c] = Sel::Fixed(cidx);
                }
                if let Some(zd) = self.dims.z {
                    sel[zd] = Sel::Fixed(opt);
                }
                sel[self.dims.y] = Sel::Axis {
                    out_axis: 1,
                    start: o[1],
                    len: wy,
                };
                sel[self.dims.x] = Sel::Axis {
                    out_axis: 0,
                    start: o[0],
                    len: wx,
                };
                let dst = &mut buf[zi * plane..(zi + 1) * plane];
                arr.read_region(&self.cache, &sel, dst, [1, s[0], plane])
                    .with_context(|| format!("reading {}", arr.path()))?;
            }
            if self.bscale != 1.0 || self.bzero != 0.0 {
                for v in &mut buf {
                    *v = (*v as f64 * self.bscale + self.bzero) as f32;
                }
            }
            outs.push(expand_clamped(&buf, o, s, bx));
        }
        Ok(outs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_numbers() {
        assert_eq!(section_number("S001"), Some(1));
        assert_eq!(section_number("S200"), Some(200));
        assert_eq!(section_number("S"), None);
        assert_eq!(section_number("l.2"), None);
        assert_eq!(section_number("S01a"), None);
    }

    #[test]
    fn folder_name_hint() {
        assert_eq!(
            name_hint("20250207_MPR_BalbC_4T1_Zsg_lung_C_A_123_200x20um"),
            Some((200, 20.0))
        );
        assert_eq!(name_hint("sample_150x15um"), Some((150, 15.0)));
        assert_eq!(name_hint("no_hint_here"), None);
    }

    #[test]
    fn dims_from_names() {
        let n: Vec<String> = ["channel", "z", "y", "x"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let d = Dims::from_names(Some(&n), 4).unwrap();
        assert_eq!((d.channel, d.z, d.y, d.x), (Some(0), Some(1), 2, 3));
        let n: Vec<String> = ["type", "channel", "z", "y", "x"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let d = Dims::from_names(Some(&n), 5).unwrap();
        assert_eq!((d.channel, d.z, d.y, d.x), (Some(1), Some(2), 3, 4));
    }
}
