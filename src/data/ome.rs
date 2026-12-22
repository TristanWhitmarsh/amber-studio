//! OME-Zarr / NGFF reader: v0.4 (and older) with attributes in `.zattrs`, v0.5
//! with attributes under the `"ome"` key of `zarr.json`. A bioformats2raw
//! layout (series in `0/`) is followed to its first image.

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

/// Image attributes found for a folder: (attributes containing `multiscales`, NGFF version).
fn image_attrs(dir: &Path) -> Option<(Value, String)> {
    if let Some(z) = read_json(&dir.join("zarr.json")) {
        let attrs = z.get("attributes")?;
        if let Some(ome) = attrs.get("ome") {
            if ome.get("multiscales").is_some() {
                let v = ome
                    .get("version")
                    .and_then(|v| v.as_str())
                    .unwrap_or("0.5")
                    .to_string();
                return Some((ome.clone(), v));
            }
        }
        if attrs.get("multiscales").is_some() {
            return Some((attrs.clone(), version_of(attrs)));
        }
    }
    if let Some(a) = read_json(&dir.join(".zattrs")) {
        if a.get("multiscales").is_some() {
            let v = version_of(&a);
            return Some((a, v));
        }
    }
    None
}

fn version_of(attrs: &Value) -> String {
    attrs
        .pointer("/multiscales/0/version")
        .and_then(|v| v.as_str())
        .unwrap_or("0.4")
        .to_string()
}

/// Find the OME-Zarr image group for a user-selected folder.
pub fn detect(path: &Path) -> Option<PathBuf> {
    if image_attrs(path).is_some() {
        return Some(path.to_path_buf());
    }
    // bioformats2raw layout or a plain wrapper group: first series "0".
    let child = path.join("0");
    if image_attrs(&child).is_some() {
        return Some(child);
    }
    None
}

fn unit_to_um(unit: Option<&str>) -> f64 {
    match unit.map(|u| u.to_ascii_lowercase()) {
        None => 1.0,
        Some(u) => match u.as_str() {
            "micrometer" | "micron" | "um" | "µm" => 1.0,
            "nanometer" | "nm" => 1e-3,
            "angstrom" => 1e-4,
            "millimeter" | "mm" => 1e3,
            "centimeter" | "cm" => 1e4,
            "meter" | "m" => 1e6,
            _ => 1.0,
        },
    }
}

/// Parse "FF00FF" / "#ff00ff" to linear-ish RGB 0..1.
pub fn parse_hex_color(s: &str) -> Option<[f32; 3]> {
    let s = s.trim().trim_start_matches('#');
    if s.len() < 6 {
        return None;
    }
    let p = |i: usize| {
        u8::from_str_radix(&s[i..i + 2], 16)
            .ok()
            .map(|v| v as f32 / 255.0)
    };
    Some([p(0)?, p(2)?, p(4)?])
}

#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    pub name: String,
    pub kind: String,
    pub unit: Option<String>,
}

/// Parse the multiscales axes (v0.4+: objects, v0.3: strings, older: tczyx).
pub fn parse_axes(ms: &Value, ndim: usize) -> Vec<Axis> {
    if let Some(a) = ms.get("axes").and_then(|v| v.as_array()) {
        let axes: Vec<Axis> = a
            .iter()
            .map(|x| match x {
                Value::String(s) => Axis {
                    name: s.clone(),
                    kind: guess_kind(s),
                    unit: None,
                },
                o => {
                    let name = o
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    Axis {
                        kind: o
                            .get("type")
                            .and_then(|v| v.as_str())
                            .map(str::to_string)
                            .unwrap_or_else(|| guess_kind(&name)),
                        unit: o.get("unit").and_then(|v| v.as_str()).map(str::to_string),
                        name,
                    }
                }
            })
            .collect();
        if axes.len() == ndim {
            return axes;
        }
    }
    let names = ["t", "c", "z", "y", "x"];
    names[5 - ndim.min(5)..]
        .iter()
        .map(|s| Axis {
            name: s.to_string(),
            kind: guess_kind(s),
            unit: None,
        })
        .collect()
}

fn guess_kind(name: &str) -> String {
    match name {
        "t" => "time",
        "c" => "channel",
        _ => "space",
    }
    .to_string()
}

/// Product of all `scale` transformations in a list.
fn scale_of(transforms: Option<&Value>, ndim: usize) -> Option<Vec<f64>> {
    let list = transforms?.as_array()?;
    let mut out = vec![1.0; ndim];
    let mut found = false;
    for t in list {
        if t.get("type").and_then(|v| v.as_str()) == Some("scale") {
            if let Some(s) = t.get("scale").and_then(|v| v.as_array()) {
                if s.len() == ndim {
                    for (o, v) in out.iter_mut().zip(s) {
                        *o *= v.as_f64().unwrap_or(1.0);
                    }
                    found = true;
                }
            }
        }
    }
    found.then_some(out)
}

#[derive(Clone, Debug, Default)]
struct DimMap {
    t: Option<usize>,
    c: Option<usize>,
    z: Option<usize>,
    y: usize,
    x: usize,
    ndim: usize,
}

pub struct OmeSource {
    name: String,
    version: String,
    cache: Arc<ChunkCache>,
    channels: Vec<ChannelInfo>,
    levels: Vec<LevelInfo>,
    arrays: Vec<ZArray>,
    dims: DimMap,
    dtype: Dtype,
    info: Vec<(String, String)>,
}

impl OmeSource {
    pub fn open(dir: &Path, cache: Arc<ChunkCache>) -> Result<OmeSource> {
        let (attrs, version) = image_attrs(dir)
            .ok_or_else(|| anyhow!("no OME-Zarr multiscales in {}", dir.display()))?;
        let ms = attrs
            .pointer("/multiscales/0")
            .ok_or_else(|| anyhow!("empty multiscales list"))?
            .clone();
        let store: Store = open_store(dir)?;

        let datasets = ms
            .get("datasets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| anyhow!("multiscales has no datasets"))?;
        if datasets.is_empty() {
            bail!("multiscales has no datasets");
        }

        let mut arrays = Vec::new();
        let mut ds_scales = Vec::new();
        for d in datasets {
            let p = d
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow!("dataset without path"))?;
            let attrs_v2 = read_json(&dir.join(p).join(".zattrs"));
            let a = ZArray::open(&store, dir, &format!("/{p}"), None, attrs_v2.as_ref())
                .with_context(|| format!("opening dataset {p}"))?;
            ds_scales.push(d.get("coordinateTransformations").cloned());
            arrays.push(a);
        }
        let ndim = arrays[0].shape.len();
        if arrays.iter().any(|a| a.shape.len() != ndim) {
            bail!("pyramid levels have different numbers of dimensions");
        }
        let axes = parse_axes(&ms, ndim);
        let find = |pred: &dyn Fn(&Axis) -> bool| axes.iter().position(pred);
        let dims = DimMap {
            t: find(&|a| a.kind == "time" || a.name == "t"),
            c: find(&|a| a.kind == "channel" || a.name == "c"),
            z: find(&|a| a.name == "z"),
            y: find(&|a| a.name == "y").ok_or_else(|| anyhow!("image has no y axis"))?,
            x: find(&|a| a.name == "x").ok_or_else(|| anyhow!("image has no x axis"))?,
            ndim,
        };

        let global = scale_of(ms.get("coordinateTransformations"), ndim);
        let unit = |i: Option<usize>| {
            i.map(|i| unit_to_um(axes[i].unit.as_deref()))
                .unwrap_or(1.0)
        };
        let ux = unit(Some(dims.x));
        let uy = unit(Some(dims.y));
        let uz = unit(dims.z);

        let mut levels = Vec::new();
        for (i, a) in arrays.iter().enumerate() {
            let shape = [
                a.shape[dims.x],
                a.shape[dims.y],
                dims.z.map(|z| a.shape[z]).unwrap_or(1),
            ];
            let scale = scale_of(ds_scales[i].as_ref(), ndim);
            let vs = match scale {
                Some(s) => {
                    let g = global.clone().unwrap_or_else(|| vec![1.0; ndim]);
                    [
                        s[dims.x] * g[dims.x] * ux,
                        s[dims.y] * g[dims.y] * uy,
                        dims.z.map(|z| s[z] * g[z] * uz).unwrap_or(1.0),
                    ]
                }
                None => {
                    // No scale: derive from the shape ratio, level 0 = 1 µm.
                    let s0 = &arrays[0].shape;
                    [
                        s0[dims.x] as f64 / a.shape[dims.x] as f64,
                        s0[dims.y] as f64 / a.shape[dims.y] as f64,
                        dims.z
                            .map(|z| s0[z] as f64 / a.shape[z] as f64)
                            .unwrap_or(1.0),
                    ]
                }
            };
            levels.push(LevelInfo {
                name: datasets[i]
                    .get("path")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?")
                    .to_string(),
                shape,
                voxel_size: vs,
            });
        }

        let n_ch = dims.c.map(|c| arrays[0].shape[c]).unwrap_or(1) as usize;
        let omero = attrs
            .get("omero")
            .and_then(|o| o.get("channels"))
            .and_then(|c| c.as_array());
        let channels = (0..n_ch)
            .map(|i| {
                let oc = omero.and_then(|c| c.get(i));
                let label = oc
                    .and_then(|c| c.get("label"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("Channel {}", i + 1));
                let color = oc
                    .and_then(|c| c.get("color"))
                    .and_then(|v| v.as_str())
                    .and_then(parse_hex_color);
                let window = oc
                    .and_then(|c| c.get("window"))
                    .and_then(|w| Some((w.get("start")?.as_f64()?, w.get("end")?.as_f64()?)));
                let range = oc
                    .and_then(|c| c.get("window"))
                    .and_then(|w| Some((w.get("min")?.as_f64()?, w.get("max")?.as_f64()?)))
                    .filter(|(a, b)| b > a);
                let active = oc.and_then(|c| c.get("active")).and_then(|v| v.as_bool());
                ChannelInfo {
                    name: label,
                    color,
                    window,
                    range,
                    active,
                }
            })
            .collect();

        let dtype = arrays[0].dtype;
        let name = ms
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty() && *s != "/")
            .map(str::to_string)
            .unwrap_or_else(|| dataset_display_name(dir));
        let info = vec![
            ("Layout".into(), format!("OME-Zarr (NGFF {version})")),
            (
                "Axes".into(),
                axes.iter()
                    .map(|a| a.name.clone())
                    .collect::<Vec<_>>()
                    .join(", "),
            ),
            ("Chunks (level 0)".into(), format!("{:?}", arrays[0].chunks)),
        ];
        Ok(OmeSource {
            name,
            version,
            cache,
            channels,
            levels,
            arrays,
            dims,
            dtype,
            info,
        })
    }
}

impl VolumeSource for OmeSource {
    fn name(&self) -> &str {
        &self.name
    }
    fn kind(&self) -> SourceKind {
        SourceKind::OmeZarr {
            version: self.version.clone(),
        }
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
        let c = &self.arrays.get(level)?.read_chunks;
        Some([
            c[self.dims.x],
            c[self.dims.y],
            self.dims.z.map(|z| c[z]).unwrap_or(1),
        ])
    }

    fn read_box(&self, channel: usize, level: usize, bx: VoxelBox) -> Result<Vec<f32>> {
        let lv = self
            .levels
            .get(level)
            .ok_or_else(|| anyhow!("level {level} out of range"))?;
        if channel >= self.channels.len() {
            bail!("channel {channel} out of range");
        }
        let arr = &self.arrays[level];
        let (o, s) = clamp_box(bx, lv.shape);
        let mut sel = vec![Sel::Fixed(0); self.dims.ndim];
        if let Some(c) = self.dims.c {
            sel[c] = Sel::Fixed(channel as u64);
        }
        if let Some(t) = self.dims.t {
            sel[t] = Sel::Fixed(0);
        }
        if let Some(z) = self.dims.z {
            sel[z] = Sel::Axis {
                out_axis: 2,
                start: o[2],
                len: s[2],
            };
        }
        sel[self.dims.y] = Sel::Axis {
            out_axis: 1,
            start: o[1],
            len: s[1],
        };
        sel[self.dims.x] = Sel::Axis {
            out_axis: 0,
            start: o[0],
            len: s[0],
        };
        let mut buf = vec![0f32; s[0] * s[1] * s[2]];
        arr.read_region(&self.cache, &sel, &mut buf, [1, s[0], s[0] * s[1]])?;
        Ok(expand_clamped(&buf, o, s, bx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hex_colors() {
        assert_eq!(parse_hex_color("FF0000"), Some([1.0, 0.0, 0.0]));
        assert_eq!(parse_hex_color("#00ff00"), Some([0.0, 1.0, 0.0]));
        assert_eq!(parse_hex_color("zz"), None);
    }

    #[test]
    fn axes_v04_and_legacy() {
        let ms = json!({"axes": [
            {"name": "c", "type": "channel"},
            {"name": "z", "type": "space", "unit": "micrometer"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"}
        ]});
        let a = parse_axes(&ms, 4);
        assert_eq!(a[0].kind, "channel");
        assert_eq!(a[1].unit.as_deref(), Some("micrometer"));
        let legacy = parse_axes(&json!({}), 3);
        assert_eq!(
            legacy.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(),
            vec!["z", "y", "x"]
        );
        let v03 = parse_axes(&json!({"axes": ["c", "y", "x"]}), 3);
        assert_eq!(v03[0].kind, "channel");
    }

    #[test]
    fn scale_product() {
        let t = json!([{"type": "scale", "scale": [1.0, 2.0, 0.5, 0.5]}, {"type": "translation", "translation": [0, 0, 0, 0]}]);
        assert_eq!(scale_of(Some(&t), 4), Some(vec![1.0, 2.0, 0.5, 0.5]));
        assert_eq!(scale_of(None, 4), None);
    }

    #[test]
    fn units() {
        assert_eq!(unit_to_um(Some("nanometer")), 1e-3);
        assert_eq!(unit_to_um(Some("millimeter")), 1e3);
        assert_eq!(unit_to_um(None), 1.0);
    }
}
