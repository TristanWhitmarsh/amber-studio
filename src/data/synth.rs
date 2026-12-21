//! Synthetic multi-channel, multi-level test stores (OME-Zarr v0.4 and v0.5, and
//! the STPT mosaic layout), for testing without real data.
//!
//! Every voxel value is given by [`value`], evaluated at the voxel centre in µm,
//! so tests can check what a reader returns.

use std::path::Path;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use zarrs::array::Array;

use super::zarr_array::open_store;

/// Description of a synthetic volume.
#[derive(Clone, Debug)]
pub struct SynthSpec {
    /// Level-0 shape, x/y/z.
    pub shape: [u64; 3],
    /// Level-0 voxel size in µm, x/y/z.
    pub voxel: [f64; 3],
    pub channels: usize,
    /// Number of levels (each halves x and y; z is kept, as in serial-section data).
    pub levels: usize,
    /// Chunk shape x/y/z.
    pub chunk: [u64; 3],
}

impl Default for SynthSpec {
    fn default() -> Self {
        Self {
            shape: [128, 96, 24],
            voxel: [1.0, 1.0, 4.0],
            channels: 3,
            levels: 3,
            chunk: [32, 32, 8],
        }
    }
}

impl SynthSpec {
    pub fn level_shape(&self, l: usize) -> [u64; 3] {
        let f = 1u64 << l;
        [
            self.shape[0].div_ceil(f),
            self.shape[1].div_ceil(f),
            self.shape[2],
        ]
    }

    pub fn level_voxel(&self, l: usize) -> [f64; 3] {
        let f = (1u64 << l) as f64;
        [self.voxel[0] * f, self.voxel[1] * f, self.voxel[2]]
    }

    pub fn extent(&self) -> [f64; 3] {
        [
            self.shape[0] as f64 * self.voxel[0],
            self.shape[1] as f64 * self.voxel[1],
            self.shape[2] as f64 * self.voxel[2],
        ]
    }

    /// Value of channel `c` at voxel (x, y, z) of level `l`.
    pub fn voxel_value(&self, c: usize, l: usize, x: u64, y: u64, z: u64) -> u16 {
        let v = self.level_voxel(l);
        let p = [
            (x as f64 + 0.5) * v[0],
            (y as f64 + 0.5) * v[1],
            (z as f64 + 0.5) * v[2],
        ];
        value(c, p, self.extent())
    }
}

/// Synthetic intensity of channel `c` at physical point `p` (µm) in a volume of
/// size `ext` (µm): a sphere, an x gradient, a shell, then offset spheres.
pub fn value(c: usize, p: [f64; 3], ext: [f64; 3]) -> u16 {
    let cx = ext[0] / 2.0;
    let cy = ext[1] / 2.0;
    let cz = ext[2] / 2.0;
    let r = ext[0].min(ext[1]).min(ext[2]) / 2.0;
    let d = ((p[0] - cx).powi(2) + (p[1] - cy).powi(2) + (p[2] - cz).powi(2)).sqrt();
    let v = match c {
        0 => {
            if d < r * 0.8 {
                40000.0
            } else {
                100.0
            }
        }
        1 => 60000.0 * p[0] / ext[0],
        2 => {
            if (d - r * 0.6).abs() < r * 0.15 {
                50000.0
            } else {
                0.0
            }
        }
        _ => {
            let k = c as f64;
            let ox = cx + (k * 1.7).cos() * r * 0.5;
            let oy = cy + (k * 1.7).sin() * r * 0.5;
            let dd = ((p[0] - ox).powi(2) + (p[1] - oy).powi(2) + (p[2] - cz).powi(2)).sqrt();
            if dd < r * 0.3 {
                30000.0
            } else {
                0.0
            }
        }
    };
    v.clamp(0.0, 65535.0) as u16
}

fn write_json(path: &Path, v: &Value) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(v)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// Write one u16 array. `shape`/`chunks` in array dimension order; `f` gives the
/// value at an array index.
fn write_array(
    root: &Path,
    rel: &str,
    v3: bool,
    shape: &[u64],
    chunks: &[u64],
    dims: &[&str],
    f: &dyn Fn(&[u64]) -> u16,
) -> Result<Value> {
    let meta = if v3 {
        json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunks}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": 0,
            "codecs": [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "zstd", "configuration": {"level": 3, "checksum": false}}
            ],
            "dimension_names": dims,
            "attributes": {}
        })
    } else {
        json!({
            "zarr_format": 2,
            "shape": shape,
            "chunks": chunks,
            "dtype": "<u2",
            "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0},
            "fill_value": 0,
            "filters": null,
            "order": "C"
        })
    };
    let dir = root.join(rel);
    if v3 {
        write_json(&dir.join("zarr.json"), &meta)?;
    } else {
        write_json(&dir.join(".zarray"), &meta)?;
        write_json(&dir.join(".zattrs"), &json!({"_ARRAY_DIMENSIONS": dims}))?;
    }
    let store = open_store(root)?;
    let array = Array::open(store, &format!("/{rel}"))
        .map_err(|e| anyhow::anyhow!("open {rel} for writing: {e}"))?;

    let nd = shape.len();
    let grid: Vec<u64> = (0..nd).map(|d| shape[d].div_ceil(chunks[d])).collect();
    let n_in_chunk: usize = chunks.iter().product::<u64>() as usize;
    let mut cidx = vec![0u64; nd];
    loop {
        let mut data = vec![0u16; n_in_chunk];
        let mut idx = vec![0u64; nd];
        for (lin, slot) in data.iter_mut().enumerate() {
            let mut rem = lin as u64;
            let mut inside = true;
            for d in (0..nd).rev() {
                let local = rem % chunks[d];
                rem /= chunks[d];
                idx[d] = cidx[d] * chunks[d] + local;
                if idx[d] >= shape[d] {
                    inside = false;
                }
            }
            if inside {
                *slot = f(&idx);
            }
        }
        array
            .store_chunk(&cidx, data)
            .map_err(|e| anyhow::anyhow!("store chunk {cidx:?} of {rel}: {e}"))?;
        let mut d = nd;
        let mut done = true;
        while d > 0 {
            d -= 1;
            cidx[d] += 1;
            if cidx[d] < grid[d] {
                done = false;
                break;
            }
            cidx[d] = 0;
        }
        if done {
            break;
        }
    }
    Ok(meta)
}

const COLORS: [&str; 4] = ["0000FF", "00FF00", "FF0000", "FF00FF"];

fn omero(spec: &SynthSpec) -> Value {
    json!({
        "channels": (0..spec.channels).map(|c| json!({
            "label": format!("Synthetic {c}"),
            "color": COLORS[c % COLORS.len()],
            "window": {"start": 0, "end": 50000, "min": 0, "max": 65535},
            "active": true
        })).collect::<Vec<_>>()
    })
}

fn multiscales(spec: &SynthSpec, version: &str) -> Value {
    json!([{
        "version": version,
        "name": "synthetic",
        "axes": [
            {"name": "c", "type": "channel"},
            {"name": "z", "type": "space", "unit": "micrometer"},
            {"name": "y", "type": "space", "unit": "micrometer"},
            {"name": "x", "type": "space", "unit": "micrometer"}
        ],
        "datasets": (0..spec.levels).map(|l| {
            let v = spec.level_voxel(l);
            json!({"path": l.to_string(), "coordinateTransformations": [
                {"type": "scale", "scale": [1.0, v[2], v[1], v[0]]}
            ]})
        }).collect::<Vec<_>>()
    }])
}

/// Write an OME-Zarr store (`version` "0.4" → Zarr v2, "0.5" → Zarr v3).
pub fn write_ome(root: &Path, spec: &SynthSpec, version: &str) -> Result<()> {
    std::fs::create_dir_all(root)?;
    let v3 = version == "0.5";
    if v3 {
        write_json(
            &root.join("zarr.json"),
            &json!({
                "zarr_format": 3,
                "node_type": "group",
                "attributes": {"ome": {
                    "version": "0.5",
                    "multiscales": multiscales(spec, "0.5"),
                    "omero": omero(spec)
                }}
            }),
        )?;
    } else {
        write_json(&root.join(".zgroup"), &json!({"zarr_format": 2}))?;
        write_json(
            &root.join(".zattrs"),
            &json!({"multiscales": multiscales(spec, "0.4"), "omero": omero(spec)}),
        )?;
    }
    for l in 0..spec.levels {
        let s = spec.level_shape(l);
        let shape = [spec.channels as u64, s[2], s[1], s[0]];
        let chunks = [1, spec.chunk[2], spec.chunk[1], spec.chunk[0]];
        let sp = spec.clone();
        write_array(
            root,
            &l.to_string(),
            v3,
            &shape,
            &chunks,
            &["c", "z", "y", "x"],
            &move |i: &[u64]| sp.voxel_value(i[0] as usize, l, i[3], i[2], i[1]),
        )?;
    }
    Ok(())
}

/// Write an STPT mosaic store: `<root>/mos/S001…`, with consolidated metadata
/// when `consolidate` is true. One optical slice per section; `spec.voxel[2]` is
/// the section thickness.
pub fn write_stpt(root: &Path, spec: &SynthSpec, consolidate: bool) -> Result<()> {
    let mos = root.join("mos");
    std::fs::create_dir_all(&mos)?;
    let factors: Vec<u64> = (0..spec.levels).map(|l| 1u64 << l).collect();
    let ms = json!({
        "datasets": factors.iter().map(|f| json!({
            "path": if *f == 1 { String::new() } else { format!("l.{f}") },
            "level": f
        })).collect::<Vec<_>>(),
        "metadata": {"method": "synthetic"}
    });
    let root_attrs = json!({"multiscale": ms.to_string(), "version": "1.0"});
    write_json(&mos.join(".zgroup"), &json!({"zarr_format": 2}))?;
    write_json(&mos.join(".zattrs"), &root_attrs)?;

    let raw_meta = json!({
        "channels": spec.channels,
        "channel_1_name": "Autofluorescence",
        "layers": 1,
        "sections": spec.shape[2],
        "sectionres": spec.voxel[2],
        "xres": 1.4423,
        "yres": 0.9615,
    });
    let sattrs = json!({
        "_ARRAY_DIMENSIONS": ["channel", "z", "y", "x"],
        "bscale": 1, "bzero": 0,
        "raw_meta": raw_meta.to_string(),
        "scale": json!({"x": spec.voxel[0], "y": spec.voxel[1], "z": 0.5}).to_string(),
        "thickness": spec.voxel[2],
    });

    let mut consolidated = serde_json::Map::new();
    consolidated.insert(".zgroup".into(), json!({"zarr_format": 2}));
    consolidated.insert(".zattrs".into(), root_attrs.clone());

    for (l, f) in factors.iter().enumerate() {
        let s = spec.level_shape(l);
        let prefix = if *f == 1 {
            String::new()
        } else {
            let p = format!("l.{f}");
            write_json(&mos.join(&p).join(".zgroup"), &json!({"zarr_format": 2}))?;
            write_json(&mos.join(&p).join(".zattrs"), &json!({}))?;
            consolidated.insert(format!("{p}/.zgroup"), json!({"zarr_format": 2}));
            consolidated.insert(format!("{p}/.zattrs"), json!({}));
            format!("{p}/")
        };
        for z in 0..spec.shape[2] {
            let rel = format!("{prefix}S{:03}", z + 1);
            let shape = [spec.channels as u64, 1, s[1], s[0]];
            let chunks = [spec.channels as u64, 1, spec.chunk[1], spec.chunk[0]];
            let sp = spec.clone();
            let meta = write_array(
                &mos,
                &rel,
                false,
                &shape,
                &chunks,
                &["channel", "z", "y", "x"],
                &move |i: &[u64]| sp.voxel_value(i[0] as usize, l, i[3], i[2], z),
            )?;
            write_json(&mos.join(&rel).join(".zattrs"), &sattrs)?;
            consolidated.insert(format!("{rel}/.zarray"), meta);
            consolidated.insert(format!("{rel}/.zattrs"), sattrs.clone());
        }
    }
    // channel coordinate array (values 1..=n), i8 like the real data
    let cmeta = json!({
        "zarr_format": 2, "shape": [spec.channels], "chunks": [spec.channels], "dtype": "<i8",
        "compressor": null, "fill_value": null, "filters": null, "order": "C"
    });
    write_json(&mos.join("channel/.zarray"), &cmeta)?;
    write_json(
        &mos.join("channel/.zattrs"),
        &json!({"_ARRAY_DIMENSIONS": ["channel"]}),
    )?;
    let bytes: Vec<u8> = (1..=spec.channels as i64)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(mos.join("channel/0"), bytes)?;
    consolidated.insert("channel/.zarray".into(), cmeta);
    consolidated.insert(
        "channel/.zattrs".into(),
        json!({"_ARRAY_DIMENSIONS": ["channel"]}),
    );

    if consolidate {
        write_json(
            &mos.join(".zmetadata"),
            &json!({"metadata": consolidated, "zarr_consolidated_format": 1}),
        )?;
    }
    Ok(())
}
