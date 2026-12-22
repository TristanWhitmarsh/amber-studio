//! Open a folder by sniffing its metadata (not its name).

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Result};

use super::chunk_cache::ChunkCache;
use super::derived::{DerivedPyramid, DEFAULT_PIN_VOXELS};
use super::{ome, stpt, VolumeSource};

/// What kind of store a folder holds, if any.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Detected {
    Stpt(std::path::PathBuf),
    Ome(std::path::PathBuf),
}

pub fn detect(path: &Path) -> Option<Detected> {
    if let Some(p) = stpt::detect(path) {
        return Some(Detected::Stpt(p));
    }
    if let Some(p) = ome::detect(path) {
        return Some(Detected::Ome(p));
    }
    None
}

/// The dataset folder for a path dropped on the window or given on the command
/// line: a file means its folder, and a folder inside a dataset (a level, a
/// section array) means the dataset around it, up to four levels up. Returns
/// the folder itself when no dataset is found, so opening reports why.
pub fn resolve_dataset(path: &Path) -> std::path::PathBuf {
    let start = if path.is_file() {
        path.parent().unwrap_or(path)
    } else {
        path
    };
    start
        .ancestors()
        .take(5)
        .find(|p| p.is_dir() && detect(p).is_some())
        .unwrap_or(start)
        .to_path_buf()
}

/// Open a dataset folder. Adds derived coarse levels if needed so the coarsest
/// level can be pinned on the GPU.
pub fn open_volume(path: &Path, cache: Arc<ChunkCache>) -> Result<Arc<dyn VolumeSource>> {
    if !path.is_dir() {
        bail!("{} is not a folder", path.display());
    }
    let inner: Arc<dyn VolumeSource> = match detect(path) {
        Some(Detected::Stpt(p)) => Arc::new(stpt::StptSource::open(&p, cache)?),
        Some(Detected::Ome(p)) => Arc::new(ome::OmeSource::open(&p, cache)?),
        None => bail!(
            "{} is not a supported Zarr store.\n\nAmber Studio opens OME-Zarr (NGFF v0.4/v0.5) images \
             and STPT mosaic stores (a `mos` group with S001, S002, … section arrays). \
             Select the folder that contains `.zattrs`/`zarr.json`, or the STPT dataset folder.",
            path.display()
        ),
    };
    if inner.channels().is_empty() || inner.levels().is_empty() {
        bail!("the dataset has no channels or no resolution levels");
    }
    for l in inner.levels() {
        if l.shape.contains(&0) || l.voxel_size.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            bail!(
                "level {} has an invalid shape or voxel size: {:?} / {:?}",
                l.name,
                l.shape,
                l.voxel_size
            );
        }
    }
    Ok(Arc::new(DerivedPyramid::new(inner, DEFAULT_PIN_VOXELS)))
}
