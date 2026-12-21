//! Persistent settings: recent datasets, render and performance settings, and
//! per-dataset channel colours/windows. Stored as JSON in the platform config
//! directory.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const MAX_RECENT: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RenderMode {
    #[default]
    Mip,
    Composite,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderSettings {
    pub mode: RenderMode,
    /// Composite opacity scale.
    pub density: f32,
    /// Ray step in voxels of the sampled level (smaller = better, slower).
    pub step: f32,
    /// LOD quality: wanted maximum projected voxel size in pixels.
    pub quality: f32,
    pub nearest_z: bool,
    pub background: [f32; 3],
    pub show_box: bool,
    pub show_stats: bool,
    pub empty_skip: bool,
    pub ortho: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            mode: RenderMode::Mip,
            density: 1.0,
            step: 0.5,
            quality: 1.0,
            nearest_z: false,
            background: [0.0, 0.0, 0.0],
            show_box: true,
            show_stats: false,
            empty_skip: true,
            ortho: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelSettings {
    pub name: String,
    pub visible: bool,
    pub color: [f32; 3],
    pub window: (f32, f32),
    pub opacity: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DatasetSettings {
    pub channels: Vec<ChannelSettings>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub recent: Vec<PathBuf>,
    /// GPU brick cache budget (MiB).
    pub gpu_budget_mb: u64,
    /// Decoded chunk cache budget (MiB).
    pub chunk_cache_mb: u64,
    /// Brick size in voxels (x, y, z).
    pub brick: [u32; 3],
    /// Loader threads (0 = automatic).
    pub loader_threads: usize,
    pub render: RenderSettings,
    pub datasets: BTreeMap<String, DatasetSettings>,
    /// Never written to disk (test / screenshot runs use defaults and leave the
    /// user's settings alone).
    #[serde(skip)]
    pub ephemeral: bool,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            recent: Vec::new(),
            gpu_budget_mb: 1024,
            chunk_cache_mb: 2048,
            brick: [64, 64, 16],
            loader_threads: 0,
            render: RenderSettings::default(),
            datasets: BTreeMap::new(),
            ephemeral: false,
        }
    }
}

pub fn project_dirs() -> Option<directories::ProjectDirs> {
    directories::ProjectDirs::from("", "", "amber-studio")
}

pub fn config_path() -> Option<PathBuf> {
    project_dirs().map(|d| d.config_dir().join("config.json"))
}

impl AppConfig {
    pub fn load() -> Self {
        let Some(p) = config_path() else {
            return Self::default();
        };
        match std::fs::read_to_string(&p) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_else(|e| {
                tracing::warn!("ignoring invalid config {}: {e}", p.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) {
        if self.ephemeral {
            return;
        }
        let Some(p) = config_path() else { return };
        if let Some(dir) = p.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        match serde_json::to_string_pretty(self) {
            Ok(s) => {
                // Write atomically so a crash can't leave a truncated file.
                let tmp = p.with_extension("json.tmp");
                if std::fs::write(&tmp, s).is_ok() {
                    let _ = std::fs::rename(&tmp, &p);
                }
            }
            Err(e) => tracing::warn!("cannot serialise config: {e}"),
        }
    }

    pub fn add_recent(&mut self, path: &Path) {
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_path_buf());
        self.recent.truncate(MAX_RECENT);
    }

    pub fn dataset_key(path: &Path) -> String {
        path.to_string_lossy().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recent_list_dedupes_and_caps() {
        let mut c = AppConfig::default();
        for i in 0..15 {
            c.add_recent(Path::new(&format!("/data/{i}")));
        }
        c.add_recent(Path::new("/data/3"));
        assert_eq!(c.recent.len(), MAX_RECENT);
        assert_eq!(c.recent[0], PathBuf::from("/data/3"));
        assert_eq!(
            c.recent
                .iter()
                .filter(|p| p.as_path() == Path::new("/data/3"))
                .count(),
            1
        );
    }

    #[test]
    fn config_roundtrip_and_defaults() {
        let mut c = AppConfig::default();
        c.datasets.insert(
            "x".into(),
            DatasetSettings {
                channels: vec![ChannelSettings {
                    name: "a".into(),
                    visible: true,
                    color: [1.0, 0.0, 0.0],
                    window: (0.0, 10.0),
                    opacity: 1.0,
                }],
            },
        );
        let s = serde_json::to_string(&c).unwrap();
        let back: AppConfig = serde_json::from_str(&s).unwrap();
        assert_eq!(back, c);
        // Missing fields take defaults.
        let partial: AppConfig = serde_json::from_str(r#"{"gpu_budget_mb": 512}"#).unwrap();
        assert_eq!(partial.gpu_budget_mb, 512);
        assert_eq!(partial.brick, [64, 64, 16]);
    }
}
