//! Repair a broken Vulkan driver setup before wgpu starts (Linux).
//!
//! Some machines ship a Vulkan ICD manifest whose `library_path` points at a
//! file that does not exist (seen: `/etc/vulkan/icd.d/nvidia_icd.x86_64.json`
//! naming `/usr/lib64/libGLX_nvidia.so.0` on a system that keeps the library in
//! `/usr/lib/x86_64-linux-gnu`). The Vulkan loader then silently skips the GPU
//! and only the software rasteriser is left. When we find such a manifest and
//! the library exists in a standard library folder, we write a corrected copy
//! to the cache folder and point `VK_ICD_FILENAMES` at the full driver list.
//!
//! Nothing is changed when the user set `VK_ICD_FILENAMES` / `VK_DRIVER_FILES`
//! themselves, or when `AMBER_NO_ICD_FIX` is set.

use std::path::{Path, PathBuf};

/// What [`fix_vulkan_icds`] did, for the log.
#[derive(Debug, Default)]
pub struct IcdFix {
    pub repaired: Vec<(PathBuf, PathBuf)>,
    pub env_value: Option<String>,
}

const MANIFEST_DIRS: &[&str] = &[
    "/etc/vulkan/icd.d",
    "/usr/local/share/vulkan/icd.d",
    "/usr/share/vulkan/icd.d",
];

const LIB_DIRS: &[&str] = &[
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/lib/x86_64-linux-gnu",
    "/lib64",
    "/usr/lib/aarch64-linux-gnu",
];

/// Check the system ICD manifests and, if one is broken but repairable, set
/// `VK_ICD_FILENAMES`. Call before any thread starts.
pub fn fix_vulkan_icds(cache_dir: &Path) -> IcdFix {
    let mut out = IcdFix::default();
    if std::env::var_os("AMBER_NO_ICD_FIX").is_some()
        || std::env::var_os("VK_ICD_FILENAMES").is_some()
        || std::env::var_os("VK_DRIVER_FILES").is_some()
    {
        return out;
    }
    let mut manifests = Vec::new();
    for dir in MANIFEST_DIRS {
        let Ok(rd) = std::fs::read_dir(dir) else {
            continue;
        };
        let mut files: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .collect();
        files.sort();
        manifests.extend(files);
    }
    let mut list = Vec::new();
    for m in manifests {
        let Ok(text) = std::fs::read_to_string(&m) else {
            continue;
        };
        match repair_manifest(&text, LIB_DIRS, |p| p.exists()) {
            Repair::Fine => list.push(m),
            Repair::Broken => {} // leave it out, as the loader would
            Repair::Fixed(new_text, lib) => {
                let name = m.file_name().map(|n| n.to_owned()).unwrap_or_default();
                let dest = cache_dir.join("vulkan-icd").join(name);
                let ok = dest
                    .parent()
                    .map(std::fs::create_dir_all)
                    .transpose()
                    .is_ok()
                    && std::fs::write(&dest, new_text).is_ok();
                if ok {
                    out.repaired.push((m.clone(), lib));
                    list.push(dest);
                } else {
                    list.push(m);
                }
            }
        }
    }
    if !out.repaired.is_empty() {
        let value = std::env::join_paths(&list)
            .ok()
            .and_then(|v| v.into_string().ok());
        if let Some(v) = &value {
            // Single-threaded at this point (called first thing in main).
            std::env::set_var("VK_ICD_FILENAMES", v);
        }
        out.env_value = value;
    }
    out
}

#[derive(Debug, PartialEq)]
enum Repair {
    Fine,
    Broken,
    Fixed(String, PathBuf),
}

/// Look at one manifest. An absolute `library_path` that does not exist is
/// replaced by the same file name in one of `lib_dirs`, when present there.
fn repair_manifest(text: &str, lib_dirs: &[&str], exists: impl Fn(&Path) -> bool) -> Repair {
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(text) else {
        return Repair::Fine;
    };
    let Some(lib) = v
        .pointer("/ICD/library_path")
        .and_then(|l| l.as_str())
        .map(PathBuf::from)
    else {
        return Repair::Fine;
    };
    // Relative names are resolved by the dynamic loader: not ours to judge.
    if !lib.is_absolute() || exists(&lib) {
        return Repair::Fine;
    }
    let Some(file) = lib.file_name() else {
        return Repair::Broken;
    };
    for dir in lib_dirs {
        let cand = Path::new(dir).join(file);
        if cand != lib && exists(&cand) {
            v["ICD"]["library_path"] = serde_json::Value::String(cand.to_string_lossy().into());
            return match serde_json::to_string_pretty(&v) {
                Ok(t) => Repair::Fixed(t, cand),
                Err(_) => Repair::Broken,
            };
        }
    }
    Repair::Broken
}

#[cfg(test)]
mod tests {
    use super::*;

    const NV: &str = r#"{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64/libGLX_nvidia.so.0","api_version":"1.4.312"}}"#;

    #[test]
    fn existing_library_is_fine() {
        assert_eq!(repair_manifest(NV, LIB_DIRS, |_| true), Repair::Fine);
    }

    #[test]
    fn relative_library_is_left_alone() {
        let t = r#"{"ICD":{"library_path":"libvulkan_lvp.so"}}"#;
        assert_eq!(repair_manifest(t, LIB_DIRS, |_| false), Repair::Fine);
    }

    #[test]
    fn missing_library_found_elsewhere_is_repaired() {
        let r = repair_manifest(NV, LIB_DIRS, |p| {
            p == Path::new("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
        });
        let Repair::Fixed(text, lib) = r else {
            panic!("{r:?}")
        };
        assert_eq!(
            lib,
            Path::new("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0")
        );
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            v["ICD"]["library_path"],
            "/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0"
        );
        assert_eq!(v["ICD"]["api_version"], "1.4.312");
    }

    #[test]
    fn missing_everywhere_is_broken() {
        assert_eq!(repair_manifest(NV, LIB_DIRS, |_| false), Repair::Broken);
    }
}
