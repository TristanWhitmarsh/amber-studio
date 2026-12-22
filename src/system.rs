//! Automatic resource settings: GPU memory budget, chunk cache size and loader
//! threads, from what the GPU and the operating system report.
//!
//! GPU memory is not exposed by wgpu, so it is read from Vulkan (a separate,
//! short-lived instance, whatever backend wgpu uses). When that fails (no
//! Vulkan driver, macOS), the budget falls back to a share of system RAM or a
//! fixed default. `AMBER_GPU_MB` and `AMBER_CACHE_MB` override the budgets.

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
/// Largest automatic GPU budget. A bigger brick atlas (one very large 3D
/// texture) makes every frame slower: measured on an A100, 24 FPS at 1 GiB,
/// 19 at 4 GiB and 16 at 16 GiB, with 2 GiB as fast as 1 GiB.
const MAX_AUTO_GPU: u64 = 2 * GIB;

/// Where the GPU memory figure came from.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuMemSource {
    /// Largest device-local heap reported by Vulkan.
    Vulkan,
    /// Integrated GPU or unified memory: a share of system RAM.
    SharedRam,
    /// `AMBER_GPU_MB`.
    Env,
    /// Nothing reported: fixed default.
    Default,
}

/// The resource settings chosen at startup.
#[derive(Clone, Debug)]
pub struct Resources {
    /// GPU memory reported for the adapter, if known.
    pub gpu_total: Option<u64>,
    pub gpu_source: GpuMemSource,
    /// GPU brick cache budget (bytes).
    pub gpu_budget: u64,
    /// Total system RAM, if known.
    pub ram_total: Option<u64>,
    /// Decoded chunk cache budget (bytes).
    pub chunk_cache: u64,
    pub chunk_cache_from_env: bool,
    /// Loader threads.
    pub threads: usize,
}

impl Resources {
    pub fn detect(adapter: Option<&wgpu_info::AdapterInfo>) -> Resources {
        let ram_total = total_ram();
        let integrated = adapter.is_some_and(|a| {
            matches!(
                a.device_type,
                wgpu_info::DeviceType::IntegratedGpu | wgpu_info::DeviceType::Cpu
            )
        }) || cfg!(target_os = "macos");

        let vk = if integrated {
            None
        } else {
            adapter.and_then(vulkan_device_memory)
        };
        let (gpu_total, gpu_source, mut gpu_budget) = match (vk, ram_total) {
            // Half the GPU memory: the rest is for the window system, other
            // programs and the renderer's own buffers.
            (Some(v), _) => (Some(v), GpuMemSource::Vulkan, v / 2),
            (None, Some(r)) if integrated => (None, GpuMemSource::SharedRam, r / 4),
            _ => (None, GpuMemSource::Default, GIB),
        };
        let mut gpu_source = gpu_source;
        if let Some(mb) = env_mb("AMBER_GPU_MB") {
            gpu_budget = mb * MIB;
            gpu_source = GpuMemSource::Env;
        } else {
            gpu_budget = gpu_budget.clamp(256 * MIB, MAX_AUTO_GPU);
        }

        let (chunk_cache, chunk_cache_from_env) = match env_mb("AMBER_CACHE_MB") {
            Some(mb) => (mb * MIB, true),
            None => (
                ram_total
                    .map(|r| r / 4)
                    .unwrap_or(2 * GIB)
                    .clamp(512 * MIB, 16 * GIB),
                false,
            ),
        };

        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 16);

        let r = Resources {
            gpu_total,
            gpu_source,
            gpu_budget,
            ram_total,
            chunk_cache,
            chunk_cache_from_env,
            threads,
        };
        tracing::info!(
            "resources: GPU memory {:?} ({:?}) -> budget {} MiB; RAM {:?} -> chunk cache {} MiB; {} loader threads",
            r.gpu_total.map(|b| b / MIB),
            r.gpu_source,
            r.gpu_budget / MIB,
            r.ram_total.map(|b| b / MIB),
            r.chunk_cache / MIB,
            r.threads
        );
        r
    }

    /// One line for the statistics overlay.
    pub fn gpu_line(&self) -> String {
        let budget = fmt_bytes(self.gpu_budget);
        match (&self.gpu_source, self.gpu_total) {
            (GpuMemSource::Vulkan, Some(t)) => format!("{budget} of {} GPU", fmt_bytes(t)),
            (GpuMemSource::SharedRam, _) => format!("{budget} (shared RAM)"),
            (GpuMemSource::Env, _) => format!("{budget} (AMBER_GPU_MB)"),
            _ => format!("{budget} (GPU memory unknown)"),
        }
    }

    /// One line for the statistics overlay.
    pub fn cache_line(&self) -> String {
        let cache = fmt_bytes(self.chunk_cache);
        if self.chunk_cache_from_env {
            format!("{cache} (AMBER_CACHE_MB)")
        } else if let Some(r) = self.ram_total {
            format!("{cache} of {} RAM", fmt_bytes(r))
        } else {
            format!("{cache} (RAM unknown)")
        }
    }
}

/// The wgpu types used here, re-exported so callers don't need wgpu directly.
pub mod wgpu_info {
    pub use eframe::egui_wgpu::wgpu::{AdapterInfo, DeviceType};
}

pub fn fmt_bytes(b: u64) -> String {
    if b >= GIB {
        format!("{:.1} GiB", b as f64 / GIB as f64)
    } else {
        format!("{} MiB", b / MIB)
    }
}

fn env_mb(var: &str) -> Option<u64> {
    std::env::var(var)
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .filter(|&v| v >= 64)
}

// ------------------------------------------------------------------ GPU memory

/// Size of the largest device-local memory heap of the Vulkan device that
/// matches the wgpu adapter.
#[cfg(not(target_os = "macos"))]
fn vulkan_device_memory(adapter: &wgpu_info::AdapterInfo) -> Option<u64> {
    use ash::vk;

    if std::env::var_os("AMBER_NO_VK_QUERY").is_some() {
        return None;
    }
    // SAFETY: loading the Vulkan loader library and using it through ash's
    // generated bindings; the instance is destroyed before returning.
    unsafe {
        let entry = ash::Entry::load().ok()?;
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 0, 0));
        let ci = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = entry.create_instance(&ci, None).ok()?;
        let mut devices = Vec::new();
        for pd in instance.enumerate_physical_devices().unwrap_or_default() {
            let props = instance.get_physical_device_properties(pd);
            if props.device_type == vk::PhysicalDeviceType::CPU {
                continue;
            }
            let mem = instance.get_physical_device_memory_properties(pd);
            let heap = mem.memory_heaps[..mem.memory_heap_count as usize]
                .iter()
                .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|h| h.size)
                .max()
                .unwrap_or(0);
            let name = props
                .device_name_as_c_str()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            devices.push((props.vendor_id, props.device_id, name, heap));
        }
        instance.destroy_instance(None);
        pick_device(&adapter.name, adapter.vendor, adapter.device, &devices)
    }
}

#[cfg(target_os = "macos")]
fn vulkan_device_memory(_adapter: &wgpu_info::AdapterInfo) -> Option<u64> {
    None
}

/// Match the wgpu adapter among Vulkan devices `(vendor, device, name, heap)`:
/// by PCI ids, then by name, then the only GPU there is.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn pick_device(
    name: &str,
    vendor: u32,
    device: u32,
    devices: &[(u32, u32, String, u64)],
) -> Option<u64> {
    let heap = |d: &(u32, u32, String, u64)| (d.3 > 0).then_some(d.3);
    if device != 0 {
        if let Some(d) = devices.iter().find(|d| d.0 == vendor && d.1 == device) {
            return heap(d);
        }
    }
    // OpenGL names look like "NVIDIA RTX A4000/PCIe/SSE2".
    let want = name.to_lowercase();
    if let Some(d) = devices.iter().find(|d| {
        let n = d.2.to_lowercase();
        !n.is_empty() && (want.contains(&n) || n.contains(&want))
    }) {
        return heap(d);
    }
    match devices {
        [d] => heap(d),
        _ => None,
    }
}

// ------------------------------------------------------------------ RAM

#[cfg(target_os = "linux")]
fn total_ram() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

#[cfg(target_os = "macos")]
fn total_ram() -> Option<u64> {
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a 64-bit integer; `v` and `len` describe a
    // buffer of exactly that size.
    let r = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut v as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (r == 0 && v > 0).then_some(v)
}

#[cfg(windows)]
fn total_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: MEMORYSTATUSEX is plain data; dwLength is set as the API requires.
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        (GlobalMemoryStatusEx(&mut m) != 0).then_some(m.ullTotalPhys)
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn total_ram() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_by_ids_then_name_then_single() {
        let devs = vec![
            (0x10de, 0x24b0, "NVIDIA RTX A4000".to_string(), 16 * GIB),
            (
                0x8086,
                0x4680,
                "Intel(R) UHD Graphics 770".to_string(),
                2 * GIB,
            ),
        ];
        assert_eq!(pick_device("x", 0x8086, 0x4680, &devs), Some(2 * GIB));
        assert_eq!(
            pick_device("NVIDIA RTX A4000/PCIe/SSE2", 0, 0, &devs),
            Some(16 * GIB)
        );
        assert_eq!(pick_device("llvmpipe", 0, 0, &devs), None);
        assert_eq!(pick_device("llvmpipe", 0, 0, &devs[..1]), Some(16 * GIB));
    }

    #[test]
    fn detects_something_sane() {
        let r = Resources::detect(None);
        assert!(r.gpu_budget >= 256 * MIB);
        assert!(r.chunk_cache >= 512 * MIB || r.chunk_cache_from_env);
        assert!((2..=16).contains(&r.threads));
    }
}
