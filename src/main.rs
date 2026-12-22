#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Amber Studio entry point.
//!
//! Usage: `amber-studio [DATASET] [--screenshot FILE] [--timeout SECS] [--zoom F]`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use amber_studio::ui::{AmberApp, StartupOptions};
use eframe::egui_wgpu::{self, wgpu};

fn parse_args() -> StartupOptions {
    let mut o = StartupOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--screenshot" => o.screenshot = args.next().map(PathBuf::from),
            "--timeout" => {
                o.screenshot_timeout = args
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .map(Duration::from_secs_f64)
            }
            "--zoom" => o.zoom = args.next().and_then(|s| s.parse().ok()),
            "--crop" => {
                o.crop = args.next().and_then(|s| {
                    let v: Vec<f32> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    <[f32; 6]>::try_from(v).ok()
                })
            }
            "--expand-channel" => o.expand_channel = args.next().and_then(|s| s.parse().ok()),
            "--list-gpus" => {
                list_gpus();
                std::process::exit(0);
            }
            #[cfg(target_os = "linux")]
            "--create-launcher" => match amber_studio::launcher::create_launcher() {
                Ok(files) => {
                    for f in files {
                        println!("wrote {}", f.display());
                    }
                    std::process::exit(0);
                }
                Err(e) => {
                    eprintln!("could not create the launcher: {e:#}");
                    std::process::exit(1);
                }
            },
            "--version" | "-V" => {
                println!("amber-studio {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--help" | "-h" => {
                println!(
                    "Amber Studio {}\n\nUsage: amber-studio [DATASET_FOLDER] [--screenshot FILE.png] [--timeout SECS] [--zoom FACTOR]\n       amber-studio --list-gpus | --create-launcher (Linux) | --version\n\n\
                     Environment: WGPU_BACKEND=vulkan|gl|metal|dx12 selects the GPU backend, AMBER_LOG sets the log filter.",
                    env!("CARGO_PKG_VERSION")
                );
                std::process::exit(0);
            }
            _ if !a.starts_with('-') => o.open = Some(PathBuf::from(a)),
            _ => eprintln!("ignoring unknown argument {a}"),
        }
    }
    o
}

/// Print every adapter wgpu can see, per backend (diagnostics for remote desktops).
fn list_gpus() {
    let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if adapters.is_empty() {
        println!("no GPU adapters found");
    }
    for a in adapters {
        let i = a.get_info();
        let l = a.limits();
        println!(
            "{:?}\t{}\t{:?}\tdriver: {} {}\tmax 3D texture {}",
            i.backend, i.name, i.device_type, i.driver, i.driver_info, l.max_texture_dimension_3d
        );
    }
}

fn main() -> eframe::Result<()> {
    // Before any thread starts: it may set VK_ICD_FILENAMES.
    #[cfg(target_os = "linux")]
    let icd_fix = directories::ProjectDirs::from("", "", "amber-studio")
        .map(|d| amber_studio::gpu_env::fix_vulkan_icds(d.cache_dir()))
        .unwrap_or_default();
    let opts = parse_args();
    let log = amber_studio::logging::init();
    #[cfg(target_os = "linux")]
    for (manifest, lib) in &icd_fix.repaired {
        tracing::warn!(
            "Vulkan driver manifest {} names a missing library; using {} instead \
             (set AMBER_NO_ICD_FIX=1 to disable)",
            manifest.display(),
            lib.display()
        );
    }
    tracing::info!(
        "Amber Studio {} on {} {}; log {:?}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
        log.file
    );
    std::panic::set_hook(Box::new(|info| {
        tracing::error!("panic: {info}");
        eprintln!("panic: {info}");
    }));

    let mut setup = egui_wgpu::WgpuSetupCreateNew::without_display_handle();
    // Indirect-draw validation needs compute shaders, which OpenGL 3.3 (e.g. an
    // NVIDIA GPU through VirtualGL) lacks; we never draw indirectly.
    setup
        .instance_descriptor
        .flags
        .remove(wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL);
    setup.native_adapter_selector = Some(Arc::new(|adapters, surface| {
        let mut usable: Vec<&wgpu::Adapter> = adapters
            .iter()
            .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
            .collect();
        usable.sort_by_key(|a| {
            let i = a.get_info();
            amber_studio::render::adapter_rank(i.backend, i.device_type)
        });
        for a in &usable {
            let i = a.get_info();
            tracing::info!(
                "adapter candidate: {:?} {} ({:?})",
                i.backend,
                i.name,
                i.device_type
            );
        }
        let chosen = usable
            .first()
            .map(|a| (*a).clone())
            .ok_or_else(|| "no GPU adapter can present to this window".to_string())?;
        let i = chosen.get_info();
        tracing::info!(
            "using adapter: {:?} {} ({})",
            i.backend,
            i.name,
            i.driver_info
        );
        if i.backend == wgpu::Backend::Gl {
            tracing::warn!(
                "running on OpenGL: volumes may not render (wgpu GL 3.3 sampler bug); \
                 prefer Vulkan, see README 'Remote desktops'"
            );
        }
        Ok(chosen)
    }));
    setup.device_descriptor = Arc::new(|adapter: &wgpu::Adapter| {
        // Ask for everything the adapter offers: large 3D atlas textures matter.
        let mut limits = adapter.limits();
        limits.max_texture_dimension_2d = limits.max_texture_dimension_2d.max(2048);
        wgpu::DeviceDescriptor {
            label: Some("amber-studio device"),
            required_limits: limits,
            ..Default::default()
        }
    });
    let mut viewport = eframe::egui::ViewportBuilder::default()
        .with_title("Amber Studio")
        .with_app_id("amber-studio")
        .with_inner_size([1400.0, 900.0])
        .with_min_inner_size([640.0, 400.0])
        .with_drag_and_drop(true);
    if let Some(icon) = amber_studio::ui::app::window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: egui_wgpu::WgpuConfiguration {
            wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(setup),
            ..Default::default()
        },
        ..Default::default()
    };
    eframe::run_native(
        "Amber Studio",
        options,
        Box::new(move |cc| Ok(Box::new(AmberApp::new(cc, log, opts)))),
    )
}
