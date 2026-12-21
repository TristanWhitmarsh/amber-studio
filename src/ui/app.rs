//! The eframe application: menu bar, channel panel, viewport, status bar.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use eframe::egui::{self, Color32, Key, KeyboardShortcut, Modifiers, RichText, Stroke, Vec2};
use eframe::egui_wgpu;
use glam::Vec2 as GVec2;

use crate::config::{AppConfig, RenderMode};
use crate::data::chunk_cache::ChunkCache;
use crate::data::{open_volume, VolumeSource};
use crate::logging::LogHandle;
use crate::render::VolumeRenderer;
use crate::viewer::{project, Viewer};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const CYTO_URL: &str = "https://github.com/TristanWhitmarsh/cyto-studio";
const OPAL_URL: &str = "https://github.com/TristanWhitmarsh/opal-studio";
pub const ICON_PNG: &[u8] = include_bytes!("../../assets/icon-256.png");

/// Command-line options.
#[derive(Clone, Debug, Default)]
pub struct StartupOptions {
    pub open: Option<PathBuf>,
    /// Save a screenshot of the window here once loading has settled, then quit.
    pub screenshot: Option<PathBuf>,
    /// Give up waiting for loading after this long (screenshot mode).
    pub screenshot_timeout: Option<Duration>,
    /// Camera zoom factor applied after opening (screenshot mode, testing).
    pub zoom: Option<f32>,
    /// Open this channel's details at start (screenshot mode, testing).
    pub expand_channel: Option<usize>,
    /// Crop box as fractions of the volume, lo xyz then hi xyz (testing).
    pub crop: Option<[f32; 6]>,
}

type OpenResult = anyhow::Result<Arc<dyn VolumeSource>>;

struct Opening {
    path: PathBuf,
    rx: Receiver<OpenResult>,
    started: Instant,
}

pub struct AmberApp {
    config: AppConfig,
    renderer: Option<VolumeRenderer>,
    gpu_error: Option<String>,
    viewer: Option<Viewer>,
    chunk_cache: Option<Arc<ChunkCache>>,
    opening: Option<Opening>,
    error: Option<String>,
    info_msg: Option<String>,
    show_about: bool,
    show_open_path: bool,
    open_path_text: String,
    log: LogHandle,
    frame_times: VecDeque<f32>,
    last_frame: Instant,
    icon: Option<egui::TextureHandle>,
    startup: StartupOptions,
    screenshot_requested: bool,
    /// Crop face being dragged: (axis, upper face).
    crop_drag: Option<(usize, bool)>,
    started: Instant,
    settled_frames: u32,
    screenshot_slot: Arc<parking_lot::Mutex<Option<Arc<egui::ColorImage>>>>,
}

impl AmberApp {
    pub fn new(cc: &eframe::CreationContext<'_>, log: LogHandle, startup: StartupOptions) -> Self {
        let config = if startup.screenshot.is_some() {
            AppConfig {
                ephemeral: true,
                ..AppConfig::default()
            }
        } else {
            AppConfig::load()
        };
        super::style::apply(&cc.egui_ctx);
        let (renderer, gpu_error) = match &cc.wgpu_render_state {
            Some(rs) => {
                let r = VolumeRenderer::new(rs);
                let i = &r.adapter_info;
                tracing::info!(
                    "GPU: {} ({:?}, backend {:?}, driver {} {}), max 3D texture {}",
                    i.name,
                    i.device_type,
                    i.backend,
                    i.driver,
                    i.driver_info,
                    r.max_texture_3d
                );
                (Some(r), None)
            }
            None => (
                None,
                Some("No wgpu render state: GPU rendering is unavailable.".to_string()),
            ),
        };
        let icon = image::load_from_memory(ICON_PNG).ok().map(|img| {
            let img = img.to_rgba8();
            let size = [img.width() as usize, img.height() as usize];
            cc.egui_ctx.load_texture(
                "amber-icon",
                egui::ColorImage::from_rgba_unmultiplied(size, img.as_raw()),
                egui::TextureOptions::LINEAR,
            )
        });
        let mut app = Self {
            config,
            renderer,
            gpu_error,
            viewer: None,
            chunk_cache: None,
            opening: None,
            error: None,
            info_msg: None,
            show_about: false,
            show_open_path: false,
            open_path_text: String::new(),
            log,
            frame_times: VecDeque::new(),
            last_frame: Instant::now(),
            icon,
            startup: startup.clone(),
            screenshot_requested: false,
            crop_drag: None,
            started: Instant::now(),
            settled_frames: 0,
            screenshot_slot: Default::default(),
        };
        if let Some(p) = startup.open {
            app.start_open(p, &cc.egui_ctx);
        }
        app
    }

    fn start_open(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.close_dataset();
        let cache = Arc::new(ChunkCache::new(
            (self.config.chunk_cache_mb.max(64) * 1024 * 1024) as usize,
        ));
        self.chunk_cache = Some(cache.clone());
        let (tx, rx) = crossbeam_channel::bounded(1);
        let p = path.clone();
        let ctx2 = ctx.clone();
        tracing::info!("opening {}", path.display());
        std::thread::spawn(move || {
            let r = open_volume(&p, cache);
            let _ = tx.send(r);
            ctx2.request_repaint();
        });
        self.opening = Some(Opening {
            path,
            rx,
            started: Instant::now(),
        });
    }

    fn poll_opening(&mut self, ctx: &egui::Context) {
        let Some(op) = &self.opening else { return };
        let r = match op.rx.try_recv() {
            Ok(r) => r,
            Err(crossbeam_channel::TryRecvError::Empty) => return,
            Err(_) => Err(anyhow::anyhow!("the opening thread stopped unexpectedly")),
        };
        let op = self.opening.take().unwrap();
        match r {
            Ok(src) => {
                tracing::info!(
                    "metadata of {} read in {:.2?}",
                    op.path.display(),
                    op.started.elapsed()
                );
                let Some(renderer) = self.renderer.as_mut() else {
                    self.error = self.gpu_error.clone();
                    return;
                };
                let key = AppConfig::dataset_key(&op.path);
                let saved = self.config.datasets.get(&key).cloned();
                let ctx2 = ctx.clone();
                let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || ctx2.request_repaint());
                match Viewer::new(
                    op.path.clone(),
                    src,
                    renderer,
                    &self.config,
                    saved.as_ref(),
                    wake,
                ) {
                    Ok(mut v) => {
                        if let Some(z) = self.startup.zoom {
                            v.camera.distance /= z.max(1e-3);
                        }
                        if let Some(c) = self.startup.crop {
                            let (_, hi) = v.volume_box();
                            let lo = glam::Vec3::new(c[0], c[1], c[2]) * hi;
                            let up = glam::Vec3::new(c[3], c[4], c[5]) * hi;
                            v.crop = (lo, up);
                        }
                        v.camera.ortho = self.config.render.ortho;
                        self.config.add_recent(&op.path);
                        self.config.save();
                        self.viewer = Some(v);
                    }
                    Err(e) => {
                        tracing::error!("cannot display {}: {e:#}", op.path.display());
                        self.error =
                            Some(format!("Cannot display {}:\n\n{e:#}", op.path.display()));
                    }
                }
            }
            Err(e) => {
                tracing::error!("cannot open {}: {e:#}", op.path.display());
                self.error = Some(format!("{e:#}"));
                self.chunk_cache = None;
            }
        }
    }

    fn close_dataset(&mut self) {
        if let Some(v) = self.viewer.take() {
            self.config
                .datasets
                .insert(AppConfig::dataset_key(&v.path), v.settings());
            self.config.save();
        }
        if let Some(r) = self.renderer.as_mut() {
            r.release();
        }
        self.chunk_cache = None;
        self.opening = None;
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        let mut dlg = rfd::FileDialog::new().set_title("Open Zarr dataset folder");
        if let Some(p) = self.config.recent.first().and_then(|p| p.parent()) {
            dlg = dlg.set_directory(p);
        }
        if let Some(p) = dlg.pick_folder() {
            self.start_open(p, ctx);
        }
    }

    fn report(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("Amber Studio {VERSION}\n"));
        s.push_str(&format!(
            "OS: {} {} ({})\n",
            std::env::consts::OS,
            std::env::consts::ARCH,
            std::env::consts::FAMILY
        ));
        if let Some(r) = &self.renderer {
            let i = &r.adapter_info;
            s.push_str(&format!(
                "GPU: {} ({:?}), backend {:?}, driver {} {}\nmax 3D texture: {}\n",
                i.name, i.device_type, i.backend, i.driver, i.driver_info, r.max_texture_3d
            ));
        }
        for var in [
            "WGPU_BACKEND",
            "WGPU_ADAPTER_NAME",
            "WAYLAND_DISPLAY",
            "DISPLAY",
            "VGL_DISPLAY",
        ] {
            if let Ok(v) = std::env::var(var) {
                s.push_str(&format!("{var}={v}\n"));
            }
        }
        s.push_str(&format!(
            "GPU budget {} MiB, chunk cache {} MiB, brick {:?}\n",
            self.config.gpu_budget_mb, self.config.chunk_cache_mb, self.config.brick
        ));
        if let Some(v) = &self.viewer {
            s.push_str(&format!("Dataset: {}\n", v.path.display()));
            for (i, l) in v.src.levels().iter().enumerate() {
                s.push_str(&format!(
                    "  level {i} {}: {:?} @ {:?} µm\n",
                    l.name, l.shape, l.voxel_size
                ));
            }
        }
        if let Some(f) = &self.log.file {
            s.push_str(&format!("\nLog: {}\n--- last log lines ---\n", f.display()));
            s.push_str(&crate::logging::tail(f, 80));
        }
        s
    }

    // ------------------------------------------------------------------ menus

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui
                    .add(
                        egui::Button::new("Open…")
                            .shortcut_text(ctx.format_shortcut(&SHORTCUT_OPEN)),
                    )
                    .clicked()
                {
                    ui.close();
                    self.open_dialog(&ctx);
                }
                if ui.button("Open path…").clicked() {
                    ui.close();
                    self.show_open_path = true;
                }
                ui.menu_button("Open Recent", |ui| {
                    if self.config.recent.is_empty() {
                        ui.label(RichText::new("No recent datasets").weak());
                    }
                    let mut chosen = None;
                    for p in &self.config.recent {
                        let exists = p.is_dir();
                        let label = p.display().to_string();
                        let r = ui.add_enabled(exists, egui::Button::new(label));
                        if !exists {
                            r.on_disabled_hover_text("Folder not found");
                        } else if r.clicked() {
                            chosen = Some(p.clone());
                        }
                    }
                    ui.separator();
                    if ui.button("Clear missing").clicked() {
                        self.config.recent.retain(|p| p.is_dir());
                        self.config.save();
                    }
                    if let Some(p) = chosen {
                        ui.close();
                        self.start_open(p, &ctx);
                    }
                });
                if ui
                    .add_enabled(self.viewer.is_some(), egui::Button::new("Close"))
                    .clicked()
                {
                    ui.close();
                    self.close_dataset();
                }
                ui.separator();
                if ui
                    .add(
                        egui::Button::new("Quit")
                            .shortcut_text(ctx.format_shortcut(&SHORTCUT_QUIT)),
                    )
                    .clicked()
                {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            ui.menu_button("View", |ui| {
                if ui.button("Reset camera").clicked() {
                    if let Some(v) = &mut self.viewer {
                        v.reset_camera();
                    }
                    ui.close();
                }
                ui.separator();
                let r = &mut self.config.render;
                ui.radio_value(&mut r.mode, RenderMode::Mip, "MIP (maximum intensity)");
                ui.radio_value(&mut r.mode, RenderMode::Composite, "Composite");
                ui.separator();
                ui.checkbox(&mut r.nearest_z, "Nearest in z");
                if ui.checkbox(&mut r.ortho, "Orthographic").changed() {
                    if let Some(v) = &mut self.viewer {
                        v.camera.ortho = r.ortho;
                    }
                }
                ui.checkbox(&mut r.show_box, "Show bounding box");
                ui.checkbox(&mut r.show_stats, "Show statistics overlay");
            });
            ui.menu_button("Help", |ui| {
                if ui.button("About Amber Studio").clicked() {
                    self.show_about = true;
                    ui.close();
                }
                if ui.button("Open log folder").clicked() {
                    if let Err(e) = crate::logging::open_folder(&self.log.dir) {
                        self.error = Some(format!("Cannot open {}: {e}", self.log.dir.display()));
                    }
                    ui.close();
                }
                if ui.button("Copy report").clicked() {
                    ctx.copy_text(self.report());
                    self.info_msg = Some("Report copied to the clipboard.".into());
                    ui.close();
                }
            });
        });
    }

    // ------------------------------------------------------------- side panel

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        let Some(v) = &mut self.viewer else {
            ui.add_space(8.0);
            ui.heading("Channels");
            ui.label(RichText::new("No dataset open.").weak());
            ui.add_space(6.0);
            if ui.button("Open…").clicked() {
                let ctx = ui.ctx().clone();
                self.open_dialog(&ctx);
            }
            ui.add_space(12.0);
            render_settings(ui, &mut self.config, None);
            return;
        };
        ui.add_space(4.0);
        ui.label(RichText::new(v.src.name()).strong())
            .on_hover_text(v.path.display().to_string());
        ui.horizontal(|ui| {
            ui.heading("Channels");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("None").clicked() {
                    for i in 0..v.channels.len() {
                        v.set_visible(i, false);
                    }
                }
                if ui.small_button("All").clicked() {
                    for i in 0..v.channels.len() {
                        if !v.set_visible(i, true) {
                            break;
                        }
                    }
                }
            });
        });
        ui.separator();
        let mut too_many = false;
        egui::ScrollArea::vertical()
            .id_salt("channels")
            .max_height(ui.available_height() * 0.62)
            .show(ui, |ui| {
                for i in 0..v.channels.len() {
                    // One id for the open state, made outside the row: ids made
                    // inside `horizontal` depend on that child layout.
                    let details_id = ui.make_persistent_id(("ch-details", i));
                    if self.startup.expand_channel == Some(i) {
                        self.startup.expand_channel = None;
                        ui.data_mut(|d| d.insert_temp(details_id, true));
                    }
                    ui.horizontal(|ui| {
                        let mut on = v.channels[i].visible;
                        if ui.checkbox(&mut on, "").changed() && !v.set_visible(i, on) {
                            too_many = true;
                        }
                        egui::color_picker::color_edit_button_rgb(ui, &mut v.channels[i].color);
                        let name = v.channels[i].name.clone();
                        let mut open = ui.data(|d| d.get_temp::<bool>(details_id).unwrap_or(false));
                        let size = egui::Vec2::splat(ui.spacing().icon_width);
                        let (_, icon) = ui.allocate_exact_size(size, egui::Sense::click());
                        egui::collapsing_header::paint_default_icon(
                            ui,
                            if open { 1.0 } else { 0.0 },
                            &icon,
                        );
                        let label = ui
                            .add(egui::Button::new(name).frame(false))
                            .on_hover_text("Show display window, gain and histogram");
                        if icon.clicked() || label.clicked() {
                            open = !open;
                            ui.data_mut(|d| d.insert_temp(details_id, open));
                        }
                    });
                    if ui.data(|d| d.get_temp::<bool>(details_id).unwrap_or(false)) {
                        ui.indent(("ch-indent", i), |ui| channel_details(ui, v, i));
                    }
                }
            });
        if too_many {
            self.info_msg = Some("At most 16 channels can be shown at the same time.".into());
        }
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt("settings")
            .show(ui, |ui| render_settings(ui, &mut self.config, Some(v)));
    }

    // -------------------------------------------------------------- viewport

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let fps = self.fps();
        let painter = ui.painter_at(rect);
        let bg = self.config.render.background;
        let bgc = Color32::from_rgb(
            (bg[0] * 255.0) as u8,
            (bg[1] * 255.0) as u8,
            (bg[2] * 255.0) as u8,
        );

        let Some(v) = &mut self.viewer else {
            painter.rect_filled(rect, 0.0, bgc);
            let msg = if let Some(op) = &self.opening {
                format!(
                    "Opening {} …  {:.0} s",
                    op.path.display(),
                    op.started.elapsed().as_secs_f32()
                )
            } else if let Some(e) = &self.gpu_error {
                e.clone()
            } else {
                "File → Open… (Ctrl+O) to open an OME-Zarr or STPT Zarr folder".into()
            };
            if let Some(icon) = &self.icon {
                if self.opening.is_none() {
                    let s = 96.0;
                    let r = egui::Rect::from_center_size(
                        rect.center() - Vec2::new(0.0, 70.0),
                        Vec2::splat(s),
                    );
                    painter.image(
                        icon.id(),
                        r,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        Color32::from_white_alpha(200),
                    );
                }
            }
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                msg,
                egui::FontId::proportional(16.0),
                Color32::GRAY,
            );
            return;
        };

        // Viewport toolbar.
        egui::Area::new(ui.scope_id().with("viewport-toolbar"))
            .fixed_pos(rect.left_top() + Vec2::new(8.0, 8.0))
            .order(egui::Order::Foreground)
            .show(ui.ctx(), |ui| {
                ui.horizontal(|ui| {
                    ui.toggle_value(&mut self.config.render.show_box, "Bounding box")
                        .on_hover_text(
                            "Show the bounding box. Drag the dots on its faces to crop the volume.",
                        );
                    if self.config.render.show_box
                        && ui
                            .add_enabled(v.is_cropped(), egui::Button::new("Reset crop"))
                            .clicked()
                    {
                        v.reset_crop();
                    }
                });
            });

        let aspect = rect.width() / rect.height().max(1.0);
        let r4 = [rect.left(), rect.top(), rect.width(), rect.height()];
        let show_box = self.config.render.show_box;
        if !show_box {
            self.crop_drag = None;
        }

        // Crop handles: grab one with the left button to move that face.
        let handles = if show_box {
            crop_handles(v, aspect, r4)
        } else {
            Vec::new()
        };
        let near = |pos: egui::Pos2| {
            handles
                .iter()
                .filter(|h| h.screen.distance(pos) <= HANDLE_RADIUS + 5.0)
                .min_by(|a, b| a.screen.distance(pos).total_cmp(&b.screen.distance(pos)))
                .map(|h| (h.axis, h.max_side))
        };
        let hovered_handle = resp.hover_pos().and_then(near);
        if resp.drag_started_by(egui::PointerButton::Primary) {
            self.crop_drag = ui.input(|i| i.pointer.press_origin()).and_then(near);
        }

        // Camera and crop input.
        let size = GVec2::new(rect.width(), rect.height());
        if let Some((axis, max_side)) = self.crop_drag {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            if resp.dragged() {
                drag_crop_face(v, axis, max_side, resp.drag_delta(), aspect, r4);
            }
            if resp.drag_stopped() || !resp.dragged() {
                self.crop_drag = None;
            }
        } else if resp.double_clicked() {
            v.reset_camera();
        } else if let Some(pos) = resp.interact_pointer_pos() {
            let d = resp.drag_delta();
            let cur = GVec2::new(pos.x - rect.left(), pos.y - rect.top());
            let prev = cur - GVec2::new(d.x, d.y);
            if resp.dragged_by(egui::PointerButton::Primary) {
                let shift = ui.input(|i| i.modifiers.shift);
                if shift {
                    v.camera.pan(GVec2::new(d.x, d.y), rect.height());
                } else {
                    v.camera.rotate(prev, cur, size);
                }
            } else if resp.dragged_by(egui::PointerButton::Secondary)
                || resp.dragged_by(egui::PointerButton::Middle)
            {
                v.camera.pan(GVec2::new(d.x, d.y), rect.height());
            }
        }
        if hovered_handle.is_some() && self.crop_drag.is_none() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
        }
        if resp.hovered() {
            // Zoom towards the point under the mouse (scroll wheel or pinch).
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            let pinch = ui.input(|i| i.zoom_delta());
            let f = (-scroll * 0.0015).exp() / pinch;
            if f != 1.0 {
                let anchor = resp.hover_pos().and_then(|p| {
                    let ndc = GVec2::new(
                        (p.x - rect.left()) / rect.width() * 2.0 - 1.0,
                        1.0 - (p.y - rect.top()) / rect.height() * 2.0,
                    );
                    v.camera.zoom_anchor(ndc, aspect, v.crop)
                });
                v.camera.zoom_by(f, anchor);
            }
        }

        let vp = [
            rect.left() * ppp,
            rect.top() * ppp,
            rect.width() * ppp,
            rect.height() * ppp,
        ];
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        let busy = v.update(renderer, vp, &self.config.render);
        if busy {
            ui.ctx().request_repaint();
        }
        let u = v.uniforms(vp, &self.config.render);
        if let Some(cb) = renderer.callback(u) {
            painter.add(egui_wgpu::Callback::new_paint_callback(rect, cb));
        }

        if show_box {
            let vpm = v.camera.view_proj(aspect);
            let draw_box = |bx, stroke: Stroke| {
                for (a, b) in Viewer::box_edges(bx) {
                    if let (Some(pa), Some(pb)) = (project(&vpm, a, r4), project(&vpm, b, r4)) {
                        painter.line_segment([pa.into(), pb.into()], stroke);
                    }
                }
            };
            if v.is_cropped() {
                draw_box(
                    v.volume_box(),
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 190, 90, 45)),
                );
            }
            draw_box(
                v.crop,
                Stroke::new(1.2, Color32::from_rgba_unmultiplied(255, 190, 90, 170)),
            );
            // Handles, drawn after this frame's camera and crop changes.
            for h in crop_handles(v, aspect, r4) {
                let active = self.crop_drag == Some((h.axis, h.max_side))
                    || (self.crop_drag.is_none() && hovered_handle == Some((h.axis, h.max_side)));
                let r = if active {
                    HANDLE_RADIUS + 2.0
                } else {
                    HANDLE_RADIUS
                };
                painter.circle(
                    h.screen,
                    r,
                    AXIS_COLORS[h.axis],
                    Stroke::new(1.5, Color32::WHITE),
                );
            }
        }

        // Progress indicator.
        if busy {
            let txt = if v.stats.is_none() && v.info.pinned_loaded == 0 {
                "Loading overview…".to_string()
            } else {
                format!(
                    "Loading… {} queued, {} in flight",
                    v.loader.queued(),
                    v.loader.in_flight()
                )
            };
            painter.text(
                rect.left_bottom() + Vec2::new(10.0, -10.0),
                egui::Align2::LEFT_BOTTOM,
                txt,
                egui::FontId::proportional(13.0),
                Color32::from_rgb(255, 190, 90),
            );
        }

        if self.config.render.show_stats {
            let cs = self.chunk_cache.as_ref().map(|c| c.stats());
            egui::Area::new(egui::Id::unique("stats-overlay"))
                .fixed_pos(rect.right_top() + Vec2::new(-300.0, 8.0))
                .order(egui::Order::Foreground)
                .show(ui.ctx(), |ui| {
                    egui::Frame::popup(ui.style()).show(ui, |ui| {
                        ui.set_width(280.0);
                        stats_overlay(ui, v, fps, cs);
                    });
                });
        }
    }

    fn fps(&self) -> f32 {
        if self.frame_times.is_empty() {
            return 0.0;
        }
        let avg = self.frame_times.iter().sum::<f32>() / self.frame_times.len() as f32;
        if avg > 0.0 {
            1.0 / avg
        } else {
            0.0
        }
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let fps = self.fps();
        // Right-hand figures first, so they always stay visible; the dataset
        // name on the left is shortened when the window is narrow.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(format!("{fps:.0} FPS"));
            let Some(v) = &self.viewer else {
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.label(RichText::new("No dataset").weak());
                });
                return;
            };
            ui.separator();
            let gb = v.slots.atlas.bytes() as f64 / 1073741824.0;
            ui.label(format!(
                "GPU cache {:.0}% of {:.2} GB",
                100.0 * v.slots.resident() as f64 / v.slots.capacity().max(1) as f64,
                gb
            ));
            ui.separator();
            ui.label(format!(
                "bricks {} / {} · queued {}",
                v.slots.resident(),
                v.slots.capacity(),
                v.loader.queued() + v.loader.in_flight()
            ));
            if v.is_loading() {
                ui.spinner();
            }
            if v.errors > 0 {
                ui.separator();
                let red = ui.visuals().error_fg_color;
                ui.label(RichText::new(format!("{} read errors", v.errors)).color(red))
                    .on_hover_text(v.last_error.clone().unwrap_or_default());
            }
            ui.separator();
            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                let l0 = &v.src.levels()[0];
                let e = l0.extent();
                let lv = v.src.levels();
                let dims = format!(
                    "{}×{}×{} vox  ·  {:.0}×{:.0}×{:.0} µm",
                    l0.shape[0], l0.shape[1], l0.shape[2], e[0], e[1], e[2]
                );
                let levels = format!(
                    "levels {}–{}",
                    lv[v.info.finest_level.min(lv.len() - 1)].name,
                    lv[v.info.coarsest_level.min(lv.len() - 1)].name
                );
                // Room left for the name after the dimensions and levels.
                let font = egui::TextStyle::Body.resolve(ui.style());
                let text_w = |t: &str| {
                    ui.fonts_mut(|f| f.layout_no_wrap(t.to_string(), font.clone(), Color32::WHITE))
                        .size()
                        .x
                };
                let others =
                    text_w(&dims) + text_w(&levels) + 4.0 * ui.spacing().item_spacing.x + 20.0;
                let name_w = (ui.available_width() - others).max(60.0);
                ui.scope(|ui| {
                    ui.set_max_width(name_w);
                    ui.add(egui::Label::new(crate::data::dataset_display_name(&v.path)).truncate())
                        .on_hover_text(v.path.display().to_string());
                });
                ui.separator();
                ui.label(dims);
                ui.separator();
                ui.label(levels);
            });
        });
    }

    fn dialogs(&mut self, ctx: &egui::Context) {
        if let Some(msg) = self.error.clone() {
            let mut close = false;
            egui::Modal::new(egui::Id::unique("error-modal")).show(ctx, |ui| {
                ui.set_max_width(520.0);
                ui.heading("Error");
                ui.add_space(6.0);
                ui.label(msg);
                ui.add_space(10.0);
                if ui.button("OK").clicked() {
                    close = true;
                }
            });
            if close {
                self.error = None;
            }
        }
        if let Some(msg) = self.info_msg.clone() {
            let mut close = false;
            egui::Modal::new(egui::Id::unique("info-modal")).show(ctx, |ui| {
                ui.label(msg);
                if ui.button("OK").clicked() {
                    close = true;
                }
            });
            if close {
                self.info_msg = None;
            }
        }
        if self.show_open_path {
            let mut open = None;
            let mut keep = true;
            egui::Window::new("Open path")
                .collapsible(false)
                .resizable(false)
                .open(&mut keep)
                .show(ctx, |ui| {
                    ui.label("Dataset folder:");
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut self.open_path_text).desired_width(460.0),
                    );
                    let enter = r.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                    if ui.button("Open").clicked() || enter {
                        open = Some(PathBuf::from(self.open_path_text.trim()));
                    }
                });
            if let Some(p) = open {
                self.show_open_path = false;
                self.start_open(p, ctx);
            } else if !keep {
                self.show_open_path = false;
            }
        }
        if self.show_about {
            let mut keep = true;
            egui::Window::new("About Amber Studio")
                .collapsible(false)
                .resizable(false)
                .open(&mut keep)
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        if let Some(icon) = &self.icon {
                            ui.add(egui::Image::new((icon.id(), Vec2::splat(72.0))));
                        }
                        ui.vertical(|ui| {
                            ui.heading(format!("Amber Studio {VERSION}"));
                            ui.label("Native 3D volume viewer for multiplexed serial-section (STPT) and OME-Zarr data.");
                            ui.label("Part of the Opal Studio / Cyto Studio family.");
                        });
                    });
                    ui.add_space(6.0);
                    ui.hyperlink_to("Cyto Studio (STPT viewer)", CYTO_URL);
                    ui.hyperlink_to("Opal Studio (multiplexed imaging)", OPAL_URL);
                    if let Some(r) = &self.renderer {
                        ui.add_space(6.0);
                        let i = &r.adapter_info;
                        ui.label(RichText::new(format!("GPU: {} ({:?})", i.name, i.backend)).weak());
                    }
                    ui.label(RichText::new(format!("Logs: {}", self.log.dir.display())).weak());
                });
            self.show_about = keep;
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_shortcut(&SHORTCUT_OPEN)) {
            self.open_dialog(ctx);
        }
        if ctx.input_mut(|i| i.consume_shortcut(&SHORTCUT_QUIT)) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    fn screenshot_logic(&mut self, ctx: &egui::Context) {
        let Some(path) = self.startup.screenshot.clone() else {
            return;
        };
        // Save the screenshot when it arrives.
        let shot = self.screenshot_slot.lock().take();
        if let Some(img) = shot {
            let [w, h] = img.resolution();
            let rgba: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_array()).collect();
            match image::RgbaImage::from_raw(w as u32, h as u32, rgba).map(|b| b.save(&path)) {
                Some(Ok(())) => tracing::info!("screenshot saved to {}", path.display()),
                _ => tracing::error!("could not save screenshot to {}", path.display()),
            }
            if let Some(v) = &self.viewer {
                tracing::info!(
                    "screenshot stats: resident per level {:?}, wanted {}, finest {}, fps {:.1}, pinned complete {:?}, uploaded {}, ready backlog {}, \
                     last frame uploads {}, traversal {:.1} ms, queued {}, in flight {}",
                    v.resident_per_level(),
                    v.info.wanted,
                    v.info.finest_level,
                    self.fps(),
                    v.pinned_complete_at,
                    v.info.uploaded_total,
                    v.info.ready_backlog,
                    v.info.uploads_last_frame,
                    v.info.traversal_ms,
                    v.loader.queued(),
                    v.loader.in_flight()
                );
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            return;
        }
        if self.screenshot_requested {
            ctx.request_repaint();
            return;
        }
        let timeout = self
            .startup
            .screenshot_timeout
            .unwrap_or(Duration::from_secs(60));
        let idle = self
            .viewer
            .as_ref()
            .is_some_and(|v| !v.is_loading() && v.pinned_complete_at.is_some());
        if idle {
            self.settled_frames += 1;
        }
        let failed = self.error.is_some() && self.opening.is_none();
        if self.settled_frames > 10 || self.started.elapsed() > timeout || failed {
            self.screenshot_requested = true;
            let slot = self.screenshot_slot.clone();
            let ctx2 = ctx.clone();
            ctx.request_screenshot(move |img| {
                *slot.lock() = Some(img);
                ctx2.request_repaint();
            });
        }
        ctx.request_repaint();
    }
}

const SHORTCUT_OPEN: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::O);
const SHORTCUT_QUIT: KeyboardShortcut = KeyboardShortcut::new(Modifiers::COMMAND, Key::Q);

fn channel_details(ui: &mut egui::Ui, v: &mut Viewer, i: usize) {
    let stats = v.stats.as_ref().and_then(|s| s.get(i)).cloned();
    let color = v.channels[i].color;
    let c = &mut v.channels[i];
    if let Some(s) = &stats {
        if crate::ui::widgets::histogram(ui, s, &mut c.window, color) {
            c.window_is_default = false;
        }
    }
    let max = stats
        .as_ref()
        .map(|s| s.max)
        .unwrap_or(c.window.1)
        .max(c.window.1)
        .max(1.0);
    let min = stats
        .as_ref()
        .map(|s| s.min.min(0.0))
        .unwrap_or(0.0)
        .min(c.window.0);
    let speed = ((max - min) / 500.0).max(1e-4);
    ui.horizontal(|ui| {
        ui.label("Window");
        let a = ui.add(
            egui::DragValue::new(&mut c.window.0)
                .speed(speed)
                .range(min..=max),
        );
        ui.label("–");
        let b = ui.add(
            egui::DragValue::new(&mut c.window.1)
                .speed(speed)
                .range(min..=max),
        );
        if a.changed() || b.changed() {
            c.window_is_default = false;
            if c.window.1 <= c.window.0 {
                c.window.1 = c.window.0 + speed;
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label("Gain");
        ui.add(egui::Slider::new(&mut c.opacity, 0.0..=4.0).max_decimals(2));
    });
    ui.horizontal(|ui| {
        let auto = ui
            .add_enabled(stats.is_some(), egui::Button::new("Auto"))
            .on_hover_text("Median to 99.99th percentile, measured on a coarse level");
        if auto.clicked() {
            v.auto_window(i);
        }
        if let Some(s) = &stats {
            ui.label(
                RichText::new(format!("range {:.0}–{:.0}", s.min, s.max))
                    .weak()
                    .small(),
            );
        }
    });
}

fn render_settings(ui: &mut egui::Ui, cfg: &mut AppConfig, v: Option<&mut Viewer>) {
    egui::CollapsingHeader::new("Render settings")
        .default_open(true)
        .show(ui, |ui| {
            let r = &mut cfg.render;
            ui.horizontal(|ui| {
                ui.label("Mode");
                ui.selectable_value(&mut r.mode, RenderMode::Mip, "MIP");
                ui.selectable_value(&mut r.mode, RenderMode::Composite, "Composite");
            });
            if r.mode == RenderMode::Composite {
                ui.add(egui::Slider::new(&mut r.density, 0.01..=10.0).logarithmic(true).text("Density"));
            }
            ui.add(
                egui::Slider::new(&mut r.step, 0.1..=2.0)
                    .logarithmic(true)
                    .text("Step (voxels)"),
            )
            .on_hover_text("Ray step relative to the voxel size; smaller = sharper, slower");
            ui.add(
                egui::Slider::new(&mut r.quality, 0.25..=16.0)
                    .logarithmic(true)
                    .text("LOD (px/voxel)"),
            )
            .on_hover_text(
                "Projected voxel size in pixels at which a finer level is loaded. Higher = faster and coarser.",
            );
            ui.checkbox(&mut r.nearest_z, "Nearest in z (no blending between sections)");
            ui.checkbox(&mut r.empty_skip, "Skip empty space");
            ui.horizontal(|ui| {
                ui.label("Background");
                egui::color_picker::color_edit_button_rgb(ui, &mut r.background);
            });
            if let Some(v) = v {
                if ui.checkbox(&mut r.ortho, "Orthographic").changed() {
                    v.camera.ortho = r.ortho;
                }
                if ui.button("Reset camera").clicked() {
                    v.reset_camera();
                }
            }
        });
    egui::CollapsingHeader::new("Performance")
        .default_open(false)
        .show(ui, |ui| {
            ui.add(
                egui::Slider::new(&mut cfg.gpu_budget_mb, 128..=16384)
                    .logarithmic(true)
                    .text("GPU MiB"),
            );
            ui.add(
                egui::Slider::new(&mut cfg.chunk_cache_mb, 128..=32768)
                    .logarithmic(true)
                    .text("Chunk cache MiB"),
            );
            ui.horizontal(|ui| {
                ui.label("Brick");
                for b in &mut cfg.brick {
                    ui.add(egui::DragValue::new(b).range(8..=256));
                }
            });
            ui.add(egui::Slider::new(&mut cfg.loader_threads, 0..=64).text("Threads (0 = auto)"));
            ui.label(
                RichText::new("Applied when a dataset is opened.")
                    .weak()
                    .small(),
            );
        });
}

fn stats_overlay(
    ui: &mut egui::Ui,
    v: &Viewer,
    fps: f32,
    cs: Option<crate::data::chunk_cache::ChunkCacheStats>,
) {
    ui.label(RichText::new("Statistics").strong());
    egui::Grid::new("stats-grid").num_columns(2).show(ui, |ui| {
        let row = |ui: &mut egui::Ui, k: &str, val: String| {
            ui.label(k);
            ui.label(val);
            ui.end_row();
        };
        row(ui, "FPS", format!("{fps:.1}"));
        row(
            ui,
            "Wanted bricks",
            format!(
                "{}{}",
                v.info.wanted,
                if v.info.truncated { " (capped)" } else { "" }
            ),
        );
        row(
            ui,
            "Resident",
            format!("{} / {}", v.slots.resident(), v.slots.capacity()),
        );
        row(
            ui,
            "Queued / in flight",
            format!("{} / {}", v.loader.queued(), v.loader.in_flight()),
        );
        row(ui, "Upload backlog", v.info.ready_backlog.to_string());
        row(ui, "Uploaded total", v.info.uploaded_total.to_string());
        row(ui, "Evictions", v.slots.evictions.to_string());
        row(ui, "Dropped (cache full)", v.info.dropped_full.to_string());
        row(ui, "Loader threads", v.loader.threads().to_string());
        row(
            ui,
            "Loaded",
            format!("{:.0} MiB", v.loader.bytes_produced() as f64 / 1048576.0),
        );
        row(ui, "Traversal", format!("{:.2} ms", v.info.traversal_ms));
        row(
            ui,
            "Overview",
            match v.pinned_complete_at {
                Some(t) => format!("ready in {:.1} s", t.as_secs_f32()),
                None => format!("{} / {}", v.info.pinned_loaded, v.info.pinned_total),
            },
        );
        if let Some(c) = cs {
            row(
                ui,
                "Chunk cache",
                format!(
                    "{:.0} / {:.0} MiB, {:.0}% hits",
                    c.bytes as f64 / 1048576.0,
                    c.budget as f64 / 1048576.0,
                    100.0 * c.hits as f64 / (c.hits + c.misses).max(1) as f64
                ),
            );
        }
    });
    ui.separator();
    ui.label(RichText::new("Resident bricks per level").small());
    let per = v.resident_per_level();
    for (i, n) in per.iter().enumerate() {
        let l = &v.src.levels()[i];
        let mark = if i == v.info.finest_level {
            " ◀ finest"
        } else {
            ""
        };
        ui.label(
            RichText::new(format!("{:>2} {:<10} {:>6}{mark}", i, l.name, n))
                .monospace()
                .small(),
        );
    }
}

impl eframe::App for AmberApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.frame_times.push_back(dt);
        while self.frame_times.len() > 30 {
            self.frame_times.pop_front();
        }

        self.poll_opening(&ctx);
        self.handle_shortcuts(&ctx);
        if self.opening.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }

        egui::Panel::top("menu").show(ui, |ui| self.menu_bar(ui));
        egui::Panel::bottom("status").show(ui, |ui| self.status_bar(ui));
        egui::Panel::left("channels")
            .resizable(true)
            .default_size(300.0)
            .size_range(220.0..=520.0)
            .show(ui, |ui| self.side_panel(ui));
        egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui));
        self.dialogs(&ctx);
        self.screenshot_logic(&ctx);
    }

    fn on_exit(&mut self) {
        self.close_dataset();
        self.config.save();
        tracing::info!("exit");
    }
}

/// Used by `main` for the window icon.
pub fn window_icon() -> Option<egui::IconData> {
    eframe::icon_data::from_png_bytes(ICON_PNG).ok()
}

/// Radius of the crop handles, in points.
const HANDLE_RADIUS: f32 = 6.0;
/// Handle colours per axis (x, y, z), as in 3D Slicer.
const AXIS_COLORS: [Color32; 3] = [
    Color32::from_rgb(230, 70, 70),
    Color32::from_rgb(80, 200, 90),
    Color32::from_rgb(70, 130, 240),
];

/// A crop handle: the centre of one face of the crop box.
struct CropHandle {
    axis: usize,
    max_side: bool,
    screen: egui::Pos2,
}

fn crop_face_centre(v: &Viewer, axis: usize, max_side: bool) -> glam::Vec3 {
    let (lo, hi) = v.crop;
    let mut p = (lo + hi) * 0.5;
    p[axis] = if max_side { hi[axis] } else { lo[axis] };
    p
}

fn crop_handles(v: &Viewer, aspect: f32, r4: [f32; 4]) -> Vec<CropHandle> {
    let vpm = v.camera.view_proj(aspect);
    let mut out = Vec::new();
    for axis in 0..3 {
        for max_side in [false, true] {
            let p = crop_face_centre(v, axis, max_side);
            if let Some(s) = project(&vpm, p, r4) {
                out.push(CropHandle {
                    axis,
                    max_side,
                    screen: egui::pos2(s[0], s[1]),
                });
            }
        }
    }
    out
}

/// Move a crop face by a mouse drag: the drag is projected onto the face
/// axis as it appears on screen.
fn drag_crop_face(v: &mut Viewer, axis: usize, max_side: bool, d: Vec2, aspect: f32, r4: [f32; 4]) {
    let vpm = v.camera.view_proj(aspect);
    let p = crop_face_centre(v, axis, max_side);
    let (vlo, vhi) = v.volume_box();
    let len = (vhi[axis] - vlo[axis]) * 0.1;
    let mut q = p;
    q[axis] += len;
    if let (Some(a), Some(b)) = (project(&vpm, p, r4), project(&vpm, q, r4)) {
        let ax = Vec2::new(b[0] - a[0], b[1] - a[1]);
        let l2 = ax.length_sq();
        if l2 > 1e-4 {
            let delta = d.dot(ax) / l2 * len;
            v.move_crop_face(axis, max_side, p[axis] + delta);
        }
    }
}
