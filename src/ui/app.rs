//! The eframe application: menu bar, channel panel, viewport, status bar.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use eframe::egui::{self, Color32, Key, KeyboardShortcut, Modifiers, RichText, Stroke, Vec2};
use eframe::egui_wgpu;
use glam::Vec2 as GVec2;

use crate::config::AppConfig;
use crate::data::chunk_cache::ChunkCache;
use crate::data::{open_volume, resolve_dataset, VolumeSource};
use crate::logging::LogHandle;
use crate::render::VolumeRenderer;
use crate::system::Resources;
use crate::viewer::{project, Viewer};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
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
    /// Select this channel at start (screenshot mode, testing).
    pub select_channel: Option<usize>,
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
    /// GPU budget, chunk cache and threads, chosen at startup.
    resources: Resources,
    renderer: Option<VolumeRenderer>,
    gpu_error: Option<String>,
    viewer: Option<Viewer>,
    chunk_cache: Option<Arc<ChunkCache>>,
    opening: Option<Opening>,
    error: Option<String>,
    info_msg: Option<String>,
    show_about: bool,
    /// Crop box editing: the face handles are shown and can be dragged.
    edit_box: bool,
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
        let resources = Resources::detect(renderer.as_ref().map(|r| &r.adapter_info));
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
            resources,
            renderer,
            gpu_error,
            viewer: None,
            chunk_cache: None,
            opening: None,
            error: None,
            info_msg: None,
            show_about: false,
            edit_box: false,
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
            app.start_open(resolve_dataset(&p), &cc.egui_ctx);
        }
        app
    }

    fn start_open(&mut self, path: PathBuf, ctx: &egui::Context) {
        self.close_dataset();
        let cache = Arc::new(ChunkCache::new(self.resources.chunk_cache as usize));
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
                    &self.resources,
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
            "GPU budget {}, chunk cache {}, {} loader threads\n",
            self.resources.gpu_line(),
            self.resources.cache_line(),
            self.resources.threads
        ));
        if let Some(v) = &self.viewer {
            s.push_str(&format!("Dataset: {}\n", v.path.display()));
            s.push_str(&format!(
                "Brick {:?}, chunk {:?}\n",
                v.layout.brick, v.chunk0
            ));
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

    /// Buttons at the top of the left panel: crop box editing and view reset.
    fn view_buttons(&mut self, ui: &mut egui::Ui) {
        let has_view = self.viewer.is_some();
        ui.horizontal(|ui| {
            ui.add_enabled_ui(has_view, |ui| {
                if icon_button(ui, Icon::AdjustBox, self.edit_box, true)
                    .on_hover_text(
                        "Adjust box: show the dots on the box faces; drag them to crop the volume.",
                    )
                    .clicked()
                {
                    self.edit_box = !self.edit_box;
                }
                let cropped = self.viewer.as_ref().is_some_and(|v| v.is_cropped());
                if icon_button(ui, Icon::ResetBox, false, cropped)
                    .on_hover_text("Reset box: show the whole volume again")
                    .on_disabled_hover_text("Reset box: the volume is not cropped")
                    .clicked()
                {
                    if let Some(v) = &mut self.viewer {
                        v.reset_crop();
                    }
                }
                if icon_button(ui, Icon::ResetView, false, true)
                    .on_hover_text("Reset view: reset the camera (or double click the view)")
                    .clicked()
                {
                    if let Some(v) = &mut self.viewer {
                        v.reset_camera();
                    }
                }
            });
        });
    }

    // ------------------------------------------------------------- side panel

    fn side_panel(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        self.view_buttons(ui);
        ui.add_space(2.0);
        ui.separator();
        // Pinned to the bottom of the panel.
        egui::Panel::bottom("panel-bottom")
            .resizable(false)
            .show_separator_line(true)
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                ui.add_space(4.0);
                ui.checkbox(
                    &mut self.config.render.show_stats,
                    "Show statistics overlay",
                );
                ui.add_space(4.0);
            });
        if let Some(i) = self.startup.select_channel.take() {
            if let Some(v) = &mut self.viewer {
                v.selected = i.min(v.channels.len().saturating_sub(1));
            } else {
                self.startup.select_channel = Some(i);
            }
        }
        settings_section(ui, &mut self.config, self.viewer.as_mut());
        ui.add_space(2.0);
        ui.separator();
        let Some(v) = &mut self.viewer else {
            return;
        };
        let mut too_many = false;
        // Show or hide all channels. "All" means as many as can be shown at
        // once, so with more than MAX_LANES channels the box still toggles.
        let shown = v.channels.iter().filter(|c| c.visible).count();
        let full = shown == v.channels.len().min(crate::cache::MAX_LANES);
        let mut all = full && shown > 0;
        ui.horizontal(|ui| {
            ui.add_space(ROW_PAD);
            if square_checkbox(ui, &mut all, shown > 0 && !full)
                .on_hover_text("Show or hide all channels")
                .clicked()
            {
                let show = !(full && shown > 0);
                for i in 0..v.channels.len() {
                    if !v.set_visible(i, show) {
                        break;
                    }
                }
            }
        });
        egui::ScrollArea::vertical()
            .id_salt("channels")
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for i in 0..v.channels.len() {
                    // The whole row selects the channel; the checkbox and the
                    // colour button inside it keep their own clicks.
                    let bg = ui.painter().add(egui::Shape::Noop);
                    let row = ui
                        .scope_builder(egui::UiBuilder::new().sense(egui::Sense::click()), |ui| {
                            ui.horizontal(|ui| {
                                ui.add_space(ROW_PAD);
                                let mut on = v.channels[i].visible;
                                if square_checkbox(ui, &mut on, false).changed()
                                    && !v.set_visible(i, on)
                                {
                                    too_many = true;
                                }
                                square_color_button(ui, &mut v.channels[i].color);
                                ui.add(
                                    egui::Label::new(v.channels[i].name.clone())
                                        .selectable(false)
                                        .truncate(),
                                );
                                // Fill the row so all of it is clickable.
                                ui.allocate_space(Vec2::new(ui.available_width(), 0.0));
                            });
                        })
                        .response;
                    if row.clicked() {
                        v.selected = i;
                    }
                    let fill = if v.selected == i {
                        ui.visuals().widgets.inactive.weak_bg_fill
                    } else if row.hovered() {
                        ui.visuals().faint_bg_color
                    } else {
                        Color32::TRANSPARENT
                    };
                    ui.painter().set(
                        bg,
                        egui::epaint::RectShape::filled(
                            row.rect.expand2(Vec2::new(0.0, 2.0)),
                            4.0,
                            fill,
                        ),
                    );
                }
            });
        if too_many {
            self.info_msg = Some("At most 16 channels can be shown at the same time.".into());
        }
    }

    // -------------------------------------------------------------- viewport

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let rect = ui.available_rect_before_wrap();
        let resp = ui.allocate_rect(rect, egui::Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let fps = self.fps();
        let painter = ui.painter_at(rect);

        let Some(v) = &mut self.viewer else {
            painter.rect_filled(rect, 0.0, Color32::BLACK);
            return;
        };

        let aspect = rect.width() / rect.height().max(1.0);
        let r4 = [rect.left(), rect.top(), rect.width(), rect.height()];
        let edit_box = self.edit_box;
        if !edit_box {
            self.crop_drag = None;
        }

        // Crop handles: grab one with the left button to move that face.
        let handles = if edit_box {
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

        {
            let vpm = v.camera.view_proj(aspect);
            let draw_box = |bx, stroke: Stroke| {
                for (a, b) in Viewer::box_edges(bx) {
                    if let (Some(pa), Some(pb)) = (project(&vpm, a, r4), project(&vpm, b, r4)) {
                        painter.line_segment([pa.into(), pb.into()], stroke);
                    }
                }
            };
            if edit_box && v.is_cropped() {
                draw_box(
                    v.volume_box(),
                    Stroke::new(1.0, Color32::from_white_alpha(50)),
                );
            }
            draw_box(v.crop, Stroke::new(1.2, Color32::from_white_alpha(200)));
            // Handles, drawn after this frame's camera and crop changes.
            let handles = if edit_box {
                crop_handles(v, aspect, r4)
            } else {
                Vec::new()
            };
            for h in handles {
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
            let txt = if v.info.pinned_loaded == 0 {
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
                        stats_overlay(ui, v, &self.resources, fps, cs);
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
                        ui.label(format!("Version {VERSION}"));
                    });
                });
            self.show_about = keep;
        }
    }

    /// Open a folder (or a file inside one) dropped on the window, and outline
    /// the view while something is dragged over it.
    fn handle_drops(&mut self, ctx: &egui::Context, view: egui::Rect) {
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovering {
            ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("drop-outline"),
            ))
            .rect_stroke(
                view.shrink(1.0),
                0.0,
                Stroke::new(3.0, Color32::from_rgb(255, 190, 90)),
                egui::StrokeKind::Inside,
            );
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.first().map(|f| f.path().to_path_buf()));
        if let Some(p) = dropped {
            let dir = resolve_dataset(&p);
            tracing::info!("dropped {} -> {}", p.display(), dir.display());
            self.start_open(dir, ctx);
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

/// Space before the checkbox in each channel row, inside its highlight.
const ROW_PAD: f32 = 2.0;

/// Width of the number fields in the settings section.
const FIELD_WIDTH: f32 = 64.0;

/// A number field of fixed width, for the settings grid.
fn field(ui: &mut egui::Ui, value: egui::DragValue<'_>) -> egui::Response {
    let h = ui.spacing().interact_size.y;
    ui.add_sized([FIELD_WIDTH, h], value)
}

/// The section above the channel list: window and gain of the selected
/// channel, then the render settings.
fn settings_section(ui: &mut egui::Ui, cfg: &mut AppConfig, mut v: Option<&mut Viewer>) {
    let label_w = 110.0;
    let slider_w = (ui.available_width() - label_w - 8.0).max(60.0);
    let r = &mut cfg.render;
    let before = r.ortho;
    egui::Grid::new("settings-grid")
        .num_columns(2)
        .spacing([8.0, 6.0])
        .min_col_width(label_w)
        .show(ui, |ui| {
            ui.spacing_mut().slider_width = slider_w;
            // Window and gain of the selected channel (disabled with no dataset).
            let enabled = v.is_some();
            let mut dummy = ((0.0f32, 1.0f32), (0.0f32, 1.0f32), 1.0f32);
            let (integer, window, range, gain) = match v.as_deref_mut() {
                Some(v) => {
                    let integer = !v.src.dtype().is_float();
                    let i = v.selected.min(v.channels.len() - 1);
                    let c = &mut v.channels[i];
                    (integer, &mut c.window, c.range, &mut c.opacity)
                }
                None => (false, &mut dummy.0, dummy.1, &mut dummy.2),
            };
            let fmt = |x: f32| {
                if integer {
                    format!("{x:.0}")
                } else {
                    format!("{x:.4}")
                }
            };
            let tip = format!("{} – {}", fmt(window.0), fmt(window.1));
            ui.add_enabled(enabled, egui::Label::new("Window:"));
            let mut w = egui::RangeSlider::new(&mut window.0, &mut window.1, range.0..=range.1)
                .show_value(false);
            if integer {
                w = w.integer();
            }
            ui.add_enabled(enabled, w).on_hover_text(tip);
            ui.end_row();

            let tip = format!("{gain:.2}");
            ui.add_enabled(enabled, egui::Label::new("Gain:"));
            ui.add_enabled(
                enabled,
                egui::Slider::new(gain, 0.0..=4.0).show_value(false),
            )
            .on_hover_text(tip);
            ui.end_row();

            let tip = "How opaque the volume is";
            let d = egui::DragValue::new(&mut r.density)
                .speed(0.01)
                .range(0.01..=10.0)
                .fixed_decimals(2);
            ui.label("Density:").on_hover_text(tip);
            field(ui, d).on_hover_text(tip);
            ui.end_row();

            let tip = "Ray step relative to the voxel size; smaller = sharper, slower";
            let d = egui::DragValue::new(&mut r.step)
                .speed(0.01)
                .range(0.1..=2.0)
                .fixed_decimals(2);
            ui.label("Step (voxels):").on_hover_text(tip);
            field(ui, d).on_hover_text(tip);
            ui.end_row();

            let tip = "Projected voxel size in pixels at which a finer level is loaded. \
                       Higher = faster and coarser.";
            let d = egui::DragValue::new(&mut r.quality)
                .speed(0.02)
                .range(0.25..=16.0)
                .fixed_decimals(2);
            ui.label("LOD (px/voxel):").on_hover_text(tip);
            field(ui, d).on_hover_text(tip);
            ui.end_row();
        });
    ui.horizontal(|ui| {
        ui.radio_value(&mut r.ortho, false, "Perspective");
        ui.radio_value(&mut r.ortho, true, "Orthographic");
    });
    if r.ortho != before {
        if let Some(v) = v {
            v.camera.ortho = r.ortho;
        }
    }
}

fn stats_overlay(
    ui: &mut egui::Ui,
    v: &Viewer,
    res: &Resources,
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
    ui.label(RichText::new("Automatic settings").strong());
    egui::Grid::new("auto-grid").num_columns(2).show(ui, |ui| {
        let row = |ui: &mut egui::Ui, k: &str, val: String| {
            ui.label(k);
            ui.label(val);
            ui.end_row();
        };
        let b = v.layout.brick;
        row(ui, "GPU memory", res.gpu_line());
        row(ui, "Chunk cache", res.cache_line());
        row(ui, "Loader threads", v.loader.threads().to_string());
        row(ui, "Brick", format!("{}×{}×{} voxels", b[0], b[1], b[2]));
        row(
            ui,
            "Zarr chunk",
            match v.chunk0 {
                Some(c) => format!("{}×{}×{}", c[0], c[1], c[2]),
                None => "unknown".into(),
            },
        );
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
        let view = egui::CentralPanel::no_frame().show(ui, |ui| self.viewport(ui));
        self.handle_drops(&ctx, view.response.rect);
        self.dialogs(&ctx);
        self.screenshot_logic(&ctx);
    }

    fn on_exit(&mut self) {
        self.close_dataset();
        self.config.save();
        tracing::info!("exit");
    }
}

/// A square colour swatch with rounded corners that opens a colour picker.
fn square_color_button(ui: &mut egui::Ui, rgb: &mut [f32; 3]) -> egui::Response {
    ui.scope(|ui| {
        let side = ui.spacing().interact_size.y;
        ui.spacing_mut().interact_size = Vec2::splat(side);
        let w = &mut ui.visuals_mut().widgets;
        for v in [&mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
            v.corner_radius = egui::CornerRadius::same(4);
        }
        egui::color_picker::color_edit_button_rgb(ui, rgb)
    })
    .inner
}

/// Size of the square icon buttons at the top of the left panel, in points.
const ICON_BUTTON: f32 = 30.0;

#[derive(Clone, Copy)]
enum Icon {
    AdjustBox,
    ResetBox,
    ResetView,
}

/// A square button with a drawn icon.
fn icon_button(ui: &mut egui::Ui, icon: Icon, selected: bool, enabled: bool) -> egui::Response {
    let resp = ui.add_enabled(
        enabled,
        egui::Button::new("")
            .selected(selected)
            .min_size(Vec2::splat(ICON_BUTTON)),
    );
    let enabled = enabled && ui.is_enabled();
    let color = if enabled {
        ui.style()
            .interact_selectable(&resp, selected)
            .fg_stroke
            .color
    } else {
        ui.visuals()
            .widgets
            .noninteractive
            .fg_stroke
            .color
            .gamma_multiply(0.45)
    };
    let p = ui.painter();
    let c = resp.rect.center();
    let stroke = Stroke::new(1.5, color);
    let h = 8.0; // half the icon size
    let button_fill = ui.style().interact_selectable(&resp, selected).weak_bg_fill;
    match icon {
        Icon::AdjustBox => {
            // A box with crop handles on its sides (x red, y green).
            let r = egui::Rect::from_center_size(c, Vec2::splat(2.0 * h));
            p.rect_stroke(r, 1.0, stroke, egui::StrokeKind::Middle);
            for (pos, axis) in [
                (r.left_center(), 0),
                (r.right_center(), 0),
                (r.center_top(), 1),
                (r.center_bottom(), 1),
            ] {
                let fill = if enabled { AXIS_COLORS[axis] } else { color };
                p.circle(pos, 2.2, fill, Stroke::new(1.0, button_fill));
            }
        }
        Icon::ResetBox => {
            // Four corner brackets: back to the full extent.
            let l = 4.5;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let corner = c + Vec2::new(sx * h, sy * h);
                p.line_segment([corner, corner - Vec2::new(sx * l, 0.0)], stroke);
                p.line_segment([corner, corner - Vec2::new(0.0, sy * l)], stroke);
            }
            p.rect_stroke(
                egui::Rect::from_center_size(c, Vec2::splat(5.0)),
                0.5,
                stroke,
                egui::StrokeKind::Middle,
            );
        }
        Icon::ResetView => {
            // A circular arrow.
            let rad = h - 0.5;
            let (a0, a1) = (-0.35 * std::f32::consts::PI, 1.35 * std::f32::consts::PI);
            let n = 24;
            let pts: Vec<egui::Pos2> = (0..=n)
                .map(|i| {
                    let a = a0 + (a1 - a0) * i as f32 / n as f32;
                    c + rad * Vec2::new(a.cos(), a.sin())
                })
                .collect();
            p.add(egui::Shape::line(pts, stroke));
            // Arrowhead at the start of the arc, pointing back along it.
            let tip = c + rad * Vec2::new(a0.cos(), a0.sin());
            let tangent = Vec2::new(a0.sin(), -a0.cos()); // direction of decreasing angle
            let normal = Vec2::new(-tangent.y, tangent.x);
            let back = tip - tangent * 4.0;
            p.add(egui::Shape::convex_polygon(
                vec![
                    tip + tangent * 1.5,
                    back + normal * 3.0,
                    back - normal * 3.0,
                ],
                color,
                Stroke::NONE,
            ));
        }
    }
    resp
}

/// A checkbox the size of [`square_color_button`], with the same corners.
fn square_checkbox(ui: &mut egui::Ui, checked: &mut bool, indeterminate: bool) -> egui::Response {
    ui.scope(|ui| {
        // The colour button's 1-point edge is drawn in its fill colour, so the
        // visible swatch is 2 points smaller than the button.
        let side = ui.spacing().interact_size.y - 2.0;
        ui.spacing_mut().icon_width = side;
        ui.spacing_mut().icon_width_inner = (side * 0.5).round();
        let w = &mut ui.visuals_mut().widgets;
        for v in [&mut w.inactive, &mut w.hovered, &mut w.active] {
            v.corner_radius = egui::CornerRadius::same(4);
            v.fg_stroke.width = v.fg_stroke.width.max(2.0);
        }
        ui.add(egui::Checkbox::new(checked, "").indeterminate(indeterminate))
    })
    .inner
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
