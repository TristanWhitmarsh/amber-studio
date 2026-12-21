//! Per-dataset engine: channel state and lanes, LOD traversal, loader jobs, GPU
//! uploads and shader uniforms. UI-independent apart from the renderer handle.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use crossbeam_channel::Receiver;
use glam::{Vec3, Vec4};

use crate::bricks::{BrickId, BrickLayout, MAX_LEVELS};
use crate::cache::{plan_atlas, SlotCache, LANES_PER_GROUP, MAX_LANES};
use crate::camera::Camera;
use crate::config::{AppConfig, ChannelSettings, DatasetSettings, RenderMode, RenderSettings};
use crate::data::stats::{compute_stats, ChannelStats};
use crate::data::VolumeSource;
use crate::loader::{GroupJob, Job, JobResult, Loader, Norm};
use crate::lod::{traverse, LodView};
use crate::render::{ChannelU, Uniforms, VolumeRenderer, PAGE_WIDTH};

/// Default channel colours, chosen to read well on black.
pub const PALETTE: [[f32; 3]; 10] = [
    [0.25, 0.45, 1.0], // blue
    [0.1, 1.0, 0.2],   // green
    [1.0, 0.15, 0.1],  // red
    [1.0, 0.2, 1.0],   // magenta
    [0.0, 1.0, 1.0],   // cyan
    [1.0, 1.0, 0.0],   // yellow
    [1.0, 0.55, 0.0],  // orange
    [1.0, 1.0, 1.0],   // white
    [0.6, 0.3, 1.0],   // purple
    [0.6, 1.0, 0.4],   // lime
];

/// Default number of channels shown when a dataset has more than this many.
pub const DEFAULT_VISIBLE: usize = 4;
/// Main-thread upload budget per frame while the view is changing.
pub const UPLOAD_BUDGET: Duration = Duration::from_millis(3);
/// Upload budget once the view has been still for [`IDLE_AFTER`]: nobody is
/// interacting, so a longer frame costs nothing and loading finishes sooner.
pub const UPLOAD_BUDGET_IDLE: Duration = Duration::from_millis(12);
pub const IDLE_AFTER: Duration = Duration::from_millis(300);
pub const MAX_STEPS: u32 = 3000;
/// Statistics use the finest level with at most this many voxels.
pub const STATS_MAX_VOXELS: u64 = 32 << 20;

/// Level used for channel statistics: fine enough that bright structures are not
/// averaged away, small enough to read in about a second.
pub fn stats_level(src: &dyn VolumeSource) -> usize {
    let levels = src.levels();
    levels
        .iter()
        .position(|l| l.shape.iter().product::<u64>() <= STATS_MAX_VOXELS)
        .unwrap_or(levels.len() - 1)
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChannelState {
    pub name: String,
    pub visible: bool,
    pub color: [f32; 3],
    /// Display window in raw data units.
    pub window: (f32, f32),
    pub opacity: f32,
    /// True until the window was set by metadata, saved settings, the user or auto-contrast.
    pub window_is_default: bool,
}

/// Values for the status bar / statistics overlay.
#[derive(Clone, Debug, Default)]
pub struct FrameInfo {
    pub wanted: usize,
    pub finest_level: usize,
    pub coarsest_level: usize,
    pub truncated: bool,
    pub uploads_last_frame: usize,
    pub uploaded_total: u64,
    pub dropped_full: u64,
    pub ready_backlog: usize,
    pub pinned_loaded: usize,
    pub pinned_total: usize,
    pub traversal_ms: f32,
}

#[derive(Clone, Debug, PartialEq)]
struct ViewKey {
    cam: Vec<f32>,
    vp: [u32; 2],
    quality: u32,
    lanes: u16,
    empty_skip: bool,
    windows: Vec<u32>,
}

pub struct Viewer {
    pub path: PathBuf,
    pub src: Arc<dyn VolumeSource>,
    pub layout: BrickLayout,
    pub slots: SlotCache,
    pub loader: Loader,
    pub channels: Vec<ChannelState>,
    /// lane -> visible channel using it
    lanes: [Option<usize>; MAX_LANES],
    /// lane -> channel whose data the atlas currently holds
    lane_data: [Option<usize>; MAX_LANES],
    pub stats: Option<Vec<ChannelStats>>,
    stats_rx: Option<Receiver<Result<Vec<ChannelStats>>>>,
    norms: Option<Vec<Norm>>,
    pub camera: Camera,
    /// Crop box (µm): only this part of the volume is rendered and loaded.
    pub crop: (Vec3, Vec3),
    brick_max: HashMap<BrickId, Box<[f32]>>,
    ready: VecDeque<JobResult>,
    /// Bricks in `ready`: loaded but not uploaded yet, so not to be requested again.
    ready_ids: HashSet<BrickId>,
    last_key: Option<ViewKey>,
    last_view_change: Instant,
    results_since_traversal: bool,
    pub info: FrameInfo,
    pub errors: u64,
    pub last_error: Option<String>,
    pub opened: Instant,
    pub pinned_complete_at: Option<Duration>,
    pub load_time_total: Duration,
}

fn natural_norm(src: &dyn VolumeSource) -> Option<Norm> {
    src.dtype().natural_range().map(|(lo, hi)| {
        // Signed integer data: normalise from 0 so the window maps simply.
        let lo = if lo < 0.0 { 0.0 } else { lo };
        Norm {
            lo: lo as f32,
            inv: 1.0 / (hi - lo) as f32,
        }
    })
}

impl Viewer {
    pub fn new(
        path: PathBuf,
        src: Arc<dyn VolumeSource>,
        renderer: &mut VolumeRenderer,
        cfg: &AppConfig,
        saved: Option<&DatasetSettings>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Viewer> {
        let n_levels = src.levels().len();
        if n_levels > MAX_LEVELS {
            tracing::warn!("dataset has {n_levels} levels; only the first {MAX_LEVELS} are used");
        }
        let brick = [
            cfg.brick[0].clamp(8, 256),
            cfg.brick[1].clamp(8, 256),
            cfg.brick[2].clamp(1, 256),
        ];
        let mut levels = src.levels().to_vec();
        if levels.len() > MAX_LEVELS {
            // Keep the finest levels and the coarsest (for the pinned fallback).
            let last = levels.last().unwrap().clone();
            levels.truncate(MAX_LEVELS - 1);
            levels.push(last);
        }
        let layout = BrickLayout::new(&levels, brick);
        let page_rows = layout.total.div_ceil(PAGE_WIDTH);
        if page_rows > renderer.max_texture_2d {
            bail!(
                "the dataset needs {} bricks, more than the page table supports; increase the brick size",
                layout.total
            );
        }
        let n_ch = src.channels().len();
        let groups = n_ch.min(MAX_LANES).div_ceil(LANES_PER_GROUP) as u32;
        let budget = cfg.gpu_budget_mb.max(64) * 1024 * 1024;
        let atlas = plan_atlas(layout.slot_dims(), groups, budget, renderer.max_texture_3d);
        let pinned_total = layout.bricks_in_level(layout.coarsest()) as usize;
        if (atlas.capacity as usize) < pinned_total + 16 {
            bail!(
                "the GPU cache ({} bricks) cannot hold the coarsest level ({} bricks); increase the GPU memory budget",
                atlas.capacity,
                pinned_total
            );
        }
        tracing::info!(
            "atlas: {} slots, {:?} texels x {} group(s) = {:.0} MiB; page table {} entries",
            atlas.capacity,
            atlas.texture_size,
            atlas.groups,
            atlas.bytes() as f64 / 1048576.0,
            layout.total
        );
        renderer.configure(atlas, layout.total);
        let slots = SlotCache::new(atlas, &layout);

        let threads = if cfg.loader_threads > 0 {
            cfg.loader_threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 16)
        };
        let loader = Loader::new(src.clone(), threads, wake.clone());

        // Statistics on the coarsest level, in the background.
        let (tx, rx) = crossbeam_channel::bounded(1);
        {
            let src = src.clone();
            let level = stats_level(src.as_ref());
            std::thread::Builder::new()
                .name("stats".into())
                .spawn(move || {
                    let t = Instant::now();
                    let r = compute_stats(src.as_ref(), level);
                    tracing::info!("channel statistics in {:.2?}", t.elapsed());
                    let _ = tx.send(r);
                    wake();
                })?;
        }

        // Channels: saved settings > metadata > defaults.
        let saved_ok = saved.filter(|s| {
            s.channels.len() == n_ch
                && s.channels
                    .iter()
                    .zip(src.channels())
                    .all(|(a, b)| a.name == b.name)
        });
        let natural = src.dtype().natural_range();
        let channels: Vec<ChannelState> = src
            .channels()
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if let Some(s) = saved_ok {
                    let s = &s.channels[i];
                    return ChannelState {
                        name: c.name.clone(),
                        visible: s.visible,
                        color: s.color,
                        window: s.window,
                        opacity: s.opacity,
                        window_is_default: false,
                    };
                }
                let visible = match c.active {
                    Some(a) => a,
                    None => n_ch <= DEFAULT_VISIBLE || i < DEFAULT_VISIBLE,
                };
                let (window, default) = match c.window {
                    Some((a, b)) if b > a => ((a as f32, b as f32), false),
                    _ => (
                        natural
                            .map(|(lo, hi)| (lo.max(0.0) as f32, hi as f32))
                            .unwrap_or((0.0, 1.0)),
                        true,
                    ),
                };
                ChannelState {
                    name: c.name.clone(),
                    visible,
                    color: c.color.unwrap_or(PALETTE[i % PALETTE.len()]),
                    window,
                    opacity: 1.0,
                    window_is_default: default,
                }
            })
            .collect();

        let ext = layout.world_max;
        let camera = Camera::for_volume(Vec3::new(ext.x as f32, ext.y as f32, ext.z as f32));
        let norms = natural_norm(src.as_ref()).map(|n| vec![n; n_ch]);

        let mut v = Viewer {
            path,
            src,
            layout,
            slots,
            loader,
            channels,
            lanes: [None; MAX_LANES],
            lane_data: [None; MAX_LANES],
            stats: None,
            stats_rx: Some(rx),
            norms,
            camera,
            crop: (
                Vec3::ZERO,
                Vec3::new(ext.x as f32, ext.y as f32, ext.z as f32),
            ),
            brick_max: HashMap::new(),
            ready: VecDeque::new(),
            ready_ids: HashSet::new(),
            last_key: None,
            last_view_change: Instant::now(),
            results_since_traversal: false,
            info: FrameInfo {
                pinned_total,
                ..Default::default()
            },
            errors: 0,
            last_error: None,
            opened: Instant::now(),
            pinned_complete_at: None,
            load_time_total: Duration::ZERO,
        };
        // Assign lanes to the initially visible channels (at most 16).
        let mut shown = 0;
        for i in 0..v.channels.len() {
            if v.channels[i].visible {
                if shown < MAX_LANES {
                    v.assign_lane(i);
                    shown += 1;
                } else {
                    v.channels[i].visible = false;
                }
            }
        }
        Ok(v)
    }

    fn lane_of(&self, ch: usize) -> Option<usize> {
        self.lanes.iter().position(|l| *l == Some(ch))
    }

    fn assign_lane(&mut self, ch: usize) -> bool {
        if self.lane_of(ch).is_some() {
            return true;
        }
        // Prefer a free lane that still holds this channel's data.
        let free = |s: &Self, l: usize| s.lanes[l].is_none();
        let lane = (0..MAX_LANES)
            .find(|&l| free(self, l) && self.lane_data[l] == Some(ch))
            .or_else(|| (0..MAX_LANES).find(|&l| free(self, l) && self.lane_data[l].is_none()))
            .or_else(|| (0..MAX_LANES).find(|&l| free(self, l)));
        let Some(lane) = lane else { return false };
        if self.lane_data[lane] != Some(ch) {
            self.slots.clear_lanes(&self.layout, 1 << lane);
            self.lane_data[lane] = Some(ch);
        }
        self.lanes[lane] = Some(ch);
        true
    }

    /// Show or hide a channel. Returns false if 16 channels are already shown.
    pub fn set_visible(&mut self, ch: usize, on: bool) -> bool {
        if on {
            if !self.assign_lane(ch) {
                self.channels[ch].visible = false;
                return false;
            }
            self.channels[ch].visible = true;
        } else {
            if let Some(l) = self.lane_of(ch) {
                self.lanes[l] = None;
            }
            self.channels[ch].visible = false;
        }
        true
    }

    pub fn required_mask(&self) -> u16 {
        let mut m = 0u16;
        for (l, c) in self.lanes.iter().enumerate() {
            if c.is_some() {
                m |= 1 << l;
            }
        }
        m
    }

    fn groups_in_use(&self) -> u32 {
        let max = self
            .lanes
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_some())
            .map(|(l, _)| l)
            .max()
            .unwrap_or(0);
        (max / LANES_PER_GROUP + 1) as u32
    }

    pub fn auto_window(&mut self, ch: usize) {
        if let Some(s) = self.stats.as_ref().and_then(|s| s.get(ch)) {
            self.channels[ch].window = s.auto_window();
            self.channels[ch].window_is_default = false;
        }
    }

    pub fn settings(&self) -> DatasetSettings {
        DatasetSettings {
            channels: self
                .channels
                .iter()
                .map(|c| ChannelSettings {
                    name: c.name.clone(),
                    visible: c.visible,
                    color: c.color,
                    window: c.window,
                    opacity: c.opacity,
                })
                .collect(),
        }
    }

    pub fn is_loading(&self) -> bool {
        self.loader.queued() > 0
            || self.loader.in_flight() > 0
            || !self.ready.is_empty()
            || self.stats_rx.is_some()
    }

    fn poll_stats(&mut self) {
        let Some(rx) = &self.stats_rx else { return };
        match rx.try_recv() {
            Ok(Ok(stats)) => {
                if self.norms.is_none() {
                    // Floating-point data: normalise by the observed range.
                    self.norms = Some(
                        stats
                            .iter()
                            .map(|s| {
                                let lo = s.min.min(0.0);
                                let hi = s.max.max(lo + 1e-6);
                                Norm {
                                    lo,
                                    inv: 1.0 / (hi - lo),
                                }
                            })
                            .collect(),
                    );
                }
                for (c, s) in self.channels.iter_mut().zip(&stats) {
                    if c.window_is_default {
                        c.window = s.auto_window();
                        c.window_is_default = false;
                    }
                }
                self.stats = Some(stats);
                self.stats_rx = None;
            }
            Ok(Err(e)) => {
                tracing::error!("statistics failed: {e:#}");
                self.last_error = Some(format!("statistics: {e:#}"));
                if self.norms.is_none() {
                    self.norms = Some(vec![Norm { lo: 0.0, inv: 1.0 }; self.channels.len()]);
                }
                self.stats_rx = None;
            }
            Err(crossbeam_channel::TryRecvError::Empty) => {}
            Err(_) => self.stats_rx = None,
        }
    }

    fn view_key(&self, vp: [f32; 4], s: &RenderSettings) -> ViewKey {
        let c = &self.camera;
        let mut cam = vec![c.target.x, c.target.y, c.target.z, c.distance];
        cam.extend_from_slice(&c.rotation.to_array());
        cam.push(if c.ortho { 1.0 } else { 0.0 });
        cam.extend_from_slice(&self.crop.0.to_array());
        cam.extend_from_slice(&self.crop.1.to_array());
        ViewKey {
            cam,
            vp: [vp[2] as u32, vp[3] as u32],
            quality: s.quality.to_bits(),
            lanes: self.required_mask(),
            empty_skip: s.empty_skip,
            windows: if s.empty_skip {
                self.channels.iter().map(|c| c.window.0.to_bits()).collect()
            } else {
                Vec::new()
            },
        }
    }

    pub fn lod_view(&self, vp: [f32; 4], s: &RenderSettings) -> LodView {
        let aspect = vp[2] / vp[3].max(1.0);
        LodView {
            eye: self.camera.eye(),
            view_proj: self.camera.view_proj(aspect),
            k: self.camera.lod_k(vp[3]),
            ortho: self.camera.ortho,
            quality: s.quality,
            clip: self.is_cropped().then_some(self.crop),
        }
    }

    /// The whole volume (µm).
    pub fn volume_box(&self) -> (Vec3, Vec3) {
        let m = self.layout.world_max;
        (Vec3::ZERO, Vec3::new(m.x as f32, m.y as f32, m.z as f32))
    }

    pub fn is_cropped(&self) -> bool {
        self.crop != self.volume_box()
    }

    pub fn reset_crop(&mut self) {
        self.crop = self.volume_box();
    }

    /// Move one face of the crop box: `axis` 0..3, `max_side` picks the upper
    /// face. The box stays inside the volume and at least 0.5 % thick.
    pub fn move_crop_face(&mut self, axis: usize, max_side: bool, value: f32) {
        let (vlo, vhi) = self.volume_box();
        let min_size = (vhi[axis] - vlo[axis]) * 0.005;
        let (lo, hi) = &mut self.crop;
        if max_side {
            hi[axis] = value.clamp(lo[axis] + min_size, vhi[axis]);
        } else {
            lo[axis] = value.clamp(vlo[axis], hi[axis] - min_size);
        }
    }

    /// Per-frame work. `vp` = viewport in physical pixels (x, y, w, h).
    /// Returns true while there is loading work (keep repainting).
    pub fn update(&mut self, renderer: &VolumeRenderer, vp: [f32; 4], s: &RenderSettings) -> bool {
        self.poll_stats();
        let Some(norms) = self.norms.clone() else {
            return true;
        };

        // 1. Collect finished jobs.
        while let Ok(r) = self.loader.results.try_recv() {
            self.loader.finished(&r.id);
            self.load_time_total += r.elapsed;
            self.ready_ids.insert(r.id);
            self.ready.push_back(r);
        }

        // 2. Upload within the time budget.
        let t0 = Instant::now();
        let budget = if self.last_view_change.elapsed() > IDLE_AFTER {
            UPLOAD_BUDGET_IDLE
        } else {
            UPLOAD_BUDGET
        };
        let mut uploaded = 0;
        while let Some(r) = self.ready.pop_front() {
            self.ready_ids.remove(&r.id);
            self.apply_result(renderer, r);
            uploaded += 1;
            if t0.elapsed() > budget {
                break;
            }
        }
        if uploaded > 0 {
            self.results_since_traversal = true;
        }
        self.info.uploads_last_frame = uploaded;
        self.info.uploaded_total += uploaded as u64;
        self.info.ready_backlog = self.ready.len();
        if let Some(r) = self.slots.take_dirty() {
            renderer.upload_page_table(self.slots.page_table(), r);
        }
        let coarsest = self.layout.coarsest();
        let req = self.required_mask();
        if self.pinned_complete_at.is_none() {
            let n = self.count_complete(coarsest, req);
            self.info.pinned_loaded = n;
            if n == self.info.pinned_total && req != 0 {
                let t = self.opened.elapsed();
                self.pinned_complete_at = Some(t);
                tracing::info!("coarsest level resident after {:.2?}", t);
            }
        }

        // 3. Traverse when the view changed or new data arrived.
        let key = self.view_key(vp, s);
        let view_changed = self.last_key.as_ref() != Some(&key);
        if view_changed {
            self.last_view_change = Instant::now();
        }
        if view_changed || self.results_since_traversal {
            self.last_key = Some(key);
            self.results_since_traversal = false;
            self.traverse_and_request(vp, s, &norms);
        }
        self.is_loading()
    }

    fn count_complete(&self, level: usize, req: u16) -> usize {
        let g = self.layout.levels[level].grid;
        let mut n = 0;
        for z in 0..g[2] {
            for y in 0..g[1] {
                for x in 0..g[0] {
                    if let Some((_, lanes)) = self.slots.lookup(BrickId::new(level, x, y, z)) {
                        if lanes & req == req {
                            n += 1;
                        }
                    }
                }
            }
        }
        n
    }

    fn apply_result(&mut self, renderer: &VolumeRenderer, r: JobResult) {
        if let Some(e) = &r.error {
            self.errors += 1;
            if self.errors <= 20 {
                tracing::warn!("brick {:?}: {e}", r.id);
            }
            self.last_error = Some(e.clone());
            return;
        }
        // Per-channel brick maxima for empty-space skipping.
        let n_ch = self.channels.len();
        let entry = self
            .brick_max
            .entry(r.id)
            .or_insert_with(|| vec![f32::NAN; n_ch].into_boxed_slice());
        for (c, m) in &r.channel_max {
            if *c < n_ch {
                entry[*c] = *m;
            }
        }
        // Lanes in this result that still belong to the same channel.
        let mut valid = 0u16;
        for &(lane, ch) in &r.lanes {
            if self.lane_data[lane] == Some(ch) {
                valid |= 1 << lane;
            }
        }
        let pinned = r.id.level as usize == self.layout.coarsest();
        let before = self.slots.lookup(r.id).map(|(_, m)| m).unwrap_or(0);
        let Some(slot) = self.slots.allocate(&self.layout, r.id, pinned) else {
            self.info.dropped_full += 1;
            return;
        };
        let before = if self.slots.lookup(r.id).is_some() {
            before
        } else {
            0
        };
        let mut group_bits = 0u16;
        for (g, data) in &r.groups {
            renderer.upload_brick(*g, slot, data);
            group_bits |= 0xF << (*g as usize * LANES_PER_GROUP);
        }
        let mask = (before & !group_bits) | (valid & group_bits);
        self.slots.set_lanes(&self.layout, r.id, mask);
    }

    fn traverse_and_request(&mut self, vp: [f32; 4], s: &RenderSettings, norms: &[Norm]) {
        let t = Instant::now();
        let view = self.lod_view(vp, s);
        let req = self.required_mask();
        let visible: Vec<(usize, f32)> = self
            .channels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.visible)
            .map(|(i, c)| (i, c.window.0))
            .collect();
        let brick_max = &self.brick_max;
        let empty_skip = s.empty_skip && !visible.is_empty();
        let skip = |id: BrickId| -> bool {
            if !empty_skip {
                return false;
            }
            match brick_max.get(&id) {
                Some(m) => visible.iter().all(|&(c, w0)| {
                    let v = m[c];
                    !v.is_nan() && v < w0
                }),
                None => false,
            }
        };
        let pinned_total = self.info.pinned_total;
        let budget = (self.slots.capacity() * 9 / 10)
            .saturating_sub(pinned_total)
            .max(16);
        let tr = traverse(&self.layout, &view, &skip, budget + pinned_total);
        self.info.wanted = tr.wanted.len();
        self.info.finest_level = tr.finest_level;
        self.info.coarsest_level = self.layout.coarsest();
        self.info.truncated = tr.truncated;

        self.slots.begin_frame();
        for id in &tr.wanted {
            self.slots.touch(*id);
        }

        if req == 0 {
            self.loader.submit(Vec::new());
            self.info.traversal_ms = t.elapsed().as_secs_f32() * 1000.0;
            return;
        }

        // Jobs: the whole coarsest level first (pinned fallback), then the wanted list.
        let coarsest = self.layout.coarsest();
        let g = self.layout.levels[coarsest].grid;
        let mut order: Vec<BrickId> = Vec::new();
        for z in 0..g[2] {
            for y in 0..g[1] {
                for x in 0..g[0] {
                    order.push(BrickId::new(coarsest, x, y, z));
                }
            }
        }
        order.extend(tr.wanted.iter().filter(|b| b.level as usize != coarsest));

        let mut jobs = Vec::new();
        for id in order {
            let have = self.slots.lookup(id).map(|(_, m)| m).unwrap_or(0);
            if have & req == req || self.loader.is_in_flight(&id) || self.ready_ids.contains(&id) {
                continue;
            }
            let mut groups = Vec::new();
            for gi in 0..self.groups_in_use() as usize {
                let gmask = 0xFu16 << (gi * LANES_PER_GROUP);
                if (have & req & gmask) == (req & gmask) {
                    continue;
                }
                let mut lanes = [None; LANES_PER_GROUP];
                for (k, lane) in lanes.iter_mut().enumerate() {
                    if let Some(ch) = self.lanes[gi * LANES_PER_GROUP + k] {
                        *lane = Some((ch, norms[ch]));
                    }
                }
                groups.push(GroupJob {
                    group: gi as u32,
                    lanes,
                });
            }
            if !groups.is_empty() {
                jobs.push(Job {
                    id,
                    read_box: self.layout.read_box(id),
                    groups,
                });
            }
        }
        self.loader.submit(jobs);
        self.info.traversal_ms = t.elapsed().as_secs_f32() * 1000.0;
    }

    /// Shader uniforms for the current state.
    pub fn uniforms(&self, vp: [f32; 4], s: &RenderSettings) -> Uniforms {
        let mut u: Uniforms = bytemuck::Zeroable::zeroed();
        u.set_layout(&self.layout, &self.slots.atlas, PAGE_WIDTH);
        // Rays are clipped to the crop box.
        u.box_min = [self.crop.0.x, self.crop.0.y, self.crop.0.z, 0.0];
        u.box_max = [self.crop.1.x, self.crop.1.y, self.crop.1.z, 0.0];
        let aspect = vp[2] / vp[3].max(1.0);
        let vpm = self.camera.view_proj(aspect);
        u.inv_view_proj = vpm.inverse().to_cols_array_2d();
        let eye = self.camera.eye();
        u.eye = [eye.x, eye.y, eye.z, 0.0];
        u.viewport = vp;
        u.bg = [s.background[0], s.background[1], s.background[2], 1.0];
        u.p0 = [
            s.step.clamp(0.05, 4.0),
            s.density,
            s.quality.max(0.1),
            self.camera.lod_k(vp[3]),
        ];
        u.p1[0] = match s.mode {
            RenderMode::Mip => 0,
            RenderMode::Composite => 1,
        };
        u.p1[1] = s.nearest_z as u32;
        u.p1[3] = self.required_mask() as u32;
        u.p2[1] = self.groups_in_use();
        u.p2[2] = MAX_STEPS;
        u.p2[3] = self.camera.ortho as u32;
        if let Some(norms) = &self.norms {
            for (lane, ch) in self.lanes.iter().enumerate() {
                let Some(ch) = *ch else { continue };
                let c = &self.channels[ch];
                let n = norms[ch];
                let lo = (c.window.0 - n.lo) * n.inv;
                let hi = (c.window.1 - n.lo) * n.inv;
                let range = (hi - lo).max(1e-7);
                u.channels[lane] = ChannelU {
                    color: [c.color[0], c.color[1], c.color[2], c.opacity],
                    win: [lo, 1.0 / range, 1.0, 0.0],
                };
            }
        }
        u
    }

    /// The 12 edges of the volume box, for the overlay.
    /// The 12 edges of a box.
    pub fn box_edges(bx: (Vec3, Vec3)) -> Vec<(Vec3, Vec3)> {
        let (lo, hi) = bx;
        let c = |i: u32| {
            Vec3::new(
                if i & 1 != 0 { hi.x } else { lo.x },
                if i & 2 != 0 { hi.y } else { lo.y },
                if i & 4 != 0 { hi.z } else { lo.z },
            )
        };
        let mut e = Vec::new();
        for i in 0..8u32 {
            for b in [1u32, 2, 4] {
                if i & b == 0 {
                    e.push((c(i), c(i | b)));
                }
            }
        }
        e
    }

    pub fn reset_camera(&mut self) {
        let m = self.layout.world_max;
        self.camera
            .reset(Vec3::new(m.x as f32, m.y as f32, m.z as f32));
    }

    pub fn resident_per_level(&self) -> Vec<usize> {
        self.slots.per_level(self.layout.levels.len())
    }
}

/// Project a world point to screen points; `None` if behind the camera.
pub fn project(vp: &glam::Mat4, p: Vec3, rect: [f32; 4]) -> Option<[f32; 2]> {
    let c = *vp * Vec4::new(p.x, p.y, p.z, 1.0);
    if c.w <= 1e-6 {
        return None;
    }
    let n = c.truncate() / c.w;
    Some([
        rect[0] + (n.x * 0.5 + 0.5) * rect[2],
        rect[1] + (0.5 - n.y * 0.5) * rect[3],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::LevelU;

    #[test]
    fn uniforms_layout_size_is_aligned() {
        assert_eq!(std::mem::size_of::<Uniforms>() % 16, 0);
        assert_eq!(std::mem::size_of::<LevelU>(), 64);
        assert_eq!(std::mem::size_of::<ChannelU>(), 32);
    }
}
