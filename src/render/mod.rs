//! GPU side: atlas textures, page table, ray-marching pipeline and the egui
//! paint callback.

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, wgpu};

use crate::bricks::{BrickLayout, MAX_LEVELS};
use crate::cache::{AtlasLayout, MAX_GROUPS, MAX_LANES};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct LevelU {
    pub voxel: [f32; 4],
    pub inv_voxel: [f32; 4],
    pub grid: [u32; 4],
    pub shape: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ChannelU {
    pub color: [f32; 4],
    pub win: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Uniforms {
    pub inv_view_proj: [[f32; 4]; 4],
    pub eye: [f32; 4],
    pub viewport: [f32; 4],
    pub box_min: [f32; 4],
    pub box_max: [f32; 4],
    pub reserved: [f32; 4],
    pub p0: [f32; 4],
    pub p1: [u32; 4],
    pub p2: [u32; 4],
    pub atlas_slots: [u32; 4],
    pub inv_atlas: [f32; 4],
    pub brick: [f32; 4],
    pub page_inv: [f32; 4],
    pub levels: [LevelU; MAX_LEVELS],
    pub channels: [ChannelU; MAX_LANES],
}

const _: () = assert!(std::mem::size_of::<Uniforms>() % 16 == 0);

impl Uniforms {
    /// Fill the per-level and atlas fields from the layout.
    pub fn set_layout(&mut self, layout: &BrickLayout, atlas: &AtlasLayout, page_width: u32) {
        let page_height = layout.total.div_ceil(page_width).max(1);
        self.page_inv = [1.0 / page_width as f32, 1.0 / page_height as f32, 0.0, 0.0];
        for (i, l) in layout.levels.iter().enumerate().take(MAX_LEVELS) {
            let v = [l.voxel[0] as f32, l.voxel[1] as f32, l.voxel[2] as f32];
            self.levels[i] = LevelU {
                voxel: [v[0], v[1], v[2], v[0].max(v[1])],
                inv_voxel: [1.0 / v[0], 1.0 / v[1], 1.0 / v[2], 0.0],
                grid: [l.grid[0], l.grid[1], l.grid[2], l.offset],
                shape: [l.shape[0] as f32, l.shape[1] as f32, l.shape[2] as f32, 0.0],
            };
        }
        self.p1[2] = layout.levels.len().min(MAX_LEVELS) as u32;
        self.p2[0] = page_width;
        self.atlas_slots = [
            atlas.slots_per_axis[0],
            atlas.slots_per_axis[1],
            atlas.slots_per_axis[2],
            0,
        ];
        self.inv_atlas = [
            1.0 / atlas.texture_size[0] as f32,
            1.0 / atlas.texture_size[1] as f32,
            1.0 / atlas.texture_size[2] as f32,
            0.0,
        ];
        self.brick = [
            layout.brick[0] as f32,
            layout.brick[1] as f32,
            layout.brick[2] as f32,
            crate::bricks::BORDER as f32,
        ];
        let w = layout.world_max;
        self.box_min = [0.0; 4];
        self.box_max = [w.x as f32, w.y as f32, w.z as f32, 0.0];
    }
}

pub const PAGE_WIDTH: u32 = 4096;

/// GPU resources that depend on the dataset.
struct DatasetGpu {
    atlas: Vec<wgpu::Texture>,
    atlas_layout: AtlasLayout,
    page: wgpu::Texture,
    page_height: u32,
    bind_group: wgpu::BindGroup,
}

pub struct VolumeRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    page_sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    dummy3d: wgpu::Texture,
    ds: Option<DatasetGpu>,
    pub max_texture_3d: u32,
    pub max_texture_2d: u32,
    pub adapter_info: wgpu::AdapterInfo,
}

impl VolumeRenderer {
    pub fn new(rs: &egui_wgpu::RenderState) -> Self {
        let device = rs.device.clone();
        let queue = rs.queue.clone();
        let limits = device.limits();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("amber volume shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("volume.wgsl").into()),
        });
        let tex3d = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("amber bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<Uniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                tex3d(3),
                tex3d(4),
                tex3d(5),
                tex3d(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("amber pipeline layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("amber volume pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: rs.target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("amber sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let page_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("amber page sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("amber uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy3d = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("amber dummy 3d"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        Self {
            device,
            queue,
            pipeline,
            bgl,
            sampler,
            page_sampler,
            uniform,
            dummy3d,
            ds: None,
            max_texture_3d: limits.max_texture_dimension_3d,
            max_texture_2d: limits.max_texture_dimension_2d,
            adapter_info: rs.adapter.get_info(),
        }
    }

    /// Create atlas textures and the page table for a dataset.
    pub fn configure(&mut self, atlas: AtlasLayout, page_entries: u32) {
        self.ds = None;
        let mk3d = |label: &str| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: atlas.texture_size[0],
                    height: atlas.texture_size[1],
                    depth_or_array_layers: atlas.texture_size[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let atlas_tex: Vec<wgpu::Texture> = (0..atlas.groups.min(MAX_GROUPS as u32))
            .map(|g| mk3d(&format!("amber atlas {g}")))
            .collect();
        let page_height = page_entries.div_ceil(PAGE_WIDTH).max(1);
        let page = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("amber page table"),
            size: wgpu::Extent3d {
                width: PAGE_WIDTH,
                height: page_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        // Clear the page table (textures start zeroed in wgpu, but be explicit).
        let zeros = vec![0u8; (PAGE_WIDTH * page_height * 8) as usize];
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &page,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &zeros,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(PAGE_WIDTH * 8),
                rows_per_image: Some(page_height),
            },
            wgpu::Extent3d {
                width: PAGE_WIDTH,
                height: page_height,
                depth_or_array_layers: 1,
            },
        );
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_view = view(&self.dummy3d);
        let atlas_views: Vec<wgpu::TextureView> = (0..MAX_GROUPS)
            .map(|g| {
                atlas_tex
                    .get(g)
                    .map(view)
                    .unwrap_or_else(|| dummy_view.clone())
            })
            .collect();
        let page_view = view(&page);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("amber bind group"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&page_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&atlas_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&atlas_views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&atlas_views[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&atlas_views[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::Sampler(&self.page_sampler),
                },
            ],
        });
        self.ds = Some(DatasetGpu {
            atlas: atlas_tex,
            atlas_layout: atlas,
            page,
            page_height,
            bind_group,
        });
    }

    pub fn release(&mut self) {
        self.ds = None;
    }

    pub fn is_configured(&self) -> bool {
        self.ds.is_some()
    }

    /// Upload one brick (RGBA16F bits, x fastest) into a slot of group `group`.
    pub fn upload_brick(&self, group: u32, slot: u32, data: &[u16]) {
        let Some(ds) = &self.ds else { return };
        let Some(tex) = ds.atlas.get(group as usize) else {
            return;
        };
        let a = ds.atlas_layout;
        let o = a.slot_origin(slot);
        let d = a.slot_dims;
        debug_assert_eq!(data.len(), (d[0] * d[1] * d[2] * 4) as usize);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: o[0],
                    y: o[1],
                    z: o[2],
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(d[0] * 8),
                rows_per_image: Some(d[1]),
            },
            wgpu::Extent3d {
                width: d[0],
                height: d[1],
                depth_or_array_layers: d[2],
            },
        );
    }

    /// Upload the page-table rows covering `range`.
    pub fn upload_page_table(&self, table: &[u32], range: std::ops::Range<usize>) {
        let Some(ds) = &self.ds else { return };
        let w = PAGE_WIDTH as usize;
        let r0 = range.start / w;
        let r1 = (range.end.max(range.start + 1) - 1) / w + 1;
        let r1 = r1.min(ds.page_height as usize);
        if r0 >= r1 {
            return;
        }
        let mut rows = vec![0f32; (r1 - r0) * w * 2];
        let src_end = (r1 * w).min(table.len());
        for (i, &e) in table[(r0 * w).min(src_end)..src_end].iter().enumerate() {
            rows[2 * i] = (e & 0xFFFF) as f32;
            rows[2 * i + 1] = (e >> 16) as f32;
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &ds.page,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: r0 as u32,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&rows),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(PAGE_WIDTH * 8),
                rows_per_image: Some((r1 - r0) as u32),
            },
            wgpu::Extent3d {
                width: PAGE_WIDTH,
                height: (r1 - r0) as u32,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn callback(&self, uniforms: Uniforms) -> Option<VolumeCallback> {
        let ds = self.ds.as_ref()?;
        Some(VolumeCallback {
            pipeline: self.pipeline.clone(),
            bind_group: ds.bind_group.clone(),
            uniform: self.uniform.clone(),
            uniforms,
        })
    }
}

pub struct VolumeCallback {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform: wgpu::Buffer,
    uniforms: Uniforms,
}

impl egui_wgpu::CallbackTrait for VolumeCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        _resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&self.uniforms));
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        _resources: &egui_wgpu::CallbackResources,
    ) {
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

use eframe::egui;

/// Preference order for GPU adapters, lower is better.
///
/// Hardware adapters on Vulkan / Metal / DX12 come first. OpenGL comes last,
/// below software Vulkan: wgpu-hal 30 asks for a GL 3.3 context and, when the
/// driver still lists `GL_ARB_compute_shader` (NVIDIA through VirtualGL does),
/// it skips the sampler-unit remapping that GLSL 330 needs, so every texture is
/// read from unit 0 and the volume pass draws nothing. Set `WGPU_BACKEND=gl`
/// to force GL anyway.
pub fn adapter_rank(backend: wgpu::Backend, device_type: wgpu::DeviceType) -> u32 {
    let device = match device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 2,
        wgpu::DeviceType::Cpu => 3,
    };
    if backend == wgpu::Backend::Gl {
        10 + device
    } else {
        device
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_vulkan_beats_software_beats_gl() {
        use wgpu::{Backend::*, DeviceType::*};
        let hw = adapter_rank(Vulkan, DiscreteGpu);
        let igpu = adapter_rank(Metal, IntegratedGpu);
        let sw = adapter_rank(Vulkan, Cpu);
        let gl = adapter_rank(Gl, Other);
        assert!(hw < igpu && igpu < sw && sw < gl);
    }
}
