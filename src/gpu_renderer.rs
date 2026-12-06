//! Safe-Rust (`#![forbid(unsafe_code)]`) 4x MSAA offscreen depth-buffered `wgpu 24.0`
//! 3D bio-microscopy renderer composited into `eframe` / `egui-wgpu 0.31`.

use crate::renderer::{
    compute_grid_vertex_normal, GpuInstanceRaw, OrbitCamera3D, SurfaceVertex, CELL_PBR_WGSL,
};
use bytemuck::{Pod, Zeroable};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use std::sync::Arc;
use wgpu::util::DeviceExt;

const OFFSCREEN_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const OFFSCREEN_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const OFFSCREEN_MSAA_SAMPLES: u32 = 4;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct UnitVertex {
    pub local_pos: [f32; 3],
    pub local_normal: [f32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub eye_pos: [f32; 4],
    pub render_flags: [f32; 4],
}

struct MeshGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    index_count: u32,
}

struct DynamicBuffer {
    buffer: wgpu::Buffer,
    capacity_bytes: usize,
    usage: wgpu::BufferUsages,
}

impl DynamicBuffer {
    fn new(device: &wgpu::Device, label: &str, initial_bytes: usize, usage: wgpu::BufferUsages) -> Self {
        let cap = initial_bytes.max(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            capacity_bytes: cap,
            usage,
        }
    }

    fn upload_bytes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, label: &str, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        if data.len() > self.capacity_bytes {
            let new_cap = (data.len() * 3 / 2).max(256);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: new_cap as u64,
                usage: self.usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity_bytes = new_cap;
        }
        queue.write_buffer(&self.buffer, 0, data);
    }
}

pub struct CytoGpuResources {
    sphere_mesh: MeshGpu,
    capsule_mesh: MeshGpu,
    mito_mesh: MeshGpu,
    chloro_mesh: MeshGpu,
    torus_mesh: MeshGpu,
    crystal_mesh: MeshGpu,
    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    opaque_instanced_pipeline: wgpu::RenderPipeline,
    opaque_instanced_double_sided_pipeline: wgpu::RenderPipeline,
    opaque_surface_pipeline: wgpu::RenderPipeline,
    translucent_instanced_pipeline: wgpu::RenderPipeline,
    translucent_surface_back_pipeline: wgpu::RenderPipeline,
    translucent_surface_front_pipeline: wgpu::RenderPipeline,
    sorted_translucent_spheres: Vec<GpuInstanceRaw>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    blit_bind_group: wgpu::BindGroup,
    offscreen_msaa_color_view: wgpu::TextureView,
    offscreen_color_tex: wgpu::Texture,
    offscreen_color_view: wgpu::TextureView,
    offscreen_depth_view: wgpu::TextureView,
    offscreen_size: [u32; 2],
    opaque_sphere_buf: DynamicBuffer,
    opaque_capsule_buf: DynamicBuffer,
    opaque_mito_buf: DynamicBuffer,
    opaque_chloro_buf: DynamicBuffer,
    opaque_torus_buf: DynamicBuffer,
    opaque_crystal_buf: DynamicBuffer,
    translucent_sphere_buf: DynamicBuffer,
    translucent_capsule_buf: DynamicBuffer,
    opaque_surface_vb: DynamicBuffer,
    opaque_surface_ib: DynamicBuffer,
    opaque_surface_index_count: u32,
    membrane_vb: DynamicBuffer,
    membrane_ib: DynamicBuffer,
    membrane_index_count: u32,
    uploaded_membrane_version: u64,
}

impl CytoGpuResources {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cyto_cell_pbr_shader"),
            source: wgpu::ShaderSource::Wgsl(CELL_PBR_WGSL.into()),
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cyto_camera_uniform"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cyto_camera_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cyto_camera_bg"),
            layout: &camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let scene_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cyto_scene_pipeline_layout"),
            bind_group_layouts: &[&camera_bgl],
            push_constant_ranges: &[],
        });

        let unit_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<UnitVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        };

        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GpuInstanceRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 32,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 48,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 64,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 80,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let surface_vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<SurfaceVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 40,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let msaa_state = wgpu::MultisampleState {
            count: OFFSCREEN_MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let opaque_instanced_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("cyto_opaque_instanced"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_instanced"),
                    buffers: &[unit_vertex_layout.clone(), instance_layout.clone()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: OFFSCREEN_COLOR_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: Some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: OFFSCREEN_DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                multiview: None,
                cache: None,
            });

        // Double-sided opaque instanced pipeline for Interactive Z-Slice optical sectioning
        // so sliced mitochondria, vesicles, and nuclei render solid interior walls instead of hollow holes.
        let opaque_instanced_double_sided_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("cyto_opaque_instanced_double_sided"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_instanced"),
                    buffers: &[unit_vertex_layout.clone(), instance_layout.clone()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: OFFSCREEN_COLOR_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: OFFSCREEN_DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                multiview: None,
                cache: None,
            });

        let opaque_surface_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("cyto_opaque_surface"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_surface"),
                    buffers: &[surface_vertex_layout.clone()],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: OFFSCREEN_COLOR_FORMAT,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: OFFSCREEN_DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::Less,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                multiview: None,
                cache: None,
            });

        let translucent_instanced_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("cyto_translucent_instanced"),
                layout: Some(&scene_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_instanced"),
                    buffers: &[unit_vertex_layout, instance_layout],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: OFFSCREEN_COLOR_FORMAT,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: OFFSCREEN_DEPTH_FORMAT,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                multiview: None,
                cache: None,
            });

        let create_translucent_surface_pipeline =
            |label: &str, cull_mode: Option<wgpu::Face>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&scene_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some("vs_surface"),
                        buffers: &[surface_vertex_layout.clone()],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: OFFSCREEN_COLOR_FORMAT,
                            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: OFFSCREEN_DEPTH_FORMAT,
                        depth_write_enabled: false,
                        depth_compare: wgpu::CompareFunction::LessEqual,
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: msaa_state,
                    multiview: None,
                    cache: None,
                })
            };
        let translucent_surface_back_pipeline = create_translucent_surface_pipeline(
            "cyto_translucent_surface_back",
            Some(wgpu::Face::Front),
        );
        let translucent_surface_front_pipeline = create_translucent_surface_pipeline(
            "cyto_translucent_surface_front",
            Some(wgpu::Face::Back),
        );

        let blit_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cyto_blit_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cyto_blit_pipeline_layout"),
            bind_group_layouts: &[&blit_bind_group_layout],
            push_constant_ranges: &[],
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cyto_blit_pipeline"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cyto_blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let initial_size = [640, 480];
        let (
            offscreen_msaa_color_view,
            offscreen_color_tex,
            offscreen_color_view,
            offscreen_depth_view,
            blit_bind_group,
        ) = create_offscreen_targets(
            device,
            &blit_bind_group_layout,
            &blit_sampler,
            initial_size,
        );

        let sphere_mesh = create_uv_sphere_mesh(device, 32, 48);
        let capsule_mesh = create_cylinder_rod_mesh(device, 16);
        let mito_mesh = create_mitochondrion_cutaway_mesh(device, 36, 32);
        let chloro_mesh = create_chloroplast_disc_mesh(device, 32, 32);
        let torus_mesh = create_torus_mesh(device, 28, 14, 1.0, 0.24);
        let crystal_mesh = create_bipyramid_crystal_mesh(device);

        Self {
            sphere_mesh,
            capsule_mesh,
            mito_mesh,
            chloro_mesh,
            torus_mesh,
            crystal_mesh,
            camera_buffer,
            camera_bind_group,
            opaque_instanced_pipeline,
            opaque_instanced_double_sided_pipeline,
            opaque_surface_pipeline,
            translucent_instanced_pipeline,
            translucent_surface_back_pipeline,
            translucent_surface_front_pipeline,
            sorted_translucent_spheres: Vec::with_capacity(64),
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
            blit_bind_group,
            offscreen_msaa_color_view,
            offscreen_color_tex,
            offscreen_color_view,
            offscreen_depth_view,
            offscreen_size: initial_size,
            opaque_sphere_buf: DynamicBuffer::new(
                device,
                "cyto_opaque_spheres",
                64 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_capsule_buf: DynamicBuffer::new(
                device,
                "cyto_opaque_capsules",
                64 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_mito_buf: DynamicBuffer::new(
                device,
                "cyto_opaque_mitos",
                16 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_chloro_buf: DynamicBuffer::new(
                device,
                "cyto_opaque_chloros",
                16 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_torus_buf: DynamicBuffer::new(
                device,
                "cyto_opaque_tori",
                16 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_crystal_buf: DynamicBuffer::new(
                device,
                "cyto_opaque_crystals",
                8 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            translucent_sphere_buf: DynamicBuffer::new(
                device,
                "cyto_translucent_spheres",
                16 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            translucent_capsule_buf: DynamicBuffer::new(
                device,
                "cyto_translucent_capsules",
                16 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_surface_vb: DynamicBuffer::new(
                device,
                "cyto_opaque_surface_vb",
                128 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            opaque_surface_ib: DynamicBuffer::new(
                device,
                "cyto_opaque_surface_ib",
                64 * 1024,
                wgpu::BufferUsages::INDEX,
            ),
            opaque_surface_index_count: 0,
            membrane_vb: DynamicBuffer::new(
                device,
                "cyto_membrane_vb",
                128 * 1024,
                wgpu::BufferUsages::VERTEX,
            ),
            membrane_ib: DynamicBuffer::new(
                device,
                "cyto_membrane_ib",
                64 * 1024,
                wgpu::BufferUsages::INDEX,
            ),
            membrane_index_count: 0,
            uploaded_membrane_version: 0,
        }
    }

    fn ensure_offscreen_size(&mut self, device: &wgpu::Device, size: [u32; 2]) {
        if self.offscreen_size == size {
            return;
        }
        let (msaa_view, color_tex, color_view, depth_view, blit_bg) = create_offscreen_targets(
            device,
            &self.blit_bind_group_layout,
            &self.blit_sampler,
            size,
        );
        self.offscreen_msaa_color_view = msaa_view;
        self.offscreen_color_tex = color_tex;
        self.offscreen_color_view = color_view;
        self.offscreen_depth_view = depth_view;
        self.blit_bind_group = blit_bg;
        self.offscreen_size = size;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_offscreen(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target_px: [u32; 2],
        camera: &OrbitCamera3D,
        aspect: f32,
        cutaway_mode_id: f32,
        sim_time_s: f32,
        microscopy_mode_id: f32,
        slice_z_um: f32,
        opaque_spheres: &[GpuInstanceRaw],
        opaque_capsules: &[GpuInstanceRaw],
        opaque_mitos: &[GpuInstanceRaw],
        opaque_chloros: &[GpuInstanceRaw],
        opaque_tori: &[GpuInstanceRaw],
        opaque_crystals: &[GpuInstanceRaw],
        translucent_spheres: &[GpuInstanceRaw],
        translucent_capsules: &[GpuInstanceRaw],
        opaque_surface_vertices: &[SurfaceVertex],
        opaque_surface_indices: &[u32],
        membrane_vertices: &[SurfaceVertex],
        membrane_indices: &[u32],
        membrane_version: u64,
    ) {
        self.ensure_offscreen_size(device, target_px);

        let vp = camera.view_proj_matrix(aspect);
        let eye = camera.eye_position();
        let cam_uniform = CameraUniform {
            view_proj: vp.to_cols_array_2d(),
            eye_pos: [eye.x, eye.y, eye.z, 1.0],
            render_flags: [cutaway_mode_id, sim_time_s, microscopy_mode_id, slice_z_um],
        };
        queue.write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));

        self.opaque_sphere_buf.upload_bytes(
            device,
            queue,
            "cyto_opaque_spheres",
            bytemuck::cast_slice(opaque_spheres),
        );
        self.opaque_capsule_buf.upload_bytes(
            device,
            queue,
            "cyto_opaque_capsules",
            bytemuck::cast_slice(opaque_capsules),
        );
        self.opaque_mito_buf.upload_bytes(
            device,
            queue,
            "cyto_opaque_mitos",
            bytemuck::cast_slice(opaque_mitos),
        );
        self.opaque_chloro_buf.upload_bytes(
            device,
            queue,
            "cyto_opaque_chloros",
            bytemuck::cast_slice(opaque_chloros),
        );
        self.opaque_torus_buf.upload_bytes(
            device,
            queue,
            "cyto_opaque_tori",
            bytemuck::cast_slice(opaque_tori),
        );
        self.opaque_crystal_buf.upload_bytes(
            device,
            queue,
            "cyto_opaque_crystals",
            bytemuck::cast_slice(opaque_crystals),
        );
        self.sorted_translucent_spheres.clear();
        if !translucent_spheres.is_empty() {
            self.sorted_translucent_spheres.extend_from_slice(translucent_spheres);
            self.sorted_translucent_spheres.sort_by(|a, b| {
                let da = (glam::Vec3::new(a.model_cols[3][0], a.model_cols[3][1], a.model_cols[3][2]) - eye)
                    .length_squared();
                let db = (glam::Vec3::new(b.model_cols[3][0], b.model_cols[3][1], b.model_cols[3][2]) - eye)
                    .length_squared();
                db.total_cmp(&da)
            });
        }
        self.translucent_sphere_buf.upload_bytes(
            device,
            queue,
            "cyto_translucent_spheres",
            bytemuck::cast_slice(&self.sorted_translucent_spheres),
        );
        self.translucent_capsule_buf.upload_bytes(
            device,
            queue,
            "cyto_translucent_capsules",
            bytemuck::cast_slice(translucent_capsules),
        );

        if self.uploaded_membrane_version != membrane_version {
            self.uploaded_membrane_version = membrane_version;
            self.opaque_surface_index_count = opaque_surface_indices.len() as u32;
            if !opaque_surface_vertices.is_empty() && !opaque_surface_indices.is_empty() {
                self.opaque_surface_vb.upload_bytes(
                    device,
                    queue,
                    "cyto_opaque_surface_vb",
                    bytemuck::cast_slice(opaque_surface_vertices),
                );
                self.opaque_surface_ib.upload_bytes(
                    device,
                    queue,
                    "cyto_opaque_surface_ib",
                    bytemuck::cast_slice(opaque_surface_indices),
                );
            }
            self.membrane_index_count = membrane_indices.len() as u32;
            if !membrane_vertices.is_empty() && !membrane_indices.is_empty() {
                self.membrane_vb.upload_bytes(
                    device,
                    queue,
                    "cyto_membrane_vb",
                    bytemuck::cast_slice(membrane_vertices),
                );
                self.membrane_ib.upload_bytes(
                    device,
                    queue,
                    "cyto_membrane_ib",
                    bytemuck::cast_slice(membrane_indices),
                );
            }
        }

        let clear_color = if microscopy_mode_id > 1.5 {
            wgpu::Color {
                r: 0.038,
                g: 0.044,
                b: 0.054,
                a: 1.0,
            }
        } else if microscopy_mode_id > 0.5 {
            wgpu::Color {
                r: 0.005,
                g: 0.008,
                b: 0.015,
                a: 1.0,
            }
        } else {
            wgpu::Color {
                r: 0.031,
                g: 0.047,
                b: 0.078,
                a: 1.0,
            }
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cyto_offscreen_3d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.offscreen_msaa_color_view,
                resolve_target: Some(&self.offscreen_color_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(clear_color),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.offscreen_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if cutaway_mode_id > 2.5 {
            pass.set_pipeline(&self.opaque_instanced_double_sided_pipeline);
        } else {
            pass.set_pipeline(&self.opaque_instanced_pipeline);
        }
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        for (mesh, buf, count) in [
            (&self.sphere_mesh, &self.opaque_sphere_buf, opaque_spheres.len()),
            (&self.capsule_mesh, &self.opaque_capsule_buf, opaque_capsules.len()),
            (&self.mito_mesh, &self.opaque_mito_buf, opaque_mitos.len()),
            (&self.chloro_mesh, &self.opaque_chloro_buf, opaque_chloros.len()),
            (&self.torus_mesh, &self.opaque_torus_buf, opaque_tori.len()),
            (&self.crystal_mesh, &self.opaque_crystal_buf, opaque_crystals.len()),
        ] {
            if count > 0 {
                pass.set_vertex_buffer(0, mesh.vb.slice(..));
                pass.set_vertex_buffer(1, buf.buffer.slice(..));
                pass.set_index_buffer(mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..count as u32);
            }
        }

        if self.opaque_surface_index_count > 0 {
            pass.set_pipeline(&self.opaque_surface_pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_vertex_buffer(0, self.opaque_surface_vb.buffer.slice(..));
            pass.set_index_buffer(
                self.opaque_surface_ib.buffer.slice(..),
                wgpu::IndexFormat::Uint32,
            );
            pass.draw_indexed(0..self.opaque_surface_index_count, 0, 0..1);
        }

        pass.set_pipeline(&self.translucent_instanced_pipeline);
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        if !translucent_spheres.is_empty() {
            pass.set_vertex_buffer(0, self.sphere_mesh.vb.slice(..));
            pass.set_vertex_buffer(1, self.translucent_sphere_buf.buffer.slice(..));
            pass.set_index_buffer(self.sphere_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(
                0..self.sphere_mesh.index_count,
                0,
                0..translucent_spheres.len() as u32,
            );
        }
        if !translucent_capsules.is_empty() {
            pass.set_vertex_buffer(0, self.capsule_mesh.vb.slice(..));
            pass.set_vertex_buffer(1, self.translucent_capsule_buf.buffer.slice(..));
            pass.set_index_buffer(self.capsule_mesh.ib.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(
                0..self.capsule_mesh.index_count,
                0,
                0..translucent_capsules.len() as u32,
            );
        }

        if self.membrane_index_count > 0 {
            for pipeline in [
                &self.translucent_surface_back_pipeline,
                &self.translucent_surface_front_pipeline,
            ] {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.camera_bind_group, &[]);
                pass.set_vertex_buffer(0, self.membrane_vb.buffer.slice(..));
                pass.set_index_buffer(self.membrane_ib.buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.membrane_index_count, 0, 0..1);
            }
        }
    }
}

fn create_offscreen_targets(
    device: &wgpu::Device,
    blit_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    size: [u32; 2],
) -> (
    wgpu::TextureView,
    wgpu::Texture,
    wgpu::TextureView,
    wgpu::TextureView,
    wgpu::BindGroup,
) {
    let extent = wgpu::Extent3d {
        width: size[0].max(32),
        height: size[1].max(32),
        depth_or_array_layers: 1,
    };
    let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cyto_offscreen_msaa_color"),
        size: extent,
        mip_level_count: 1,
        sample_count: OFFSCREEN_MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cyto_offscreen_color"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_COLOR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cyto_offscreen_depth"),
        size: extent,
        mip_level_count: 1,
        sample_count: OFFSCREEN_MSAA_SAMPLES,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let msaa_view = msaa_tex.create_view(&Default::default());
    let color_view = color_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cyto_blit_bg"),
        layout: blit_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    (msaa_view, color_tex, color_view, depth_view, blit_bg)
}

fn create_uv_sphere_mesh(device: &wgpu::Device, stacks: u32, slices: u32) -> MeshGpu {
    let mut verts = Vec::with_capacity(((stacks + 1) * (slices + 1)) as usize);
    let mut indices = Vec::with_capacity((stacks * slices * 6) as usize);

    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let phi = v * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            let theta = u * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let nx = sp * ct;
            let ny = cp;
            let nz = sp * st;
            verts.push(UnitVertex {
                local_pos: [nx, ny, nz],
                local_normal: [nx, ny, nz],
            });
        }
    }

    let stride = slices + 1;
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * stride + j;
            let b = (i + 1) * stride + j;
            let c = (i + 1) * stride + (j + 1);
            let d = i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }

    upload_unit_mesh(device, "cyto_uv_sphere", &verts, &indices)
}

/// Smooth closed-end capsule rod aligned along `X in [-1.04, +1.04]` with radius `1.0` in `(Y, Z)`.
fn create_cylinder_rod_mesh(device: &wgpu::Device, radial_segs: u32) -> MeshGpu {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let rings: [(f32, f32, f32); 7] = [
        (-1.04, 0.00, -1.00),
        (-1.01, 0.62, -0.78),
        (-0.96, 1.00, -0.22),
        (0.0, 1.00, 0.0),
        (0.96, 1.00, 0.22),
        (1.01, 0.62, 0.78),
        (1.04, 0.00, 1.00),
    ];

    for &(x, r, nx_bias) in &rings {
        for j in 0..=radial_segs {
            let theta = (j as f32 / radial_segs as f32) * std::f32::consts::TAU;
            let (st, ct) = theta.sin_cos();
            let ny = ct;
            let nz = st;
            let len = (nx_bias * nx_bias + ny * ny + nz * nz).sqrt().max(1e-4);
            verts.push(UnitVertex {
                local_pos: [x, r * ny, r * nz],
                local_normal: [nx_bias / len, ny / len, nz / len],
            });
        }
    }

    let stride = radial_segs + 1;
    for r_i in 0..(rings.len() as u32 - 1) {
        for j in 0..radial_segs {
            let a = r_i * stride + j;
            let b = (r_i + 1) * stride + j;
            let c = (r_i + 1) * stride + (j + 1);
            let d = r_i * stride + (j + 1);
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }

    upload_unit_mesh(device, "cyto_cylinder_rod", &verts, &indices)
}

/// Sculpted curved kidney-bean double-walled mitochondrion with a smooth recessed matrix trough
/// and organic serpentine cristae shelves (not uniform breadstick stripes).
fn create_mitochondrion_cutaway_mesh(device: &wgpu::Device, stacks: usize, slices: usize) -> MeshGpu {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    for i in 0..=stacks {
        let u = (i as f32 / stacks as f32) * 2.0 - 1.0; // -1..+1 along long axis
        let phi = (i as f32 / stacks as f32) * std::f32::consts::PI;
        let sp = phi.sin();
        let cp = phi.cos();
        // Kidney-bean bend + gently swelling polar caps so silhouette reads organic rather than rod-like
        let arch_y = 0.34 * (1.0 - u * u) - 0.06;
        let curve_z = 0.22 * (u * 1.9 + 0.35).sin();
        let rad_profile = 1.0 + 0.16 * u * u * (1.0 - 0.65 * u * u);
        for j in 0..=slices {
            let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            let x = -cp * 0.96;
            let mut ry = sp * ct * 0.92 * rad_profile;
            let mut rz = sp * st * 0.96 * rad_profile;
            // Smooth upper-front cutaway cavity exposing gentle alternating serpentine matrix waves
            if u.abs() < 0.74 && ct > -0.05 && st > -0.08 {
                let win = ((1.0 - (u / 0.74).powi(2))
                    * ((ct + 0.05) / 1.05)
                    * ((st + 0.08) / 1.08))
                .clamp(0.0, 1.0);
                let wave = (u * 11.5 + st * 2.2).sin() * 0.11;
                let recess = 0.58 * win;
                ry = ry * (1.0 - recess) + wave * win;
                rz = rz * (1.0 - recess) + 0.06 * (u * 11.5).cos() * win;
            }
            positions.push(glam::Vec3::new(x, ry + arch_y, rz + curve_z));
        }
    }
    build_grid_mesh(device, "cyto_mito_mesh", stacks, slices, &positions)
}

/// Biconvex discoid chloroplast with raised outer envelope rim exposing 5 tall thylakoid grana coin stacks.
fn create_chloroplast_disc_mesh(device: &wgpu::Device, stacks: usize, slices: usize) -> MeshGpu {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    let grana_centers: [(f32, f32); 5] = [
        (-0.42, -0.16),
        (0.04, 0.24),
        (0.44, -0.10),
        (-0.12, -0.28),
        (0.18, -0.04),
    ];
    let g_r = 0.165_f32;
    for i in 0..=stacks {
        let phi = (i as f32 / stacks as f32) * std::f32::consts::PI;
        let (sp, cp) = phi.sin_cos();
        for j in 0..=slices {
            let th = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let (st, ct) = th.sin_cos();
            let x = sp * ct;
            let z = sp * st * 0.76;
            let r_xz = (x * x + (z / 0.76).powi(2)).sqrt();
            let mut y = cp * 0.40;
            if cp > 0.10 {
                let face_blend = ((cp - 0.10) / 0.24).clamp(0.0, 1.0);
                // Raised double-envelope cutaway lip around the outer perimeter (r_xz > 0.78)
                let rim_lip = ((r_xz - 0.74) / 0.26).clamp(0.0, 1.0);
                let dish_recess = -0.10 * (1.0 - rim_lip * rim_lip) * face_blend;
                let mut boost = 0.0_f32;
                for &(gx, gz) in &grana_centers {
                    let dx = x - gx;
                    let dz = z - gz;
                    let d = (dx * dx + dz * dz).sqrt();
                    if d < g_r + 0.04 {
                        let u = (d / g_r).clamp(0.0, 1.25);
                        let plateau = if u <= 0.78 {
                            1.0
                        } else if u <= 1.0 {
                            1.0 - (u - 0.78) / 0.22
                        } else {
                            -0.12 * (1.0 - (u - 1.0) / 0.25).clamp(0.0, 1.0)
                        };
                        boost = boost.max(plateau);
                    }
                }
                // Low stromal lamella bridges linking grana across the dish
                let lamella_bridge =
                    0.032 * (x * 9.0 + z * 5.0).cos().max(0.0) * (1.0 - rim_lip);
                y += dish_recess + (0.22 * boost + lamella_bridge) * face_blend;
            }
            positions.push(glam::Vec3::new(x, y, z));
        }
    }
    build_grid_mesh(device, "cyto_chloro_mesh", stacks, slices, &positions)
}

/// Smooth 3D torus ring (`Y-Z` plane around `X` axis) for Nuclear Pore Complexes, rings & scars.
fn create_torus_mesh(
    device: &wgpu::Device,
    major_segs: usize,
    minor_segs: usize,
    major_r: f32,
    minor_r: f32,
) -> MeshGpu {
    let mut verts = Vec::with_capacity((major_segs + 1) * (minor_segs + 1));
    let mut indices = Vec::with_capacity(major_segs * minor_segs * 6);

    for i in 0..=major_segs {
        let u = (i as f32 / major_segs as f32) * std::f32::consts::TAU;
        let (su, cu) = u.sin_cos();
        for j in 0..=minor_segs {
            let v = (j as f32 / minor_segs as f32) * std::f32::consts::TAU;
            let (sv, cv) = v.sin_cos();
            let radial = major_r + minor_r * cv;
            let px = minor_r * sv;
            let py = radial * cu;
            let pz = radial * su;
            let nx = sv;
            let ny = cv * cu;
            let nz = cv * su;
            verts.push(UnitVertex {
                local_pos: [px, py, pz],
                local_normal: [nx, ny, nz],
            });
        }
    }

    let stride = minor_segs + 1;
    for i in 0..major_segs {
        for j in 0..minor_segs {
            let a = (i * stride + j) as u32;
            let b = ((i + 1) * stride + j) as u32;
            let c = ((i + 1) * stride + j + 1) as u32;
            let d = (i * stride + j + 1) as u32;
            indices.extend_from_slice(&[a, b, d, b, c, d]);
        }
    }

    upload_unit_mesh(device, "cyto_torus_mesh", &verts, &indices)
}

/// Sharp faceted tetragonal bipyramid crystal with flat normals for birefringent triuret/guanine inclusions.
fn create_bipyramid_crystal_mesh(device: &wgpu::Device) -> MeshGpu {
    let apex_p = glam::Vec3::new(1.0, 0.0, 0.0);
    let apex_m = glam::Vec3::new(-1.0, 0.0, 0.0);
    let ring = [
        glam::Vec3::new(0.0, 0.72, 0.0),
        glam::Vec3::new(0.0, 0.0, 0.72),
        glam::Vec3::new(0.0, -0.72, 0.0),
        glam::Vec3::new(0.0, 0.0, -0.72),
    ];

    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(24);
    let mut push_tri = |a: glam::Vec3, b: glam::Vec3, c: glam::Vec3| {
        let base = verts.len() as u32;
        let n = (b - a).cross(c - a).normalize_or_zero();
        for p in [a, b, c] {
            verts.push(UnitVertex {
                local_pos: p.to_array(),
                local_normal: n.to_array(),
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    };

    for i in 0..4 {
        let r0 = ring[i];
        let r1 = ring[(i + 1) % 4];
        push_tri(apex_p, r1, r0);
        push_tri(apex_m, r0, r1);
    }

    upload_unit_mesh(device, "cyto_bipyramid_crystal", &verts, &indices)
}

fn build_grid_mesh(
    device: &wgpu::Device,
    label: &str,
    stacks: usize,
    slices: usize,
    positions: &[glam::Vec3],
) -> MeshGpu {
    let mut verts = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    let stride = slices + 1;
    for ix in 0..=stacks {
        for it in 0..=slices {
            let p = positions[ix * stride + it];
            let normal = compute_grid_vertex_normal(positions, stacks, slices, ix, it);
            verts.push(UnitVertex {
                local_pos: p.to_array(),
                local_normal: normal.to_array(),
            });
        }
    }
    for ix in 0..stacks {
        for it in 0..slices {
            let a = (ix * stride + it) as u32;
            let b = ((ix + 1) * stride + it) as u32;
            let c = ((ix + 1) * stride + it + 1) as u32;
            let d = (ix * stride + it + 1) as u32;
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
    upload_unit_mesh(device, label, &verts, &indices)
}

fn upload_unit_mesh(
    device: &wgpu::Device,
    label: &str,
    verts: &[UnitVertex],
    indices: &[u32],
) -> MeshGpu {
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_vb")),
        contents: bytemuck::cast_slice(verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(&format!("{label}_ib")),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    MeshGpu {
        vb,
        ib,
        index_count: indices.len() as u32,
    }
}

#[derive(Default, Clone)]
pub struct SceneGpuInstances {
    pub opaque_spheres: Vec<GpuInstanceRaw>,
    pub opaque_capsules: Vec<GpuInstanceRaw>,
    pub opaque_mitos: Vec<GpuInstanceRaw>,
    pub opaque_chloros: Vec<GpuInstanceRaw>,
    pub opaque_tori: Vec<GpuInstanceRaw>,
    pub opaque_crystals: Vec<GpuInstanceRaw>,
    pub translucent_spheres: Vec<GpuInstanceRaw>,
    pub translucent_capsules: Vec<GpuInstanceRaw>,
}

pub struct CytoGpuCallback {
    pub camera: OrbitCamera3D,
    pub viewport_points: [f32; 2],
    pub render_scale: f32,
    pub cutaway_mode_id: f32,
    pub sim_time_s: f32,
    pub microscopy_mode_id: f32,
    pub slice_z_um: f32,
    pub instances: Arc<SceneGpuInstances>,
    pub opaque_surface_vertices: Arc<Vec<SurfaceVertex>>,
    pub opaque_surface_indices: Arc<Vec<u32>>,
    pub membrane_vertices: Arc<Vec<SurfaceVertex>>,
    pub membrane_indices: Arc<Vec<u32>>,
    pub membrane_version: u64,
}

impl CallbackTrait for CytoGpuCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<CytoGpuResources>() else {
            return Vec::new();
        };

        let ppp = screen_descriptor.pixels_per_point.max(1.0);
        let scale = self.render_scale.clamp(0.5, 1.0);
        let w_px = ((self.viewport_points[0] * ppp * scale).round() as u32).clamp(32, 4096);
        let h_px = ((self.viewport_points[1] * ppp * scale).round() as u32).clamp(32, 4096);
        let aspect = (self.viewport_points[0] / self.viewport_points[1].max(1.0)).max(0.2);

        res.render_scene_offscreen(
            device,
            queue,
            egui_encoder,
            [w_px, h_px],
            &self.camera,
            aspect,
            self.cutaway_mode_id,
            self.sim_time_s,
            self.microscopy_mode_id,
            self.slice_z_um,
            &self.instances.opaque_spheres,
            &self.instances.opaque_capsules,
            &self.instances.opaque_mitos,
            &self.instances.opaque_chloros,
            &self.instances.opaque_tori,
            &self.instances.opaque_crystals,
            &self.instances.translucent_spheres,
            &self.instances.translucent_capsules,
            &self.opaque_surface_vertices,
            &self.opaque_surface_indices,
            &self.membrane_vertices,
            &self.membrane_indices,
            self.membrane_version,
        );

        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<CytoGpuResources>() else {
            return;
        };
        let clip = info.clip_rect_in_pixels();
        if clip.width_px <= 0 || clip.height_px <= 0 {
            return;
        }
        render_pass.set_scissor_rect(
            clip.left_px.max(0) as u32,
            clip.top_px.max(0) as u32,
            clip.width_px as u32,
            clip.height_px as u32,
        );
        render_pass.set_pipeline(&res.blit_pipeline);
        render_pass.set_bind_group(0, &res.blit_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

#[allow(clippy::too_many_arguments)]
fn save_offscreen_snapshot_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: &mut CytoGpuResources,
    world: &crate::physics::IntracellularWorld,
    cam: &OrbitCamera3D,
    cutaway_mode_id: f32,
    microscopy_mode_id: f32,
    slice_z_um: f32,
    out_path: &std::path::Path,
    w: u32,
    h: u32,
) -> Result<(), String> {
    use crate::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    let mut scene = Scene3DFrame::default();
    let mut mem_cache = MembraneMeshCache::default();
    assemble_scene_3d(world, None, &mut scene);
    mem_cache.update_if_needed(world);

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    res.render_scene_offscreen(
        device,
        queue,
        &mut enc,
        [w, h],
        cam,
        w as f32 / h as f32,
        cutaway_mode_id,
        world.sim_time_s as f32,
        microscopy_mode_id,
        slice_z_um,
        &scene.opaque_spheres,
        &scene.opaque_capsules,
        &scene.opaque_mitos,
        &scene.opaque_chloros,
        &scene.opaque_tori,
        &scene.opaque_crystals,
        &scene.translucent_spheres,
        &scene.translucent_capsules,
        &mem_cache.opaque_vertices,
        &mem_cache.opaque_indices,
        &mem_cache.vertices,
        &mem_cache.indices,
        mem_cache.version,
    );
    queue.submit(Some(enc.finish()));

    write_offscreen_color_png(device, queue, res, out_path, w, h)
}

fn write_offscreen_color_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: &CytoGpuResources,
    out_path: &std::path::Path,
    w: u32,
    h: u32,
) -> Result<(), String> {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let bytes_per_row_unpadded = w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = ((bytes_per_row_unpadded + align - 1) / align) * align;
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cyto_snapshot_readback"),
        size: (padded_bytes_per_row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &res.offscreen_color_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback_buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(enc.finish()));

    let slice = readback_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("readback recv error: {e}"))?
        .map_err(|e| format!("buffer map failed: {e}"))?;

    let mapped = slice.get_mapped_range();
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for row in 0..h as usize {
        let start = row * padded_bytes_per_row as usize;
        rgba.extend_from_slice(&mapped[start..start + bytes_per_row_unpadded as usize]);
    }
    drop(mapped);
    readback_buf.unmap();

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let file = std::fs::File::create(out_path).map_err(|e| e.to_string())?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&rgba).map_err(|e| e.to_string())?;
    Ok(())
}

/// Runs a real hardware `wgpu` offscreen 3D rendering benchmark across all 32 lineages
/// (PC `1280x720` and Android `0.85x` `1088x612`) and optionally saves PNG snapshots.
pub fn run_offscreen_gpu_benchmark(
    snapshot_out: Option<&std::path::Path>,
    snapshot_all_dir: Option<&std::path::Path>,
) -> Result<(), String> {
    use crate::cell_cycle::CellCycleStage;
    use crate::palette::{CellType, ImmuneCellSubtype};
    use crate::physics::IntracellularWorld;
    use crate::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No wgpu hardware GPU adapter found".to_string())?;

    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("cyto_headless_gpu_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: Default::default(),
        },
        None,
    ))
    .map_err(|e| format!("request_device failed: {e}"))?;

    println!(
        "=== CRV Science Cell Atlas v1.7.0 Hardware WGPU 3D Benchmark (4x MSAA) ===\nAdapter: {} ({:?})",
        info.name, info.backend
    );

    let mut res = CytoGpuResources::new(&device, OFFSCREEN_COLOR_FORMAT);
    let cam = OrbitCamera3D::default();
    let mut scene = Scene3DFrame::default();
    let mut mem_cache = MembraneMeshCache::default();

    for (prof_label, target_px) in [
        ("PC 1280x720 (1.0x)", [1280u32, 720]),
        ("Android 1088x612 (0.85x)", [1088u32, 612]),
    ] {
        println!("\nRender Target: {prof_label}");
        let mut total_ms = 0.0_f64;
        let frames_per_lineage = 30u32;
        for &ct in &CellType::ALL {
            let mut world = IntracellularWorld::new_with_type(42, ct);
            let stage = if ct.is_post_mitotic_g0() || ct.is_prokaryote() {
                CellCycleStage::G0Quiescence
            } else {
                CellCycleStage::Metaphase
            };
            world.set_cell_cycle_stage(stage);
            world.step_physics(0.02);
            assemble_scene_3d(&world, None, &mut scene);
            mem_cache.update_if_needed(&world);

            let aspect = target_px[0] as f32 / target_px[1] as f32;
            let mut warmup_enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            res.render_scene_offscreen(
                &device,
                &queue,
                &mut warmup_enc,
                target_px,
                &cam,
                aspect,
                0.0,
                world.sim_time_s as f32,
                0.0,
                0.0,
                &scene.opaque_spheres,
                &scene.opaque_capsules,
                &scene.opaque_mitos,
                &scene.opaque_chloros,
                &scene.opaque_tori,
                &scene.opaque_crystals,
                &scene.translucent_spheres,
                &scene.translucent_capsules,
                &mem_cache.opaque_vertices,
                &mem_cache.opaque_indices,
                &mem_cache.vertices,
                &mem_cache.indices,
                mem_cache.version,
            );
            queue.submit(Some(warmup_enc.finish()));
            device.poll(wgpu::Maintain::Wait);

            let t0 = std::time::Instant::now();
            for _ in 0..frames_per_lineage {
                let mut enc =
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
                res.render_scene_offscreen(
                    &device,
                    &queue,
                    &mut enc,
                    target_px,
                    &cam,
                    aspect,
                    0.0,
                    world.sim_time_s as f32,
                    0.0,
                    0.0,
                    &scene.opaque_spheres,
                    &scene.opaque_capsules,
                    &scene.opaque_mitos,
                    &scene.opaque_chloros,
                    &scene.opaque_tori,
                    &scene.opaque_crystals,
                    &scene.translucent_spheres,
                    &scene.translucent_capsules,
                    &mem_cache.opaque_vertices,
                    &mem_cache.opaque_indices,
                    &mem_cache.vertices,
                    &mem_cache.indices,
                    mem_cache.version,
                );
                queue.submit(Some(enc.finish()));
                device.poll(wgpu::Maintain::Wait);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ms_per_frame = ms / frames_per_lineage as f64;
            total_ms += ms;
            println!(
                "  {:<12} | {:<9} | {:>5} inst | {:>5.2} ms/frame ({:>6.0} eq GPU FPS)",
                ct.short_label(),
                stage.short_code(),
                scene.total_gpu_instances(),
                ms_per_frame,
                1000.0 / ms_per_frame.max(1e-4)
            );
        }
        let avg_ms = total_ms / (frames_per_lineage as f64 * CellType::ALL.len() as f64);
        println!(
            "  => Average: {:.2} ms/frame ({:.0} eq GPU FPS)",
            avg_ms,
            1000.0 / avg_ms.max(1e-4)
        );
    }

    if let Some(out_path) = snapshot_out {
        let mut world = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
        world.set_cell_cycle_stage(CellCycleStage::Metaphase);
        world.step_physics(0.02);
        save_offscreen_snapshot_png(&device, &queue, &mut res, &world, &cam, 0.0, 0.0, 0.0, out_path, 1280, 720)?;
        println!("Saved hardware WGPU 3D snapshot -> {}", out_path.display());
    }

    if let Some(out_dir) = snapshot_all_dir {
        std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
        let suite: [(&str, CellType, ImmuneCellSubtype, CellCycleStage, f32, f32, f32, f32, f32); 62] = [
            ("animal_g1.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 32.0, 0.55, 0.0, 0.0, 0.0),
            ("animal_metaphase.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Metaphase, 35.0, 0.55, 0.0, 0.0, 0.0),
            ("plant_g1.png", CellType::PlantParenchyma, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 32.0, 0.68, 0.0, 0.0, 0.0),
            ("yeast_g2.png", CellType::FungalBuddingYeast, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G2Preparation, 28.0, 0.55, 0.0, 0.0, 0.0),
            ("amoeba_g1.png", CellType::ProtistAmoebaProteus, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 32.0, 0.55, 0.0, 0.0, 0.0),
            ("neuron_g0.png", CellType::MammalianNeuron, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 31.0, 0.80, 0.0, 0.0, 0.0),
            ("paramecium_g1.png", CellType::CiliateParamecium, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 28.5, 0.55, 0.0, 0.0, 0.0),
            ("tgondii_g1.png", CellType::ApicomplexanTachyzoite, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 26.5, 0.55, 0.0, 0.0, 0.0),
            ("09_plant_plasmolysis.png", CellType::PlantParenchyma, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 32.0, 0.08, 0.0, 0.0, 0.0),
            ("10_animal_confocal.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 32.0, 0.55, 1.0, 0.0, 0.0),
            ("11_animal_cryo_em.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 32.0, 0.55, 2.0, 0.0, 0.0),
            ("12_animal_z_slice.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 32.0, 0.55, 0.0, 3.0, -0.4),
            ("13_amoeba_cytokinesis.png", CellType::ProtistAmoebaProteus, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Cytokinesis, 30.0, 0.65, 0.0, 0.0, 0.0),
            ("14_animal_meiosis_metaphase.png", CellType::AnimalMeiosis, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Metaphase, 35.5, 0.75, 0.0, 0.0, 0.0),
            ("15_animal_meiosis_cytokinesis.png", CellType::AnimalMeiosis, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Cytokinesis, 31.5, 0.75, 0.0, 0.0, 0.0),
            ("16_animal_meiosis_movement.png", CellType::AnimalMeiosis, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 35.0, 0.75, 0.0, 0.0, 0.0),
            ("17_animal_somatic_movement.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 33.5, 0.65, 0.0, 0.0, 0.0),
            ("18_immune_neutrophil_g1.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::Neutrophil, CellCycleStage::G1Growth, 33.5, 0.85, 0.0, 0.0, 0.0),
            ("19_immune_dendritic_movement.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::DendriticCell, CellCycleStage::Movement, 39.5, 0.65, 0.0, 0.0, 0.0),
            ("20_immune_plasma_cell.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::PlasmaCell, CellCycleStage::G0Quiescence, 34.0, 0.85, 0.0, 0.0, 0.0),
            ("21_organelle_closeup_golgi.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 13.5, 0.55, 0.0, 0.0, 0.0),
            ("22_immune_macrophage_phagocytosis.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::Macrophage, CellCycleStage::G1Growth, 34.0, 0.75, 0.0, 0.0, 0.0),
            ("23_immune_ctl_synapse.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::CytotoxicTCell, CellCycleStage::G1Growth, 34.0, 0.85, 0.0, 0.0, 0.0),
            ("24_immune_mast_degranulation.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::MastCell, CellCycleStage::G1Growth, 34.5, 0.88, 0.0, 0.0, 0.0),
            ("25_immune_memory_b_antigen.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::MemoryBCell, CellCycleStage::G1Growth, 34.5, 0.78, 0.0, 0.0, 0.0),
            ("26_plant_phragmoplast_cytokinesis.png", CellType::PlantParenchyma, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Cytokinesis, 32.0, 0.68, 0.0, 0.0, 0.0),
            ("27_tgondii_endodyogeny.png", CellType::ApicomplexanTachyzoite, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Cytokinesis, 26.5, 0.55, 0.0, 0.0, 0.0),
            ("28_osteocyte_lacuna.png", CellType::Osteocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 32.0, 0.75, 0.0, 0.0, 0.0),
            ("29_skeletal_myocyte_sarcomeres.png", CellType::SkeletalMyocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 31.0, 0.75, 0.0, 0.0, 0.0),
            ("30_intestinal_enterocyte_villi.png", CellType::IntestinalEnterocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 38.0, 0.75, 0.0, 0.0, 0.0),
            ("31_alveolar_pneumocyte_gas_exchange.png", CellType::AlveolarPneumocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 33.5, 0.75, 0.0, 0.0, 0.0),
            ("32_cnidocyte_armed.png", CellType::CnidarianCnidocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 34.0, 0.45, 0.0, 0.0, 0.0),
            ("33_cnidocyte_triggered_fire.png", CellType::CnidarianCnidocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 58.5, 0.96, 0.0, 0.0, 0.0),
            ("34_erythrocyte_g0.png", CellType::Erythrocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 16.5, 0.55, 0.0, 0.0, 0.0),
            ("35_erythrocyte_env.png", CellType::Erythrocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 31.0, 0.65, 0.0, 0.0, 0.0),
            ("36_animal_final_cytokinesis.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::FinalCytokinesis, 34.0, 0.60, 0.0, 0.0, 0.0),
            ("37_enterocyte_env.png", CellType::IntestinalEnterocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 42.0, 0.78, 0.0, 0.0, 0.0),
            ("38_alveolae_env.png", CellType::AlveolarPneumocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 40.0, 0.78, 0.0, 0.0, 0.0),
            ("39_neuron_env.png", CellType::MammalianNeuron, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 38.0, 0.80, 0.0, 0.0, 0.0),
            ("40_neuron_movement.png", CellType::MammalianNeuron, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 35.0, 0.80, 0.0, 0.0, 0.0),
            ("41_immune_nk_synapse.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::NkCell, CellCycleStage::G0Quiescence, 33.5, 0.65, 0.0, 0.0, 0.0),
            ("42_photoreceptor.png", CellType::Photoreceptor, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 34.0, 0.72, 0.0, 0.0, 0.0),
            ("43_spermatozoon.png", CellType::Spermatozoon, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 38.5, 0.80, 0.0, 0.0, 0.0),
            ("44_bacterium.png", CellType::Bacterium, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 26.0, 0.70, 0.0, 0.0, 0.0),
            ("45_marine_diatom.png", CellType::MarineDiatom, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 28.0, 0.72, 0.0, 0.0, 0.0),
            ("46_plant_guard_cell.png", CellType::PlantGuardCell, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 35.0, 0.85, 0.0, 0.0, 0.0),
            ("47_dinoflagellate.png", CellType::Dinoflagellate, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 41.0, 0.78, 0.0, 0.0, 0.0),
            ("48_human_oocyte.png", CellType::HumanOocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 39.0, 0.75, 0.0, 0.0, 0.0),
            ("49_reptile_ovum.png", CellType::ReptileOvum, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 33.5, 0.78, 0.0, 0.0, 0.0),
            ("50_cardiomyocyte.png", CellType::Cardiomyocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.72, 0.0, 0.0, 0.0),
            ("51_hepatocyte.png", CellType::Hepatocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.65, 0.0, 0.0, 0.0),
            ("52_pancreatic_beta_triggered.png", CellType::PancreaticBeta, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.78, 0.0, 0.0, 0.0),
            ("53_inner_ear_hair_cell.png", CellType::InnerEarHairCell, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.70, 0.0, 0.0, 0.0),
            ("54_adipocyte_white.png", CellType::Adipocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.25, 0.0, 0.0, 0.0),
            ("55_adipocyte_brown.png", CellType::Adipocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.85, 0.0, 0.0, 0.0),
            ("56_platelet_activated.png", CellType::Platelet, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 0.0, 0.78, 0.0, 0.0, 0.0),
            ("57_cyanobacterium.png", CellType::Cyanobacterium, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.68, 0.0, 0.0, 0.0),
            ("58_archaeon.png", CellType::Archaeon, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.72, 0.0, 0.0, 0.0),
            ("59_euglena.png", CellType::Euglena, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Movement, 0.0, 0.75, 0.0, 0.0, 0.0),
            ("60_human_oocyte_fertilized.png", CellType::HumanOocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.75, 0.0, 0.0, 0.0),
            ("61_reptile_ovum_fertilized.png", CellType::ReptileOvum, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.0, 0.78, 0.0, 0.0, 0.0),
            ("62_platelet_env_clot.png", CellType::Platelet, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 32.0, 0.78, 0.0, 0.0, 0.0),
        ];
        for (fname, ct, imm_sub, stage, dist, turgor, stain_id, cut_id, slice_z) in suite {
            let mut world = IntracellularWorld::new_with_type(42, ct);
            world.params.turgor_pressure_mpa = turgor;
            if ct == CellType::ImmuneLeukocyte {
                world.set_immune_subtype(imm_sub);
            }
            world.set_cell_cycle_stage(stage);
            let is_triggered = matches!(
                fname,
                "33_cnidocyte_triggered_fire.png"
                    | "52_pancreatic_beta_triggered.png"
                    | "56_platelet_activated.png"
                    | "60_human_oocyte_fertilized.png"
                    | "61_reptile_ovum_fertilized.png"
            );
            if fname == "33_cnidocyte_triggered_fire.png" {
                world.trigger_cnidocyte_discharge();
            } else if is_triggered {
                world.trigger_lineage_action();
            }
            let warmup = if fname == "33_cnidocyte_triggered_fire.png" {
                24
            } else if fname == "60_human_oocyte_fertilized.png" {
                10
            } else if is_triggered {
                22
            } else if turgor < 0.20 {
                48
            } else {
                8
            };
            for _ in 0..warmup {
                world.step_physics(0.05);
            }
            let mut suite_cam = OrbitCamera3D::default();
            if dist <= 0.0 {
                suite_cam.apply_lineage_preset(ct, imm_sub);
            } else {
                suite_cam.distance_um = dist;
            }
            if fname == "21_organelle_closeup_golgi.png" {
                suite_cam.apply_preset("golgi");
            } else if fname == "33_cnidocyte_triggered_fire.png" {
                suite_cam.target_um.y = 7.4;
            } else if fname == "41_immune_nk_synapse.png" {
                suite_cam.target_um = glam::Vec3::new(3.2, 0.0, 0.0);
            } else if fname == "43_spermatozoon.png" {
                suite_cam.target_um = glam::Vec3::new(5.0, 0.0, 0.0);
            } else if fname == "46_plant_guard_cell.png" {
                suite_cam.yaw_rad = 0.22;
                suite_cam.pitch_rad = 0.20;
                suite_cam.distance_um = 40.0;
                suite_cam.target_um = glam::Vec3::new(7.4, 0.0, 0.0);
            }
            let p = out_dir.join(fname);
            save_offscreen_snapshot_png(&device, &queue, &mut res, &world, &suite_cam, cut_id, stain_id, slice_z, &p, 1280, 720)?;
            println!("Saved hardware WGPU 3D snapshot -> {}", p.display());
        }
    }

    Ok(())
}

/// Renders high-resolution raw hardware WGPU 3D assets (`1024x1024` icon/hero cuts and
/// `1920x1080` 16:9 showcase scenes) for the Android Play Store graphics pipeline.
pub fn render_play_store_assets(out_dir: &std::path::Path) -> Result<(), String> {
    use crate::cell_cycle::CellCycleStage;
    use crate::palette::{CellType, ImmuneCellSubtype};
    use crate::physics::IntracellularWorld;

    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))
    .ok_or_else(|| "No hardware/WGPU adapter available for Play Store asset rendering".to_string())?;

    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("cyto_hearth_store_assets_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| format!("Failed to open WGPU device: {e}"))?;

    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut res = CytoGpuResources::new(&device, format);

    // 1. Hero 1024x1024 icon & feature graphic subjects
    // Icon: whole intact translucent animal cell framed with full membrane cleanly inside the canvas
    let mut icon_world = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
    icon_world.set_cell_cycle_stage(CellCycleStage::G1Growth);
    for _ in 0..10 {
        icon_world.step_physics(0.04);
    }
    let mut icon_cam = OrbitCamera3D::default();
    icon_cam.yaw_rad = 0.48;
    icon_cam.pitch_rad = 0.28;
    icon_cam.distance_um = 33.5;
    save_offscreen_snapshot_png(
        &device,
        &queue,
        &mut res,
        &icon_world,
        &icon_cam,
        2.0,
        0.0,
        0.0,
        &out_dir.join("icon_cell_1024.png"),
        1024,
        1024,
    )?;

    let mut feat_world = IntracellularWorld::new_with_type(42, CellType::CnidarianCnidocyte);
    feat_world.set_cell_cycle_stage(CellCycleStage::G0Quiescence);
    feat_world.params.turgor_pressure_mpa = 0.88;
    feat_world.trigger_cnidocyte_discharge();
    for _ in 0..18 {
        feat_world.step_physics(0.05);
    }
    let mut feat_cam = OrbitCamera3D::default();
    feat_cam.yaw_rad = 0.72;
    feat_cam.pitch_rad = 0.24;
    feat_cam.distance_um = 46.0;
    feat_cam.target_um.y = 5.4;
    save_offscreen_snapshot_png(
        &device,
        &queue,
        &mut res,
        &feat_world,
        &feat_cam,
        0.0,
        0.0,
        0.0,
        &out_dir.join("feature_cell_1024.png"),
        1024,
        1024,
    )?;

    // 2. Ten crisp 1920x1080 (exact 16:9) showcase frames across v1.7.0 CRV Science Cell Atlas scenes
    #[allow(clippy::type_complexity)]
    let shots: [(
        &str,
        CellType,
        ImmuneCellSubtype,
        CellCycleStage,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
        bool,
    ); 10] = [
        ("raw_01_animal_cutaway.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 0.56, 0.34, 31.5, 0.65, 0.0, 0.0, 0.0, false),
        ("raw_02_cnidocyte_fire.png", CellType::CnidarianCnidocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G0Quiescence, 0.68, 0.24, 52.0, 0.94, 0.0, 0.0, 6.8, true),
        ("raw_03_neuron_env.png", CellType::MammalianNeuron, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 0.62, 0.26, 42.0, 0.85, 0.0, 0.0, 0.0, false),
        ("raw_04_immune_nk_synapse.png", CellType::ImmuneLeukocyte, ImmuneCellSubtype::NkCell, CellCycleStage::G0Quiescence, 0.56, 0.28, 33.0, 0.82, 0.0, 0.0, 0.0, false),
        ("raw_05_enterocyte_env.png", CellType::IntestinalEnterocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 0.45, 0.22, 42.0, 0.80, 0.0, 0.0, 0.0, false),
        ("raw_06_alveolar_env.png", CellType::AlveolarPneumocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 0.55, 0.26, 42.0, 0.82, 0.0, 0.0, 0.0, false),
        ("raw_07_erythrocyte_env.png", CellType::Erythrocyte, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Environment, 0.50, 0.26, 34.0, 0.62, 0.0, 2.0, 0.0, false),
        ("raw_08_final_cytokinesis.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::FinalCytokinesis, 0.48, 0.24, 44.0, 0.65, 0.0, 0.0, 0.0, false),
        ("raw_09_plant_vacuole.png", CellType::PlantParenchyma, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::G1Growth, 0.54, 0.34, 33.5, 0.72, 0.0, 0.0, 0.0, false),
        ("raw_10_confocal_metaphase.png", CellType::AnimalSomatic, ImmuneCellSubtype::HscStemProgenitor, CellCycleStage::Metaphase, 0.36, 0.26, 32.0, 0.65, 1.0, 0.0, 0.0, false),
    ];

    for (fname, ct, imm_sub, stage, yaw, pitch, dist, turgor, stain_id, cut_id, target_y, fire_cnido) in shots {
        let mut world = IntracellularWorld::new_with_type(42, ct);
        world.params.turgor_pressure_mpa = turgor;
        if ct == CellType::ImmuneLeukocyte {
            world.set_immune_subtype(imm_sub);
        }
        world.set_cell_cycle_stage(stage);
        if fire_cnido {
            world.trigger_cnidocyte_discharge();
        }
        let steps = if fire_cnido { 22 } else { 10 };
        for _ in 0..steps {
            world.step_physics(0.05);
        }
        let mut cam = OrbitCamera3D::default();
        cam.yaw_rad = yaw;
        cam.pitch_rad = pitch;
        cam.distance_um = dist;
        cam.target_um.y = target_y;
        let path = out_dir.join(fname);
        save_offscreen_snapshot_png(&device, &queue, &mut res, &world, &cam, cut_id, stain_id, 0.0, &path, 1920, 1080)?;
        println!("Rendered Play Store raw asset -> {}", path.display());
    }

    Ok(())
}

/// Renders crisp offscreen WGPU 3D + egui UI screenshots of the intro radial menus
/// (`01_intro_cell_atlas_radial.png` and `02_tools_radial_menu.png`) at `1460x900`.
pub fn render_ui_menu_snapshots(out_dir: &std::path::Path) -> Result<(), String> {
    use crate::cell_cycle::CellCycleStage;
    use crate::palette::{CellType, ImmuneCellSubtype};
    use crate::physics::IntracellularWorld;
    use crate::radial_menu::{draw_cell_atlas_radial, draw_tools_radial, RadialAtlasView, RadialCategory};
    use crate::renderer::{assemble_scene_3d, MembraneMeshCache, Scene3DFrame};

    std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok_or_else(|| "No compatible WGPU adapter found for UI menu snapshot rendering".to_string())?;
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("cyto_hearth_ui_snapshot_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .map_err(|e| format!("Failed to open WGPU device: {e}"))?;

    let mut res = CytoGpuResources::new(&device, OFFSCREEN_COLOR_FORMAT);
    let mut egui_renderer = egui_wgpu::Renderer::new(&device, OFFSCREEN_COLOR_FORMAT, None, 1, false);

    let mut world = IntracellularWorld::new_with_type(42, CellType::AnimalSomatic);
    world.set_cell_cycle_stage(CellCycleStage::G1Growth);
    for _ in 0..10 {
        world.step_physics(0.04);
    }
    let mut cam = OrbitCamera3D::default();
    cam.yaw_rad = 0.56;
    cam.pitch_rad = 0.34;
    cam.distance_um = 31.5;

    let mut scene = Scene3DFrame::default();
    let mut mem_cache = MembraneMeshCache::default();
    assemble_scene_3d(&world, None, &mut scene);
    mem_cache.update_if_needed(&world);

    let (w, h) = (1460u32, 900u32);
    let screen_desc = ScreenDescriptor {
        size_in_pixels: [w, h],
        pixels_per_point: 1.0,
    };

    let render_overlay = |out_name: &str,
                          res: &mut CytoGpuResources,
                          egui_renderer: &mut egui_wgpu::Renderer,
                          scene_override: Option<&Scene3DFrame>,
                          use_empty_meshes: bool,
                          cam_override: Option<&OrbitCamera3D>,
                          build_ui: &dyn Fn(&egui::Context)|
     -> Result<(), String> {
        let egui_ctx = egui::Context::default();
        crate::gui::apply_high_contrast_visuals(&egui_ctx);
        let mut last_tris = Vec::new();
        let mut pending_free = Vec::new();
        for frame_idx in 0..2 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(w as f32, h as f32),
                )),
                ..Default::default()
            };
            let full_output = egui_ctx.run(raw_input, |ctx| {
                build_ui(ctx);
            });
            for (id, delta) in &full_output.textures_delta.set {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }
            pending_free.extend(full_output.textures_delta.free);
            if frame_idx == 1 {
                last_tris = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
            }
        }
        let tris = last_tris;
        let sc = scene_override.unwrap_or(&scene);
        let active_cam = cam_override.unwrap_or(&cam);
        let empty_v: Vec<crate::renderer::SurfaceVertex> = Vec::new();
        let empty_i: Vec<u32> = Vec::new();

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        res.render_scene_offscreen(
            &device,
            &queue,
            &mut enc,
            [w, h],
            active_cam,
            w as f32 / h as f32,
            if use_empty_meshes { 2.0 } else { 0.0 },
            world.sim_time_s as f32,
            0.0,
            0.0,
            &sc.opaque_spheres,
            &sc.opaque_capsules,
            &sc.opaque_mitos,
            &sc.opaque_chloros,
            &sc.opaque_tori,
            &sc.opaque_crystals,
            &sc.translucent_spheres,
            &sc.translucent_capsules,
            if use_empty_meshes { &empty_v } else { &mem_cache.opaque_vertices },
            if use_empty_meshes { &empty_i } else { &mem_cache.opaque_indices },
            if use_empty_meshes { &empty_v } else { &mem_cache.vertices },
            if use_empty_meshes { &empty_i } else { &mem_cache.indices },
            if use_empty_meshes { 0 } else { mem_cache.version },
        );
        let extra_cmds = egui_renderer.update_buffers(&device, &queue, &mut enc, &tris, &screen_desc);
        {
            let mut rpass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("cyto_egui_overlay_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &res.offscreen_color_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    occlusion_query_set: None,
                    timestamp_writes: None,
                })
                .forget_lifetime();
            egui_renderer.render(&mut rpass, &tris, &screen_desc);
        }
        let mut cmds = extra_cmds;
        cmds.push(enc.finish());
        queue.submit(cmds);

        for id in &pending_free {
            egui_renderer.free_texture(id);
        }

        let out_path = out_dir.join(out_name);
        write_offscreen_color_png(&device, &queue, res, &out_path, w, h)?;
        println!("Rendered UI menu snapshot -> {}", out_path.display());
        Ok(())
    };

    let draw_top_header = |ctx: &egui::Context, atlas_open: bool, tools_open: bool, embryo_open: bool| {
        egui::TopBottomPanel::top("top_menu_bar").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    egui::RichText::new("CRV Science Cell Atlas v1.7")
                        .strong()
                        .color(egui::Color32::from_rgb(56, 189, 248)),
                );
                ui.separator();
                let _ = ui.add(
                    egui::Button::new(
                        egui::RichText::new(if atlas_open { "Close Atlas" } else { "Cell Atlas (32)" })
                            .strong()
                            .color(egui::Color32::WHITE),
                    )
                    .fill(egui::Color32::from_rgb(24, 92, 148))
                    .corner_radius(egui::CornerRadius::same(8)),
                );
                let _ = ui.add(
                    egui::Button::new(
                        egui::RichText::new(if embryo_open { "Embryo [Active]" } else { "Embryo" })
                            .strong()
                            .color(egui::Color32::WHITE),
                    )
                    .fill(if embryo_open {
                        egui::Color32::from_rgb(18, 128, 98)
                    } else {
                        egui::Color32::from_rgb(28, 72, 92)
                    })
                    .stroke(egui::Stroke::new(1.2_f32, egui::Color32::from_rgb(84, 224, 186)))
                    .corner_radius(egui::CornerRadius::same(8)),
                );
                let _ = ui.selectable_label(
                    false,
                    egui::RichText::new("Animal Cell")
                        .strong()
                        .color(egui::Color32::from_rgb(226, 240, 255)),
                );
                ui.separator();
                let _ = ui.button("Pause");
                let _ = ui.add(
                    egui::Button::new(egui::RichText::new("Tools Radial").strong().color(egui::Color32::WHITE))
                        .fill(if tools_open {
                            egui::Color32::from_rgb(92, 64, 156)
                        } else {
                            egui::Color32::from_rgb(44, 56, 82)
                        })
                        .corner_radius(egui::CornerRadius::same(8)),
                );
                let _ = ui.button("Camera");
                let _ = ui.button("File");
            });
        });
    };

    render_overlay(
        "01_intro_cell_atlas_radial.png",
        &mut res,
        &mut egui_renderer,
        None,
        false,
        None,
        &|ctx| {
            draw_top_header(ctx, true, false, false);
            let mut view = RadialAtlasView::Overview;
            let _ = draw_cell_atlas_radial(
                ctx,
                CellType::AnimalSomatic,
                ImmuneCellSubtype::HscStemProgenitor,
                &mut view,
            );
        },
    )?;

    render_overlay(
        "02_category_human_organs_radial.png",
        &mut res,
        &mut egui_renderer,
        None,
        false,
        None,
        &|ctx| {
            draw_top_header(ctx, true, false, false);
            let mut view = RadialAtlasView::Category(RadialCategory::HumanOrgans);
            let _ = draw_cell_atlas_radial(
                ctx,
                CellType::Cardiomyocyte,
                ImmuneCellSubtype::HscStemProgenitor,
                &mut view,
            );
        },
    )?;

    render_overlay(
        "03_tools_radial_menu.png",
        &mut res,
        &mut egui_renderer,
        None,
        false,
        None,
        &|ctx| {
            draw_top_header(ctx, false, true, false);
            let _ = draw_tools_radial(ctx, false, false, false, false, false, true, true, false);
        },
    )?;

    let mut em_cam = OrbitCamera3D::default();
    em_cam.yaw_rad = 0.56;
    em_cam.pitch_rad = 0.34;
    em_cam.distance_um = 27.5;
    em_cam.target_um = glam::Vec3::new(-3.2, 0.0, 0.0);

    for (out_name, strat, div) in [
        ("04_embryo_radial_div16.png", crate::embryo::CleavageStrategy::RadialHoloblastic, 4.0_f32),
        ("05_embryo_discoidal_reptile.png", crate::embryo::CleavageStrategy::DiscoidalMeroblastic, 5.0_f32),
        ("06_embryo_rotational_blastocyst.png", crate::embryo::CleavageStrategy::RotationalHoloblastic, 8.0_f32),
    ] {
        let mut em_scene = Scene3DFrame::default();
        let st = crate::embryo::EmbryoLabState {
            open: true,
            strategy: strat,
            division_progress: div,
            cutaway_half: true,
            ..Default::default()
        };
        crate::embryo::assemble_embryo_scene_3d(&st, &mut em_scene);
        render_overlay(
            out_name,
            &mut res,
            &mut egui_renderer,
            Some(&em_scene),
            true,
            Some(&em_cam),
            &|ctx| {
                draw_top_header(ctx, false, false, true);
                let mut ui_st = crate::embryo::EmbryoLabState {
                    open: true,
                    strategy: strat,
                    division_progress: div,
                    cutaway_half: true,
                    ..Default::default()
                };
                let _ = crate::embryo::draw_embryo_overlay(ctx, &mut ui_st);
            },
        )?;
    }

    Ok(())
}
