//! Retained GPU geometry for large, static 2D content.
//!
//! Unlike the immediate batched path, a [`RetainedMesh`] uploads its vertices
//! and 32-bit indices once and issues draw calls directly from immutable GPU
//! buffers on subsequent frames.

use std::{
    cell::RefCell, collections::HashSet, marker::PhantomData, mem::size_of, ops::Range, rc::Rc,
    sync::OnceLock,
};

use miniquad::{
    Backend, BlendFactor, BlendState, BlendValue, BufferId, BufferLayout, BufferSource, BufferType,
    BufferUsage, Equation, PassAction, Pipeline, PipelineParams, RenderPass, ShaderId, ShaderMeta,
    ShaderSource, TextureId, UniformBlockLayout, UniformDesc, UniformType, VertexAttribute,
    VertexFormat,
};

use crate::math::{Mat4, Vec2, Vec4};

/// One vertex in the retained pipeline.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RetainedVertex {
    pub position: [f32; 2],
    pub texcoord: [f32; 2],
    pub color: [f32; 4],
}

#[repr(C)]
struct Uniforms {
    model: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    alpha: f32,
}

const VERTEX: &str = r#"#version 100
attribute vec2 position;
attribute vec2 texcoord;
attribute vec4 color0;

varying lowp vec2 v_uv;
varying lowp vec4 v_color;
varying highp vec2 v_pos_h;
varying highp float v_pos_w;

uniform mat4 Model;
uniform mat4 Projection;
uniform float Alpha;

void main() {
    vec4 world = Model * vec4(position, 0.0, 1.0);
    gl_Position = Projection * world;
    v_pos_h = world.xy;
    v_pos_w = world.w;
    v_uv = texcoord;
    v_color = vec4(color0.rgb, color0.a * Alpha);
}
"#;

const FRAGMENT: &str = r#"#version 100
precision mediump float;

varying lowp vec2 v_uv;
varying lowp vec4 v_color;

uniform sampler2D Texture;

void main() {
    gl_FragColor = v_color * texture2D(Texture, v_uv);
}
"#;

/// Rewrites a `varying ... v_pos;` declaration in `fragment` to perform
/// per-fragment homogeneous division (`v_pos_h / v_pos_w`), preserving accurate
/// screen positions under perspective `Model` matrices in GLSL ES 1.00.
pub fn with_screen_position(fragment: &str) -> String {
    let mut out = String::with_capacity(fragment.len() + 128);
    for line in fragment.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with("varying")
            && trimmed.trim_end_matches(';').split_whitespace().last() == Some("v_pos")
        {
            out.push_str(
                "varying highp vec2 v_pos_h;\n\
                 varying highp float v_pos_w;\n\
                 #define v_pos (v_pos_h / v_pos_w)\n",
            );
        } else {
            out.push_str(line);
        }
    }
    out
}

#[derive(Clone, Copy)]
struct ActivePass {
    pass: Option<RenderPass>,
}

thread_local! {
    static PIPELINE: RefCell<Option<Pipeline>> = const { RefCell::new(None) };
    static ACTIVE_PASS: RefCell<Option<ActivePass>> = const { RefCell::new(None) };
    static REMOVED_MATERIALS: RefCell<Vec<(Pipeline, ShaderId)>> = const { RefCell::new(Vec::new()) };
}

fn retained_pipeline_params() -> PipelineParams {
    PipelineParams {
        color_blend: Some(BlendState::new(
            Equation::Add,
            BlendFactor::Value(BlendValue::SourceAlpha),
            BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
        )),
        alpha_blend: Some(BlendState::new(
            Equation::Add,
            BlendFactor::One,
            BlendFactor::OneMinusValue(BlendValue::SourceAlpha),
        )),
        ..Default::default()
    }
}

fn backend_supports_retained(ctx: &dyn miniquad::RenderingBackend) -> bool {
    let info = ctx.info();
    // GLES2 / WebGL 1 do not guarantee 32-bit index buffer support without extensions.
    matches!(info.backend, Backend::OpenGl)
        && ((!info.gl_version_string.starts_with("OpenGL ES")
            && !info.gl_version_string.starts_with("WebGL 1."))
            || info.glsl_support.v300es)
}

/// Whether the active rendering backend supports retained 32-bit indexed GLSL meshes.
pub fn is_supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| backend_supports_retained(crate::get_quad_context()))
}

fn ensure_pipeline(ctx: &mut dyn miniquad::RenderingBackend) -> Pipeline {
    PIPELINE.with(|slot| {
        if let Some(pipeline) = *slot.borrow() {
            return pipeline;
        }
        let shader = ctx
            .new_shader(
                ShaderSource::Glsl {
                    vertex: VERTEX,
                    fragment: FRAGMENT,
                },
                ShaderMeta {
                    uniforms: UniformBlockLayout {
                        uniforms: vec![
                            UniformDesc::new("Model", UniformType::Mat4),
                            UniformDesc::new("Projection", UniformType::Mat4),
                            UniformDesc::new("Alpha", UniformType::Float1),
                        ],
                    },
                    images: vec!["Texture".to_string()],
                },
            )
            .expect("retained geometry shader");
        let pipeline = ctx.new_pipeline(
            &[BufferLayout {
                stride: size_of::<RetainedVertex>() as i32,
                ..Default::default()
            }],
            &[
                VertexAttribute::new("position", VertexFormat::Float2),
                VertexAttribute::new("texcoord", VertexFormat::Float2),
                VertexAttribute::new("color0", VertexFormat::Float4),
            ],
            shader,
            retained_pipeline_params(),
        );
        *slot.borrow_mut() = Some(pipeline);
        pipeline
    })
}

/// Returns the shared 1x1 opaque white texture for untextured solid geometry.
pub fn white_texture() -> TextureId {
    crate::get_context().gl.white_texture
}

/// Immutable GPU vertex and 32-bit index buffers paired with a texture ID.
///
/// Must be created, drawn, and dropped on the rendering thread; the caller is
/// responsible for keeping the bound texture alive while drawing.
pub struct RetainedMesh {
    vertex_buffer: BufferId,
    index_buffer: BufferId,
    texture: TextureId,
    index_count: i32,
    _render_thread: PhantomData<Rc<()>>,
}

impl RetainedMesh {
    /// Uploads `vertices` and `indices` once. Returns `None` for empty or
    /// out-of-bounds geometry, oversized index counts, or unsupported backends.
    pub fn new(vertices: &[RetainedVertex], indices: &[u32], texture: TextureId) -> Option<Self> {
        if vertices.is_empty()
            || indices.is_empty()
            || indices.len() > i32::MAX as usize / size_of::<u32>()
            || indices.iter().any(|&idx| idx as usize >= vertices.len())
            || !is_supported()
        {
            return None;
        }
        let ctx = crate::get_quad_context();
        let vertex_buffer = ctx.new_buffer(
            BufferType::VertexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(vertices),
        );
        let index_buffer = ctx.new_buffer(
            BufferType::IndexBuffer,
            BufferUsage::Immutable,
            BufferSource::slice(indices),
        );
        Some(Self {
            vertex_buffer,
            index_buffer,
            texture,
            index_count: indices.len() as i32,
            _render_thread: PhantomData,
        })
    }
}

impl Drop for RetainedMesh {
    fn drop(&mut self) {
        let Some(ctx) = crate::try_get_quad_context() else {
            return;
        };
        end_pass_if_active(ctx);
        ctx.delete_buffer(self.index_buffer);
        ctx.delete_buffer(self.vertex_buffer);
    }
}

/// A retained pipeline with a custom fragment shader and uniform block.
///
/// Cloning shares the underlying GPU pipeline while deep-copying uniform data.
pub struct RetainedMaterial {
    gpu: Rc<MaterialGpu>,
    uniform_data: RefCell<Vec<f32>>,
    offsets: Vec<(String, usize, UniformType)>,
    textures: Vec<TextureId>,
}

struct MaterialGpu {
    pipeline: Pipeline,
    shader: ShaderId,
}

impl Drop for MaterialGpu {
    fn drop(&mut self) {
        let _ = REMOVED_MATERIALS.try_with(|removed| {
            removed.borrow_mut().push((self.pipeline, self.shader));
        });
    }
}

impl Clone for RetainedMaterial {
    fn clone(&self) -> Self {
        Self {
            gpu: Rc::clone(&self.gpu),
            uniform_data: RefCell::new(self.uniform_data.borrow().clone()),
            offsets: self.offsets.clone(),
            textures: self.textures.clone(),
        }
    }
}

impl RetainedMaterial {
    /// Builds a retained material for the fixed [`RetainedVertex`] layout.
    ///
    /// Custom non-array `Float1`, `Float2`, `Float4`, and `Mat4` uniforms are
    /// appended after `Model`, `Projection`, and `Alpha`; `textures` are bound
    /// after `Texture`.
    pub fn new(
        fragment: &str,
        uniforms: &[UniformDesc],
        textures: &[(String, TextureId)],
    ) -> Option<Self> {
        let mut names = HashSet::from(["Model", "Projection", "Alpha", "Texture"]);
        for uniform in uniforms {
            if uniform.array_count != 1
                || !matches!(
                    uniform.uniform_type,
                    UniformType::Float1
                        | UniformType::Float2
                        | UniformType::Float4
                        | UniformType::Mat4
                )
                || !names.insert(uniform.name.as_str())
            {
                return None;
            }
        }
        if textures
            .iter()
            .any(|(name, _)| !names.insert(name.as_str()))
            || !is_supported()
        {
            return None;
        }

        let mut all_uniforms = Vec::with_capacity(3 + uniforms.len());
        all_uniforms.push(UniformDesc::new("Model", UniformType::Mat4));
        all_uniforms.push(UniformDesc::new("Projection", UniformType::Mat4));
        all_uniforms.push(UniformDesc::new("Alpha", UniformType::Float1));
        all_uniforms.extend_from_slice(uniforms);

        let mut offsets = Vec::with_capacity(all_uniforms.len());
        let mut size = 0usize;
        for uniform in &all_uniforms {
            offsets.push((uniform.name.clone(), size, uniform.uniform_type));
            size = size.checked_add(uniform.uniform_type.size() / size_of::<f32>())?;
        }
        if size.checked_mul(size_of::<f32>())? > i32::MAX as usize {
            return None;
        }

        let mut images = Vec::with_capacity(1 + textures.len());
        images.push("Texture".to_string());
        images.extend(textures.iter().map(|(name, _)| name.clone()));

        let fragment = with_screen_position(fragment);
        let ctx = crate::get_quad_context();
        let shader = ctx
            .new_shader(
                ShaderSource::Glsl {
                    vertex: VERTEX,
                    fragment: &fragment,
                },
                ShaderMeta {
                    uniforms: UniformBlockLayout {
                        uniforms: all_uniforms,
                    },
                    images,
                },
            )
            .ok()?;

        let pipeline = ctx.new_pipeline(
            &[BufferLayout {
                stride: size_of::<RetainedVertex>() as i32,
                ..Default::default()
            }],
            &[
                VertexAttribute::new("position", VertexFormat::Float2),
                VertexAttribute::new("texcoord", VertexFormat::Float2),
                VertexAttribute::new("color0", VertexFormat::Float4),
            ],
            shader,
            retained_pipeline_params(),
        );

        Some(Self {
            gpu: Rc::new(MaterialGpu { pipeline, shader }),
            uniform_data: RefCell::new(vec![0.; size]),
            offsets,
            textures: textures.iter().map(|(_, tex)| *tex).collect(),
        })
    }

    pub fn set_f32(&self, name: &str, value: f32) {
        self.write(name, UniformType::Float1, &[value]);
    }

    pub fn set_vec2(&self, name: &str, value: Vec2) {
        self.write(name, UniformType::Float2, &value.to_array());
    }

    pub fn set_vec4(&self, name: &str, value: Vec4) {
        self.write(name, UniformType::Float4, &value.to_array());
    }

    pub fn set_mat4(&self, name: &str, value: Mat4) {
        self.write(name, UniformType::Mat4, &value.to_cols_array());
    }

    fn set_fixed(&self, model: Mat4, projection: Mat4, alpha: f32) {
        let mut data = self.uniform_data.borrow_mut();
        data[..16].copy_from_slice(&model.to_cols_array());
        data[16..32].copy_from_slice(&projection.to_cols_array());
        data[32] = alpha;
    }

    fn write(&self, name: &str, expected: UniformType, values: &[f32]) {
        let Some((_, offset, uniform_type)) = self.offsets.iter().find(|(n, _, _)| n == name)
        else {
            return;
        };
        if std::mem::discriminant(uniform_type) != std::mem::discriminant(&expected)
            || uniform_type.size() != std::mem::size_of_val(values)
        {
            return;
        }
        let mut data = self.uniform_data.borrow_mut();
        if let Some(dst) = data.get_mut(*offset..*offset + values.len()) {
            dst.copy_from_slice(values);
        }
    }
}

fn pass_size(ctx: &dyn miniquad::RenderingBackend, pass: Option<RenderPass>) -> (i32, i32) {
    let (width, height) = if let Some(pass) = pass {
        ctx.render_pass_color_attachments(pass)
            .first()
            .copied()
            .map(|tex| {
                let (w, h) = ctx.texture_size(tex);
                (w as f32, h as f32)
            })
            .unwrap_or_else(miniquad::window::screen_size)
    } else {
        miniquad::window::screen_size()
    };
    (width as i32, height as i32)
}

fn begin_pass(ctx: &mut dyn miniquad::RenderingBackend, pass: Option<RenderPass>) -> (i32, i32) {
    let size = pass_size(ctx, pass);
    if let Some(pass) = pass {
        ctx.begin_pass(Some(pass), PassAction::Nothing);
    } else {
        ctx.begin_default_pass(PassAction::Nothing);
    }
    size
}

/// Closes an active retained render pass and reclaims dropped retained materials.
pub(crate) fn end_pass_if_active(ctx: &mut dyn miniquad::RenderingBackend) {
    if ACTIVE_PASS
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten()
        .is_some()
    {
        ctx.end_render_pass();
    }
    let removed = REMOVED_MATERIALS
        .try_with(|queue| std::mem::take(&mut *queue.borrow_mut()))
        .unwrap_or_default();
    for (pipeline, shader) in removed {
        ctx.delete_pipeline(pipeline);
        ctx.delete_shader(shader);
    }
}

/// Draws retained meshes with the built-in retained pipeline.
///
/// When `ranges` is non-empty, each entry restricts the corresponding mesh to a
/// sub-range of indices (`None` skips that mesh).
pub fn draw_meshes_ranges(
    meshes: &[RetainedMesh],
    ranges: &[Option<Range<u32>>],
    model: Mat4,
    alpha: f32,
) {
    draw_meshes_ranges_inner(meshes, ranges, model, alpha, None);
}

/// Draws retained meshes using a custom [`RetainedMaterial`].
pub fn draw_meshes_ranges_with_material(
    meshes: &[RetainedMesh],
    ranges: &[Option<Range<u32>>],
    model: Mat4,
    alpha: f32,
    material: &RetainedMaterial,
) {
    draw_meshes_ranges_inner(meshes, ranges, model, alpha, Some(material));
}

fn draw_meshes_ranges_inner(
    meshes: &[RetainedMesh],
    ranges: &[Option<Range<u32>>],
    model: Mat4,
    alpha: f32,
    material: Option<&RetainedMaterial>,
) {
    if meshes.is_empty() {
        return;
    }

    let mut gl = unsafe { crate::window::get_internal_gl() };
    let pass = gl.quad_gl.get_active_render_pass();
    let scissor = gl.quad_gl.get_scissor();
    let viewport = gl.quad_gl.get_viewport_raw();
    let projection = gl.quad_gl.get_projection_matrix();

    if gl.quad_gl.has_pending_draw_calls() {
        gl.flush();
    }

    let ctx = gl.quad_context;
    let reuse = ACTIVE_PASS.with(|slot| slot.borrow().map(|s| s.pass)) == Some(pass);
    let (width, height) = if reuse {
        pass_size(ctx, pass)
    } else {
        end_pass_if_active(ctx);
        let size = begin_pass(ctx, pass);
        ACTIVE_PASS.with(|slot| *slot.borrow_mut() = Some(ActivePass { pass }));
        size
    };

    let (x, y, w, h) = viewport.unwrap_or((0, 0, width, height));
    ctx.apply_viewport(x, y, w, h);
    if let Some((x, y, w, h)) = scissor {
        ctx.apply_scissor_rect(x, height - (y + h), w, h);
    } else {
        ctx.apply_scissor_rect(0, 0, width, height);
    }

    if let Some(material) = material {
        ctx.apply_pipeline(&material.gpu.pipeline);
        material.set_fixed(model, projection, alpha);
        let data = material.uniform_data.borrow();
        ctx.apply_uniforms_from_bytes(data.as_ptr().cast(), data.len() * size_of::<f32>());
    } else {
        let pipeline = ensure_pipeline(ctx);
        ctx.apply_pipeline(&pipeline);
        let uniforms = Uniforms {
            model: model.to_cols_array_2d(),
            projection: projection.to_cols_array_2d(),
            alpha,
        };
        ctx.apply_uniforms(miniquad::UniformsSource::table(&uniforms));
    }

    let mut material_images = material
        .filter(|m| !m.textures.is_empty())
        .map(|m| Vec::with_capacity(1 + m.textures.len()));
    let mut drawn_calls = 0u32;
    let mut drawn_indices = 0u32;

    for (index, mesh) in meshes.iter().enumerate() {
        let (first, count) = if ranges.is_empty() {
            (0, mesh.index_count)
        } else {
            let Some(range) = ranges.get(index).and_then(|r| r.as_ref()) else {
                continue;
            };
            let start = range.start.min(mesh.index_count as u32);
            let end = range.end.min(mesh.index_count as u32);
            if end <= start {
                continue;
            }
            (start as i32, (end - start) as i32)
        };

        let vbs = std::slice::from_ref(&mesh.vertex_buffer);
        if let (Some(material), Some(images)) = (material, material_images.as_mut()) {
            images.clear();
            images.push(mesh.texture);
            images.extend_from_slice(&material.textures);
            ctx.apply_bindings_from_slice(vbs, mesh.index_buffer, images);
        } else {
            ctx.apply_bindings_from_slice(
                vbs,
                mesh.index_buffer,
                std::slice::from_ref(&mesh.texture),
            );
        }
        ctx.draw(first, count, 1);
        drawn_calls += 1;
        drawn_indices += count as u32;
    }

    gl.quad_gl
        .record_retained_draws(!reuse, drawn_calls, drawn_indices);
}

#[cfg(test)]
mod tests {
    use super::with_screen_position;

    #[test]
    fn rewrites_v_pos_varying_only() {
        let src = "#version 100\nvarying lowp vec2 v_uv;\nvarying highp vec2 v_pos;\nvoid main() { vec2 p = v_pos; }\n";
        let out = with_screen_position(src);
        assert!(out.contains("varying highp vec2 v_pos_h;"));
        assert!(out.contains("varying highp float v_pos_w;"));
        assert!(out.contains("#define v_pos (v_pos_h / v_pos_w)"));
        assert!(out.contains("varying lowp vec2 v_uv;"));
        assert!(!out.contains("varying highp vec2 v_pos;"));
    }
}
