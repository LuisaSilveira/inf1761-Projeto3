
struct Matrix {
  vertex: mat4x4<f32>,       // modelo (mundo) ja composto com a projecao da sombra
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

struct Global {
  projection: mat4x4<f32>,   // mundo -> NDC (projecao * vista da camera)
  cor_sombra: vec4<f32>,     // rgb + alfa (transparencia da sombra)
}
@group(0) @binding(0) var<uniform> global: Global;

struct VertexOutput {
  @builtin(position) clip_position: vec4<f32>,
}

@vertex
fn vs_main (@builtin(instance_index) instance_index: u32,
            @location(0) coord: vec3<f32>) -> VertexOutput {
  let m = matrix[instance_index];
  var out: VertexOutput;
  out.clip_position = global.projection * (m.vertex * vec4<f32>(coord, 1.0));
  return out;
}

@fragment
fn fs_main (in: VertexOutput) -> @location(0) vec4<f32> {
  return global.cor_sombra;
}