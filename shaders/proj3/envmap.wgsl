
struct Matrix {
  vertex: mat4x4<f32>,
  normal: mat4x4<f32>,
}
@group(1) @binding(0) var<storage, read> matrix: array<Matrix>;

struct Global {
  projection: mat4x4<f32>,       // mundo -> NDC
  camera_position: vec4<f32>,    // posicao da camera no mundo
  refletividade: f32,            // 1 = espelho perfeito
}
@group(0) @binding(0) var<uniform> global: Global;

struct Material {
  base_color: vec3<f32>,
  opacity: f32,
  specular_color: vec3<f32>,
  shininess: f32,
}
@group(2) @binding(0) var<uniform> material: Material;

@group(3) @binding(0) var env_texture: texture_cube<f32>;
@group(3) @binding(1) var env_sampler: sampler;

struct VertexOutput {
  @builtin(position) clip_position: vec4<f32>,
  @location(0) position: vec3<f32>,   // posicao no mundo
  @location(1) normal: vec3<f32>,     // normal no mundo
}

@vertex
fn vs_main (@builtin(instance_index) instance_index: u32,
            @location(0) coord: vec3<f32>, @location(1) normal: vec3<f32>) -> VertexOutput {
  let m = matrix[instance_index];
  var out: VertexOutput;
  let pworld = m.vertex * vec4<f32>(coord, 1.0);
  out.position = pworld.xyz;
  out.normal = (m.normal * vec4<f32>(normal, 0.0)).xyz;
  out.clip_position = global.projection * pworld;
  return out;
}

@fragment
fn fs_main (in: VertexOutput) -> @location(0) vec4<f32> {
  let n = normalize(in.normal);
  let v = normalize(global.camera_position.xyz - in.position);
  let r = reflect(-v, n);
  let refletido = textureSample(env_texture, env_sampler, r).rgb;
  // mistura a cor refletida com a cor-base do material
  let cor = mix(material.base_color, refletido, global.refletividade);
  return vec4<f32>(cor, 1.0);
}