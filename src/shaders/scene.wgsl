struct Camera {
  viewProj: mat4x4f,
  eye: vec4f,
  light: vec4f,
  surface: vec4f,
  espOrigin: vec4f,
  espDims: vec4u,
};

struct Atom {
  pos: vec4f,
  color: vec4f,
};

struct Bond {
  a: vec4f,
  b: vec4f,
  ca: vec4f,
  cb: vec4f,
};

struct Vertex {
  p: vec4f,
  n: vec4f,
};

@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read> bonds: array<Bond>;
@group(0) @binding(3) var<storage, read> verts: array<Vertex>;
@group(0) @binding(4) var<storage, read> esp: array<f32>;

const COPPER = vec3f(0.93, 0.52, 0.26);
const BLUE = vec3f(0.29, 0.62, 0.93);

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec4f,
};

fn shade(base: vec3f, nIn: vec3f, world: vec3f, front: bool, gloss: f32) -> vec3f {
  var n = normalize(nIn);
  if (!front) { n = -n; }
  let v = normalize(cam.eye.xyz - world);
  let l = normalize(cam.light.xyz);
  let h = normalize(l + v);
  let ndl = max(dot(n, l), 0.0);
  let fill = max(dot(n, normalize(-l + vec3f(0.0, 0.4, 0.0))), 0.0) * 0.22;
  let hemi = mix(vec3f(0.14, 0.14, 0.15), vec3f(0.40, 0.40, 0.42), n.y * 0.5 + 0.5);
  let spec = pow(max(dot(n, h), 0.0), mix(24.0, 90.0, gloss)) * mix(0.15, 0.55, gloss);
  let fres = pow(1.0 - max(dot(n, v), 0.0), 4.0);
  var c = base * (hemi + ndl * 0.85 + fill) + vec3f(spec) + fres * 0.16 * mix(vec3f(1.0), base, 0.5);
  return c / (c + vec3f(0.65)) * 1.55;
}

@vertex
fn vsAtom(@location(0) p: vec3f, @builtin(instance_index) i: u32) -> VSOut {
  let a = atoms[i];
  var o: VSOut;
  o.world = a.pos.xyz + p * a.pos.w;
  o.pos = cam.viewProj * vec4f(o.world, 1.0);
  o.normal = p;
  o.color = a.color;
  return o;
}

@fragment
fn fsAtom(i: VSOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  var c = shade(i.color.rgb, i.normal, i.world, front, 0.8);
  c += vec3f(0.95, 0.62, 0.32) * i.color.a * 0.45;
  return vec4f(c, 1.0);
}

@vertex
fn vsBond(@location(0) p: vec3f, @builtin(instance_index) i: u32) -> VSOut {
  let b = bonds[i];
  let axis = b.b.xyz - b.a.xyz;
  let w = normalize(axis);
  var u = cross(w, vec3f(0.0, 0.0, 1.0));
  if (length(u) < 1e-3) { u = cross(w, vec3f(1.0, 0.0, 0.0)); }
  u = normalize(u);
  let v = cross(w, u);
  var o: VSOut;
  o.world = b.a.xyz + axis * p.z + (u * p.x + v * p.y) * b.a.w;
  o.pos = cam.viewProj * vec4f(o.world, 1.0);
  o.normal = u * p.x + v * p.y;
  o.color = select(b.cb, b.ca, p.z < 0.5);
  return o;
}

@fragment
fn fsBond(i: VSOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  return vec4f(shade(i.color.rgb, i.normal, i.world, front, 0.6), 1.0);
}

fn espAt(r: vec3f) -> f32 {
  let g = (r - cam.espOrigin.xyz) / cam.espOrigin.w;
  let d = vec3i(cam.espDims.xyz) - 1;
  let q = clamp(g, vec3f(0.0), vec3f(d) - 1e-3);
  let b = vec3i(floor(q));
  let f = q - vec3f(b);
  let nx = i32(cam.espDims.x);
  let nxy = nx * i32(cam.espDims.y);
  var v = 0.0;
  for (var c = 0; c < 8; c++) {
    let o = vec3i(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    let w = select(1.0 - f.x, f.x, o.x == 1) * select(1.0 - f.y, f.y, o.y == 1) * select(1.0 - f.z, f.z, o.z == 1);
    let k = b + o;
    v += w * esp[k.x + nx * k.y + nxy * k.z];
  }
  return v;
}

fn diverging(t: f32) -> vec3f {
  let s = clamp(t, -1.0, 1.0);
  let mid = vec3f(0.86, 0.84, 0.80);
  if (s < 0.0) {
    let a = -s;
    return mix(mix(mid, vec3f(1.0, 0.86, 0.56), smoothstep(0.0, 0.35, a)), vec3f(0.86, 0.34, 0.13), smoothstep(0.35, 1.0, a));
  }
  return mix(mix(mid, vec3f(0.62, 0.9, 1.0), smoothstep(0.0, 0.35, s)), vec3f(0.16, 0.5, 0.86), smoothstep(0.35, 1.0, s));
}

@vertex
fn vsSurface(@builtin(vertex_index) k: u32) -> VSOut {
  let v = verts[k];
  var o: VSOut;
  o.world = v.p.xyz;
  o.pos = cam.viewProj * vec4f(v.p.xyz, 1.0);
  o.normal = v.n.xyz;
  let mode = u32(cam.surface.y);
  var c = select(BLUE, COPPER, v.p.w > 0.0);
  if (mode == 1u) { c = vec3f(0.78, 0.78, 0.80); }
  if (mode == 2u) { c = diverging(espAt(v.p.xyz) / cam.surface.z); }
  o.color = vec4f(c, cam.surface.x);
  return o;
}

@fragment
fn fsSurface(i: VSOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let c = shade(i.color.rgb, i.normal, i.world, front, 0.5);
  return vec4f(c * i.color.a, i.color.a);
}
