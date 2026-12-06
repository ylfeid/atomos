struct Params {
  origin: vec4f,
  dims: vec4u,
  iso: vec4f,
};

struct Vertex {
  p: vec4f,
  n: vec4f,
};

struct Args {
  count: atomic<u32>,
  instances: u32,
  first: u32,
  firstInstance: u32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> field: array<f32>;
@group(0) @binding(2) var<storage, read> counts: array<u32>;
@group(0) @binding(3) var<storage, read> tris: array<i32>;
@group(0) @binding(4) var<storage, read_write> verts: array<Vertex>;
@group(0) @binding(5) var<storage, read_write> args: Args;

const MAX_TRIS = 5u;
const CORNERS = array<vec3u, 8>(
  vec3u(0, 0, 0), vec3u(1, 0, 0), vec3u(0, 1, 0), vec3u(1, 1, 0),
  vec3u(0, 0, 1), vec3u(1, 0, 1), vec3u(0, 1, 1), vec3u(1, 1, 1),
);
const EDGES = array<vec2u, 12>(
  vec2u(0, 1), vec2u(0, 2), vec2u(0, 4), vec2u(1, 3),
  vec2u(1, 5), vec2u(2, 3), vec2u(2, 6), vec2u(3, 7),
  vec2u(4, 5), vec2u(4, 6), vec2u(5, 7), vec2u(6, 7),
);

fn at(i: u32, j: u32, k: u32) -> f32 {
  return P.iso.y * field[i + P.dims.x * (j + P.dims.y * k)];
}

fn grad(c: vec3u) -> vec3f {
  let mx = P.dims.x - 1u;
  let my = P.dims.y - 1u;
  let mz = P.dims.z - 1u;
  return vec3f(
    at(min(c.x + 1u, mx), c.y, c.z) - at(max(c.x, 1u) - 1u, c.y, c.z),
    at(c.x, min(c.y + 1u, my), c.z) - at(c.x, max(c.y, 1u) - 1u, c.z),
    at(c.x, c.y, min(c.z + 1u, mz)) - at(c.x, c.y, max(c.z, 1u) - 1u),
  );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let cx = P.dims.x - 1u;
  let cy = P.dims.y - 1u;
  let cz = P.dims.z - 1u;
  let idx = gid.x + gid.y * nwg.x * 64u;
  if (idx >= cx * cy * cz) { return; }
  let base = vec3u(idx % cx, (idx / cx) % cy, idx / (cx * cy));
  var CORNER = CORNERS;
  var EDGE = EDGES;

  var val: array<f32, 8>;
  var cube = 0u;
  for (var c = 0u; c < 8u; c++) {
    let q = base + CORNER[c];
    val[c] = at(q.x, q.y, q.z);
    if (val[c] > P.iso.x) { cube |= 1u << c; }
  }
  let nt = counts[cube];
  if (nt == 0u) { return; }
  let first = atomicAdd(&args.count, 3u * nt);
  if (first + 3u * nt > P.dims.w) { return; }

  let h = P.origin.w;
  for (var tri = 0u; tri < nt; tri++) {
    var vs: array<Vertex, 3>;
    for (var c = 0u; c < 3u; c++) {
      let e = EDGE[u32(tris[cube * 3u * MAX_TRIS + 3u * tri + c])];
      let fa = val[e.x];
      let fb = val[e.y];
      let s = clamp((P.iso.x - fa) / (fb - fa), 0.0, 1.0);
      let qa = base + CORNER[e.x];
      let qb = base + CORNER[e.y];
      let pos = P.origin.xyz + mix(vec3f(qa), vec3f(qb), s) * h;
      let g = mix(grad(qa), grad(qb), s);
      vs[c] = Vertex(vec4f(pos, P.iso.y), vec4f(-g / max(length(g), 1e-20), 0.0));
    }
    let geo = cross(vs[1].p.xyz - vs[0].p.xyz, vs[2].p.xyz - vs[0].p.xyz);
    let nrm = vs[0].n.xyz + vs[1].n.xyz + vs[2].n.xyz;
    let o = first + 3u * tri;
    if (dot(geo, nrm) < 0.0) {
      verts[o] = vs[0];
      verts[o + 1u] = vs[2];
      verts[o + 2u] = vs[1];
    } else {
      verts[o] = vs[0];
      verts[o + 1u] = vs[1];
      verts[o + 2u] = vs[2];
    }
  }
}

@compute @workgroup_size(1)
fn clampCount() {
  let c = atomicLoad(&args.count);
  atomicStore(&args.count, min(c, P.dims.w));
}
