struct Grid {
  origin: vec4f,
  dims: vec4u,
  params: vec4u,
};

@group(0) @binding(0) var<uniform> grid: Grid;
@group(0) @binding(1) var<storage, read> shells: array<vec4f>;
@group(0) @binding(2) var<storage, read> prims: array<vec2f>;
@group(0) @binding(3) var<storage, read> coef: array<f32>;
@group(0) @binding(4) var<storage, read> occ: array<f32>;
@group(0) @binding(5) var<storage, read_write> field: array<f32>;

const MAXBF = 160u;
const S3 = 1.7320508075688772;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let idx = gid.x + gid.y * nwg.x * 64u;
  if (idx >= grid.dims.w) { return; }
  let nx = grid.dims.x;
  let ny = grid.dims.y;
  let i = idx % nx;
  let j = (idx / nx) % ny;
  let k = idx / (nx * ny);
  let r = grid.origin.xyz + vec3f(f32(i), f32(j), f32(k)) * grid.origin.w;

  var phi: array<f32, MAXBF>;
  let nbf = grid.params.y;
  for (var m = 0u; m < nbf; m++) { phi[m] = 0.0; }

  for (var s = 0u; s < grid.params.x; s++) {
    let a = shells[2u * s];
    let b = shells[2u * s + 1u];
    let d = r - a.xyz;
    let r2 = dot(d, d);
    let l = u32(a.w);
    let np = u32(b.x);
    let po = u32(b.y);
    let off = u32(b.z);
    var rad = 0.0;
    for (var p = 0u; p < np; p++) {
      let pr = prims[po + p];
      let ar2 = pr.x * r2;
      if (ar2 < 36.0) { rad += pr.y * exp(-ar2); }
    }
    if (rad == 0.0) { continue; }
    if (l == 0u) {
      phi[off] = rad;
    } else if (l == 1u) {
      phi[off] = rad * d.x;
      phi[off + 1u] = rad * d.y;
      phi[off + 2u] = rad * d.z;
    } else {
      phi[off] = rad * d.x * d.x;
      phi[off + 1u] = rad * S3 * d.x * d.y;
      phi[off + 2u] = rad * S3 * d.x * d.z;
      phi[off + 3u] = rad * d.y * d.y;
      phi[off + 4u] = rad * S3 * d.y * d.z;
      phi[off + 5u] = rad * d.z * d.z;
    }
  }

  var v = 0.0;
  if (grid.params.w == 0u) {
    for (var m = 0u; m < nbf; m++) { v += coef[m] * phi[m]; }
  } else {
    for (var c = 0u; c < grid.params.z; c++) {
      var psi = 0.0;
      let base = c * nbf;
      for (var m = 0u; m < nbf; m++) { psi += coef[base + m] * phi[m]; }
      v += occ[c] * psi * psi;
    }
  }
  field[idx] = v;
}
