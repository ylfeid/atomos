struct Params {
  origin: vec4f,
  dims: vec4u,
  range: vec4u,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rec: array<f32>;
@group(0) @binding(2) var<storage, read> atoms: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> esp: array<f32>;

const PI = 3.141592653589793;

fn boys(L: u32, T: f32) -> array<f32, 5> {
  var F: array<f32, 5>;
  let e = exp(-T);
  if (T < 24.0) {
    var term = 1.0 / f32(2u * L + 1u);
    var sum = term;
    for (var k = 1u; k < 120u; k++) {
      term *= 2.0 * T / f32(2u * L + 2u * k + 1u);
      sum += term;
      if (term < sum * 1e-8) { break; }
    }
    F[L] = e * sum;
    for (var n = i32(L) - 1; n >= 0; n--) {
      F[n] = (2.0 * T * F[n + 1] + e) / f32(2 * n + 1);
    }
  } else {
    F[0] = 0.5 * sqrt(PI / T);
    for (var n = 0u; n < L; n++) {
      F[n + 1u] = (f32(2u * n + 1u) * F[n] - e) / (2.0 * T);
    }
  }
  return F;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let idx = gid.x + gid.y * nwg.x * 64u;
  if (idx >= P.dims.w) { return; }
  let nx = P.dims.x;
  let ny = P.dims.y;
  let c = P.origin.xyz + vec3f(f32(idx % nx), f32((idx / nx) % ny), f32(idx / (nx * ny))) * P.origin.w;

  var v = 0.0;
  if (P.range.w == 1u) {
    for (var a = 0u; a < P.range.z; a++) {
      let at = atoms[a];
      v += at.w / max(distance(at.xyz, c), 1e-3);
    }
  }

  var R: array<f32, 250>;
  var o = P.range.x;
  while (o < P.range.y) {
    let X = rec[o] - c.x;
    let Y = rec[o + 1u] - c.y;
    let Z = rec[o + 2u] - c.z;
    let p = rec[o + 3u];
    let L = u32(rec[o + 4u]);
    let nh = u32(rec[o + 5u]);
    let d = o + 8u;
    o += 8u + nh + (8u - (8u + nh) % 8u) % 8u;
    let F = boys(L, p * (X * X + Y * Y + Z * Z));
    if (L == 0u) {
      v += rec[d] * F[0];
      continue;
    }
    let S = L + 1u;
    let S2 = S * S;
    let m2a = -2.0 * p;
    var pw = 1.0;
    for (var k = 0u; k < L; k++) { pw *= m2a; }
    var prev = 0u;
    var cur = 125u;
    R[prev] = pw * F[L];
    for (var n = i32(L) - 1; n >= 0; n--) {
      pw /= m2a;
      R[cur] = pw * F[n];
      let top = L - u32(n);
      for (var s = 1u; s <= top; s++) {
        for (var t = i32(s); t >= 0; t--) {
          for (var u = i32(s) - t; u >= 0; u--) {
            let w = i32(s) - t - u;
            var r = 0.0;
            if (t > 0) {
              r = X * R[prev + u32(t - 1) * S2 + u32(u) * S + u32(w)];
              if (t > 1) { r += f32(t - 1) * R[prev + u32(t - 2) * S2 + u32(u) * S + u32(w)]; }
            } else if (u > 0) {
              r = Y * R[prev + u32(u - 1) * S + u32(w)];
              if (u > 1) { r += f32(u - 1) * R[prev + u32(u - 2) * S + u32(w)]; }
            } else {
              r = Z * R[prev + u32(w - 1)];
              if (w > 1) { r += f32(w - 1) * R[prev + u32(w - 2)]; }
            }
            R[cur + u32(t) * S2 + u32(u) * S + u32(w)] = r;
          }
        }
      }
      let tmp = prev;
      prev = cur;
      cur = tmp;
    }
    var h = 0u;
    for (var n = 0u; n <= L; n++) {
      for (var t = i32(n); t >= 0; t--) {
        for (var u = i32(n) - t; u >= 0; u--) {
          let w = i32(n) - t - u;
          v += rec[d + h] * R[prev + u32(t) * S2 + u32(u) * S + u32(w)];
          h++;
        }
      }
    }
  }
  if (P.range.w == 1u) { esp[idx] = v; } else { esp[idx] += v; }
}
