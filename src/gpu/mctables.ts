export const CORNERS: [number, number, number][] = Array.from({ length: 8 }, (_, k) => [k & 1, (k >> 1) & 1, (k >> 2) & 1]);

export const EDGES: [number, number][] = [];
for (let a = 0; a < 8; a++)
  for (let b = a + 1; b < 8; b++) {
    const d = a ^ b;
    if (d === 1 || d === 2 || d === 4) EDGES.push([a, b]);
  }

const edgeIndex = (a: number, b: number) => EDGES.findIndex(([p, q]) => (p === a && q === b) || (p === b && q === a));

const FACES: number[][] = [
  [0, 1, 3, 2],
  [4, 5, 7, 6],
  [0, 1, 5, 4],
  [2, 3, 7, 6],
  [0, 2, 6, 4],
  [1, 3, 7, 5],
];

export const MAX_TRIS = 5;
const STRIDE = 3 * MAX_TRIS;

export const buildTables = () => {
  const counts = new Uint32Array(256);
  const tris = new Int32Array(256 * STRIDE).fill(-1);
  for (let c = 0; c < 256; c++) {
    const inside = (k: number) => ((c >> k) & 1) === 1;
    const segs: [number, number][] = [];
    for (const f of FACES) {
      const crossed: number[] = [];
      for (let i = 0; i < 4; i++) {
        const a = f[i], b = f[(i + 1) % 4];
        if (inside(a) !== inside(b)) crossed.push(i);
      }
      if (crossed.length === 2) {
        segs.push([edgeIndex(f[crossed[0]], f[(crossed[0] + 1) % 4]), edgeIndex(f[crossed[1]], f[(crossed[1] + 1) % 4])]);
      } else if (crossed.length === 4) {
        for (let i = 0; i < 4; i++) {
          if (!inside(f[i])) continue;
          const prev = edgeIndex(f[(i + 3) % 4], f[i]);
          const next = edgeIndex(f[i], f[(i + 1) % 4]);
          segs.push([prev, next]);
        }
      }
    }
    const used = new Array(segs.length).fill(false);
    let t = 0;
    for (let s = 0; s < segs.length; s++) {
      if (used[s]) continue;
      used[s] = true;
      const loop = [segs[s][0], segs[s][1]];
      for (;;) {
        const tail = loop[loop.length - 1];
        const k = segs.findIndex((g, i) => !used[i] && (g[0] === tail || g[1] === tail));
        if (k < 0) break;
        used[k] = true;
        const nxt = segs[k][0] === tail ? segs[k][1] : segs[k][0];
        if (nxt === loop[0]) break;
        loop.push(nxt);
      }
      for (let i = 1; i + 1 < loop.length; i++) {
        tris[c * STRIDE + 3 * t] = loop[0];
        tris[c * STRIDE + 3 * t + 1] = loop[i];
        tris[c * STRIDE + 3 * t + 2] = loop[i + 1];
        t++;
      }
    }
    counts[c] = t;
  }
  return { counts, tris };
};

export const extractCPU = (field: (x: number, y: number, z: number) => number, n: number, iso: number) => {
  const { counts, tris } = buildTables();
  const out: number[] = [];
  const v = (i: number, j: number, k: number) => field(i, j, k);
  for (let k = 0; k < n - 1; k++)
    for (let j = 0; j < n - 1; j++)
      for (let i = 0; i < n - 1; i++) {
        const vals = CORNERS.map(([x, y, z]) => v(i + x, j + y, k + z));
        let c = 0;
        vals.forEach((f, q) => (c |= f > iso ? 1 << q : 0));
        for (let t = 0; t < 3 * counts[c]; t++) {
          const [a, b] = EDGES[tris[c * STRIDE + t]];
          const s = (iso - vals[a]) / (vals[b] - vals[a]);
          for (let d = 0; d < 3; d++) out.push([i, j, k][d] + CORNERS[a][d] + s * (CORNERS[b][d] - CORNERS[a][d]));
        }
      }
  return out;
};
