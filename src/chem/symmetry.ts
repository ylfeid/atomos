import { CART, COMPONENT_NORM, type Atom, type Basis } from './basis.ts';
import { ISOTOPE_MASS } from './elements.ts';
import { mul, mulTN, type Mat } from './linalg.ts';

type V3 = [number, number, number];
type M3 = number[];

const TOL = 1e-2;
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
const unit = (a: V3): V3 => {
  const l = len(a);
  return [a[0] / l, a[1] / l, a[2] / l];
};
const apply = (m: M3, v: V3): V3 => [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
const mmul = (a: M3, b: M3): M3 => {
  const o = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
  return o;
};

export const rotation = (axis: V3, angle: number): M3 => {
  const [x, y, z] = unit(axis);
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  return [t * x * x + c, t * x * y - s * z, t * x * z + s * y, t * x * y + s * z, t * y * y + c, t * y * z - s * x, t * x * z - s * y, t * y * z + s * x, t * z * z + c];
};
export const reflection = (normal: V3): M3 => {
  const n = unit(normal);
  return [1 - 2 * n[0] * n[0], -2 * n[0] * n[1], -2 * n[0] * n[2], -2 * n[1] * n[0], 1 - 2 * n[1] * n[1], -2 * n[1] * n[2], -2 * n[2] * n[0], -2 * n[2] * n[1], 1 - 2 * n[2] * n[2]];
};
const INV: M3 = [-1, 0, 0, 0, -1, 0, 0, 0, -1];
const improper = (axis: V3, angle: number) => mmul(reflection(axis), rotation(axis, angle));

interface Frame {
  com: V3;
  rel: V3[];
  z: number[];
}

const frameOf = (atoms: Atom[]): Frame => {
  const m = atoms.map((a) => ISOTOPE_MASS[a.z]);
  const M = m.reduce((s, x) => s + x, 0);
  const com = [0, 1, 2].map((c) => atoms.reduce((s, a, k) => s + m[k] * a.xyz[c], 0) / M) as V3;
  return { com, rel: atoms.map((a) => [a.xyz[0] - com[0], a.xyz[1] - com[1], a.xyz[2] - com[2]] as V3), z: atoms.map((a) => a.z) };
};

export const permutation = (f: Frame, R: M3, tol = TOL): Int32Array | null => {
  const n = f.rel.length;
  const p = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const q = apply(R, f.rel[i]);
    let hit = -1;
    for (let j = 0; j < n; j++) {
      if (f.z[j] !== f.z[i]) continue;
      if (Math.hypot(q[0] - f.rel[j][0], q[1] - f.rel[j][1], q[2] - f.rel[j][2]) < tol) {
        hit = j;
        break;
      }
    }
    if (hit < 0) return null;
    p[i] = hit;
  }
  return p;
};

const isSym = (f: Frame, R: M3) => permutation(f, R) !== null;

const candidates = (f: Frame): V3[] => {
  const out: V3[] = [];
  const push = (v: V3) => {
    if (len(v) < 1e-6) return;
    const u = unit(v);
    if (u[2] < -1e-9 || (Math.abs(u[2]) < 1e-9 && (u[1] < -1e-9 || (Math.abs(u[1]) < 1e-9 && u[0] < 0)))) for (let k = 0; k < 3; k++) u[k] = -u[k];
    if (!out.some((w) => Math.abs(dot(w, u)) > 1 - 1e-6)) out.push(u);
  };
  for (const e of [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as V3[]) push(e);
  const n = f.rel.length;
  for (let i = 0; i < n; i++) {
    push(f.rel[i]);
    for (let j = 0; j < i; j++) {
      if (f.z[i] !== f.z[j]) continue;
      push([f.rel[i][0] + f.rel[j][0], f.rel[i][1] + f.rel[j][1], f.rel[i][2] + f.rel[j][2]]);
      push([f.rel[i][0] - f.rel[j][0], f.rel[i][1] - f.rel[j][1], f.rel[i][2] - f.rel[j][2]]);
      push(cross(f.rel[i], f.rel[j]));
    }
  }
  return out;
};

export interface PointGroup {
  name: string;
  irreps: string[];
  classes: { label: string; op: M3; size: number }[];
  table: number[][];
  linearAxis?: V3;
}

const isLinear = (f: Frame) => {
  const big = f.rel.reduce((b, r) => (len(r) > len(b) ? r : b), [0, 0, 0] as V3);
  if (len(big) < 1e-6) return null;
  const u = unit(big);
  return f.rel.every((r) => len(cross(r, u)) < TOL) ? u : null;
};

const planeNormal = (f: Frame): V3 | null => {
  for (let i = 0; i < f.rel.length; i++)
    for (let j = 0; j < i; j++) {
      const n = cross(f.rel[i], f.rel[j]);
      if (len(n) < 0.1) continue;
      const u = unit(n);
      if (f.rel.every((r) => Math.abs(dot(r, u)) < TOL)) return u;
    }
  return null;
};

const perp = (u: V3): V3 => unit(Math.abs(u[0]) < 0.9 ? cross(u, [1, 0, 0]) : cross(u, [0, 1, 0]));

export const detect = (atoms: Atom[]): PointGroup => {
  const f = frameOf(atoms);
  const axis = isLinear(f);
  if (axis) {
    const inv = isSym(f, INV);
    return { name: inv ? 'D∞h' : 'C∞v', irreps: [], classes: [], table: [], linearAxis: axis };
  }
  const dirs = candidates(f);
  const inv = isSym(f, INV);
  const axes: { u: V3; n: number }[] = [];
  for (const u of dirs) {
    let best = 0;
    for (const n of [6, 5, 4, 3, 2]) if (isSym(f, rotation(u, (2 * Math.PI) / n))) {
      best = n;
      break;
    }
    if (best) axes.push({ u, n: best });
  }
  const planes = dirs.filter((u) => isSym(f, reflection(u)));
  const nMax = axes.reduce((m, a) => Math.max(m, a.n), 1);
  const c3 = axes.filter((a) => a.n === 3).length;
  const c2 = axes.filter((a) => a.n === 2 || a.n === 4 || a.n === 6).length;
  const flat = planeNormal(f);

  if (c3 >= 4 && !inv) {
    const atomAxis = f.rel.findIndex((r) => len(r) > 0.5 && axes.some((a) => a.n === 3 && Math.abs(dot(unit(r), a.u)) > 1 - 1e-6));
    const others = f.rel.map((r, i) => ({ r, i })).filter(({ r, i }) => i !== atomAxis && f.z[i] === f.z[atomAxis] && len(r) > 0.5);
    const h1 = unit(f.rel[atomAxis]);
    const h2 = unit(others[0].r);
    const s4 = unit([h1[0] + h2[0], h1[1] + h2[1], h1[2] + h2[2]]);
    return {
      name: 'Td',
      irreps: ['A1', 'A2', 'E', 'T1', 'T2'],
      classes: [
        { label: 'E', op: [1, 0, 0, 0, 1, 0, 0, 0, 1], size: 1 },
        { label: 'C3', op: rotation(h1, (2 * Math.PI) / 3), size: 8 },
        { label: 'C2', op: rotation(s4, Math.PI), size: 3 },
        { label: 'S4', op: improper(s4, Math.PI / 2), size: 6 },
        { label: 'σd', op: reflection(cross(h1, h2)), size: 6 },
      ],
      table: [[1, 1, 1, 1, 1], [1, 1, 1, -1, -1], [2, -1, 2, 0, 0], [3, 0, -1, 1, -1], [3, 0, -1, -1, 1]],
    };
  }
  const main = axes.filter((a) => a.n === nMax);
  if (nMax === 6 && inv) {
    const z = main[0].u;
    const ring = f.rel.find((r) => len(r) > 0.5 && Math.abs(dot(r, z)) < TOL)!;
    const c2p = unit(ring);
    const c2pp = apply(rotation(z, Math.PI / 6), c2p);
    return {
      name: 'D6h',
      irreps: ['A1g', 'A2g', 'B1g', 'B2g', 'E1g', 'E2g', 'A1u', 'A2u', 'B1u', 'B2u', 'E1u', 'E2u'],
      classes: [
        { label: 'E', op: [1, 0, 0, 0, 1, 0, 0, 0, 1], size: 1 },
        { label: 'C6', op: rotation(z, Math.PI / 3), size: 2 },
        { label: 'C3', op: rotation(z, (2 * Math.PI) / 3), size: 2 },
        { label: 'C2', op: rotation(z, Math.PI), size: 1 },
        { label: "C2'", op: rotation(c2p, Math.PI), size: 3 },
        { label: "C2''", op: rotation(c2pp, Math.PI), size: 3 },
        { label: 'i', op: INV, size: 1 },
        { label: 'S3', op: improper(z, (2 * Math.PI) / 3), size: 2 },
        { label: 'S6', op: improper(z, Math.PI / 3), size: 2 },
        { label: 'σh', op: reflection(z), size: 1 },
        { label: 'σd', op: reflection(c2p), size: 3 },
        { label: 'σv', op: reflection(c2pp), size: 3 },
      ],
      table: [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, -1, -1, 1, 1, 1, 1, -1, -1],
        [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
        [1, -1, 1, -1, -1, 1, 1, -1, 1, -1, -1, 1],
        [2, 1, -1, -2, 0, 0, 2, 1, -1, -2, 0, 0],
        [2, -1, -1, 2, 0, 0, 2, -1, -1, 2, 0, 0],
        [1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1],
        [1, 1, 1, 1, -1, -1, -1, -1, -1, -1, 1, 1],
        [1, -1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1],
        [1, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1, -1],
        [2, 1, -1, -2, 0, 0, -2, -1, 1, 2, 0, 0],
        [2, -1, -1, 2, 0, 0, -2, 1, 1, -2, 0, 0],
      ],
    };
  }
  if (nMax === 3) {
    const z = main[0].u;
    const off = f.rel.find((r) => len(cross(r, z)) > 0.5)!;
    const vplane = unit(cross(z, off));
    if (planes.some((p) => Math.abs(dot(p, z)) > 1 - 1e-6)) {
      const c2 = unit(cross(z, vplane));
      return {
        name: 'D3h',
        irreps: ["A1'", "A2'", "E'", "A1''", "A2''", "E''"],
        classes: [
          { label: 'E', op: [1, 0, 0, 0, 1, 0, 0, 0, 1], size: 1 },
          { label: 'C3', op: rotation(z, (2 * Math.PI) / 3), size: 2 },
          { label: 'C2', op: rotation(c2, Math.PI), size: 3 },
          { label: 'σh', op: reflection(z), size: 1 },
          { label: 'S3', op: improper(z, (2 * Math.PI) / 3), size: 2 },
          { label: 'σv', op: reflection(vplane), size: 3 },
        ],
        table: [[1, 1, 1, 1, 1, 1], [1, 1, -1, 1, 1, -1], [2, -1, 0, 2, -1, 0], [1, 1, 1, -1, -1, -1], [1, 1, -1, -1, -1, 1], [2, -1, 0, -2, 1, 0]],
      };
    }
    if (isSym(f, reflection(vplane)))
      return {
        name: 'C3v',
        irreps: ['A1', 'A2', 'E'],
        classes: [
          { label: 'E', op: [1, 0, 0, 0, 1, 0, 0, 0, 1], size: 1 },
          { label: 'C3', op: rotation(z, (2 * Math.PI) / 3), size: 2 },
          { label: 'σv', op: reflection(vplane), size: 3 },
        ],
        table: [[1, 1, 1], [1, 1, -1], [2, -1, 0]],
      };
  }
  if (nMax === 2 && c2 >= 3 && inv) {
    const c2axes = axes.filter((a) => a.n === 2).map((a) => a.u);
    const onAxis = (u: V3) => f.rel.filter((r) => len(r) > 0.1 && len(cross(r, u)) < TOL).length;
    let x: V3;
    let z: V3;
    if (flat) {
      x = c2axes.reduce((b, u) => (Math.abs(dot(u, flat)) > Math.abs(dot(b, flat)) ? u : b));
      const rest = c2axes.filter((u) => Math.abs(dot(u, x)) < 0.5);
      z = rest.reduce((b, u) => (onAxis(u) > onAxis(b) ? u : b));
    } else {
      const sorted = [...c2axes].sort((a, b) => onAxis(b) - onAxis(a));
      z = sorted[0];
      x = sorted.find((u) => Math.abs(dot(u, z)) < 0.5)!;
    }
    const y = cross(z, x);
    return {
      name: 'D2h',
      irreps: ['Ag', 'B1g', 'B2g', 'B3g', 'Au', 'B1u', 'B2u', 'B3u'],
      classes: [
        { label: 'E', op: [1, 0, 0, 0, 1, 0, 0, 0, 1], size: 1 },
        { label: 'C2(z)', op: rotation(z, Math.PI), size: 1 },
        { label: 'C2(y)', op: rotation(y, Math.PI), size: 1 },
        { label: 'C2(x)', op: rotation(x, Math.PI), size: 1 },
        { label: 'i', op: INV, size: 1 },
        { label: 'σ(xy)', op: reflection(z), size: 1 },
        { label: 'σ(xz)', op: reflection(y), size: 1 },
        { label: 'σ(yz)', op: reflection(x), size: 1 },
      ],
      table: [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, -1, -1, 1, 1, -1, -1],
        [1, -1, 1, -1, 1, -1, 1, -1],
        [1, -1, -1, 1, 1, -1, -1, 1],
        [1, 1, 1, 1, -1, -1, -1, -1],
        [1, 1, -1, -1, -1, -1, 1, 1],
        [1, -1, 1, -1, -1, 1, -1, 1],
        [1, -1, -1, 1, -1, 1, 1, -1],
      ],
    };
  }
  if (nMax === 2) {
    const z = main[0].u;
    const vp = planes.filter((p) => Math.abs(dot(p, z)) < 1e-6);
    if (vp.length >= 1) {
      const x = flat && Math.abs(dot(flat, z)) < 1e-6 ? flat : vp[0];
      const y = cross(z, x);
      return {
        name: 'C2v',
        irreps: ['A1', 'A2', 'B1', 'B2'],
        classes: [
          { label: 'E', op: [1, 0, 0, 0, 1, 0, 0, 0, 1], size: 1 },
          { label: 'C2', op: rotation(z, Math.PI), size: 1 },
          { label: 'σv(xz)', op: reflection(y), size: 1 },
          { label: "σv'(yz)", op: reflection(x), size: 1 },
        ],
        table: [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]],
      };
    }
    if (planes.some((p) => Math.abs(dot(p, z)) > 1 - 1e-6))
      return {
        name: 'C2h',
        irreps: ['Ag', 'Bg', 'Au', 'Bu'],
        classes: [
          { label: 'E', op: [1, 0, 0, 0, 1, 0, 0, 0, 1], size: 1 },
          { label: 'C2', op: rotation(z, Math.PI), size: 1 },
          { label: 'i', op: INV, size: 1 },
          { label: 'σh', op: reflection(z), size: 1 },
        ],
        table: [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
      };
  }
  const E: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (planes.length > 0) return { name: 'Cs', irreps: ["A'", "A''"], classes: [{ label: 'E', op: E, size: 1 }, { label: 'σh', op: reflection(planes[0]), size: 1 }], table: [[1, 1], [1, -1]] };
  const anyC2 = axes.find((a) => a.n % 2 === 0);
  if (anyC2) return { name: 'C2', irreps: ['A', 'B'], classes: [{ label: 'E', op: E, size: 1 }, { label: 'C2', op: rotation(anyC2.u, Math.PI), size: 1 }], table: [[1, 1], [1, -1]] };
  if (inv) return { name: 'Ci', irreps: ['Ag', 'Au'], classes: [{ label: 'E', op: E, size: 1 }, { label: 'i', op: INV, size: 1 }], table: [[1, 1], [1, -1]] };
  return { name: 'C1', irreps: ['A'], classes: [{ label: 'E', op: E, size: 1 }], table: [[1]] };
};

export const aoRepresentation = (basis: Basis, R: M3, perm: Int32Array): Mat => {
  const n = basis.nbf;
  const T = new Float64Array(n * n);
  const shellOf = new Map<string, number>();
  basis.shells.forEach((s, i) => shellOf.set(`${s.atom}:${i}`, i));
  const sameShells = (atom: number) => basis.shells.map((s, i) => ({ s, i })).filter((x) => x.s.atom === atom);
  for (let I = 0; I < basis.shells.length; I++) {
    const sh = basis.shells[I];
    const srcList = sameShells(sh.atom);
    const k = srcList.findIndex((x) => x.i === I);
    const dst = sameShells(perm[sh.atom])[k].s;
    const l = sh.l;
    CART[l].forEach((exps, c) => {
      let poly = new Map<string, number>([['0,0,0', COMPONENT_NORM[l][c]]]);
      const factors: number[] = [];
      for (let a = 0; a < 3; a++) for (let t = 0; t < exps[a]; t++) factors.push(a);
      for (const a of factors) {
        const next = new Map<string, number>();
        for (const [key, coef] of poly) {
          const e = key.split(',').map(Number);
          for (let j = 0; j < 3; j++) {
            const r = R[j * 3 + a];
            if (Math.abs(r) < 1e-14) continue;
            const ee = [...e];
            ee[j]++;
            const kk = ee.join(',');
            next.set(kk, (next.get(kk) ?? 0) + coef * r);
          }
        }
        poly = next;
      }
      for (const [key, coef] of poly) {
        const e = key.split(',').map(Number);
        const d = CART[l].findIndex((x) => x[0] === e[0] && x[1] === e[1] && x[2] === e[2]);
        T[(dst.offset + d) * n + sh.offset + c] += coef / COMPONENT_NORM[l][d];
      }
    });
  }
  return T;
};

export interface OrbitalLabels {
  group: string;
  labels: string[];
}

const lower = (s: string) => s.replace(/^[A-Z]/, (c) => c.toLowerCase());

export const labelOrbitals = (basis: Basis, S: Mat, C: Mat, eps: Float64Array, atoms: Atom[] = basis.atoms): OrbitalLabels => {
  const n = basis.nbf;
  const m = eps.length;
  const pg = detect(atoms);
  const f = frameOf(atoms);
  const groups: number[][] = [];
  for (let k = 0; k < m; k++) {
    const last = groups[groups.length - 1];
    if (last && Math.abs(eps[k] - eps[last[0]]) < 1e-5) last.push(k);
    else groups.push([k]);
  }
  const charactersFor = (R: M3) => {
    const perm = permutation(f, R);
    if (!perm) return null;
    const T = aoRepresentation(basis, R, perm);
    const TC = mul(T, C, n, n, m);
    const STC = mul(S, TC, n, n, m);
    const M = mulTN(C, STC, n, m, m);
    return groups.map((g) => g.reduce((s, k) => s + M[k * m + k], 0));
  };
  const labels = new Array<string>(m).fill('');
  const counter = new Map<string, number>();
  const assign = (gi: number, irrep: string) => {
    const c = (counter.get(irrep) ?? 0) + 1;
    counter.set(irrep, c);
    for (const k of groups[gi]) labels[k] = `${c}${irrep}`;
  };
  if (pg.linearAxis) {
    const u = pg.linearAxis;
    const chiA = charactersFor(rotation(u, Math.PI / 2));
    const chiB = charactersFor(rotation(u, Math.PI / 3));
    const chiI = pg.name === 'D∞h' ? charactersFor(INV) : null;
    const chiV = charactersFor(reflection(perp(u)));
    if (!chiA || !chiB || !chiV) return { group: pg.name, labels };
    groups.forEach((g, gi) => {
      const d = g.length;
      let lam = '';
      if (d === 1) lam = chiV[gi] > 0 ? 'σ' : 'σ⁻';
      else if (d === 2) {
        const a = chiA[gi] / 2, b = chiB[gi] / 2;
        if (Math.abs(a) < 0.3 && b > 0.2) lam = 'π';
        else if (a < -0.7) lam = 'δ';
        else if (Math.abs(a) < 0.3 && b < -0.7) lam = 'φ';
      }
      if (!lam) return;
      const par = chiI ? (chiI[gi] > 0 ? 'g' : 'u') : '';
      assign(gi, lam + par);
    });
    return { group: pg.name, labels };
  }
  const chars = pg.classes.map((c) => charactersFor(c.op));
  if (chars.some((c) => c === null)) return { group: pg.name, labels };
  groups.forEach((_, gi) => {
    let best = -1;
    let err = Infinity;
    pg.table.forEach((row, ir) => {
      let e = 0;
      row.forEach((x, ci) => (e += Math.abs(x - chars[ci]![gi])));
      if (e < err) {
        err = e;
        best = ir;
      }
    });
    if (best >= 0 && err < 0.3 * pg.classes.length) assign(gi, lower(pg.irreps[best]));
  });
  return { group: pg.name, labels };
};
