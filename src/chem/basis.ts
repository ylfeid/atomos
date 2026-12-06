import sto3g from './basis/sto-3g.json' with { type: 'json' };
import b631g from './basis/6-31g.json' with { type: 'json' };
import b631gs from './basis/6-31gs.json' with { type: 'json' };

export interface BasisData {
  name: string;
  source: string;
  url: string;
  cartesian: boolean;
  renormalize?: boolean;
  elements: Record<string, { l: number[]; exps: number[]; coefs: number[][] }[]>;
}

export const BASIS_SETS: Record<string, BasisData> = {
  'sto-3g': sto3g as BasisData,
  '6-31g': b631g as BasisData,
  '6-31g*': b631gs as BasisData,
};
export type BasisName = keyof typeof BASIS_SETS;

export interface Atom {
  z: number;
  xyz: [number, number, number];
}

export interface Shell {
  l: number;
  atom: number;
  center: Float64Array;
  exps: Float64Array;
  coefs: Float64Array;
  offset: number;
  size: number;
}

export interface Basis {
  name: string;
  shells: Shell[];
  nbf: number;
  bfAtom: Int32Array;
  bfL: Int32Array;
  atoms: Atom[];
}

export const ncart = (l: number) => ((l + 1) * (l + 2)) / 2;

export const CART: [number, number, number][][] = [];
for (let l = 0; l <= 4; l++) {
  const c: [number, number, number][] = [];
  for (let lx = l; lx >= 0; lx--) for (let ly = l - lx; ly >= 0; ly--) c.push([lx, ly, l - lx - ly]);
  CART.push(c);
}

const dfact = (n: number) => {
  let r = 1;
  for (let k = n; k > 1; k -= 2) r *= k;
  return r;
};

export const COMPONENT_NORM: Float64Array[] = CART.map((cs) =>
  Float64Array.from(cs.map(([a, b, c]) => {
    const l = a + b + c;
    return Math.sqrt(dfact(2 * l - 1) / (dfact(2 * a - 1) * dfact(2 * b - 1) * dfact(2 * c - 1)));
  })),
);

export const normalizeShell = (l: number, exps: number[], coefs: number[], renormalize = true): Float64Array => {
  const prim = exps.map((a) => (2 * a / Math.PI) ** 0.75 * (4 * a) ** (l / 2) / Math.sqrt(dfact(2 * l - 1)));
  const c = coefs.map((ci, i) => ci * prim[i]);
  let s = 0;
  for (let i = 0; i < exps.length; i++)
    for (let j = 0; j < exps.length; j++) {
      const p = exps[i] + exps[j];
      s += c[i] * c[j] * (Math.PI / p) ** 1.5 * dfact(2 * l - 1) / (2 * p) ** l;
    }
  return Float64Array.from(c.map((x) => (renormalize ? x / Math.sqrt(s) : x)));
};

export const buildBasis = (atoms: Atom[], basis: BasisName | BasisData): Basis => {
  const data = typeof basis === 'string' ? BASIS_SETS[basis] : basis;
  if (!data) throw new Error(`unknown basis ${basis}`);
  const shells: Shell[] = [];
  let offset = 0;
  atoms.forEach((atom, ia) => {
    const el = data.elements[String(atom.z)];
    if (!el) throw new Error(`${data.name} has no element Z=${atom.z}`);
    for (const sh of el) {
      sh.l.forEach((l, k) => {
        const coefs = sh.coefs[sh.l.length === 1 ? 0 : k];
        shells.push({
          l,
          atom: ia,
          center: Float64Array.from(atom.xyz),
          exps: Float64Array.from(sh.exps),
          coefs: normalizeShell(l, sh.exps, coefs, data.renormalize !== false),
          offset,
          size: ncart(l),
        });
        offset += ncart(l);
      });
    }
  });
  const sorted: Shell[] = [];
  for (let ia = 0; ia < atoms.length; ia++) {
    const own = shells.filter((s) => s.atom === ia);
    const maxL = Math.max(...own.map((s) => s.l));
    for (let l = 0; l <= maxL; l++) sorted.push(...own.filter((s) => s.l === l));
  }
  offset = 0;
  for (const s of sorted) {
    s.offset = offset;
    offset += s.size;
  }
  const bfAtom = new Int32Array(offset);
  const bfL = new Int32Array(offset);
  for (const s of sorted)
    for (let k = 0; k < s.size; k++) {
      bfAtom[s.offset + k] = s.atom;
      bfL[s.offset + k] = s.l;
    }
  return { name: data.name, shells: sorted, nbf: offset, bfAtom, bfL, atoms };
};

export const moveBasis = (b: Basis, atoms: Atom[]): Basis => {
  for (const s of b.shells) s.center.set(atoms[s.atom].xyz);
  b.atoms = atoms;
  return b;
};
