import { atomicNumber, BOHR } from './elements.ts';
import type { Atom } from './basis.ts';

export interface MoleculeAtom {
  sym: string;
  xyz: [number, number, number];
}

export interface ScanSpec {
  kind: 'bond' | 'angle';
  atoms: number[];
  from: number;
  to: number;
  steps: number;
  move?: number[];
}

export interface Molecule {
  id: string;
  name: string;
  formula: string;
  charge: number;
  multiplicity: number;
  atoms: MoleculeAtom[];
  geometry: string;
  source: string;
  scan: ScanSpec;
}

const D = Math.PI / 180;

const diatomic = (a: string, b: string, r: number): MoleculeAtom[] => [
  { sym: a, xyz: [0, 0, 0] },
  { sym: b, xyz: [0, 0, r] },
];

const bent = (x: string, h: string, r: number, ang: number): MoleculeAtom[] => {
  const t = (ang * D) / 2;
  return [
    { sym: x, xyz: [0, 0, 0] },
    { sym: h, xyz: [0, r * Math.sin(t), -r * Math.cos(t)] },
    { sym: h, xyz: [0, -r * Math.sin(t), -r * Math.cos(t)] },
  ];
};

const pyramid = (r: number, ang: number): MoleculeAtom[] => {
  const s = Math.sin((ang * D) / 2) / Math.sin((60 * D));
  const th = Math.asin(s);
  const atoms: MoleculeAtom[] = [{ sym: 'N', xyz: [0, 0, 0] }];
  for (let k = 0; k < 3; k++) {
    const phi = (k * 120 + 90) * D;
    atoms.push({ sym: 'H', xyz: [r * Math.sin(th) * Math.cos(phi), r * Math.sin(th) * Math.sin(phi), -r * Math.cos(th)] });
  }
  return atoms;
};

const tetrahedron = (r: number): MoleculeAtom[] => {
  const k = r / Math.sqrt(3);
  return [
    { sym: 'C', xyz: [0, 0, 0] },
    { sym: 'H', xyz: [k, k, k] },
    { sym: 'H', xyz: [-k, -k, k] },
    { sym: 'H', xyz: [-k, k, -k] },
    { sym: 'H', xyz: [k, -k, -k] },
  ];
};

const formaldehyde = (rco: number, rch: number, hch: number): MoleculeAtom[] => {
  const t = (hch * D) / 2;
  return [
    { sym: 'C', xyz: [0, 0, 0] },
    { sym: 'O', xyz: [0, 0, rco] },
    { sym: 'H', xyz: [0, rch * Math.sin(t), -rch * Math.cos(t)] },
    { sym: 'H', xyz: [0, -rch * Math.sin(t), -rch * Math.cos(t)] },
  ];
};

const ethylene = (rcc: number, rch: number, hch: number): MoleculeAtom[] => {
  const t = (hch * D) / 2;
  const z = rcc / 2;
  const hy = rch * Math.sin(t), hz = rch * Math.cos(t);
  return [
    { sym: 'C', xyz: [0, 0, z] },
    { sym: 'C', xyz: [0, 0, -z] },
    { sym: 'H', xyz: [0, hy, z + hz] },
    { sym: 'H', xyz: [0, -hy, z + hz] },
    { sym: 'H', xyz: [0, hy, -z - hz] },
    { sym: 'H', xyz: [0, -hy, -z - hz] },
  ];
};

const benzene = (rcc: number, rch: number): MoleculeAtom[] => {
  const atoms: MoleculeAtom[] = [];
  for (let k = 0; k < 6; k++) {
    const p = k * 60 * D;
    atoms.push({ sym: 'C', xyz: [rcc * Math.cos(p), rcc * Math.sin(p), 0] });
  }
  for (let k = 0; k < 6; k++) {
    const p = k * 60 * D;
    atoms.push({ sym: 'H', xyz: [(rcc + rch) * Math.cos(p), (rcc + rch) * Math.sin(p), 0] });
  }
  return atoms;
};

const CCCBDB = 'NIST CCCBDB, Release 22 (May 2022), experimental geometry';

export const MOLECULES: Molecule[] = [
  {
    id: 'h2', name: 'Hydrogen', formula: 'H₂', charge: 0, multiplicity: 1,
    atoms: diatomic('H', 'H', 0.7414), geometry: 'r = 0.7414 Å', source: `${CCCBDB} (Huber & Herzberg 1979)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 0.4, to: 4.0, steps: 37 },
  },
  {
    id: 'heh+', name: 'Helium hydride ion', formula: 'HeH⁺', charge: 1, multiplicity: 1,
    atoms: diatomic('He', 'H', 1.4632 * BOHR), geometry: 'R = 1.4632 a₀ (Szabo & Ostlund)', source: 'Szabo & Ostlund, Modern Quantum Chemistry, §3.5.2',
    scan: { kind: 'bond', atoms: [0, 1], from: 0.5, to: 3.0, steps: 26 },
  },
  {
    id: 'lih', name: 'Lithium hydride', formula: 'LiH', charge: 0, multiplicity: 1,
    atoms: diatomic('Li', 'H', 1.5949), geometry: 'r = 1.5949 Å', source: `${CCCBDB} (Huber & Herzberg 1979)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 1.1, to: 4.0, steps: 30 },
  },
  {
    id: 'hf', name: 'Hydrogen fluoride', formula: 'HF', charge: 0, multiplicity: 1,
    atoms: diatomic('F', 'H', 0.9168), geometry: 'r = 0.9168 Å', source: `${CCCBDB} (Huber & Herzberg 1979)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 0.6, to: 3.0, steps: 25 },
  },
  {
    id: 'h2o', name: 'Water', formula: 'H₂O', charge: 0, multiplicity: 1,
    atoms: bent('O', 'H', 0.9572, 104.52), geometry: 'r(OH) = 0.9572 Å, ∠HOH = 104.52°', source: 'Benedict, Gailar & Plyler, J. Chem. Phys. 24, 1139 (1956)',
    scan: { kind: 'angle', atoms: [1, 0, 2], from: 80, to: 180, steps: 26 },
  },
  {
    id: 'nh3', name: 'Ammonia', formula: 'NH₃', charge: 0, multiplicity: 1,
    atoms: pyramid(1.0124, 106.67), geometry: 'r(NH) = 1.0124 Å, ∠HNH = 106.67°', source: `${CCCBDB} (Herzberg 1966)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 0.7, to: 2.5, steps: 19 },
  },
  {
    id: 'ch4', name: 'Methane', formula: 'CH₄', charge: 0, multiplicity: 1,
    atoms: tetrahedron(1.087), geometry: 'r(CH) = 1.087 Å, Td', source: `${CCCBDB} (Hirota 1979)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 0.75, to: 2.5, steps: 19 },
  },
  {
    id: 'n2', name: 'Nitrogen', formula: 'N₂', charge: 0, multiplicity: 1,
    atoms: diatomic('N', 'N', 1.0977), geometry: 'r = 1.0977 Å', source: `${CCCBDB} (Huber & Herzberg 1979)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 0.85, to: 2.4, steps: 32 },
  },
  {
    id: 'co', name: 'Carbon monoxide', formula: 'CO', charge: 0, multiplicity: 1,
    atoms: diatomic('C', 'O', 1.1283), geometry: 'r = 1.1283 Å', source: `${CCCBDB} (Huber & Herzberg 1979)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 0.85, to: 2.4, steps: 32 },
  },
  {
    id: 'hcn', name: 'Hydrogen cyanide', formula: 'HCN', charge: 0, multiplicity: 1,
    atoms: [
      { sym: 'H', xyz: [0, 0, -1.064] },
      { sym: 'C', xyz: [0, 0, 0] },
      { sym: 'N', xyz: [0, 0, 1.156] },
    ],
    geometry: 'r(CH) = 1.064 Å, r(CN) = 1.156 Å', source: `${CCCBDB} (Herzberg 1966)`,
    scan: { kind: 'bond', atoms: [1, 2], from: 0.9, to: 2.2, steps: 27 },
  },
  {
    id: 'h2co', name: 'Formaldehyde', formula: 'H₂CO', charge: 0, multiplicity: 1,
    atoms: formaldehyde(1.205, 1.111, 116.133), geometry: 'r(CO) = 1.205 Å, r(CH) = 1.111 Å, ∠HCH = 116.133°', source: `${CCCBDB} (Gurvich)`,
    scan: { kind: 'bond', atoms: [0, 1], from: 0.95, to: 2.4, steps: 30 },
  },
  {
    id: 'c2h4', name: 'Ethylene', formula: 'C₂H₄', charge: 0, multiplicity: 1,
    atoms: ethylene(1.339, 1.086, 117.6), geometry: 'r(CC) = 1.339 Å, r(CH) = 1.086 Å, ∠HCH = 117.6°', source: `${CCCBDB} (Herzberg 1966)`,
    scan: { kind: 'bond', atoms: [1, 0], from: 1.1, to: 2.6, steps: 31, move: [2, 3] },
  },
  {
    id: 'c6h6', name: 'Benzene', formula: 'C₆H₆', charge: 0, multiplicity: 1,
    atoms: benzene(1.397, 1.084), geometry: 'r(CC) = 1.397 Å, r(CH) = 1.084 Å, D6h', source: `${CCCBDB} (Herzberg 1966)`,
    scan: { kind: 'bond', atoms: [0, 6], from: 0.8, to: 2.4, steps: 17 },
  },
];

export const molecule = (id: string) => {
  const m = MOLECULES.find((x) => x.id === id);
  if (!m) throw new Error(`unknown molecule ${id}`);
  return m;
};

export const toAtoms = (atoms: MoleculeAtom[]): Atom[] =>
  atoms.map((a) => ({ z: atomicNumber(a.sym), xyz: [a.xyz[0] / BOHR, a.xyz[1] / BOHR, a.xyz[2] / BOHR] }));

export const cloneAtoms = (atoms: Atom[]): Atom[] => atoms.map((a) => ({ z: a.z, xyz: [...a.xyz] as [number, number, number] }));

export const scanGeometry = (base: Atom[], spec: ScanSpec, value: number): Atom[] => {
  const atoms = cloneAtoms(base);
  if (spec.kind === 'bond') {
    const [a, b] = spec.atoms;
    const A = atoms[a].xyz, B = atoms[b].xyz;
    const d = [B[0] - A[0], B[1] - A[1], B[2] - A[2]];
    const r = Math.hypot(d[0], d[1], d[2]);
    const shift = value / BOHR - r;
    for (const k of [b, ...(spec.move ?? [])]) for (let c = 0; c < 3; c++) atoms[k].xyz[c] += (d[c] / r) * shift;
  } else {
    const [a, v, b] = spec.atoms;
    const V = atoms[v].xyz;
    const ua = atoms[a].xyz.map((x, c) => x - V[c]);
    const ub = atoms[b].xyz.map((x, c) => x - V[c]);
    const ra = Math.hypot(...ua), rb = Math.hypot(...ub);
    const bis = ua.map((x, c) => x / ra + ub[c] / rb);
    const bl = Math.hypot(...bis);
    const perp = ua.map((x, c) => x / ra - ub[c] / rb);
    const pl = Math.hypot(...perp);
    const t = (value * D) / 2;
    const bisN = bl > 1e-9 ? bis.map((x) => x / bl) : [0, 0, -1];
    for (const [k, r, s] of [[a, ra, 1], [b, rb, -1]] as const)
      for (let c = 0; c < 3; c++) atoms[k].xyz[c] = V[c] + r * (Math.cos(t) * bisN[c] + s * Math.sin(t) * (perp[c] / pl));
  }
  return atoms;
};
