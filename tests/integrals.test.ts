import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildBasis, type Atom, type BasisName } from '../src/chem/basis.ts';
import { cloneAtoms, molecule, toAtoms } from '../src/chem/molecules.ts';
import { oneElectron, oneElectronGradient, nuclearRepulsion, nuclearRepulsionGradient } from '../src/chem/oneints.ts';
import { eriGradient, buildPairs, eriQuartet } from '../src/chem/eri.ts';
import { LocalJK, scf } from '../src/chem/scf.ts';
import { energyWeightedDensity, totalDensity, gradient } from '../src/chem/properties.ts';

const distorted = (id: string) => {
  const a = toAtoms(molecule(id).atoms);
  a[1].xyz[0] += 0.13;
  a[a.length - 1].xyz[2] -= 0.07;
  return a;
};

const fd = (atoms: Atom[], f: (a: Atom[]) => number, h = 1e-4) => {
  const g = new Float64Array(3 * atoms.length);
  for (let i = 0; i < atoms.length; i++)
    for (let c = 0; c < 3; c++) {
      const p = cloneAtoms(atoms), m = cloneAtoms(atoms);
      p[i].xyz[c] += h;
      m[i].xyz[c] -= h;
      g[3 * i + c] = (f(p) - f(m)) / (2 * h);
    }
  return g;
};

const close = (a: Float64Array, b: Float64Array, tol: number, what: string) => {
  for (let k = 0; k < a.length; k++) assert.ok(Math.abs(a[k] - b[k]) < tol, `${what}[${k}]: ${a[k]} vs ${b[k]}`);
};

for (const basis of ['sto-3g', '6-31g*'] as BasisName[]) {
  test(`gradient pieces match finite differences (H₂CO, ${basis})`, async () => {
    const atoms = distorted('h2co');
    const r = await scf(buildBasis(atoms, basis), { guess: 'sad', basisName: basis });
    const P = totalDensity(r), W = energyWeightedDensity(r), D = r.D[0];
    const n = r.nbf;
    const b0 = buildBasis(atoms, basis);
    close(nuclearRepulsionGradient(atoms), fd(atoms, nuclearRepulsion), 1e-7, 'nuclear');
    const e1 = (a: Atom[]) => {
      const { S, H } = oneElectron(buildBasis(a, basis));
      let e = 0;
      for (let k = 0; k < n * n; k++) e += P[k] * H[k] - W[k] * S[k];
      return e;
    };
    close(oneElectronGradient(b0, P, W), fd(atoms, e1), 2e-7, 'one-electron');
    const e2 = (a: Atom[]) => {
      const { J, K } = new LocalJK(buildBasis(a, basis)).jk([D]);
      let e = 0;
      for (let k = 0; k < n * n; k++) e += D[k] * (2 * J[k] - K[0][k]);
      return e;
    };
    close(eriGradient(b0, [D]), fd(atoms, e2), 2e-7, 'two-electron');
  });
}

test('UHF gradient matches finite differences of the energy (open-shell NH₂-like H₂O⁺, 6-31G*)', async () => {
  const atoms = distorted('h2o');
  const E = async (a: Atom[]) => (await scf(buildBasis(a, '6-31g*'), { method: 'uhf', charge: 1, multiplicity: 2, eTol: 1e-13, dTol: 1e-11 })).energy;
  const r = await scf(buildBasis(atoms, '6-31g*'), { method: 'uhf', charge: 1, multiplicity: 2, eTol: 1e-13, dTol: 1e-11 });
  const g = gradient(r);
  const h = 1e-4;
  for (const k of [0, 4, 8]) {
    const p = cloneAtoms(atoms), m = cloneAtoms(atoms);
    p[Math.floor(k / 3)].xyz[k % 3] += h;
    m[Math.floor(k / 3)].xyz[k % 3] -= h;
    const num = ((await E(p)) - (await E(m))) / (2 * h);
    assert.ok(Math.abs(num - g[k]) < 1e-7, `g[${k}] ${g[k]} vs ${num}`);
  }
});

test('ERI permutational symmetry and Schwarz bound', () => {
  const b = buildBasis(distorted('hcn'), '6-31g*');
  const { pairs, Q } = buildPairs(b);
  const sh = b.shells;
  const pi = (I: number, J: number) => (I * (I + 1)) / 2 + J;
  const buf1 = new Float64Array(1296), buf2 = new Float64Array(1296);
  const d = sh.findIndex((s) => s.l === 2);
  const p = sh.findIndex((s) => s.l === 1);
  const s = 0;
  eriQuartet(pairs[pi(d, p)], pairs[pi(p, s)], buf1);
  eriQuartet(pairs[pi(p, s)], pairs[pi(d, p)], buf2);
  const nab = sh[d].size * sh[p].size, ncd = sh[p].size * sh[s].size;
  for (let ab = 0; ab < nab; ab++) for (let cd = 0; cd < ncd; cd++) assert.ok(Math.abs(buf1[ab * ncd + cd] - buf2[cd * nab + ab]) < 1e-14);
  for (let ab = 0; ab < nab; ab++) for (let cd = 0; cd < ncd; cd++) assert.ok(Math.abs(buf1[ab * ncd + cd]) <= Q[pi(d, p)] * Q[pi(p, s)] * (1 + 1e-12));
});

test('overlap: normalised functions on the diagonal', () => {
  const { S } = oneElectron(buildBasis(distorted('c2h4'), '6-31g*'));
  const n = Math.sqrt(S.length);
  for (let i = 0; i < n; i++) assert.ok(Math.abs(S[i * n + i] - 1) < 1e-13);
});

test('incremental ERI refresh after moving one atom equals a full rebuild (C₂H₄, 6-31G*)', async () => {
  const { buildPairs, quartetList, EriStore, refreshPairs, finishJK, SCHWARZ } = await import('../src/chem/eri.ts');
  const { buildBasis, moveBasis } = await import('../src/chem/basis.ts');
  const { molecule, toAtoms, cloneAtoms } = await import('../src/chem/molecules.ts');
  const atoms = toAtoms(molecule('c2h4').atoms);
  const basis = buildBasis(atoms, '6-31g*');
  const built = buildPairs(basis);
  const list = quartetList(basis, built.Q, SCHWARZ / 100);
  const store = new EriStore(basis, built.pairs, list);
  const moved = cloneAtoms(atoms);
  moved[2].xyz[0] += 0.21;
  moved[2].xyz[1] -= 0.13;
  moveBasis(basis, moved);
  const flags = new Uint8Array(atoms.length);
  flags[2] = 1;
  refreshPairs(basis, built.pairs, flags);
  store.refresh(built.pairs, flags);
  const fresh = buildBasis(moved, '6-31g*');
  const fb = buildPairs(fresh);
  const fstore = new EriStore(fresh, fb.pairs, quartetList(fresh, fb.Q));
  const n = basis.nbf;
  const D = new Float64Array(n * n).map((_, k) => Math.cos(k * 0.37) * 0.1);
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) D[j * n + i] = D[i * n + j];
  const jk = (st: InstanceType<typeof EriStore>) => {
    const Jl = new Float64Array(n * n), Kl = [new Float64Array(n * n)];
    st.accumulate(D, [D], Jl, Kl);
    return finishJK(Jl, Kl, n);
  };
  const a = jk(store), b = jk(fstore);
  let d = 0;
  for (let k = 0; k < n * n; k++) d = Math.max(d, Math.abs(a.J[k] - b.J[k]), Math.abs(a.K[0][k] - b.K[0][k]));
  assert.ok(d < 1e-11, `max |ΔJ|,|ΔK| = ${d}`);
});
