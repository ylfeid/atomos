import { boys, NMAX } from './boys.ts';
import { buildBasis, type Atom, type BasisData, type BasisName } from './basis.ts';
import { BOHR } from './elements.ts';
import { Engine, type EngineOptions } from './engine.ts';
import { molecule } from './molecules.ts';
import { optimize } from './optimize.ts';
import { dipole, gradient, mulliken } from './properties.ts';
import { scf, type JKBuilder, type Method } from './scf.ts';
import { vibrate, type Vibrations } from './vibrations.ts';
import boysRef from './reference/boys.json' with { type: 'json' };
import pyscfRef from './reference/pyscf.json' with { type: 'json' };
import inputs from './reference/inputs.json' with { type: 'json' };
import cccbdb from './reference/cccbdb.json' with { type: 'json' };
import h2Exact from './reference/h2-exact.json' with { type: 'json' };

export interface Metric {
  label: string;
  value: number;
  limit?: number;
  unit?: string;
}
export interface Series {
  label: string;
  x: number[];
  y: number[];
  style?: 'line' | 'dash' | 'points';
  color?: number;
}
export interface Plot {
  title: string;
  xLabel: string;
  yLabel: string;
  series: Series[];
  yRange?: [number, number];
}
export interface Table {
  title?: string;
  head: string[];
  rows: string[][];
}
export interface CaseResult {
  metrics: Metric[];
  tables: Table[];
  plots: Plot[];
}
export interface CaseEnv {
  jkFactory?: EngineOptions['jkFactory'];
  progress?: (msg: string) => void;
  only?: string[];
}
export interface Case {
  id: string;
  title: string;
  description: string;
  run: (env: CaseEnv) => Promise<CaseResult>;
}

export const passed = (r: CaseResult) => r.metrics.every((m) => m.limit === undefined || m.value <= m.limit);

const TIGHT = { eTol: 1e-12, dTol: 1e-10 };
const BASES: BasisName[] = ['sto-3g', '6-31g', '6-31g*'];
type InputMol = (typeof inputs.molecules)[number];
const inputAtoms = (m: { atoms: { z: number; xyz: number[] }[] }): Atom[] => m.atoms.map((a) => ({ z: a.z, xyz: [a.xyz[0], a.xyz[1], a.xyz[2]] }));
const maxAbs = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};
const fmtE = (x: number) => (x === 0 ? '0' : x.toExponential(1));
const mols = (env: CaseEnv) => inputs.molecules.filter((m) => !env.only || env.only.includes(m.id));

const boysCase: Case = {
  id: 'boys',
  title: 'Boys function',
  description: `F_n(T) for n = 0–${NMAX} at ${boysRef.values.length} arguments from 0 to 500 (spanning both branches of the evaluator), against ${boysRef.source}.`,
  run: async () => {
    const out = new Float64Array(NMAX + 1);
    let rel = 0;
    let worst = '';
    for (const row of boysRef.values) {
      boys(NMAX, row.t, out);
      row.f.forEach((f, n) => {
        const e = Math.abs(out[n] - f) / Math.abs(f);
        if (e > rel) {
          rel = e;
          worst = `n = ${n}, T = ${row.t}`;
        }
      });
    }
    return {
      metrics: [{ label: 'max relative error', value: rel, limit: 1e-14 }],
      tables: [{ head: ['worst case'], rows: [[worst]] }],
      plots: [],
    };
  },
};

const sto3g1s = (zeta: number) => ({
  l: [0],
  exps: [0.109818, 0.405771, 2.22766].map((a) => a * zeta * zeta),
  coefs: [[0.444635, 0.535328, 0.154329]],
});
const SO_BASIS: BasisData = {
  name: 'STO-3G (Szabo & Ostlund exponents)',
  source: 'Szabo & Ostlund, Modern Quantum Chemistry, Appendix B',
  url: '',
  cartesian: false,
  renormalize: false,
  elements: { '1': [sto3g1s(1.24)], '2': [sto3g1s(2.0925)] },
};

const szaboCase: Case = {
  id: 'szabo',
  title: 'Szabo & Ostlund: H₂ and HeH⁺ in STO-3G',
  description:
    'minimal-basis results printed in Modern Quantum Chemistry (Dover 1996): H₂ at R = 1.4 a₀ (§3.5.2, ζ = 1.24) and HeH⁺ at R = 1.4632 a₀ (Appendix B program, ζ_He = 2.0925, ζ_H = 1.24; its printed output, as distributed by CCL). H₂ limits are half a unit in the last printed place. the program does not renormalise the contraction (with these six-digit coefficients its norm is 1 + 1.4e-6), so neither does this case; S₁₂ then agrees to 1e-9. it evaluates F₀ through the Abramowitz–Stegun erf approximation (|error| < 1.5e-7), which moves H^core by up to 1.5e-7 and the two-electron integrals, and so the energies, by a few µEh; those rows allow 1e-5.',
  run: async () => {
    const h2 = await scf(buildBasis([{ z: 1, xyz: [0, 0, 0] }, { z: 1, xyz: [0, 0, 1.4] }], SO_BASIS), TIGHT);
    const heh = await scf(buildBasis([{ z: 2, xyz: [0, 0, 0] }, { z: 1, xyz: [0, 0, 1.4632] }], SO_BASIS), { charge: 1, ...TIGHT });
    const n = 2;
    const rows: [string, number, number, number][] = [
      ['H₂ S₁₂', h2.S[1], 0.6593, 5e-5],
      ['H₂ H^core₁₁', h2.H[0], -1.1204, 5e-5],
      ['H₂ H^core₁₂', h2.H[1], -0.9584, 5e-5],
      ['H₂ ε₁', h2.eps[0][0], -0.578, 5e-4],
      ['H₂ ε₂', h2.eps[0][1], 0.6703, 5e-5],
      ['H₂ E₀ (electronic)', h2.energy - h2.eNuc, -1.8310, 5e-5],
      ['H₂ E (total)', h2.energy, -1.1167, 5e-5],
      ['HeH⁺ S₁₂', heh.S[1], 0.4507704116, 1e-9],
      ['HeH⁺ H^core₁₁', heh.H[0], -2.652744703, 5e-7],
      ['HeH⁺ H^core₁₂', heh.H[1], -1.347205024, 5e-7],
      ['HeH⁺ H^core₂₂', heh.H[n + 1], -1.731828436, 5e-7],
      ['HeH⁺ ε₁', heh.eps[0][0], -1.597448132, 1e-5],
      ['HeH⁺ ε₂', heh.eps[0][1], -0.06166851652, 1e-5],
      ['HeH⁺ E (electronic)', heh.energy - heh.eNuc, -4.22752913203, 1e-5],
      ['HeH⁺ E (total)', heh.energy, -2.86066199152, 1e-5],
    ];
    return {
      metrics: rows.map(([label, v, ref, lim]) => ({ label, value: Math.abs(v - ref), limit: lim, unit: label.includes('S₁₂') ? '' : 'Eh' })),
      tables: [{ head: ['quantity', 'atomos', 'Szabo & Ostlund'], rows: rows.map(([l, v, r]) => [l, v.toFixed(7), String(r)]) }],
      plots: [],
    };
  },
};

type PyMethod = { energy: number; mo_energy: number[] | number[][]; dipole: number[]; mulliken: number[]; gradient: number[][] };
const pyEntry = (id: string, basis: BasisName) => (pyscfRef.molecules as unknown as Record<string, Record<string, { nbf: number; rhf?: PyMethod; uhf: PyMethod }>>)[id][basis];

export interface PyscfComparison {
  id: string;
  basis: BasisName;
  method: Method;
  nbf: number;
  dE: number;
  dEps: number;
  dMu: number;
  dQ: number;
  dG: number;
  iterations: number;
}

export const comparePyscf = async (m: InputMol, basis: BasisName, method: Method, env: CaseEnv = {}): Promise<PyscfComparison> => {
  const ref = pyEntry(m.id, basis)[method]!;
  const atoms = inputAtoms(m);
  const b = buildBasis(atoms, basis);
  const jk: JKBuilder | undefined = env.jkFactory ? await env.jkFactory(b) : undefined;
  const r = await scf(b, { method, charge: m.charge, multiplicity: m.multiplicity, guess: 'sad', basisName: basis, jk, ...TIGHT });
  const eps = method === 'rhf' ? [r.eps[0]] : r.eps;
  const refEps = (method === 'rhf' ? [ref.mo_energy] : ref.mo_energy) as number[][];
  let dEps = 0;
  eps.forEach((e, s) => (dEps = Math.max(dEps, maxAbs(e, refEps[s]))));
  const g = gradient(r);
  return {
    id: m.id,
    basis,
    method,
    nbf: r.nbf,
    dE: Math.abs(r.energy - ref.energy),
    dEps,
    dMu: maxAbs(dipole(r), ref.dipole),
    dQ: maxAbs(mulliken(r), ref.mulliken),
    dG: maxAbs(g, ref.gradient.flat()),
    iterations: r.iterations,
  };
};

const pyscfCase = (basis: BasisName): Case => ({
  id: `pyscf-${basis}`,
  title: `PySCF reference: ${basis.toUpperCase()}`,
  description: `RHF and UHF for every bundled molecule at its experimental geometry against ${pyscfRef.program} (conv_tol ${pyscfRef.settings.conv_tol}, Cartesian d, same basis JSON). energies, every orbital energy, Mulliken charges, the dipole (a.u., origin 0) and the analytic gradient (Eh/a₀).`,
  run: async (env) => {
    const rows: string[][] = [];
    const worst = { dE: 0, dEps: 0, dMu: 0, dQ: 0, dG: 0 };
    for (const m of mols(env)) {
      for (const method of ['rhf', 'uhf'] as Method[]) {
        env.progress?.(`${m.id} ${method.toUpperCase()}`);
        const c = await comparePyscf(m, basis, method, env);
        for (const k of Object.keys(worst) as (keyof typeof worst)[]) worst[k] = Math.max(worst[k], c[k]);
        rows.push([`${molecule(m.id).formula} ${method.toUpperCase()}`, String(c.nbf), fmtE(c.dE), fmtE(c.dEps), fmtE(c.dMu), fmtE(c.dQ), fmtE(c.dG), String(c.iterations)]);
      }
    }
    return {
      metrics: [
        { label: '|ΔE| total energy', value: worst.dE, limit: 1e-8, unit: 'Eh' },
        { label: '|Δε| orbital energies', value: worst.dEps, limit: 1e-8, unit: 'Eh' },
        { label: '|Δμ| dipole', value: worst.dMu, limit: 1e-8, unit: 'a.u.' },
        { label: '|Δq| Mulliken charges', value: worst.dQ, limit: 1e-8, unit: 'e' },
        { label: '|Δg| gradient', value: worst.dG, limit: 1e-8, unit: 'Eh/a₀' },
      ],
      tables: [{ head: ['molecule', 'nbf', 'ΔE', 'Δε', 'Δμ', 'Δq', 'Δg', 'iter'], rows }],
      plots: [],
    };
  },
});

const scanCase: Case = {
  id: 'scans',
  title: 'bond and angle scans, RHF/6-31G*',
  description:
    'the live energy panel’s scans, out to stretched bonds where plain DIIS struggles, each point started from the previous density as in the app. compared point by point with PySCF (each point also from its predecessor).',
  run: async (env) => {
    const rows: string[][] = [];
    let worst = 0;
    const plots: Plot[] = [];
    for (const m of mols(env)) {
      const ref = (pyscfRef.scans as Record<string, { values: number[]; rhf: number[]; kind: string }>)[m.id];
      if (!ref) continue;
      env.progress?.(`${m.id} scan`);
      const eng = new Engine({ basis: '6-31g*', method: 'rhf', charge: m.charge, multiplicity: m.multiplicity, jkFactory: env.jkFactory, eTol: 1e-11, dTol: 1e-7 });
      const ours: number[] = [];
      let fallbacks = 0;
      for (const geo of m.scan.geometries) {
        const s = await eng.solve(inputAtoms({ atoms: geo }));
        if (s.result.strategy !== 'DIIS') fallbacks++;
        ours.push(s.energy);
      }
      const d = maxAbs(ours, ref.rhf);
      worst = Math.max(worst, d);
      rows.push([molecule(m.id).formula, `${ref.kind === 'bond' ? 'r' : '∠'} ${ref.values[0]}–${ref.values[ref.values.length - 1]}${ref.kind === 'bond' ? ' Å' : '°'}`, String(ref.values.length), fmtE(d), String(fallbacks)]);
      if (['n2', 'h2o', 'c2h4'].includes(m.id))
        plots.push({
          title: `${molecule(m.id).formula}`,
          xLabel: ref.kind === 'bond' ? 'r (Å)' : 'angle (°)',
          yLabel: 'E (Eh)',
          series: [
            { label: 'PySCF', x: ref.values, y: ref.rhf, style: 'line', color: 3 },
            { label: 'atomos', x: ref.values, y: ours, style: 'points', color: 1 },
          ],
        });
    }
    return {
      metrics: [{ label: 'max |ΔE| along all scans', value: worst, limit: 1e-8, unit: 'Eh' }],
      tables: [{ head: ['molecule', 'coordinate', 'points', 'max ΔE', 'needed fallback'], rows }],
      plots,
    };
  },
};

type CccbdbMol = {
  coords: { label: string; kind: string; elements: string[]; hf: number; exp: number }[];
  hf_frequencies: { mode: number; sym: string; freq: number; scaled: number; ir: number }[];
  exp_fundamentals: { mode: number; sym: string; fundamental: number }[];
};
const cdb = cccbdb.molecules as unknown as Record<string, CccbdbMol>;
const SYM_Z: Record<string, number> = { H: 1, He: 2, Li: 3, Be: 4, B: 5, C: 6, N: 7, O: 8, F: 9, Ne: 10 };

export const measure = (atoms: Atom[], kind: string, el: string[]) => {
  const dist = (i: number, j: number) => Math.hypot(...atoms[i].xyz.map((x, c) => x - atoms[j].xyz[c])) * BOHR;
  const z = el.map((e) => SYM_Z[e]);
  if (kind === 'r') {
    let best = Infinity;
    for (let i = 0; i < atoms.length; i++) for (let j = 0; j < atoms.length; j++) if (i !== j && atoms[i].z === z[0] && atoms[j].z === z[1]) best = Math.min(best, dist(i, j));
    return best;
  }
  let best = Infinity;
  for (let c = 0; c < atoms.length; c++) {
    if (atoms[c].z !== z[1]) continue;
    for (let i = 0; i < atoms.length; i++)
      for (let j = 0; j < atoms.length; j++) {
        if (i === j || i === c || j === c || atoms[i].z !== z[0] || atoms[j].z !== z[2] || dist(c, i) > 1.3 || dist(c, j) > 1.3) continue;
        const u = atoms[i].xyz.map((x, k) => x - atoms[c].xyz[k]);
        const v = atoms[j].xyz.map((x, k) => x - atoms[c].xyz[k]);
        const cos = (u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (Math.hypot(...u) * Math.hypot(...v));
        best = Math.min(best, (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI);
      }
  }
  return best;
};

const optimizeHF = async (id: string, env: CaseEnv) => {
  const m = inputs.molecules.find((x) => x.id === id)!;
  const eng = new Engine({ basis: '6-31g*', method: 'rhf', charge: m.charge, multiplicity: m.multiplicity, jkFactory: env.jkFactory, ...TIGHT });
  const ev = async (a: Atom[]) => {
    const s = await eng.solve(a, { withGradient: true });
    return { energy: s.energy, gradient: s.gradient!, dipole: s.dipole };
  };
  const opt = await optimize(inputAtoms(m), ev, { gmax: 1e-6, grms: 7e-7, maxSteps: 200 });
  return { opt, ev };
};

const optCache = new Map<string, ReturnType<typeof optimizeHF>>();
const optimized = (id: string, env: CaseEnv) => {
  if (!optCache.has(id)) optCache.set(id, optimizeHF(id, env));
  return optCache.get(id)!;
};

const CCCBDB_OUTLIERS: Record<string, string> = {
  co: 'CCCBDB lists r(CO) = 1.1073 Å for HF/6-31G*; PySCF/geomeTRIC and Atomos both give 1.1138 Å on the same basis, so the CCCBDB entry is shown but not scored.',
};

const geometryCase: Case = {
  id: 'geometry',
  title: 'HF/6-31G* equilibrium geometries',
  description:
    'relax (BFGS on analytic gradients, |g| < 1e-6 Eh/a₀) from the experimental geometry. compared with PySCF + geomeTRIC on the same surface, and with the HF/6-31G* geometries in NIST CCCBDB (printed to 4 decimals). experiment (the starting geometry, with its source in the molecule list) is shown for scale: Hartree–Fock bonds come out short because HF lacks correlation.',
  run: async (env) => {
    const rows: string[][] = [];
    let dPy = 0, dPyA = 0, dCc = 0, dCcA = 0, steps = 0;
    for (const m of mols(env)) {
      if (!cdb[m.id]) continue;
      env.progress?.(`${m.id} relax`);
      const { opt } = await optimized(m.id, env);
      steps = Math.max(steps, opt.steps.length);
      const py = (pyscfRef.optimized as unknown as Record<string, { atoms: { z: number; xyz: number[] }[] }>)[m.id];
      const pyAtoms = inputAtoms(py);
      for (const c of cdb[m.id].coords) {
        const ours = measure(opt.atoms, c.kind, c.elements);
        const ref = measure(pyAtoms, c.kind, c.elements);
        const isR = c.kind === 'r';
        const scored = !CCCBDB_OUTLIERS[m.id];
        if (isR) {
          dPy = Math.max(dPy, Math.abs(ours - ref));
          if (scored) dCc = Math.max(dCc, Math.abs(ours - c.hf));
        } else {
          dPyA = Math.max(dPyA, Math.abs(ours - ref));
          if (scored) dCcA = Math.max(dCcA, Math.abs(ours - c.hf));
        }
        const exp = measure(inputAtoms(m), c.kind, c.elements);
        const f = (x: number) => x.toFixed(isR ? 4 : 2);
        rows.push([`${molecule(m.id).formula} ${c.label}`, f(ours), f(ref), f(c.hf) + (CCCBDB_OUTLIERS[m.id] ? ' *' : ''), f(exp), isR ? `${((ours - exp) * 1000).toFixed(1)} mÅ` : `${(ours - exp).toFixed(2)}°`]);
      }
    }
    return {
      metrics: [
        { label: 'bonds vs PySCF/geomeTRIC', value: dPy, limit: 1e-4, unit: 'Å' },
        { label: 'angles vs PySCF/geomeTRIC', value: dPyA, limit: 0.01, unit: '°' },
        { label: 'bonds vs CCCBDB HF/6-31G* (CO excluded, see note)', value: dCc, limit: 1e-3, unit: 'Å' },
        { label: 'angles vs CCCBDB HF/6-31G*', value: dCcA, limit: 0.1, unit: '°' },
        { label: 'most BFGS steps', value: steps },
      ],
      tables: [
        { head: ['coordinate', 'atomos', 'PySCF', 'CCCBDB HF', 'experiment', 'atomos − exp'], rows },
        { head: ['* not scored against CCCBDB'], rows: Object.entries(CCCBDB_OUTLIERS).map(([, why]) => [why]) },
      ],
      plots: [],
    };
  },
};

export const SCALE = cccbdb.scale_factor as number;

const uniqueModes = (v: Vibrations) => {
  const out: { freq: number; ir: number; deg: number }[] = [];
  for (const md of v.modes) {
    const last = out[out.length - 1];
    if (last && Math.abs(md.frequency - last.freq) < 1.0) {
      last.ir += md.intensity;
      last.deg++;
    } else out.push({ freq: md.frequency, ir: md.intensity, deg: 1 });
  }
  return out;
};

const FREQ_SKIP = new Set(['c6h6']);

const frequencyCase: Case = {
  id: 'frequencies',
  title: 'harmonic frequencies and IR intensities',
  description: `Hessian by central differences (±0.0025 a₀) of analytic gradients at the relaxed HF/6-31G* geometry; IR intensities from dipole derivatives on the same displacements. compared with PySCF’s analytic Hessian, with CCCBDB’s HF/6-31G* frequencies, and, scaled by CCCBDB’s factor ${SCALE}, with experimental fundamentals. CCCBDB rounds to whole cm⁻¹ and comes from another program’s optimisation, so it allows 5 cm⁻¹ (worst: HF and HCN ν₁, 1–4 cm⁻¹) where PySCF, run on the same footing, allows 0.5. benzene is left out here (72 gradients); the lab computes it on request.`,
  run: async (env) => {
    const rows: string[][] = [];
    let dPy = 0, dInt = 0, dCc = 0;
    const errs: number[] = [];
    const plots: Plot[] = [];
    for (const m of mols(env)) {
      const cm = cdb[m.id];
      if (!cm || FREQ_SKIP.has(m.id)) continue;
      env.progress?.(`${m.id} Hessian`);
      const { opt, ev } = await optimized(m.id, env);
      const vib = await vibrate(opt.atoms, ev);
      const py = (pyscfRef.optimized as unknown as Record<string, { frequencies: number[]; ir_intensities: number[] }>)[m.id];
      const ours = vib.modes.map((x) => x.frequency);
      const pyF = [...py.frequencies].sort((a, b) => a - b);
      dPy = Math.max(dPy, maxAbs(ours, pyF));
      const order = py.frequencies.map((f, k) => [f, py.ir_intensities[k]]).sort((a, b) => a[0] - b[0]);
      vib.modes.forEach((md, k) => (dInt = Math.max(dInt, Math.abs(md.intensity - order[k][1]))));
      const uniq = uniqueModes(vib);
      for (const hf of cm.hf_frequencies) {
        const u = uniq.reduce((best, x) => (Math.abs(x.freq - hf.freq) < Math.abs(best.freq - hf.freq) ? x : best));
        dCc = Math.max(dCc, Math.abs(u.freq - hf.freq));
        const exp = cm.exp_fundamentals.find((e) => e.mode === hf.mode);
        const scaled = u.freq * SCALE;
        const pct = exp ? (100 * (scaled - exp.fundamental)) / exp.fundamental : NaN;
        if (exp) errs.push(pct);
        rows.push([`${molecule(m.id).formula} ν${hf.mode}`, hf.sym, u.freq.toFixed(1), String(hf.freq), u.ir.toFixed(1), scaled.toFixed(0), exp ? String(exp.fundamental) : '–', Number.isFinite(pct) ? `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%` : '–']);
      }
      if (m.id === 'h2o' || m.id === 'h2co') {
        plots.push({
          title: `${molecule(m.id).formula}: scaled HF/6-31G* stick spectrum vs experimental band centres`,
          xLabel: 'wavenumber (cm⁻¹)',
          yLabel: 'km/mol',
          series: [
            { label: 'atomos (scaled)', x: uniq.flatMap((u) => [u.freq * SCALE, u.freq * SCALE, NaN]), y: uniq.flatMap((u) => [0, u.ir, NaN]), style: 'line', color: 1 },
            { label: 'experiment', x: cm.exp_fundamentals.map((e) => e.fundamental), y: cm.exp_fundamentals.map(() => 0), style: 'points', color: 2 },
          ],
        });
      }
    }
    const rmsPct = Math.sqrt(errs.reduce((s, e) => s + e * e, 0) / errs.length);
    return {
      metrics: [
        { label: 'frequencies vs PySCF analytic Hessian', value: dPy, limit: 0.5, unit: 'cm⁻¹' },
        { label: 'IR intensities vs PySCF', value: dInt, limit: 0.5, unit: 'km/mol' },
        { label: 'frequencies vs CCCBDB HF/6-31G*', value: dCc, limit: 5, unit: 'cm⁻¹' },
        { label: 'scaled vs experiment, RMS', value: rmsPct, unit: '%' },
        { label: 'scaled vs experiment, worst', value: Math.max(...errs.map(Math.abs)), unit: '%' },
      ],
      tables: [{ head: ['mode', 'sym', 'atomos', 'CCCBDB HF', 'IR km/mol', `× ${SCALE}`, 'experiment', 'Δ'], rows }],
      plots,
    };
  },
};

const h2Case: Case = {
  id: 'h2',
  title: 'H₂ dissociation: RHF fails, UHF fixes it',
  description:
    'RHF forces both electrons into one spatial orbital, so at long range half the wavefunction is H⁺ + H⁻ and the energy rises far above two H atoms. UHF breaks spin symmetry beyond the Coulson–Fischer point and goes to two H atoms, at the cost of spin contamination. exact curve: Sims & Hagstrom (2006) to 6 a₀ and Kołos & Wolniewicz (1965) beyond.',
  run: async () => {
    const plots: Plot[] = [];
    const metrics: Metric[] = [];
    for (const basis of ['sto-3g', '6-31g'] as BasisName[]) {
      const ref = (pyscfRef.h2 as Record<string, { r: number[]; rhf: number[]; uhf: number[] }>)[basis];
      const rhf: number[] = [], uhf: number[] = [];
      for (const r of ref.r) {
        const b = buildBasis([{ z: 1, xyz: [0, 0, 0] }, { z: 1, xyz: [0, 0, r] }], basis);
        rhf.push((await scf(b, TIGHT)).energy);
        const u = await scf(b, { method: 'uhf', guess: 'core', breakSymmetry: true, ...TIGHT, dTol: 1e-7 });
        uhf.push(u.energy);
      }
      const hAtom = (await scf(buildBasis([{ z: 1, xyz: [0, 0, 0] }], basis), { method: 'uhf', multiplicity: 2, ...TIGHT })).energy;
      const last = ref.r.length - 1;
      metrics.push(
        { label: `${basis.toUpperCase()} RHF vs PySCF`, value: maxAbs(rhf, ref.rhf), limit: 1e-8, unit: 'Eh' },
        { label: `${basis.toUpperCase()} UHF vs PySCF`, value: maxAbs(uhf, ref.uhf), limit: 1e-8, unit: 'Eh' },
        { label: `${basis.toUpperCase()} UHF(10 a₀) − 2E(H)`, value: Math.abs(uhf[last] - 2 * hAtom), limit: 1e-5, unit: 'Eh' },
        { label: `${basis.toUpperCase()} RHF(10 a₀) − 2E(H): the failure`, value: rhf[last] - 2 * hAtom, unit: 'Eh' },
      );
      plots.push({
        title: `H₂ in ${basis.toUpperCase()}`,
        xLabel: 'R (a₀)',
        yLabel: 'E (Eh)',
        yRange: [-1.2, -0.6],
        series: [
          { label: 'exact', x: h2Exact.r, y: h2Exact.e, style: 'line', color: 3 },
          { label: 'RHF', x: ref.r, y: rhf, style: 'line', color: 2 },
          { label: 'UHF', x: ref.r, y: uhf, style: 'dash', color: 1 },
        ],
      });
    }
    return { metrics, tables: [], plots };
  },
};

export const CASES: Case[] = [boysCase, szaboCase, ...BASES.map(pyscfCase), scanCase, geometryCase, frequencyCase, h2Case];

