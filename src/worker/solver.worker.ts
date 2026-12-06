import type { Atom, Basis } from '../chem/basis.ts';
import { Engine, type Solution } from '../chem/engine.ts';
import { scanGeometry, cloneAtoms } from '../chem/molecules.ts';
import { optimize } from '../chem/optimize.ts';
import { packBasis, packDensityHermite, spinSquared } from '../chem/pack.ts';
import { totalDensity } from '../chem/properties.ts';
import { LocalJK } from '../chem/scf.ts';
import { labelOrbitals } from '../chem/symmetry.ts';
import { vibrate } from '../chem/vibrations.ts';
import { EriPool } from './pool.ts';
import type { Config, Request, Response, SolutionMsg } from './protocol.ts';

const POOL_MIN_NBF = 20;
let poolSize = Math.max(0, Math.min(8, (navigator.hardwareConcurrency ?? 4) - 1));
let pool: EriPool | null = null;

let config: Config | null = null;
let engine: Engine | null = null;
let wantEsp = false;
let pendingSolve: { id: number; atoms: Atom[]; interactive: boolean } | null = null;
let task: Request | null = null;
let busy = false;
let cancelled = false;
let lastWorkers = 1;

const post = (m: Response, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);
const yieldEvents = () => new Promise<void>((r) => setTimeout(r, 0));

const jkFactory = async (basis: Basis) => {
  if (basis.nbf >= POOL_MIN_NBF && poolSize >= 2) {
    pool ??= new EriPool(poolSize);
    lastWorkers = pool.size;
    return pool.prepare(basis.atoms, config!.basis, basis);
  }
  lastWorkers = 1;
  return new LocalJK(basis);
};

const makeEngine = (c: Config) =>
  new Engine({ basis: c.basis, method: c.method, charge: c.charge, multiplicity: c.multiplicity, jkFactory });

const pack = (s: Solution, id: number, atoms: Atom[], taskName?: 'relax' | 'scan', loose = false): { msg: SolutionMsg; transfer: Transferable[] } => {
  const r = s.result;
  const C = r.C.map((c) => Float32Array.from(c));
  const labels = r.eps.map((e, k) => labelOrbitals(r.basis, r.S, r.C[k], e, atoms));
  const gpu = packBasis(r.basis);
  const herm = wantEsp ? packDensityHermite(r.basis, totalDensity(r)) : { data: new Float32Array(0), count: 0 };
  const msg: SolutionMsg = {
    type: 'solution',
    version: config!.version,
    id,
    atoms,
    energy: s.energy,
    converged: r.converged,
    iterations: r.iterations,
    strategy: r.strategy,
    method: r.method,
    nbf: r.nbf,
    nmo: r.nmo,
    nalpha: r.nalpha,
    nbeta: r.nbeta,
    eps: r.eps,
    C,
    labels: labels.map((l) => l.labels),
    pointGroup: labels[0].group,
    dipole: s.dipole,
    charges: s.charges,
    spin2: r.method === 'uhf' ? spinSquared(r.D[0], r.D[1], r.S, r.nalpha, r.nbeta) : undefined,
    timings: { integrals: s.timings.integrals, scf: s.timings.scf, total: s.timings.total },
    loose,
    workers: lastWorkers,
    gpu,
    hermite: herm.data,
    npairs: herm.count,
    task: taskName,
  };
  return { msg, transfer: [...C.map((c) => c.buffer), gpu.shells.buffer, gpu.prims.buffer, herm.data.buffer] };
};

const send = (s: Solution, id: number, atoms: Atom[], taskName?: 'relax' | 'scan', loose = false) => {
  const { msg, transfer } = pack(s, id, atoms, taskName, loose);
  post(msg, transfer);
};

const runTask = async (t: Request) => {
  const version = config!.version;
  const stale = () => cancelled || config!.version !== version;
  const eng = engine!;
  if (t.type === 'relax') {
    let step = 0;
    const res = await optimize(
      t.atoms,
      async (atoms) => {
        await yieldEvents();
        if (stale()) throw new Error('cancelled');
        const s = await eng.solve(atoms, { withGradient: true });
        send(s, -1, cloneAtoms(atoms), 'relax');
        return { energy: s.energy, gradient: s.gradient! };
      },
      {
        gmax: 1e-5,
        grms: 1e-5,
        onStep: (s) => post({ type: 'relax-step', version, step: ++step, energy: s.energy, gmax: s.gmax, atoms: s.atoms }),
      },
    );
    post({ type: 'relax-done', version, converged: res.converged, steps: res.steps.length, atoms: res.atoms, energy: res.energy });
  } else if (t.type === 'vibrate') {
    const vib = await vibrate(
      t.atoms,
      async (atoms) => {
        await yieldEvents();
        if (stale()) throw new Error('cancelled');
        const s = await eng.solve(atoms, { withGradient: true });
        return { gradient: s.gradient!, dipole: s.dipole };
      },
      undefined,
      (k, n) => post({ type: 'progress', version, task: 'vibrate', done: k, total: n }),
    );
    await eng.solve(t.atoms);
    post({ type: 'vibrations', version, atoms: t.atoms, modes: vib.modes, linear: vib.linear });
  } else if (t.type === 'scan') {
    const scanEngine = makeEngine(config!);
    for (let i = 0; i < t.values.length; i++) {
      await yieldEvents();
      if (stale()) {
        post({ type: 'scan-done', version, cancelled: true });
        return;
      }
      const breakSymmetry = config!.method === 'uhf' && config!.multiplicity === 1;
      const s = await scanEngine.solve(scanGeometry(t.atoms, t.spec, t.values[i]), { breakSymmetry });
      post({ type: 'scan-point', version, value: t.values[i], energy: s.result.converged ? s.energy : NaN, index: i });
    }
    post({ type: 'scan-done', version, cancelled: false });
  }
};

const pump = async () => {
  if (busy || !engine) return;
  busy = true;
  try {
    while (true) {
      if (pendingSolve) {
        const { id, atoms, interactive } = pendingSolve;
        pendingSolve = null;
        const s = await engine.solve(atoms, { loose: interactive });
        send(s, id, atoms, undefined, interactive);
        await yieldEvents();
        continue;
      }
      if (task) {
        const t = task;
        task = null;
        cancelled = false;
        try {
          await runTask(t);
        } catch (e) {
          if ((e as Error).message !== 'cancelled') throw e;
          if (t.type === 'scan') post({ type: 'scan-done', version: config!.version, cancelled: true });
        }
        continue;
      }
      break;
    }
  } catch (e) {
    post({ type: 'error', version: config?.version ?? 0, message: (e as Error).message ?? String(e) });
  } finally {
    busy = false;
  }
};

self.onmessage = (e: MessageEvent<Request>) => {
  const m = e.data;
  switch (m.type) {
    case 'configure':
      config = m.config;
      engine = makeEngine(m.config);
      cancelled = true;
      task = null;
      pendingSolve = { id: 0, atoms: m.config.atoms, interactive: false };
      break;
    case 'options':
      wantEsp = m.esp;
      if (m.workers !== undefined && m.workers !== poolSize) {
        pool?.terminate();
        pool = null;
        poolSize = m.workers;
      }
      return;
    case 'solve':
      pendingSolve = { id: m.id, atoms: m.atoms, interactive: !!m.interactive };
      break;
    case 'relax':
    case 'vibrate':
    case 'scan':
      cancelled = true;
      task = m;
      break;
    case 'cancel':
      cancelled = true;
      task = null;
      return;
  }
  void pump();
};
