import { BASIS_SETS, type Basis, type BasisName } from '../chem/basis.ts';
import { CASES } from '../chem/cases.ts';
import { LocalJK } from '../chem/scf.ts';
import { EriPool } from './pool.ts';

const size = Math.max(0, Math.min(8, (navigator.hardwareConcurrency ?? 4) - 1));
const pool = size >= 2 ? new EriPool(size) : null;
const jkFactory = (basis: Basis) => {
  const name = basis.name.toLowerCase() as BasisName;
  return pool && basis.nbf >= 20 && name in BASIS_SETS ? pool.prepare(basis.atoms, name, basis) : new LocalJK(basis);
};

self.onmessage = async (e: MessageEvent<{ ids: string[] }>) => {
  for (const id of e.data.ids) {
    const c = CASES.find((x) => x.id === id)!;
    const t0 = performance.now();
    try {
      const result = await c.run({ jkFactory, progress: (msg) => self.postMessage({ type: 'progress', id, msg }) });
      self.postMessage({ type: 'result', id, result, seconds: (performance.now() - t0) / 1000 });
    } catch (err) {
      self.postMessage({ type: 'error', id, message: (err as Error).message });
    }
  }
  self.postMessage({ type: 'done' });
};
