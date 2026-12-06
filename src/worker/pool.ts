import type { Atom, Basis, BasisName } from '../chem/basis.ts';
import { finishJK } from '../chem/eri.ts';
import type { JK, JKBuilder } from '../chem/scf.ts';
import type { Mat } from '../chem/linalg.ts';

export class EriPool {
  readonly size: number;
  private workers: Worker[] = [];
  private seq = 0;
  private waiting = new Map<number, { left: number; results: unknown[]; resolve: (r: unknown[]) => void; next?: (w: number) => void }>();

  constructor(size: number) {
    this.size = size;
    for (let k = 0; k < size; k++) {
      const w = new Worker(new URL('./eri.worker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (e) => {
        const job = this.waiting.get(e.data.seq);
        if (!job) return;
        job.results.push(e.data);
        job.next?.(k);
        if (--job.left === 0) {
          this.waiting.delete(e.data.seq);
          job.resolve(job.results);
        }
      };
      this.workers.push(w);
    }
  }

  private broadcast(make: (k: number, seq: number) => { msg: object; transfer?: Transferable[] }) {
    const seq = ++this.seq;
    return new Promise<unknown[]>((resolve) => {
      this.waiting.set(seq, { left: this.size, results: [], resolve });
      this.workers.forEach((w, k) => {
        const { msg, transfer } = make(k, seq);
        w.postMessage(msg, transfer ?? []);
      });
    });
  }

  async prepare(atoms: Atom[], basisName: BasisName, basis: Basis): Promise<JKBuilder> {
    await this.broadcast((k, seq) => ({ msg: { type: 'build', atoms, basis: basisName, part: k, nparts: this.size, seq } }));
    const n = basis.nbf;
    return {
      jk: async (Ds: Mat[]): Promise<JK> => {
        const parts = (await this.broadcast((_, seq) => ({ msg: { type: 'jk', D: Ds, seq } }))) as { Jl: Float64Array; Kl: Float64Array[] }[];
        const Jl = new Float64Array(n * n);
        const Kl = Ds.map(() => new Float64Array(n * n));
        for (const p of parts) {
          for (let i = 0; i < n * n; i++) Jl[i] += p.Jl[i];
          p.Kl.forEach((k, s) => {
            for (let i = 0; i < n * n; i++) Kl[s][i] += k[i];
          });
        }
        return finishJK(Jl, Kl, n);
      },
      gradient2e: async (Ds: Mat[]) => {
        for (const w of this.workers) w.postMessage({ type: 'grad-density', D: Ds });
        const nchunks = this.size * 12;
        const seq = ++this.seq;
        let given = 0;
        const give = (w: number) => {
          if (given < nchunks) this.workers[w].postMessage({ type: 'grad', chunk: given++, nchunks, seq });
        };
        const parts = (await new Promise<unknown[]>((resolve) => {
          this.waiting.set(seq, { left: nchunks, results: [], resolve, next: give });
          for (let w = 0; w < this.size; w++) give(w);
        })) as { g: Float64Array }[];
        const g = new Float64Array(parts[0].g.length);
        for (const p of parts) for (let k = 0; k < g.length; k++) g[k] += p.g[k];
        return g;
      },
    };
  }

  terminate() {
    for (const w of this.workers) w.terminate();
  }
}
