import { buildBasis, moveBasis, type Atom, type Basis, type BasisName } from '../chem/basis.ts';
import { buildPairs, EriStore, eriGradient, partition, quartetList, refreshPairs, SCHWARZ, type PairData } from '../chem/eri.ts';

const REBUILD = 1.0;

let store: EriStore | null = null;
let basis: Basis | null = null;
let pairs: PairData[] = [];
let key = '';
let refAtoms: Atom[] = [];
let lastAtoms: Atom[] = [];
let allQuartets: Int32Array = new Int32Array(0);
let cumCost = new Float64Array(1);
let gradD: Float64Array[] = [];
let derivPairs: ReturnType<typeof buildPairs> | null = null;

type Msg =
  | { type: 'build'; atoms: Atom[]; basis: BasisName; part: number; nparts: number; seq: number }
  | { type: 'jk'; D: Float64Array[]; seq: number }
  | { type: 'grad-density'; D: Float64Array[] }
  | { type: 'grad'; chunk: number; nchunks: number; seq: number };

const maxShift = (a: Atom[], b: Atom[]) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.hypot(a[i].xyz[0] - b[i].xyz[0], a[i].xyz[1] - b[i].xyz[1], a[i].xyz[2] - b[i].xyz[2]));
  return m;
};

self.onmessage = (e: MessageEvent<Msg>) => {
  const m = e.data;
  if (m.type === 'build') {
    derivPairs = null;
    const t0 = performance.now();
    const k = `${m.basis}|${m.part}/${m.nparts}|${m.atoms.map((a) => a.z).join(',')}`;
    let mode = 'full';
    if (store && basis && k === key && maxShift(m.atoms, refAtoms) < REBUILD) {
      const moved = new Uint8Array(m.atoms.length);
      m.atoms.forEach((a, i) => (moved[i] = a.xyz.some((x, c) => x !== lastAtoms[i].xyz[c]) ? 1 : 0));
      moveBasis(basis, m.atoms);
      basis.atoms = m.atoms;
      refreshPairs(basis, pairs, moved);
      store.refresh(pairs, moved);
      mode = 'update';
    } else {
      basis = buildBasis(m.atoms, m.basis);
      const built = buildPairs(basis);
      pairs = built.pairs;
      const list = quartetList(basis, built.Q, SCHWARZ * 1e-4);
      store = new EriStore(basis, pairs, list, partition(list, m.nparts)[m.part]);
      allQuartets = list.quartets;
      cumCost = new Float64Array(list.cost.length + 1);
      for (let i = 0; i < list.cost.length; i++) cumCost[i + 1] = cumCost[i] + list.cost[i];
      refAtoms = m.atoms;
      key = k;
    }
    lastAtoms = m.atoms;
    self.postMessage({ type: 'built', seq: m.seq, ms: performance.now() - t0, mode, integrals: store!.values.length });
  } else if (m.type === 'grad-density') {
    gradD = m.D;
    derivPairs ??= buildPairs(basis!, true);
  } else if (m.type === 'grad') {
    const total = cumCost[cumCost.length - 1];
    const at = (c: number) => {
      let lo = 0, hi = cumCost.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (cumCost[mid] < c) lo = mid + 1;
        else hi = mid;
      }
      return lo;
    };
    const i0 = m.chunk === 0 ? 0 : at((total * m.chunk) / m.nchunks);
    const i1 = m.chunk === m.nchunks - 1 ? cumCost.length - 1 : at((total * (m.chunk + 1)) / m.nchunks);
    const g = eriGradient(basis!, gradD, SCHWARZ, allQuartets.subarray(4 * i0, 4 * i1), derivPairs!);
    self.postMessage({ type: 'grad', seq: m.seq, g }, { transfer: [g.buffer] });
  } else if (m.type === 'jk') {
    const n = basis!.nbf;
    const Dsum = m.D.length === 1 ? m.D[0] : m.D[0].map((v, k) => v + m.D[1][k]);
    const Jl = new Float64Array(n * n);
    const Kl = m.D.map(() => new Float64Array(n * n));
    store!.accumulate(Dsum, m.D, Jl, Kl);
    self.postMessage({ type: 'jk', seq: m.seq, Jl, Kl }, { transfer: [Jl.buffer, ...Kl.map((k) => k.buffer)] });
  }
};
