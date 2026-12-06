import type { Atom, BasisName } from '../chem/basis.ts';
import type { Method } from '../chem/scf.ts';
import type { ScanSpec } from '../chem/molecules.ts';

export interface Config {
  version: number;
  atoms: Atom[];
  basis: BasisName;
  method: Method;
  charge: number;
  multiplicity: number;
}

export type Request =
  | { type: 'configure'; config: Config }
  | { type: 'solve'; id: number; atoms: Atom[]; interactive?: boolean }
  | { type: 'relax'; atoms: Atom[] }
  | { type: 'vibrate'; atoms: Atom[] }
  | { type: 'scan'; atoms: Atom[]; spec: ScanSpec; values: number[] }
  | { type: 'cancel' }
  | { type: 'options'; esp: boolean; workers?: number };

export interface GpuBasis {
  shells: Float32Array;
  prims: Float32Array;
  nbf: number;
  nshell: number;
}

export interface SolutionMsg {
  type: 'solution';
  version: number;
  id: number;
  atoms: Atom[];
  energy: number;
  converged: boolean;
  iterations: number;
  strategy: string;
  method: Method;
  nbf: number;
  nmo: number;
  nalpha: number;
  nbeta: number;
  eps: Float64Array[];
  C: Float32Array[];
  labels: string[][];
  pointGroup: string;
  dipole: [number, number, number];
  charges: Float64Array;
  spin2?: number;
  timings: { integrals: number; scf: number; total: number };
  loose: boolean;
  workers: number;
  gpu: GpuBasis;
  hermite: Float32Array;
  npairs: number;
  task?: 'relax' | 'scan';
}

export type Response =
  | SolutionMsg
  | { type: 'relax-step'; version: number; step: number; energy: number; gmax: number; atoms: Atom[] }
  | { type: 'relax-done'; version: number; converged: boolean; steps: number; atoms: Atom[]; energy: number }
  | { type: 'progress'; version: number; task: string; done: number; total: number }
  | { type: 'vibrations'; version: number; atoms: Atom[]; modes: { frequency: number; intensity: number; displacement: Float64Array; reducedMass: number }[]; linear: boolean }
  | { type: 'scan-point'; version: number; value: number; energy: number; index: number }
  | { type: 'scan-done'; version: number; cancelled: boolean }
  | { type: 'error'; version: number; message: string };
