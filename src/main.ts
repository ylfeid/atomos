import type { Atom, BasisName } from './chem/basis.ts';
import { BASIS_SETS } from './chem/basis.ts';
import { ATOM_COLOR, BOHR, COVALENT_RADIUS, DEBYE, HARTREE_EV, SYMBOLS } from './chem/elements.ts';
import { MOLECULES, cloneAtoms, toAtoms, type Molecule } from './chem/molecules.ts';
import { bonded } from './chem/optimize.ts';
import type { Method } from './chem/scf.ts';
import pyscfRef from './chem/reference/pyscf.json';
import cccbdb from './chem/reference/cccbdb.json';
import h2exact from './chem/reference/h2-exact.json';
import { OrbitCamera } from './gpu/camera.ts';
import { addV, dot, norm, sub, type Vec3 } from './gpu/math.ts';
import { Renderer, type SurfaceMode } from './gpu/renderer.ts';
import { Chart, type Series } from './ui/charts.ts';
import type { Request, Response, SolutionMsg } from './worker/protocol.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');

const fail = (reason?: string) => {
  $('unsupported').hidden = false;
  if (reason) $('unsupported-reason').textContent = reason;
};

type Display = SurfaceMode;
type Labels = 'none' | 'symbols' | 'charges';
interface Mode {
  frequency: number;
  intensity: number;
  displacement: Float64Array;
  reducedMass: number;
}

const SCALE = cccbdb.scale_factor as number;
const CCC = cccbdb.molecules as Record<string, { exp_fundamentals: { mode: number; sym: string; fundamental: number }[]; coords: { label: string; kind: string; elements: string[]; hf: number; exp: number }[] }>;

const atomRadius = (z: number) => (0.28 + 0.42 * COVALENT_RADIUS[z]) / BOHR;
const fmtE = (e: number) => e.toFixed(6);

const measure = (atoms: Atom[], kind: string, idx: number[]) => {
  const p = idx.map((i) => atoms[i].xyz as Vec3);
  if (kind === 'r') return Math.hypot(...sub(p[0], p[1])) * BOHR;
  const u = norm(sub(p[0], p[1])), v = norm(sub(p[2], p[1]));
  return (Math.acos(Math.max(-1, Math.min(1, dot(u, v)))) * 180) / Math.PI;
};

const internals = (atoms: Atom[]) => {
  const out: { kind: 'r' | 'a'; idx: number[]; label: string }[] = [];
  const sym = (i: number) => `${SYMBOLS[atoms[i].z]}${i + 1}`;
  for (let i = 0; i < atoms.length; i++) for (let j = i + 1; j < atoms.length; j++) if (bonded(atoms, i, j)) out.push({ kind: 'r', idx: [i, j], label: `r(${sym(i)}–${sym(j)})` });
  for (let c = 0; c < atoms.length; c++) {
    const nb = atoms.map((_, k) => k).filter((k) => k !== c && bonded(atoms, c, k));
    for (let a = 0; a < nb.length; a++) for (let b = a + 1; b < nb.length; b++) out.push({ kind: 'a', idx: [nb[a], c, nb[b]], label: `∠${sym(nb[a])}${sym(c)}${sym(nb[b])}` });
  }
  return out.slice(0, 14);
};

class App {
  renderer: Renderer;
  camera = new OrbitCamera();
  worker: Worker;
  mol: Molecule = MOLECULES[4];
  basis: BasisName = '6-31g*';
  method: Method = 'rhf';
  display: Display = 'orbital';
  labels: Labels = 'symbols';
  iso = 0.05;
  quality = 72;
  atoms: Atom[] = [];
  version = 0;
  solveId = 0;
  sol: SolutionMsg | null = null;
  orbitalOffset = 0;
  orbitalSpin = 0;
  prevCoef: Float32Array | null = null;
  dragging: { atom: number; plane: { p: Vec3; n: Vec3 }; offset: Vec3 } | null = null;
  hover = -1;
  busy = '';
  vib: { modes: Mode[]; atoms: Atom[]; linear: boolean } | null = null;
  activeMode = -1;
  scan: { x: number[]; y: number[]; basis: BasisName; method: Method } | null = null;
  scanning = false;
  solveTimes: number[] = [];
  dirtyScene = true;
  lastInteraction = 0;
  frameDt = 16;
  slowFrames = 0;
  shotRequested = false;
  charts: { scan: Chart; ir: Chart };
  ladderHit: { x0: number; x1: number; y: number; k: number; spin: number }[] = [];

  constructor(renderer: Renderer) {
    this.renderer = renderer;
    this.worker = new Worker(new URL('./worker/solver.worker.ts', import.meta.url), { type: 'module' });
    this.worker.onmessage = (e: MessageEvent<Response>) => this.onMessage(e.data);
    this.worker.onerror = (e) => this.setState(`worker error: ${e.message}`);
    this.charts = { scan: new Chart($<HTMLCanvasElement>('chart-scan')), ir: new Chart($<HTMLCanvasElement>('chart-ir')) };
    this.readUrl();
    this.buildControls();
    this.bindPointer();
    this.bindKeys();
    this.fillSources();
    this.load(this.mol, true);
    new ResizeObserver(() => this.resize()).observe($('viewport'));
    this.resize();
    requestAnimationFrame((t) => this.frame(t));
  }

  readUrl() {
    const q = new URLSearchParams(location.search);
    const m = MOLECULES.find((x) => x.id === q.get('m'));
    if (m) this.mol = m;
    const b = q.get('b');
    if (b && b in BASIS_SETS) this.basis = b as BasisName;
    if (q.get('method') === 'uhf') this.method = 'uhf';
    const d = q.get('view');
    if (d === 'orbital' || d === 'density' || d === 'esp' || d === 'none') this.display = d;
    if (q.has('orb')) this.orbitalOffset = Number(q.get('orb')) || 0;
    if (q.has('iso')) this.iso = Math.min(0.2, Math.max(0.001, Number(q.get('iso')) || 0.05));
    const lab = q.get('labels');
    if (lab === 'none' || lab === 'symbols' || lab === 'charges') this.labels = lab;
    if (q.has('q')) this.quality = Number(q.get('q')) || 72;
    if (q.has('workers')) this.workers = Math.max(0, Math.min(16, Number(q.get('workers')) || 0));
    const cam = q.get('cam')?.split(',').map(Number);
    if (cam && cam.length === 3 && cam.every(Number.isFinite)) this.urlCamera = cam;
  }
  urlCamera: number[] | null = null;
  workers: number | undefined;

  writeUrl() {
    const q = new URLSearchParams();
    q.set('m', this.mol.id);
    q.set('b', this.basis);
    if (this.method !== 'rhf') q.set('method', this.method);
    q.set('view', this.display);
    if (this.orbitalOffset !== 0) q.set('orb', String(this.orbitalOffset));
    q.set('iso', String(+this.iso.toPrecision(3)));
    if (this.labels !== 'symbols') q.set('labels', this.labels);
    if (this.quality !== 72) q.set('q', String(this.quality));
    const p = this.camera.pose;
    q.set('cam', [p.yaw, p.pitch, p.distance].map((x) => +x.toFixed(3)).join(','));
    history.replaceState(null, '', `?${q}`);
  }

  setState(s: string) {
    $('s-state').textContent = s;
  }

  load(m: Molecule, keepCamera = false) {
    this.mol = m;
    this.atoms = toAtoms(m.atoms);
    this.vib = null;
    this.activeMode = -1;
    this.scan = null;
    this.prevCoef = null;
    this.sol = null;
    if (!keepCamera || !this.urlCamera) this.frameCamera(keepCamera ? 0 : 600);
    else {
      const [yaw, pitch, distance] = this.urlCamera;
      this.camera.animateTo({ target: this.center(), yaw, pitch, distance }, 0);
    }
    this.urlCamera = null;
    this.configure();
    this.updateMoleculeButtons();
    this.renderMolInfo();
    this.renderVibrations();
    this.renderScan();
    this.writeUrl();
  }

  center(): Vec3 {
    const c: Vec3 = [0, 0, 0];
    for (const a of this.atoms) for (let k = 0; k < 3; k++) c[k] += a.xyz[k] / this.atoms.length;
    return c;
  }

  frameCamera(ms: number) {
    const c = this.center();
    let r = 1;
    for (const a of this.atoms) r = Math.max(r, Math.hypot(...sub(a.xyz as Vec3, c)));
    const distance = Math.max(10, ((r + 3.2) / Math.tan(this.camera.fov / 2)) * 0.95);
    this.camera.animateTo({ target: c, yaw: 0.5, pitch: 0.3, distance }, reducedMotion.matches ? 0 : ms);
  }

  configure() {
    this.version++;
    const multiplicity = this.mol.multiplicity;
    this.post({ type: 'options', esp: this.display === 'esp', workers: this.workers });
    this.post({ type: 'configure', config: { version: this.version, atoms: cloneAtoms(this.atoms), basis: this.basis, method: this.method, charge: this.mol.charge, multiplicity } });
    this.busy = '';
    this.scanning = false;
    this.setState('solving…');
    this.dirtyScene = true;
  }

  post(m: Request) {
    this.worker.postMessage(m);
  }

  requestSolve(interactive = false) {
    this.post({ type: 'solve', id: ++this.solveId, atoms: cloneAtoms(this.atoms), interactive });
  }

  onMessage(m: Response) {
    if (m.version !== this.version) return;
    switch (m.type) {
      case 'solution':
        this.onSolution(m);
        break;
      case 'relax-step':
        $('hud-task').textContent = `relax step ${m.step} · E ${fmtE(m.energy)} · |g|max ${m.gmax.toExponential(1)}`;
        break;
      case 'relax-done':
        this.busy = '';
        this.atoms = m.atoms;
        this.dirtyScene = true;
        $('hud-task').textContent = m.converged ? `relaxed in ${m.steps} steps` : `stopped after ${m.steps} steps`;
        this.requestSolve();
        this.renderGeometry();
        this.updateButtons();
        break;
      case 'progress':
        $('hud-task').textContent = `Hessian ${m.done}/${m.total} displacements`;
        break;
      case 'vibrations':
        this.busy = '';
        this.vib = { modes: m.modes, atoms: m.atoms, linear: m.linear };
        this.activeMode = -1;
        $('hud-task').textContent = `${m.modes.length} modes`;
        this.renderVibrations();
        this.updateButtons();
        break;
      case 'scan-point':
        if (this.scan) {
          this.scan.x[m.index] = this.scanValues()[m.index];
          this.scan.y[m.index] = m.energy;
          $('hud-task').textContent = `scan ${m.index + 1}/${this.scanValues().length}`;
          this.renderScan();
        }
        break;
      case 'scan-done':
        this.scanning = false;
        this.busy = '';
        $('hud-task').textContent = m.cancelled ? 'scan stopped' : '';
        this.updateButtons();
        break;
      case 'error':
        this.busy = '';
        this.setState(`error: ${m.message}`);
        this.updateButtons();
        break;
    }
  }

  onSolution(s: SolutionMsg) {
    this.sol = s;
    if (s.task !== 'relax' && !this.dragging && this.busy !== 'relax') {
    } else if (s.task === 'relax') {
      this.atoms = s.atoms;
      this.dirtyScene = true;
    }
    const now = performance.now();
    this.solveTimes.push(now);
    while (this.solveTimes.length && now - this.solveTimes[0] > 2000) this.solveTimes.shift();
    $('s-energy').textContent = fmtE(s.energy);
    $('s-nbf').textContent = String(s.nbf);
    $('s-iter').textContent = String(s.iterations);
    $('s-time').textContent = `${s.timings.total.toFixed(0)} ms${s.workers > 1 ? ` (${s.workers} workers)` : ''}`;
    this.setState(s.converged ? '' : `not converged (${s.strategy})`);
    this.updateField();
    if (this.display === 'esp') this.renderer.setEsp(s.hermite, s.atoms.map((a) => ({ xyz: a.xyz, z: a.z })));
    this.renderLadder();
    this.renderProperties();
    this.renderGeometry();
    this.updateHud();
  }

  orbitalIndex() {
    const s = this.sol!;
    const nocc = this.orbitalSpin === 0 ? s.nalpha : s.nbeta;
    return Math.max(0, Math.min(s.nmo - 1, nocc - 1 + this.orbitalOffset));
  }

  updateField() {
    const s = this.sol;
    if (!s) return;
    const n = s.nbf, m = s.nmo;
    let coef: Float32Array;
    let occ: Float32Array;
    const density = this.display === 'density' || this.display === 'esp';
    if (!density) {
      const spin = Math.min(this.orbitalSpin, s.C.length - 1);
      const k = this.orbitalIndex();
      coef = new Float32Array(n);
      for (let mu = 0; mu < n; mu++) coef[mu] = s.C[spin][mu * m + k];
      if (this.prevCoef && this.prevCoef.length === n) {
        let d = 0;
        for (let mu = 0; mu < n; mu++) d += coef[mu] * this.prevCoef[mu];
        if (d < 0) for (let mu = 0; mu < n; mu++) coef[mu] = -coef[mu];
      }
      this.prevCoef = coef;
      occ = new Float32Array([1]);
    } else {
      const cols: { spin: number; k: number; w: number }[] = [];
      if (s.method === 'rhf') for (let k = 0; k < s.nalpha; k++) cols.push({ spin: 0, k, w: 2 });
      else {
        for (let k = 0; k < s.nalpha; k++) cols.push({ spin: 0, k, w: 1 });
        for (let k = 0; k < s.nbeta; k++) cols.push({ spin: 1, k, w: 1 });
      }
      coef = new Float32Array(cols.length * n);
      cols.forEach((c, j) => {
        for (let mu = 0; mu < n; mu++) coef[j * n + mu] = s.C[c.spin][mu * m + c.k];
      });
      occ = Float32Array.from(cols.map((c) => c.w));
    }
    this.renderer.mode = this.display;
    this.renderer.iso = this.display === 'orbital' ? this.iso : this.display === 'density' ? this.iso : 0.002;
    this.renderer.setField({ shells: s.gpu.shells, prims: s.gpu.prims, nbf: n, nshell: s.gpu.nshell, coef, occ, density, centers: s.atoms.map((a) => a.xyz) });
  }

  sceneAtoms() {
    let atoms = this.atoms;
    if (this.vib && this.activeMode >= 0 && !reducedMotion.matches) {
      const md = this.vib.modes[this.activeMode];
      const t = performance.now() / 1000;
      const amp = this.modeAmplitude(md) * Math.sin(2 * Math.PI * 0.8 * t);
      atoms = this.vib.atoms.map((a, i) => ({ z: a.z, xyz: [0, 1, 2].map((c) => a.xyz[c] + amp * md.displacement[3 * i + c]) as [number, number, number] }));
    }
    return atoms;
  }

  modeAmplitude(md: Mode) {
    let mx = 0;
    for (let i = 0; i < md.displacement.length / 3; i++) mx = Math.max(mx, Math.hypot(md.displacement[3 * i], md.displacement[3 * i + 1], md.displacement[3 * i + 2]));
    return 0.35 / Math.max(mx, 1e-9);
  }

  pushScene() {
    const atoms = this.sceneAtoms();
    const bonds: { a: number; b: number }[] = [];
    for (let i = 0; i < atoms.length; i++) for (let j = i + 1; j < atoms.length; j++) if (bonded(atoms, i, j)) bonds.push({ a: i, b: j });
    const drag = this.dragging?.atom ?? -1;
    this.renderer.setScene(
      atoms.map((a, i) => ({ xyz: a.xyz, radius: atomRadius(a.z), color: ATOM_COLOR[a.z], highlight: i === drag ? 1 : i === this.hover ? 0.5 : 0 })),
      bonds,
    );
  }

  resize() {
    const c = $<HTMLCanvasElement>('scene');
    const o = $<HTMLCanvasElement>('overlay');
    const r = c.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio, 2);
    for (const cv of [c, o]) {
      cv.width = Math.max(1, Math.round(r.width * dpr));
      cv.height = Math.max(1, Math.round(r.height * dpr));
    }
    this.renderLadder();
  }

  frame(t: number) {
    const dt = t - (this.lastFrame || t);
    this.lastFrame = t;
    this.frameDt = this.frameDt * 0.9 + dt * 0.1;
    const moving = this.camera.update(t);
    const animating = this.vib && this.activeMode >= 0 && !reducedMotion.matches;
    if (this.dirtyScene || animating || this.dragging || moving) {
      this.pushScene();
      this.dirtyScene = false;
    }
    const idle = !this.dragging && t - this.lastInteraction > 250;
    const res = idle ? this.quality : Math.min(this.quality, 44);
    if (res !== this.renderer.resolution) {
      this.renderer.resolution = res;
      this.renderer.invalidate();
    }
    this.renderer.mode = animating ? 'none' : this.display;
    this.renderer.render(this.camera, t / 1000);
    if (this.shotRequested) {
      this.shotRequested = false;
      $<HTMLCanvasElement>('scene').toBlob((b) => b && download(`atomos-${this.mol.id}-${this.display}.png`, b));
    }
    if (idle && this.frameDt > 45 && this.quality > 40) {
      if (++this.slowFrames > 40) {
        this.quality -= 12;
        this.slowFrames = 0;
        this.renderer.invalidate();
        this.updateQualityButtons();
      }
    } else this.slowFrames = 0;
    const ls = this.renderer.lastSurface;
    $('s-grid').textContent = ls.points ? ls.dims.join('×') : '–';
    $('s-rate').textContent = this.solveTimes.length > 1 ? (((this.solveTimes.length - 1) * 1000) / (this.solveTimes[this.solveTimes.length - 1] - this.solveTimes[0])).toFixed(1) : '–';
    this.drawOverlay();
    if (moving && t - this.lastUrl > 400) {
      this.lastUrl = t;
      this.writeUrl();
    }
    requestAnimationFrame((tt) => this.frame(tt));
  }
  lastFrame = 0;
  lastUrl = 0;

  drawOverlay() {
    const o = $<HTMLCanvasElement>('overlay');
    const ctx = o.getContext('2d')!;
    ctx.clearRect(0, 0, o.width, o.height);
    const dpr = o.width / o.getBoundingClientRect().width || 1;
    const w = o.width / dpr, h = o.height / dpr;
    ctx.save();
    ctx.scale(dpr, dpr);
    const atoms = this.sceneAtoms();
    if (this.labels !== 'none') {
      ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      const charges = this.sol && this.sol.charges.length === atoms.length ? this.sol.charges : null;
      atoms.forEach((a, i) => {
        const [x, y, z] = this.camera.project(a.xyz as Vec3, w, h);
        if (z < -1 || z > 1) return;
        const text = this.labels === 'charges' && charges ? `${charges[i] >= 0 ? '+' : '−'}${Math.abs(charges[i]).toFixed(2)}` : SYMBOLS[a.z];
        ctx.fillStyle = 'rgba(0,0,0,0.72)';
        const tw = ctx.measureText(text).width + 8;
        ctx.fillRect(x - tw / 2, y - 8, tw, 16);
        ctx.fillStyle = '#f2f2f2';
        ctx.fillText(text, x, y);
      });
    }
    if (this.vib && this.activeMode >= 0) {
      const md = this.vib.modes[this.activeMode];
      const amp = this.modeAmplitude(md) * 2.2;
      ctx.strokeStyle = '#f2f2f2';
      ctx.fillStyle = '#f2f2f2';
      ctx.lineWidth = 2;
      this.vib.atoms.forEach((a, i) => {
        const d: Vec3 = [md.displacement[3 * i] * amp, md.displacement[3 * i + 1] * amp, md.displacement[3 * i + 2] * amp];
        if (Math.hypot(...d) < 0.08) return;
        const [x0, y0] = this.camera.project(a.xyz as Vec3, w, h);
        const [x1, y1] = this.camera.project(addV(a.xyz as Vec3, d), w, h);
        const ang = Math.atan2(y1 - y0, x1 - x0);
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x1 - 8 * Math.cos(ang - 0.4), y1 - 8 * Math.sin(ang - 0.4));
        ctx.lineTo(x1 - 8 * Math.cos(ang + 0.4), y1 - 8 * Math.sin(ang + 0.4));
        ctx.fill();
      });
    }
    ctx.restore();
  }

  pick(x: number, y: number) {
    const r = $<HTMLCanvasElement>('overlay').getBoundingClientRect();
    const { origin, dir } = this.camera.ray(x, y, r.width, r.height);
    let best = -1;
    let bt = Infinity;
    this.atoms.forEach((a, i) => {
      const oc = sub(origin, a.xyz as Vec3);
      const rad = atomRadius(a.z) * 1.15;
      const b = dot(oc, dir);
      const c = dot(oc, oc) - rad * rad;
      const disc = b * b - c;
      if (disc < 0) return;
      const t = -b - Math.sqrt(disc);
      if (t > 0 && t < bt) {
        bt = t;
        best = i;
      }
    });
    return { atom: best, origin, dir };
  }

  bindPointer() {
    const el = $<HTMLCanvasElement>('overlay');
    let mode: 'orbit' | 'pan' | 'atom' | null = null;
    let last = [0, 0];
    el.addEventListener('contextmenu', (e) => e.preventDefault());
    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId);
      last = [e.offsetX, e.offsetY];
      this.lastInteraction = performance.now();
      const hit = this.pick(e.offsetX, e.offsetY);
      if (e.button === 0 && !e.shiftKey && hit.atom >= 0 && !this.busy && this.activeMode < 0) {
        const p = this.atoms[hit.atom].xyz as Vec3;
        const { forward } = this.camera.basis();
        const t = dot(sub(p, hit.origin), forward) / dot(hit.dir, forward);
        const onPlane = addV(hit.origin, [hit.dir[0] * t, hit.dir[1] * t, hit.dir[2] * t]);
        this.dragging = { atom: hit.atom, plane: { p, n: forward }, offset: sub(p, onPlane) };
        mode = 'atom';
        el.classList.add('dragging');
      } else mode = e.button === 2 || e.shiftKey ? 'pan' : 'orbit';
    });
    el.addEventListener('pointermove', (e) => {
      const dx = e.offsetX - last[0], dy = e.offsetY - last[1];
      last = [e.offsetX, e.offsetY];
      if (!mode) {
        const h = this.pick(e.offsetX, e.offsetY).atom;
        if (h !== this.hover) {
          this.hover = h;
          this.dirtyScene = true;
          el.classList.toggle('grab', h >= 0);
        }
        return;
      }
      this.lastInteraction = performance.now();
      if (mode === 'orbit') this.camera.orbit(dx, dy);
      else if (mode === 'pan') this.camera.pan(dx, dy, el.getBoundingClientRect().height);
      else if (mode === 'atom' && this.dragging) {
        const { origin, dir } = this.pick(e.offsetX, e.offsetY);
        const { p, n } = this.dragging.plane;
        const t = dot(sub(p, origin), n) / dot(dir, n);
        const q = addV(addV(origin, [dir[0] * t, dir[1] * t, dir[2] * t]), this.dragging.offset);
        const a = this.dragging.atom;
        const ok = this.atoms.every((b, j) => j === a || Math.hypot(...sub(q, b.xyz as Vec3)) > 0.6);
        if (ok) {
          this.atoms[a].xyz = q;
          this.dirtyScene = true;
          this.vib = null;
          this.requestSolve(true);
        }
      }
    });
    const end = () => {
      if (mode === 'atom') {
        this.requestSolve();
        this.renderVibrations();
        this.renderGeometry();
      }
      if (mode === 'orbit' || mode === 'pan') this.writeUrl();
      mode = null;
      this.dragging = null;
      this.dirtyScene = true;
      this.lastInteraction = performance.now();
      el.classList.remove('dragging');
    };
    el.addEventListener('pointerup', end);
    el.addEventListener('pointercancel', end);
    el.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        this.camera.zoom(Math.exp(e.deltaY * 0.0012));
        this.lastInteraction = performance.now();
        this.writeUrl();
      },
      { passive: false },
    );
  }

  bindKeys() {
    addEventListener('keydown', (e) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.metaKey || e.ctrlKey) return;
      const k = e.key.toLowerCase();
      if (k === 'o') this.relax();
      else if (k === 'v') this.vibrate();
      else if (k === 's') this.runScan();
      else if (k === 'r') this.reset();
      else if (k === 'p') this.shotRequested = true;
      else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        e.preventDefault();
        this.selectOrbital(this.orbitalOffset + (e.key === 'ArrowUp' ? 1 : -1), this.orbitalSpin);
      } else return;
    });
  }

  relax() {
    if (this.busy === 'relax') {
      this.post({ type: 'cancel' });
      this.busy = '';
      this.updateButtons();
      return;
    }
    if (this.busy) return;
    this.busy = 'relax';
    this.vib = null;
    this.activeMode = -1;
    this.renderVibrations();
    this.post({ type: 'relax', atoms: cloneAtoms(this.atoms) });
    $('hud-task').textContent = 'relaxing…';
    this.updateButtons();
  }

  vibrate() {
    if (this.busy === 'vibrate') {
      this.post({ type: 'cancel' });
      this.busy = '';
      this.updateButtons();
      return;
    }
    if (this.busy) return;
    this.busy = 'vibrate';
    this.post({ type: 'vibrate', atoms: cloneAtoms(this.atoms) });
    $('hud-task').textContent = 'Hessian…';
    this.updateButtons();
  }

  scanValues() {
    const s = this.mol.scan;
    return Array.from({ length: s.steps }, (_, k) => s.from + ((s.to - s.from) * k) / (s.steps - 1));
  }

  runScan() {
    if (this.busy === 'scan') {
      this.post({ type: 'cancel' });
      this.busy = '';
      this.scanning = false;
      this.updateButtons();
      return;
    }
    if (this.busy) return;
    this.busy = 'scan';
    this.scanning = true;
    const values = this.scanValues();
    this.scan = { x: [], y: [], basis: this.basis, method: this.method };
    this.post({ type: 'scan', atoms: cloneAtoms(this.atoms), spec: this.mol.scan, values });
    this.updateButtons();
  }

  reset() {
    if (this.busy) this.post({ type: 'cancel' });
    this.busy = '';
    this.load(this.mol);
    this.updateButtons();
  }

  selectOrbital(offset: number, spin: number) {
    if (!this.sol) return;
    const nocc = spin === 0 ? this.sol.nalpha : this.sol.nbeta;
    this.orbitalOffset = Math.max(-(nocc - 1), Math.min(this.sol.nmo - nocc, offset));
    this.orbitalSpin = this.sol.method === 'uhf' ? spin : 0;
    this.prevCoef = null;
    if (this.display !== 'orbital') this.setDisplay('orbital');
    else this.updateField();
    this.renderLadder();
    this.updateHud();
    this.writeUrl();
  }

  setDisplay(d: Display) {
    this.display = d;
    this.post({ type: 'options', esp: d === 'esp' });
    if (d === 'esp') {
      this.renderer.espReady = false;
      this.requestSolve();
    }
    this.syncToggle('display', d);
    this.updateField();
    this.updateHud();
    this.updateDisplayNote();
    this.writeUrl();
  }

  syncToggle(id: string, value: string) {
    for (const b of $(id).querySelectorAll<HTMLButtonElement>('button')) b.classList.toggle('active', b.dataset.value === value);
  }

  bindToggle(id: string, value: string, on: (v: string) => void) {
    this.syncToggle(id, value);
    $(id).addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest('button');
      if (!b?.dataset.value) return;
      on(b.dataset.value);
    });
  }

  buildControls() {
    const nav = $('molecules');
    for (const m of MOLECULES) {
      const b = document.createElement('button');
      b.textContent = m.formula;
      b.title = m.name;
      b.dataset.id = m.id;
      b.addEventListener('click', () => {
        if (this.busy) this.post({ type: 'cancel' });
        this.busy = '';
        this.orbitalOffset = 0;
        this.load(m);
        this.updateButtons();
      });
      nav.append(b);
    }
    this.bindToggle('display', this.display, (v) => this.setDisplay(v as Display));
    this.bindToggle('basis', this.basis, (v) => {
      this.basis = v as BasisName;
      this.syncToggle('basis', v);
      this.vib = null;
      this.prevCoef = null;
      this.configure();
      this.renderVibrations();
      this.writeUrl();
    });
    this.bindToggle('method', this.method, (v) => {
      this.method = v as Method;
      this.syncToggle('method', v);
      this.orbitalSpin = 0;
      this.vib = null;
      this.configure();
      this.renderVibrations();
      this.writeUrl();
    });
    this.updateQualityButtons();
    $('quality').addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest('button');
      if (!b?.dataset.value) return;
      this.quality = Number(b.dataset.value);
      this.updateQualityButtons();
      this.renderer.invalidate();
      this.writeUrl();
    });
    this.bindToggle('labels', this.labels, (v) => {
      this.labels = v as Labels;
      this.syncToggle('labels', v);
      this.writeUrl();
    });
    const iso = $<HTMLInputElement>('in-iso');
    iso.value = String(Math.log10(this.iso));
    const showIso = () => ($('out-iso').textContent = this.iso.toPrecision(2));
    showIso();
    iso.addEventListener('input', () => {
      this.iso = 10 ** Number(iso.value);
      showIso();
      this.lastInteraction = performance.now();
      this.updateField();
    });
    iso.addEventListener('change', () => this.writeUrl());
    $('btn-relax').addEventListener('click', () => this.relax());
    $('btn-vibrate').addEventListener('click', () => this.vibrate());
    $('btn-reset').addEventListener('click', () => this.reset());
    $('btn-shot').addEventListener('click', () => (this.shotRequested = true));
    $('btn-scan').addEventListener('click', () => this.runScan());
    $('ladder').addEventListener('click', (e) => {
      const hit = this.ladderHit.find((h) => e.offsetX >= h.x0 && e.offsetX <= h.x1 && Math.abs(e.offsetY - h.y) < 6);
      if (!hit || !this.sol) return;
      const nocc = hit.spin === 0 ? this.sol.nalpha : this.sol.nbeta;
      this.selectOrbital(hit.k - (nocc - 1), hit.spin);
    });
    this.updateDisplayNote();
  }

  updateQualityButtons() {
    const vals = [48, 72, 100];
    const nearest = vals.reduce((b, v) => (Math.abs(v - this.quality) < Math.abs(b - this.quality) ? v : b));
    this.syncToggle('quality', String(nearest));
  }

  updateMoleculeButtons() {
    for (const b of $('molecules').querySelectorAll<HTMLButtonElement>('button')) b.classList.toggle('active', b.dataset.id === this.mol.id);
  }

  updateButtons() {
    $('btn-relax').textContent = this.busy === 'relax' ? 'stop' : 'relax';
    $('btn-vibrate').textContent = this.busy === 'vibrate' ? 'stop' : 'vibrate';
    $('btn-scan').textContent = this.busy === 'scan' ? 'stop' : 'scan';
    for (const [id, task] of [['btn-relax', 'relax'], ['btn-vibrate', 'vibrate'], ['btn-scan', 'scan']]) $<HTMLButtonElement>(id).disabled = !!this.busy && this.busy !== task;
  }

  updateDisplayNote() {
    const notes: Record<Display, string> = {
      orbital: 'One molecular orbital, drawn at ±isovalue (a.u.).',
      density: 'Total electron density ρ at the isovalue (e/a₀³).',
      esp: 'Electrostatic potential on the ρ = 0.002 e/a₀³ surface, ±0.06 Eh/e: copper is electron-rich (negative), blue electron-poor.',
      none: 'Atoms and bonds only.',
    };
    $('display-note').textContent = notes[this.display];
    const leg = $('legend');
    leg.innerHTML =
      this.display === 'orbital'
        ? '<span><i class="sw pos"></i>ψ &gt; 0</span><span><i class="sw neg"></i>ψ &lt; 0</span>'
        : this.display === 'esp'
          ? '<span><i class="sw pos"></i>−0.06</span><span><i class="sw mid"></i>0</span><span><i class="sw neg"></i>+0.06 Eh/e</span>'
          : '';
  }

  updateHud() {
    $('hud-mol').textContent = `${this.mol.name} · ${BASIS_SETS[this.basis].name} · ${this.method.toUpperCase()}${this.sol ? ` · ${this.sol.pointGroup}` : ''}`;
    const s = this.sol;
    if (!s) return;
    if (this.display === 'orbital') {
      const k = this.orbitalIndex();
      const spin = Math.min(this.orbitalSpin, s.eps.length - 1);
      const nocc = spin === 0 ? s.nalpha : s.nbeta;
      const rel = k - (nocc - 1);
      const name = rel === 0 ? 'HOMO' : rel === 1 ? 'LUMO' : rel < 0 ? `HOMO−${-rel}` : `LUMO+${rel - 1}`;
      const label = s.labels[spin][k] ? ` ${s.labels[spin][k]}` : '';
      $('hud-orb').textContent = `${name}${label}${s.method === 'uhf' ? (spin ? ' β' : ' α') : ''} · ε = ${s.eps[spin][k].toFixed(4)} Eh · ±${this.iso.toPrecision(2)}`;
    } else $('hud-orb').textContent = this.display === 'density' ? `ρ = ${this.iso.toPrecision(2)} e/a₀³` : this.display === 'esp' ? 'ESP on ρ = 0.002' : '';
  }

  renderLadder() {
    const cv = $<HTMLCanvasElement>('ladder');
    const s = this.sol;
    const r = cv.getBoundingClientRect();
    const dpr = Math.min(devicePixelRatio, 2);
    cv.width = Math.max(1, Math.round(r.width * dpr));
    cv.height = Math.max(1, Math.round(r.height * dpr));
    const ctx = cv.getContext('2d')!;
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, r.width, r.height);
    this.ladderHit = [];
    if (!s) return;
    const spins = s.method === 'uhf' ? 2 : 1;
    const lo = Math.max(-1.6, Math.min(...s.eps.map((e, sp) => e[Math.max(0, (sp ? s.nbeta : s.nalpha) - 5)] ?? -1)) - 0.08);
    const hi = Math.min(1.2, Math.max(...s.eps.map((e, sp) => e[Math.min(e.length - 1, (sp ? s.nbeta : s.nalpha) + 3)])) + 0.08);
    const top = 10, bottom = r.height - 14, left = 46, right = r.width - 8;
    const y = (e: number) => bottom - ((e - lo) / (hi - lo)) * (bottom - top);
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = '#8c8c8c';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const step = hi - lo > 1.5 ? 0.5 : 0.25;
    for (let e = Math.ceil(lo / step) * step; e <= hi; e += step) {
      ctx.fillText(e.toFixed(2), left - 8, y(e));
      ctx.fillStyle = '#1a1a1a';
      ctx.fillRect(left, Math.round(y(e)), right - left, 1);
      ctx.fillStyle = '#8c8c8c';
    }
    ctx.save();
    ctx.translate(10, (top + bottom) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('ε (Eh)', 0, 0);
    ctx.restore();
    const colW = (right - left) / spins;
    const curK = this.orbitalIndex();
    const curSpin = Math.min(this.orbitalSpin, spins - 1);
    for (let sp = 0; sp < spins; sp++) {
      const eps = s.eps[sp];
      const nocc = sp === 0 ? s.nalpha : s.nbeta;
      const x0 = left + sp * colW + 10, x1 = left + (sp + 1) * colW - 10;
      const groups: number[][] = [];
      for (let k = 0; k < eps.length; k++) {
        const g = groups[groups.length - 1];
        if (g && Math.abs(eps[k] - eps[g[0]]) < 1e-4) g.push(k);
        else groups.push([k]);
      }
      let lastLabelY = Infinity;
      for (const g of groups) {
        const e = eps[g[0]];
        if (e < lo || e > hi) continue;
        const yy = y(e);
        const w = (x1 - x0 - 60) / g.length;
        g.forEach((k, j) => {
          const a = x0 + j * w + 2, b = a + w - 6;
          const occ = k < nocc;
          const sel = k === curK && sp === curSpin && this.display === 'orbital';
          ctx.fillStyle = sel ? '#f2f2f2' : occ ? '#9a9a9a' : '#3a3a3a';
          ctx.fillRect(a, yy - (sel ? 1.5 : 1), b - a, sel ? 3 : 2);
          this.ladderHit.push({ x0: a, x1: b, y: yy, k, spin: sp });
        });
        const lab = s.labels[sp][g[0]];
        const rel = g[0] - (nocc - 1);
        const tag = g.includes(nocc - 1) ? 'HOMO' : g.includes(nocc) ? 'LUMO' : '';
        void rel;
        if (lastLabelY - yy < 11 && !tag) continue;
        ctx.textAlign = 'left';
        ctx.fillStyle = tag ? '#f2f2f2' : '#8c8c8c';
        ctx.fillText(`${lab}${tag ? ' ' + tag : ''}`, x1 - 56, Math.min(yy, lastLabelY - 11));
        lastLabelY = Math.min(yy, lastLabelY - 11);
      }
      if (spins === 2) {
        ctx.textAlign = 'center';
        ctx.fillStyle = '#8c8c8c';
        ctx.fillText(sp ? 'β' : 'α', (x0 + x1) / 2, r.height - 5);
      }
    }
    $('orb-sub').textContent = `${s.pointGroup} · HOMO ${s.eps[0][s.nalpha - 1].toFixed(4)} Eh (${(s.eps[0][s.nalpha - 1] * HARTREE_EV).toFixed(2)} eV)`;
  }

  renderProperties() {
    const s = this.sol!;
    const mu = Math.hypot(...s.dipole);
    const rows: [string, string][] = [
      ['Energy', `${fmtE(s.energy)} Eh`],
      ['HOMO–LUMO gap', s.nalpha < s.nmo ? `${((s.eps[0][s.nalpha] - s.eps[0][s.nalpha - 1]) * HARTREE_EV).toFixed(2)} eV` : '–'],
      ['Dipole', `${(mu * DEBYE).toFixed(3)} D`],
      ['Point group', s.pointGroup],
      ['SCF', `${s.iterations} it · ${s.strategy}${s.converged ? '' : ' · not converged'}`],
    ];
    if (s.spin2 !== undefined) rows.push(['⟨S²⟩', s.spin2.toFixed(4)]);
    $('props').innerHTML = rows.map(([k, v]) => `<li><span class="k">${k}</span><span class="v">${v}</span></li>`).join('');
    $('prop-sub').textContent = `${BASIS_SETS[this.basis].name} ${this.method.toUpperCase()}`;
    const t = $('charges');
    t.innerHTML = '<tr><th>atom</th><th>Mulliken q</th><th>x</th><th>y</th><th>z (Å)</th></tr>';
    s.atoms.forEach((a, i) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${SYMBOLS[a.z]}${i + 1}</td><td>${s.charges[i] >= 0 ? '+' : '−'}${Math.abs(s.charges[i]).toFixed(3)}</td>${a.xyz.map((c) => `<td class="dim">${(c * BOHR).toFixed(3)}</td>`).join('')}`;
      t.append(tr);
    });
  }

  renderGeometry() {
    const exp = toAtoms(this.mol.atoms);
    const rows = internals(exp);
    const t = $('geometry');
    t.innerHTML = '<tr><th>coordinate</th><th>now</th><th>experiment</th><th>Δ</th></tr>';
    for (const c of rows) {
      const now = measure(this.atoms, c.kind, c.idx);
      const ref = measure(exp, c.kind, c.idx);
      const d = now - ref;
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${c.label}</td><td>${now.toFixed(c.kind === 'r' ? 4 : 2)}</td><td class="dim">${ref.toFixed(c.kind === 'r' ? 4 : 2)}</td><td>${c.kind === 'r' ? `${(d * 1000).toFixed(1)} mÅ` : `${d.toFixed(2)}°`}</td>`;
      t.append(tr);
    }
    $('geo-sub').textContent = this.mol.geometry;
    $('geo-note').textContent = `Experiment: ${this.mol.source}. Relax at HF/6-31G* shortens most bonds by 0.01–0.02 Å: Hartree–Fock misses electron correlation.`;
  }

  renderMolInfo() {
    const m = this.mol;
    const rows: [string, string][] = [
      ['Name', m.name],
      ['Formula', m.formula],
      ['Charge, multiplicity', `${m.charge}, ${m.multiplicity}`],
      ['Geometry', m.geometry],
      ['Source', m.source],
    ];
    $('mol-info').innerHTML = rows.map(([k, v]) => `<li><span class="k">${k}</span><span class="v">${v}</span></li>`).join('');
    this.renderGeometry();
    this.updateHud();
  }

  renderScan() {
    const m = this.mol;
    const spec = m.scan;
    const isBond = spec.kind === 'bond';
    const unit = isBond ? 'Å' : '°';
    const name = isBond ? `r(${SYMBOLS[this.atoms[spec.atoms[0]].z]}–${SYMBOLS[this.atoms[spec.atoms[1]].z]})` : `∠${spec.atoms.map((i) => SYMBOLS[this.atoms[i].z]).join('')}`;
    $('scan-sub').textContent = `along ${name}`;
    const series: Series[] = [];
    let e0 = Infinity;
    const ref = (pyscfRef.scans as Record<string, { values: number[]; rhf: number[] }>)[m.id];
    if (m.id === 'h2') {
      const idx = h2exact.r.map((_, k) => k).filter((k) => h2exact.r[k] * BOHR <= spec.to + 1e-9);
      series.push({ label: 'exact (Kołos–Wolniewicz)', color: '--series-3', x: idx.map((k) => h2exact.r[k] * BOHR), y: idx.map((k) => h2exact.e[k]) });
      const hb = this.basis === 'sto-3g' ? 'sto-3g' : '6-31g';
      const h = (pyscfRef.h2 as Record<string, { r: number[]; rhf: number[]; uhf: number[] }>)[hb];
      const keep = h.r.map((_, k) => k).filter((k) => h.r[k] * BOHR <= spec.to + 1e-9);
      series.push({ label: `PySCF RHF/${hb}`, color: '--series-2', x: keep.map((k) => h.r[k] * BOHR), y: keep.map((k) => h.rhf[k]), dashed: true });
      series.push({ label: `PySCF UHF/${hb}`, color: '--series-4', x: keep.map((k) => h.r[k] * BOHR), y: keep.map((k) => h.uhf[k]), dashed: true });
    } else if (ref) {
      series.push({ label: 'PySCF RHF/6-31G* (experimental geometry)', color: '--series-2', x: ref.values, y: ref.rhf, dashed: true });
    }
    if (this.scan && this.scan.x.length) {
      const xs: number[] = [], ys: number[] = [];
      this.scan.x.forEach((x, k) => {
        if (x !== undefined && Number.isFinite(this.scan!.y[k])) {
          xs.push(x);
          ys.push(this.scan!.y[k]);
        }
      });
      series.unshift({ label: `Atomos ${this.scan.method.toUpperCase()}/${BASIS_SETS[this.scan.basis].name}`, color: '--series-1', x: xs, y: ys, dots: true });
    }
    for (const s of series) for (let k = 0; k < s.y.length; k++) e0 = Math.min(e0, s.y[k]);
    const xNow = measure(this.atoms, isBond ? 'r' : 'a', spec.atoms);
    this.charts.scan.draw({
      series,
      xLabel: `${name} (${unit})`,
      yUnit: ' Eh',
      xRange: [spec.from, spec.to],
      markers: [{ x: xNow, label: 'now' }],
      emptyText: 'Scan runs the current method and basis along this coordinate',
    });
    $('scan-note').textContent =
      m.id === 'h2'
        ? 'RHF keeps both electrons paired and dissociates to H⁺ + H⁻ as well as 2H, so it rises far above the exact curve; UHF breaks spin symmetry past the Coulson–Fischer point (≈1.2 Å) and goes to two H atoms.'
        : `The scan starts from the current geometry and moves ${isBond ? 'one bond' : 'the angle symmetrically'}; the dashed reference uses the experimental geometry, so they coincide only before you move atoms. Stretched bonds are where RHF fails and the SCF needs its fallbacks.`;
    void e0;
  }

  renderVibrations() {
    const v = this.vib;
    const exp = CCC[this.mol.id]?.exp_fundamentals ?? [];
    const t = $('modes');
    t.replaceChildren();
    const markers = exp.map((e) => ({ x: e.fundamental, label: '' }));
    if (!v) {
      this.charts.ir.draw({ series: [], xLabel: 'wavenumber (cm⁻¹)', xRange: [400, 4200], emptyText: 'Vibrate to compute the IR spectrum', markers });
      $('vib-sub').textContent = '';
      return;
    }
    const xs: number[] = [], ys: number[] = [];
    const gamma = 12;
    for (let x = 300; x <= 4300; x += 4) {
      let y = 0;
      for (const md of v.modes) {
        if (md.frequency <= 0) continue;
        const d = x - md.frequency * SCALE;
        y += (md.intensity * (gamma / Math.PI)) / (d * d + gamma * gamma);
      }
      xs.push(x);
      ys.push(y);
    }
    this.charts.ir.draw({
      series: [{ label: `HF × ${SCALE}`, color: '--series-1', x: xs, y: ys }],
      xLabel: 'wavenumber (cm⁻¹), experimental fundamentals marked',
      xRange: [300, 4300],
      markers,
    });
    t.innerHTML = '<tr><th>#</th><th>harmonic</th><th>× scale</th><th>IR km/mol</th><th>experiment</th></tr>';
    const levels: number[][] = [];
    v.modes.forEach((md, i) => {
      const last = levels[levels.length - 1];
      if (last && Math.abs(v.modes[last[0]].frequency - md.frequency) < 1) last.push(i);
      else levels.push([i]);
    });
    const sortedExp = [...exp].sort((a, b) => a.fundamental - b.fundamental);
    const expFor = (i: number) => {
      if (levels.length === sortedExp.length) return sortedExp[levels.findIndex((l) => l.includes(i))]?.fundamental;
      const sc = v.modes[i].frequency * SCALE;
      const near = sortedExp.reduce<number | undefined>((b, e) => (b === undefined || Math.abs(e.fundamental - sc) < Math.abs(b - sc) ? e.fundamental : b), undefined);
      return near !== undefined && Math.abs(near - sc) < 150 ? near : undefined;
    };
    v.modes.forEach((md, i) => {
      const tr = document.createElement('tr');
      tr.className = i === this.activeMode ? 'active' : '';
      const scaled = md.frequency * SCALE;
      const f = md.frequency < 0 ? `${Math.abs(md.frequency).toFixed(0)}i` : md.frequency.toFixed(0);
      tr.innerHTML = `<td>${i + 1}</td><td>${f}</td><td>${md.frequency > 0 ? scaled.toFixed(0) : '–'}</td><td>${md.intensity.toFixed(1)}</td><td class="dim">${expFor(i) ?? ''}</td>`;
      tr.style.cursor = 'pointer';
      tr.addEventListener('click', () => {
        this.activeMode = this.activeMode === i ? -1 : i;
        this.renderVibrations();
      });
      t.append(tr);
    });
    const imag = v.modes.filter((m) => m.frequency < 0).length;
    $('vib-sub').textContent = `${v.modes.length} modes${imag ? ` · ${imag} imaginary: not a minimum` : ''}`;
    $('vib-note').textContent = `Click a mode to ${reducedMotion.matches ? 'show its displacements' : 'animate it'}. Harmonic HF frequencies run about 10% high; CCCBDB's HF/6-31G* factor ${SCALE} brings them near the measured fundamentals (marked).${this.basis !== '6-31g*' || this.method !== 'rhf' ? ' The scale factor is fitted for RHF/6-31G*.' : ''}`;
  }

  fillSources() {
    const rows: [string, string, string?][] = [
      ['Basis sets', `${Object.values(BASIS_SETS).map((b) => b.source).join('; ')}`, 'https://www.basissetexchange.org'],
      ['Reference program', `${pyscfRef.program}, generated ${pyscfRef.generated} (scripts/reference.py)`, 'https://pyscf.org'],
      ['Geometries, frequencies', `${cccbdb.source}, retrieved ${cccbdb.retrieved}`, cccbdb.url],
      ['H₂ exact curve', 'Sims & Hagstrom, J. Chem. Phys. 124, 094101 (2006); Kołos & Wolniewicz, J. Chem. Phys. 43, 2429 (1965)'],
      ['Textbook', 'Szabo & Ostlund, Modern Quantum Chemistry (Dover 1996)'],
      ['Integrals', 'McMurchie & Davidson, J. Comput. Phys. 26, 218 (1978); Helgaker, Jørgensen & Olsen, Molecular Electronic-Structure Theory (2000)'],
    ];
    $('sources').innerHTML = rows.map(([k, v, url]) => `<tr><td>${k}</td><td>${url ? `<a href="${url}">${v}</a>` : v}</td></tr>`).join('');
  }
}

const download = (name: string, blob: Blob) => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

const init = async () => {
  if (!navigator.gpu) return fail();
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return fail('No suitable GPU adapter was found.');
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 2 ** 20),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 * 2 ** 20),
    },
  });
  device.lost.then((info) => {
    if (info.reason !== 'destroyed') fail(`The GPU device was lost: ${info.message}`);
  });
  const renderer = new Renderer(device, $<HTMLCanvasElement>('scene'));
  const app = new App(renderer);
  Object.assign(window, { atomos: app });
};

init();
