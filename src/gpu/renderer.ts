import fieldCode from '../shaders/field.wgsl?raw';
import espCode from '../shaders/esp.wgsl?raw';
import mcCode from '../shaders/mc.wgsl?raw';
import sceneCode from '../shaders/scene.wgsl?raw';
import { buildTables } from './mctables.ts';
import type { OrbitCamera } from './camera.ts';

const SAMPLES = 4;
const VERTEX_CAPACITY = 1_500_000;
const ESP_CHUNK = 24_000;
const MAXBF = 160;

export type SurfaceMode = 'orbital' | 'density' | 'esp' | 'none';

export interface SceneAtom {
  xyz: [number, number, number];
  radius: number;
  color: [number, number, number];
  highlight: number;
}

export interface FieldInput {
  shells: Float32Array;
  prims: Float32Array;
  nbf: number;
  nshell: number;
  coef: Float32Array;
  occ: Float32Array;
  density: boolean;
  centers: [number, number, number][];
}

const icosphere = (levels: number) => {
  const t = (1 + Math.sqrt(5)) / 2;
  let v: number[][] = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]];
  let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
  v = v.map((p) => {
    const l = Math.hypot(p[0], p[1], p[2]);
    return p.map((x) => x / l);
  });
  for (let k = 0; k < levels; k++) {
    const cache = new Map<string, number>();
    const mid = (a: number, b: number) => {
      const key = a < b ? `${a},${b}` : `${b},${a}`;
      let i = cache.get(key);
      if (i === undefined) {
        const p = [0, 1, 2].map((c) => v[a][c] + v[b][c]);
        const l = Math.hypot(p[0], p[1], p[2]);
        i = v.push(p.map((x) => x / l)) - 1;
        cache.set(key, i);
      }
      return i;
    };
    f = f.flatMap(([a, b, c]) => {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      return [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]];
    });
  }
  return { vertices: Float32Array.from(v.flat()), indices: Uint32Array.from(f.flat()) };
};

const cylinder = (seg: number) => {
  const v: number[] = [];
  const idx: number[] = [];
  for (let k = 0; k <= seg; k++) {
    const a = (2 * Math.PI * k) / seg;
    v.push(Math.cos(a), Math.sin(a), 0, Math.cos(a), Math.sin(a), 0.5, Math.cos(a), Math.sin(a), 1);
  }
  for (let k = 0; k < seg; k++) {
    const a = 3 * k, b = 3 * (k + 1);
    for (let r = 0; r < 2; r++) idx.push(a + r, b + r, b + r + 1, a + r, b + r + 1, a + r + 1);
  }
  return { vertices: Float32Array.from(v), indices: Uint32Array.from(idx) };
};

export class Renderer {
  readonly device: GPUDevice;
  readonly canvas: HTMLCanvasElement;
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;
  private msaa?: GPUTexture;
  private depth?: GPUTexture;

  private atomPipe: GPURenderPipeline;
  private bondPipe: GPURenderPipeline;
  private surfBack: GPURenderPipeline;
  private surfFront: GPURenderPipeline;
  private fieldPipe: GPUComputePipeline;
  private espPipe: GPUComputePipeline;
  private mcPipe: GPUComputePipeline;
  private clampPipe: GPUComputePipeline;

  private camBuf: GPUBuffer;
  private sphere: { v: GPUBuffer; i: GPUBuffer; n: number };
  private cyl: { v: GPUBuffer; i: GPUBuffer; n: number };
  private atomBuf: GPUBuffer;
  private bondBuf: GPUBuffer;
  private natoms = 0;
  private nbonds = 0;

  private gridBuf: GPUBuffer;
  private mcParams: GPUBuffer[];
  private espParams: GPUBuffer;
  private shellBuf: GPUBuffer;
  private primBuf: GPUBuffer;
  private coefBuf: GPUBuffer;
  private occBuf: GPUBuffer;
  private fieldBuf: GPUBuffer;
  private vertBuf: GPUBuffer;
  private argsBuf: GPUBuffer;
  private countsBuf: GPUBuffer;
  private trisBuf: GPUBuffer;
  private espBuf: GPUBuffer;
  private espWork: GPUBuffer;
  private recBuf: GPUBuffer;
  private espAtoms: GPUBuffer;
  private sceneGroup!: GPUBindGroup;
  private fieldGroup!: GPUBindGroup;
  private mcGroups!: GPUBindGroup[];
  private espGroup!: GPUBindGroup;

  private field: FieldInput | null = null;
  private fieldDirty = false;
  private dims = [0, 0, 0];
  private origin: [number, number, number] = [0, 0, 0];
  private spacing = 0.2;
  private espDims = [2, 2, 2];
  private espOrigin: [number, number, number] = [0, 0, 0];
  private espSpacing = 1;
  private espRecords: Float32Array | null = null;
  private espCursor = -1;
  private espAtomCount = 0;
  espReady = false;

  mode: SurfaceMode = 'orbital';
  iso = 0.05;
  alpha = 0.78;
  espRange = 0.06;
  resolution = 72;
  margin = 5.5;
  clearColor: GPUColor = { r: 0, g: 0, b: 0, a: 1 };
  lastSurface = { points: 0, dims: [0, 0, 0] };

  constructor(device: GPUDevice, canvas: HTMLCanvasElement) {
    this.device = device;
    this.canvas = canvas;
    this.context = canvas.getContext('webgpu')!;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' });

    const S = GPUBufferUsage.STORAGE, U = GPUBufferUsage.UNIFORM, D = GPUBufferUsage.COPY_DST, C = GPUBufferUsage.COPY_SRC;
    const buf = (size: number, usage: number) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 16) * 16), usage });
    this.camBuf = buf(160, U | D);
    this.gridBuf = buf(48, U | D);
    this.mcParams = [buf(48, U | D), buf(48, U | D)];
    this.espParams = buf(48, U | D);
    this.atomBuf = buf(32 * 64, S | D);
    this.bondBuf = buf(64 * 128, S | D);
    this.shellBuf = buf(32 * 256, S | D);
    this.primBuf = buf(8 * 1024, S | D);
    this.coefBuf = buf(4 * MAXBF * 64, S | D);
    this.occBuf = buf(4 * 256, S | D);
    this.fieldBuf = buf(4 * 8, S | D);
    this.vertBuf = buf(32 * VERTEX_CAPACITY, S);
    this.argsBuf = buf(16, S | GPUBufferUsage.INDIRECT | D);
    this.espBuf = buf(4 * 8, S | D | C);
    this.espWork = buf(4 * 8, S | C);
    this.recBuf = buf(4 * 8, S | D);
    this.espAtoms = buf(16 * 32, S | D);

    const { counts, tris } = buildTables();
    this.countsBuf = buf(counts.byteLength, S | D);
    this.trisBuf = buf(tris.byteLength, S | D);
    device.queue.writeBuffer(this.countsBuf, 0, counts);
    device.queue.writeBuffer(this.trisBuf, 0, tris);

    const mesh = (m: { vertices: Float32Array; indices: Uint32Array }) => {
      const v = device.createBuffer({ size: m.vertices.byteLength, usage: GPUBufferUsage.VERTEX | D });
      const i = device.createBuffer({ size: m.indices.byteLength, usage: GPUBufferUsage.INDEX | D });
      device.queue.writeBuffer(v, 0, m.vertices);
      device.queue.writeBuffer(i, 0, m.indices);
      return { v, i, n: m.indices.length };
    };
    this.sphere = mesh(icosphere(3));
    this.cyl = mesh(cylinder(28));

    const scene = device.createShaderModule({ code: sceneCode });
    const vbuf: GPUVertexBufferLayout[] = [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }];
    const depthStencil = (write: boolean): GPUDepthStencilState => ({ format: 'depth24plus', depthWriteEnabled: write, depthCompare: 'less' });
    const target = (blend: boolean): GPUColorTargetState => ({
      format: this.format,
      blend: blend
        ? { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } }
        : undefined,
    });
    const sceneLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout] });
    const makeL = (vs: string, fs: string, buffers: GPUVertexBufferLayout[], blend: boolean, cull: GPUCullMode) =>
      device.createRenderPipeline({
        layout: pl,
        vertex: { module: scene, entryPoint: vs, buffers },
        fragment: { module: scene, entryPoint: fs, targets: [target(blend)] },
        primitive: { topology: 'triangle-list', cullMode: cull },
        depthStencil: depthStencil(!blend),
        multisample: { count: SAMPLES },
      });
    this.atomPipe = makeL('vsAtom', 'fsAtom', vbuf, false, 'back');
    this.bondPipe = makeL('vsBond', 'fsBond', vbuf, false, 'none');
    this.surfBack = makeL('vsSurface', 'fsSurface', [], true, 'front');
    this.surfFront = makeL('vsSurface', 'fsSurface', [], true, 'back');
    this.sceneLayout = sceneLayout;

    const compute = (code: string, entry = 'main') => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: entry } });
    this.fieldPipe = compute(fieldCode);
    this.espPipe = compute(espCode);
    const mcModule = device.createShaderModule({ code: mcCode });
    const mcLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const mcPl = device.createPipelineLayout({ bindGroupLayouts: [mcLayout] });
    this.mcLayout = mcLayout;
    this.mcPipe = device.createComputePipeline({ layout: mcPl, compute: { module: mcModule, entryPoint: 'main' } });
    this.clampPipe = device.createComputePipeline({ layout: mcPl, compute: { module: mcModule, entryPoint: 'clampCount' } });
    device.queue.writeBuffer(this.argsBuf, 0, new Uint32Array([0, 1, 0, 0]));
    this.rebind();
  }

  private sceneLayout: GPUBindGroupLayout;
  private mcLayout: GPUBindGroupLayout;

  private grow(name: 'atomBuf' | 'bondBuf' | 'shellBuf' | 'primBuf' | 'coefBuf' | 'occBuf' | 'fieldBuf' | 'espBuf' | 'espWork' | 'recBuf' | 'espAtoms', bytes: number) {
    if (this[name].size >= bytes) return false;
    const usage = this[name].usage;
    this[name].destroy();
    this[name] = this.device.createBuffer({ size: Math.ceil((bytes * 1.25) / 16) * 16, usage });
    return true;
  }

  private rebind() {
    const d = this.device;
    const e = (b: GPUBuffer) => ({ buffer: b });
    this.sceneGroup = d.createBindGroup({
      layout: this.sceneLayout,
      entries: [this.camBuf, this.atomBuf, this.bondBuf, this.vertBuf, this.espBuf].map((b, i) => ({ binding: i, resource: e(b) })),
    });
    this.fieldGroup = d.createBindGroup({
      layout: this.fieldPipe.getBindGroupLayout(0),
      entries: [this.gridBuf, this.shellBuf, this.primBuf, this.coefBuf, this.occBuf, this.fieldBuf].map((b, i) => ({ binding: i, resource: e(b) })),
    });
    this.mcGroups = this.mcParams.map((p) =>
      d.createBindGroup({
        layout: this.mcLayout,
        entries: [p, this.fieldBuf, this.countsBuf, this.trisBuf, this.vertBuf, this.argsBuf].map((b, i) => ({ binding: i, resource: e(b) })),
      }),
    );
    this.espGroup = d.createBindGroup({
      layout: this.espPipe.getBindGroupLayout(0),
      entries: [this.espParams, this.recBuf, this.espAtoms, this.espWork].map((b, i) => ({ binding: i, resource: e(b) })),
    });
  }

  setScene(atoms: SceneAtom[], bonds: { a: number; b: number }[]) {
    let g = this.grow('atomBuf', 32 * atoms.length);
    g = this.grow('bondBuf', 64 * bonds.length) || g;
    if (g) this.rebind();
    const A = new Float32Array(8 * atoms.length);
    atoms.forEach((a, i) => A.set([...a.xyz, a.radius, ...a.color, a.highlight], 8 * i));
    const B = new Float32Array(16 * bonds.length);
    bonds.forEach(({ a, b }, i) => {
      const p = atoms[a], q = atoms[b];
      B.set([...p.xyz, 0.17, ...q.xyz, 0, ...p.color, 1, ...q.color, 1], 16 * i);
    });
    if (A.length) this.device.queue.writeBuffer(this.atomBuf, 0, A);
    if (B.length) this.device.queue.writeBuffer(this.bondBuf, 0, B);
    this.natoms = atoms.length;
    this.nbonds = bonds.length;
  }

  setField(f: FieldInput | null) {
    this.field = f;
    this.fieldDirty = true;
  }

  invalidate() {
    this.fieldDirty = true;
  }

  setEsp(records: Float32Array, atoms: { xyz: [number, number, number]; z: number }[]) {
    this.espRecords = records;
    this.espAtomCount = atoms.length;
    let g = this.grow('recBuf', records.byteLength + 16);
    g = this.grow('espAtoms', 16 * atoms.length) || g;
    if (g) this.rebind();
    if (records.length) this.device.queue.writeBuffer(this.recBuf, 0, records);
    this.device.queue.writeBuffer(this.espAtoms, 0, Float32Array.from(atoms.flatMap((a) => [...a.xyz, a.z])));
    this.espCursor = 0;
  }

  get espPending() {
    return this.espCursor >= 0;
  }

  private layoutGrid() {
    const f = this.field!;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const c of f.centers)
      for (let k = 0; k < 3; k++) {
        lo[k] = Math.min(lo[k], c[k] - this.margin);
        hi[k] = Math.max(hi[k], c[k] + this.margin);
      }
    const side = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    const h = side / (this.resolution - 1);
    const dims = [0, 1, 2].map((k) => Math.max(2, Math.ceil((hi[k] - lo[k]) / h) + 1));
    this.dims = dims;
    this.spacing = h;
    this.origin = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2 - ((dims[k] - 1) * h) / 2) as [number, number, number];
    const eh = side / 31;
    this.espDims = [0, 1, 2].map((k) => Math.max(2, Math.ceil((hi[k] - lo[k]) / eh) + 1));
    this.espSpacing = eh;
    this.espOrigin = [0, 1, 2].map((k) => (lo[k] + hi[k]) / 2 - ((this.espDims[k] - 1) * eh) / 2) as [number, number, number];
  }

  private dispatch(pass: GPUComputePassEncoder, n: number) {
    const groups = Math.ceil(n / 64);
    const x = Math.min(groups, 65535);
    pass.dispatchWorkgroups(x, Math.ceil(groups / x));
  }

  private encodeSurface(enc: GPUCommandEncoder) {
    const d = this.device;
    d.queue.writeBuffer(this.argsBuf, 0, new Uint32Array([0, 1, 0, 0]));
    const f = this.field;
    if (!f || this.mode === 'none' || f.nbf > MAXBF) {
      this.lastSurface = { points: 0, dims: [0, 0, 0] };
      return;
    }
    this.layoutGrid();
    const npts = this.dims[0] * this.dims[1] * this.dims[2];
    let g = this.grow('fieldBuf', 4 * npts);
    g = this.grow('shellBuf', f.shells.byteLength) || g;
    g = this.grow('primBuf', f.prims.byteLength) || g;
    g = this.grow('coefBuf', f.coef.byteLength) || g;
    g = this.grow('occBuf', f.occ.byteLength + 16) || g;
    const espPts = this.espDims[0] * this.espDims[1] * this.espDims[2];
    if (this.grow('espBuf', 4 * espPts)) {
      g = true;
      this.espReady = false;
    }
    g = this.grow('espWork', 4 * espPts) || g;
    if (g) this.rebind();
    d.queue.writeBuffer(this.shellBuf, 0, f.shells);
    d.queue.writeBuffer(this.primBuf, 0, f.prims);
    d.queue.writeBuffer(this.coefBuf, 0, f.coef);
    d.queue.writeBuffer(this.occBuf, 0, f.occ.length ? f.occ : new Float32Array(4));
    const ncol = f.density ? f.occ.length : 1;
    const grid = new ArrayBuffer(48);
    new Float32Array(grid, 0, 4).set([...this.origin, this.spacing]);
    new Uint32Array(grid, 16, 8).set([...this.dims, npts, f.nshell, f.nbf, ncol, f.density ? 1 : 0]);
    d.queue.writeBuffer(this.gridBuf, 0, grid);
    const signs = f.density ? [1] : [1, -1];
    signs.forEach((s, k) => {
      const p = new ArrayBuffer(48);
      new Float32Array(p, 0, 4).set([...this.origin, this.spacing]);
      new Uint32Array(p, 16, 4).set([...this.dims, VERTEX_CAPACITY]);
      new Float32Array(p, 32, 4).set([this.iso, s, 0, 0]);
      d.queue.writeBuffer(this.mcParams[k], 0, p);
    });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.fieldPipe);
    pass.setBindGroup(0, this.fieldGroup);
    this.dispatch(pass, npts);
    pass.setPipeline(this.mcPipe);
    const cells = (this.dims[0] - 1) * (this.dims[1] - 1) * (this.dims[2] - 1);
    signs.forEach((_, k) => {
      pass.setBindGroup(0, this.mcGroups[k]);
      this.dispatch(pass, cells);
    });
    pass.setPipeline(this.clampPipe);
    pass.dispatchWorkgroups(1);
    pass.end();
    this.lastSurface = { points: npts, dims: [...this.dims] };
    if (this.espRecords) this.espCursor = 0;
  }

  private encodeEsp(enc: GPUCommandEncoder) {
    if (this.espCursor < 0 || !this.espRecords || !this.field) return;
    const total = this.espRecords.length;
    const pts = this.espDims[0] * this.espDims[1] * this.espDims[2];
    if (this.espWork.size < 4 * pts) return;
    let end = this.espCursor;
    while (end < total && end - this.espCursor < ESP_CHUNK) {
      const nh = this.espRecords[end + 5];
      end += 8 + nh + ((8 - ((8 + nh) % 8)) % 8);
    }
    const p = new ArrayBuffer(48);
    new Float32Array(p, 0, 4).set([...this.espOrigin, this.espSpacing]);
    new Uint32Array(p, 16, 8).set([...this.espDims, pts, this.espCursor, end, this.espAtomCount, this.espCursor === 0 ? 1 : 0]);
    this.device.queue.writeBuffer(this.espParams, 0, p);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.espPipe);
    pass.setBindGroup(0, this.espGroup);
    this.dispatch(pass, pts);
    pass.end();
    this.espCursor = end;
    if (end >= total) {
      enc.copyBufferToBuffer(this.espWork, 0, this.espBuf, 0, 4 * pts);
      this.espCursor = -1;
      this.espReady = true;
    }
  }

  private ensureTargets() {
    const w = this.canvas.width, h = this.canvas.height;
    if (this.msaa && this.msaa.width === w && this.msaa.height === h) return;
    this.msaa?.destroy();
    this.depth?.destroy();
    this.msaa = this.device.createTexture({ size: [w, h], sampleCount: SAMPLES, format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.depth = this.device.createTexture({ size: [w, h], sampleCount: SAMPLES, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  }

  render(camera: OrbitCamera, time: number): boolean {
    const d = this.device;
    this.ensureTargets();
    camera.aspect = this.canvas.width / this.canvas.height;
    const { viewProj } = camera.matrices();
    const eye = camera.eye();
    const { right, up, forward } = camera.basis();
    const light = [0, 1, 2].map((k) => 0.45 * right[k] + 0.75 * up[k] - 0.5 * forward[k]);
    const cam = new ArrayBuffer(160);
    const fv = new Float32Array(cam);
    fv.set(viewProj, 0);
    fv.set([...eye, 1], 16);
    fv.set([...light, 0], 20);
    const smode = this.mode === 'density' ? 1 : this.mode === 'esp' ? 2 : 0;
    const alpha = this.mode === 'density' ? 0.42 : this.mode === 'esp' ? 0.9 : this.alpha;
    fv.set([alpha, smode, this.espRange, time], 24);
    fv.set([...this.espOrigin, this.espSpacing], 28);
    new Uint32Array(cam, 128, 4).set([...this.espDims, 0]);
    d.queue.writeBuffer(this.camBuf, 0, cam);

    const enc = d.createCommandEncoder();
    const rebuilt = this.fieldDirty;
    if (this.fieldDirty) {
      this.fieldDirty = false;
      this.encodeSurface(enc);
    }
    if (this.mode === 'esp') this.encodeEsp(enc);

    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: this.msaa!.createView(), resolveTarget: this.context.getCurrentTexture().createView(), clearValue: this.clearColor, loadOp: 'clear', storeOp: 'discard' }],
      depthStencilAttachment: { view: this.depth!.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    pass.setBindGroup(0, this.sceneGroup);
    if (this.natoms) {
      pass.setPipeline(this.atomPipe);
      pass.setVertexBuffer(0, this.sphere.v);
      pass.setIndexBuffer(this.sphere.i, 'uint32');
      pass.drawIndexed(this.sphere.n, this.natoms);
    }
    if (this.nbonds) {
      pass.setPipeline(this.bondPipe);
      pass.setVertexBuffer(0, this.cyl.v);
      pass.setIndexBuffer(this.cyl.i, 'uint32');
      pass.drawIndexed(this.cyl.n, this.nbonds);
    }
    const showSurface = this.field && this.mode !== 'none' && (this.mode !== 'esp' || this.espReady);
    if (showSurface) {
      pass.setPipeline(this.surfBack);
      pass.drawIndirect(this.argsBuf, 0);
      pass.setPipeline(this.surfFront);
      pass.drawIndirect(this.argsBuf, 0);
    }
    pass.end();
    d.queue.submit([enc.finish()]);
    return rebuilt;
  }

  async readEsp() {
    const pts = this.espDims[0] * this.espDims[1] * this.espDims[2];
    const rb = this.device.createBuffer({ size: 4 * pts, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.espBuf, 0, rb, 0, 4 * pts);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    rb.destroy();
    return { values, dims: [...this.espDims], origin: [...this.espOrigin], spacing: this.espSpacing };
  }

  async surfaceVertices(): Promise<number> {
    const rb = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.argsBuf, 0, rb, 0, 16);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const n = new Uint32Array(rb.getMappedRange())[0];
    rb.unmap();
    rb.destroy();
    return n;
  }
}
