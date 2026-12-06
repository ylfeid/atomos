import { CASES, type CaseResult } from './chem/cases.ts';
import { Chart } from './ui/charts.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

const fmt = (v: number) => {
  if (!Number.isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e4)) return v.toExponential(1);
  return v.toFixed(a < 0.1 ? 4 : a < 10 ? 3 : 1);
};

const COLORS = ['--series-1', '--series-2', '--series-3', '--series-4'];

const views = new Map(
  CASES.map((c) => {
    const el = document.createElement('section');
    el.className = `panel ${c.id === 'boys' || c.id === 'szabo' ? 'half' : 'wide'} case`;
    el.innerHTML = `<header><h2></h2><span class="status">queued</span></header><p class="note"></p><div class="scroll"><table class="grid metrics"><tbody></tbody></table></div><div class="tables"></div><div class="plots"></div>`;
    el.querySelector('h2')!.textContent = c.title;
    el.querySelector('.note')!.textContent = c.description;
    $('cases').append(el);
    return [c.id, { el, status: el.querySelector<HTMLElement>('.status')!, body: el.querySelector('tbody')!, tables: el.querySelector<HTMLElement>('.tables')!, plots: el.querySelector<HTMLElement>('.plots')! }];
  }),
);

const render = (id: string, r: CaseResult, seconds: number) => {
  const v = views.get(id)!;
  let ok = true;
  v.body.replaceChildren();
  for (const m of r.metrics) {
    const pass = m.limit === undefined || m.value <= m.limit;
    ok &&= pass;
    const tr = document.createElement('tr');
    tr.innerHTML = '<td class="label"></td><td></td><td></td><td></td>';
    const [a, b, c, d] = tr.children;
    a.textContent = m.label;
    b.textContent = `${fmt(m.value)}${m.unit ? (m.unit === '%' || m.unit === '°' ? m.unit : ' ' + m.unit) : ''}`;
    c.textContent = m.limit === undefined ? 'info' : `≤ ${fmt(m.limit)}`;
    d.textContent = m.limit === undefined ? '' : pass ? 'pass' : 'fail';
    d.className = pass ? 'pass' : 'fail';
    v.body.append(tr);
  }
  v.tables.replaceChildren();
  for (const t of r.tables) {
    const wrap = document.createElement('div');
    wrap.className = 'scroll';
    const table = document.createElement('table');
    table.className = 'grid';
    const head = document.createElement('tr');
    for (const h of t.head) {
      const th = document.createElement('th');
      th.textContent = h;
      head.append(th);
    }
    table.append(head);
    for (const row of t.rows) {
      const tr = document.createElement('tr');
      for (const cell of row) {
        const td = document.createElement('td');
        td.textContent = cell;
        tr.append(td);
      }
      table.append(tr);
    }
    if (t.title) {
      const p = document.createElement('p');
      p.className = 'note';
      p.textContent = t.title;
      v.tables.append(p);
    }
    wrap.append(table);
    v.tables.append(wrap);
  }
  v.plots.replaceChildren();
  for (const p of r.plots) {
    const title = document.createElement('p');
    title.className = 'note';
    title.textContent = p.title;
    const canvas = document.createElement('canvas');
    canvas.className = 'chart tall';
    v.plots.append(title, canvas);
    new Chart(canvas).draw({
      series: p.series.map((s, k) => ({ label: s.label, color: COLORS[(s.color ?? k + 1) - 1] ?? '--series-1', x: s.x, y: s.y, dashed: s.style === 'dash', dots: s.style === 'points', line: s.style !== 'points' })),
      xLabel: p.xLabel,
      yRange: p.yRange,
      yUnit: ` ${p.yLabel}`,
    });
  }
  v.status.textContent = `${ok ? 'pass' : 'fail'} · ${seconds.toFixed(1)} s`;
  v.status.className = `status ${ok ? 'pass' : 'fail'}`;
  return ok;
};

let passed = 0;
let failed = 0;
const button = $<HTMLButtonElement>('btn-run');
const summary = () => ($('summary').innerHTML = `<span class="pass">${passed} passed</span> · <span class="${failed ? 'fail' : ''}">${failed} failed</span>`);

const runAll = () => {
  button.disabled = true;
  passed = failed = 0;
  const worker = new Worker(new URL('./worker/validation.worker.ts', import.meta.url), { type: 'module' });
  for (const v of views.values()) v.status.textContent = 'queued';
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'progress') views.get(m.id)!.status.textContent = `running · ${m.msg}`;
    else if (m.type === 'result') {
      if (render(m.id, m.result, m.seconds)) passed++;
      else failed++;
      summary();
    } else if (m.type === 'error') {
      failed++;
      views.get(m.id)!.status.textContent = `error: ${m.message}`;
      summary();
    } else if (m.type === 'done') {
      button.disabled = false;
      worker.terminate();
      Object.assign(window, { atomosValidation: { passed, failed, done: true } });
    }
  };
  const ids = CASES.map((c) => c.id);
  ids.forEach((id) => (views.get(id)!.status.textContent = 'queued'));
  worker.postMessage({ ids });
};

button.addEventListener('click', runAll);
const params = new URLSearchParams(location.search);
if (params.has('run')) runAll();
