import { chromium } from 'playwright';

const base = process.argv[2] ?? 'http://localhost:5173/';
const molecules = (process.argv[3] ?? 'h2o,nh3,hcn,h2co,c2h4,c6h6').split(',');
const browser = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal'] });

const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[s.length >> 1] : NaN;
};

const drag = async (page, atom, amp, ms) => {
  const pos = await page.evaluate((k) => {
    const a = window.atomos;
    const el = document.getElementById('overlay').getBoundingClientRect();
    const [x, y] = a.camera.project(a.atoms[k].xyz, el.width, el.height);
    window.__sols = [];
    if (!a.__wrapped) {
      const orig = a.onSolution.bind(a);
      a.onSolution = (s) => {
        window.__sols?.push({ t: performance.now(), ms: s.timings.total, it: s.iterations, loose: s.loose, w: s.workers });
        orig(s);
      };
      a.__wrapped = true;
    }
    window.__frames = [];
    const loop = (t) => {
      window.__frames.push(t);
      if (window.__frames.length < 4000) requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    return [x + el.left, y + el.top];
  }, atom);
  await page.mouse.move(pos[0], pos[1]);
  await page.mouse.down();
  const t0 = Date.now();
  for (let k = 1; Date.now() - t0 < ms; k++) {
    await page.mouse.move(pos[0] + amp * Math.sin(k / 12), pos[1] + 0.6 * amp * Math.sin(k / 19));
    await page.waitForTimeout(16);
  }
  await page.mouse.up();
  await page.waitForTimeout(800);
  return page.evaluate(() => {
    const s = window.__sols.filter((x) => x.loose);
    const f = window.__frames;
    const dt = f.slice(1).map((t, i) => t - f[i]);
    const span = s.length > 1 ? (s[s.length - 1].t - s[0].t) / 1000 : NaN;
    return { n: s.length, rate: (s.length - 1) / span, ms: s.map((x) => x.ms), it: s.map((x) => x.it), frames: dt, workers: s[0]?.w ?? 0 };
  });
};

const task = async (page, name) => {
  const t0 = Date.now();
  await page.evaluate((t) => window.atomos[t](), name);
  await page.waitForFunction(() => window.atomos.busy === '', null, { timeout: 1_800_000, polling: 200 });
  return (Date.now() - t0) / 1000;
};

const rows = [];
for (const id of molecules) {
  const page = await browser.newPage({ viewport: { width: 1500, height: 1000 } });
  await page.goto(`${base}?m=${id}&b=6-31g*`);
  await page.waitForFunction(() => window.atomos?.sol, null, { timeout: 120000 });
  await page.waitForTimeout(1000);
  const nbf = await page.evaluate(() => window.atomos.sol.nbf);
  const gentle = await drag(page, 1, 6, 4000);
  const relax = await task(page, 'relax');
  const vibrate = id === 'c6h6' ? NaN : await task(page, 'vibrate');
  rows.push([id, nbf, gentle.workers, median(gentle.ms).toFixed(0), median(gentle.it), gentle.rate.toFixed(1), median(gentle.frames).toFixed(1), relax.toFixed(1), Number.isFinite(vibrate) ? vibrate.toFixed(1) : '–']);
  console.error(`${id} done`);
  await page.close();
}
const head = ['molecule', 'nbf', 'workers', 'drag re-solve ms', 'SCF it', 'solves/s', 'frame ms', 'Relax s', 'Vibrate s'];
console.log(`| ${head.join(' | ')} |\n|${head.map(() => '---').join('|')}|`);
for (const r of rows) console.log(`| ${r.join(' | ')} |`);
console.log(`\n${await browser.version()} headless, 6-31G* RHF.`);
await browser.close();
