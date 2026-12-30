/* How often is the swarm right, and does it beat a show of hands? The numbers behind the chart on the page.
     node swarm-curve.mjs [RUNS_PER_POINT] [WIDTH] [HEIGHT]
   The 49 simulated people decide without a visitor. The right answer takes each position equally often.
   Swarm and vote are scored on the same crowds, so their difference is a paired comparison. */
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';

const THREADS = 6, KNOWS = Array.from({ length: 15 }, (_, i) => (10 + 5 * i) / 100);
if (isMainThread) {
  const [runs = 3000, W = 780, H = 680] = process.argv.slice(2).map(Number);
  const jobs = [3, 4].flatMap(k => KNOWS.map(p => ({ k, p }))), out = [];
  await Promise.all(Array.from({ length: THREADS }, (_, i) => new Promise((ok, no) => {
    new Worker(fileURLToPath(import.meta.url), { workerData: { jobs: jobs.filter((_, j) => j % THREADS === i), runs, W, H, seed: 11 + i } }).once('message', r => { out.push(...r); ok(); }).once('error', no);
  })));
  for (const k of [3, 4]) {
    const rows = out.filter(r => r.k === k).sort((a, b) => a.p - b.p);
    console.log(`\n${k} answers, ${runs} runs a point\nknows  swarm   vote   swarm-vote (95% interval)   swarm by position of the right answer`);
    for (const r of rows) {
      const n = r.runs, d = (r.only.swarm - r.only.vote) / n, se = Math.sqrt((r.only.swarm + r.only.vote) / n - d * d) / Math.sqrt(n);
      console.log(`${(100 * r.p).toFixed(0).padStart(4)}%  ${(100 * r.swarm / n).toFixed(1).padStart(5)}  ${(100 * r.vote / n).toFixed(1).padStart(5)}   ${(100 * d).toFixed(1).padStart(5)} ± ${(196 * se).toFixed(1)}                ${r.pos.map(v => (100 * v * k / n).toFixed(0).padStart(3)).join(' ')}`);
    }
    console.log(JSON.stringify({ swarm: rows.map(r => Math.round(1000 * r.swarm / r.runs) / 10), vote: rows.map(r => Math.round(1000 * r.vote / r.runs) / 10) }));
  }
} else {
  const S = createRequire(import.meta.url)('../swarm-sim.js'), { jobs, runs, W, H } = workerData;
  let a = workerData.seed * 7919;
  const rand = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  parentPort.postMessage(jobs.map(({ k, p }) => {
    const n = Math.ceil(runs / k) * k, r = { k, p, runs: n, swarm: 0, vote: 0, only: { swarm: 0, vote: 0 }, pos: Array(k).fill(0) };
    for (let i = 0; i < n; i++) {
      const right = i % k, people = S.crowd(k, right, p, rand), v = S.vote(people, k, rand) === right, s = { k, people, puck: S.puck(k), t: 0 };
      let got = -1; while (got < 0) got = S.step(s, 1 / 60, W, H, null, null, rand).reached;
      const w = got === right; r.swarm += w; r.vote += v; r.pos[right] += w; if (w && !v) r.only.swarm++; if (v && !w) r.only.vote++;
    }
    return r;
  }));
}
