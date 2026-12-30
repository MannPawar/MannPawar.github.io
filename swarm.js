/* The swarm: the visitor and 49 simulated people pull one puck toward their answers until it settles.
   The rules are in swarm-sim.js. The visitor sets how often each simulated person's hunch is right; the chart shows what that does.
   They are simulated: no clinicians, no patients and no study data are involved. The question is answered by one of Mann's own projects. */
(() => {
  const root = document.getElementById('swarm');
  const S = window.SwarmSim;
  if (!root || !S) return;
  const $ = s => root.querySelector(s);
  const { CROWD } = S;
  let knows = .4, voted = null; // how often a hunch is right, and what a show of hands picks
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const canvas = $('canvas'), ctx = canvas.getContext('2d');

  const Q = () => QUESTION, QUESTION = {
    name: 'Lackey Clinic', ctx: 'Lackey is a free clinic, and some patients stop coming. If staff know who is likely to leave, they can offer a telehealth visit first. I trained a model on more than 4,000 patients to flag them.',
      q: 'Of every 100 patients who left, how many did it flag?', options: ['About 50', 'About 65', 'About 80', 'About 95'], right: 2,
      fact: 'It flagged 81 of every 100, which is what a sensitivity of 81% means. The clinic’s outreach plan starts with the patients it flags.',
  };

  let W = 0, H = 0, phase = 'ask', people = [], puck, you, first, sim = null, raf = 0, last = 0, share = [], pointer = null;
  const spot = i => { const c = S.corners(Q().options.length, (W || 1) / (H || 1))[i]; return { x: c[0] * W, y: c[1] * H }; };
  const reach = () => S.reach(W, H);

  function ask() {
    phase = 'ask'; first = null; pointer = null; you = null;
    const q = Q();
    gather();
    $('.sw-count').textContent = `From my work at ${q.name}`;
    $('.sw-ctx').textContent = q.ctx;
    $('.sw-q').textContent = q.q;
    $('.sw-opts').replaceChildren(...q.options.map((o, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'sw-opt'; b.textContent = o; b.setAttribute('aria-pressed', 'false');
      b.addEventListener('click', () => pull(i));
      return b;
    }));
    $('.sw-said').textContent = 'Pick your best guess. The others already have theirs, and everyone starts pulling at once.';
    $('.sw-ask').hidden = false; $('.sw-answer').hidden = true;
    draw();
  }
  function gather() { // a fresh crowd that knows as much as the slider says
    const q = Q(), k = q.options.length;
    people = S.crowd(k, q.right, knows).map(p => ({ ...p, a: (Math.random() - .5) * 1.3, d: Math.random(), x: Math.random(), y: Math.random() }));
    puck = S.puck(k); sim = { k, people, puck, t: 0 }; voted = S.vote(people, k); share = q.options.map(() => 0);
    measure();
  }
  function mark(i) { root.querySelectorAll('.sw-opt').forEach((b, k) => b.setAttribute('aria-pressed', String(k === i))); }
  function pull(i) {
    if (phase === 'done') return;
    if (!W) size();
    pointer = null; you = i; mark(i);
    if (phase === 'ask') {
      first = i; phase = 'pull'; slider.disabled = rerun.disabled = true;
      $('.sw-said').textContent = 'Pulling. Switch answers if the crowd convinces you.';
      show(canvas, 'center');
      if (reduce) { while (phase === 'pull') step(1 / 60); draw(); }
      else { last = performance.now(); cancelAnimationFrame(raf); raf = requestAnimationFrame(frame); }
    }
  }

  // on a phone the arena sits below the question, so bring whichever matters into view
  const show = (el, block) => { if (matchMedia('(max-width: 760px)').matches) el.scrollIntoView({ block, behavior: reduce ? 'auto' : 'smooth' }); };

  /* ---------- the swarm ---------- */
  function step(dt) {
    const { sup, reached } = S.step(sim, dt, W || 1, H || 1, you, pointer), total = sup.reduce((a, b) => a + b, 0);
    share = sup.map((s, i) => share[i] + (s / total - share[i]) * Math.min(1, dt * 5));
    if (reached >= 0) settle(reached);
  }
  function settle(i) {
    phase = 'done';
    const q = Q(), alone = people.filter(p => p.hunch === q.right).length, swarm = i === q.right, me = first === q.right;
    slider.disabled = rerun.disabled = false;
    $('.sw-verdict').textContent = swarm ? 'The swarm got it.' : 'The swarm missed.';
    $('.sw-picked').textContent = `It settled on “${q.options[i]}”. ${q.fact}`;
    $('.sw-alone').textContent = `On their own, ${alone} of the 49 had the right hunch. Without you, a show of hands would have picked “${q.options[voted]}”. Your first pick was ${me ? 'right' : 'wrong'}.`;
    $('.sw-ask').hidden = true; $('.sw-answer').hidden = $('.sw-lab').hidden = false;
    $('.sw-verdict').focus({ preventScroll: true });
    if (!reduce) setTimeout(() => show($('.sw-box'), 'start'), 1100);
  }

  /* ---------- drawing ---------- */
  const disc = (x, y, r, fill) => { ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fillStyle = fill; ctx.fill(); };
  function draw() {
    if (!W) return;
    const q = Q(), k = q.options.length, small = W < 480, INK = '#7d0c14', PAPER = '#e2e2e2';
    ctx.fillStyle = PAPER; ctx.fillRect(0, 0, W, H);
    // support for each answer swells the dots around it
    const s = small ? 12 : 15, R2 = (Math.min(W, H) * .42) ** 2, spots = q.options.map((_, i) => spot(i));
    ctx.fillStyle = '#d0a6a9'; ctx.beginPath();
    for (let row = 0, y = s / 2; y < H + s; y += s * .866, row++) for (let x = row % 2 ? s : s / 2; x < W + s; x += s) {
      let v = 0; for (let i = 0; i < k; i++) v += share[i] * Math.exp(-((x - spots[i].x) ** 2 + (y - spots[i].y) ** 2) / R2);
      const r = s * Math.min(.5, .07 + .62 * v);
      ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 6.2832);
    }
    ctx.fill();
    const px = puck.x * W, py = puck.y * H, pr = small ? 17 : 24;
    ctx.font = `600 ${small ? 13 : 16}px "Hanken Grotesk", Arial, sans-serif`; ctx.textBaseline = 'middle';
    q.options.forEach((o, i) => {
      const c = spots[i], r = reach() * .5, won = phase === 'done' && i === q.right;
      disc(c.x, c.y, r, won ? INK : '#ffffff');
      if (you === i && !pointer) { ctx.lineWidth = 4; ctx.strokeStyle = INK; ctx.beginPath(); ctx.arc(c.x, c.y, r + 5, 0, 6.2832); ctx.stroke(); }
    });
    const names = () => q.options.forEach((o, i) => {
      const c = spots[i], r = reach() * .5;
      ctx.font = `600 ${small ? 13 : 16}px "Hanken Grotesk", Arial, sans-serif`;
      const w = ctx.measureText(o).width, below = c.y < H / 2, tx = Math.min(W - w / 2 - 12, Math.max(w / 2 + 12, c.x)), ty = c.y + (below ? r + 21 : -r - 21);
      ctx.fillStyle = PAPER; ctx.fillRect(tx - w / 2 - 7, ty - 13, w + 14, 26);
      ctx.textAlign = 'center'; ctx.fillStyle = INK; ctx.fillText(o, tx, ty);
    });
    // each person hangs on the puck, on the side of the answer they are pulling for
    for (const p of people) {
      let x, y;
      if (phase === 'ask') { x = W * (.5 + (p.x - .5) * .44); y = H * (.5 + (p.y - .5) * .4); }
      else {
        const c = spots[p.o], a = Math.atan2(c.y - py, c.x - px) + p.a, d = pr + 12 + p.d * (small ? 30 : 52) + p.c * 10;
        x = px + Math.cos(a) * d; y = py + Math.sin(a) * d;
      }
      p.sx = p.sx === undefined || reduce ? x : p.sx + (x - p.sx) * .16; p.sy = p.sy === undefined || reduce ? y : p.sy + (y - p.sy) * .16;
      disc(p.sx, p.sy, (small ? 3.4 : 4.6) * (.7 + .5 * p.c) + 1.5, PAPER); disc(p.sx, p.sy, (small ? 3.4 : 4.6) * (.7 + .5 * p.c), INK);
    }
    names();
    if (you !== null) {
      const c = pointer ? { x: pointer.x * W, y: pointer.y * H } : spots[you], a = Math.atan2(c.y - py, c.x - px), d = pr + (small ? 34 : 50), x = px + Math.cos(a) * d, y = py + Math.sin(a) * d;
      ctx.lineWidth = 5; ctx.strokeStyle = INK; ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(x, y); ctx.stroke();
      const r = small ? 15 : 19; disc(x, y, r, INK); disc(x, y, r - 3, '#ffffff');
      ctx.textAlign = 'center'; ctx.fillStyle = INK; ctx.font = `600 ${small ? 11 : 13}px "Hanken Grotesk", Arial, sans-serif`; ctx.fillText('You', x, y + .5);
    }
    disc(px, py, pr + 3, PAPER); disc(px, py, pr, INK); disc(px, py, pr * .45, PAPER);
  }
  function frame(now) {
    const dt = Math.min(.05, (now - last) / 1000); last = now;
    if (phase === 'pull') step(dt);
    draw();
    if (phase === 'pull' || (phase === 'done' && now - (frame.end || (frame.end = now)) < 900)) raf = requestAnimationFrame(frame); else frame.end = 0;
  }
  function size() {
    const r = canvas.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1);
    if (!r.width) return;
    W = r.width; H = r.height; canvas.width = Math.round(W * d); canvas.height = Math.round(H * d);
    ctx.setTransform(d, 0, 0, d, 0, 0);
    people.forEach(p => { p.sx = p.sy = undefined; }); draw();
  }

  /* ---------- pulling by hand: click an answer in the arena, or lead with the mouse once the puck is moving ---------- */
  const spotAt = (x, y) => Q().options.findIndex((_, i) => { const c = spot(i); return Math.hypot(c.x - x, c.y - y) < reach() + 12; });
  const local = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  canvas.addEventListener('click', e => { const i = spotAt(...local(e)); if (i >= 0) pull(i); });
  canvas.addEventListener('pointermove', e => {
    const [x, y] = local(e);
    canvas.style.cursor = phase !== 'done' && spotAt(x, y) >= 0 ? 'pointer' : '';
    if (phase !== 'pull' || e.pointerType !== 'mouse' || !(e.buttons & 1)) return;
    pointer = { x: x / W, y: y / H }; mark(-1);
  });
  $('.sw-more').addEventListener('click', () => { $('.sw-lab').scrollIntoView({ block: 'start', behavior: reduce ? 'auto' : 'smooth' }); slider.focus({ preventScroll: true }); });
  $('.sw-again').addEventListener('click', () => { ask(); $('.sw-q').focus({ preventScroll: true }); });

  /* ---------- how much the crowd knows ---------- */
  // measured by training/swarm-curve.mjs: 6,000 rounds a point without a visitor, hunches right 10%, 15% ... 80% of the time
  const CURVE = {
    4: { swarm: [.1, 1.3, 8, 25.5, 50.3, 74.5, 89.4, 97.3, 99.4, 99.9, 100, 100, 100, 100, 100], vote: [0, .7, 6.8, 25.9, 52.4, 78, 91.5, 98.2, 99.6, 100, 100, 100, 100, 100, 100] },
  };
  const slider = $('.sw-knows'), chart = $('.sw-chart'), rerun = $('.sw-rerun');
  function measure() {
    const k = Q().options.length, c = CURVE[k], pct = Math.round(knows * 100), i = Math.round((pct - 10) / 5), per = v => `${v > 99.4 && v < 100 ? 'over 99' : v > 0 && v < .5 ? 'under 1' : Math.round(v)}%`;
    slider.value = pct; slider.setAttribute('aria-valuetext', `Each person is right ${pct}% of the time`);
    $('.sw-pct').textContent = `${pct}%`;
    const chance = 100 / k, blind = pct < chance - 3 ? 'That is worse than guessing, so the crowd agrees on a wrong answer.' : pct < chance + 3 ? 'That is about as good as guessing, so there is almost nothing to add up.' : c.swarm[i] - pct > 5 ? 'Hunches that lean the right way add up.' : '';
    $('.sw-reads').textContent = `With four answers to choose from, the swarm is right ${per(c.swarm[i])} of the time and a show of hands ${per(c.vote[i])}. ${blind}`;
    $('.sw-share').textContent = `${pct}%`;
    plot(k, c, i);
  }
  let box = null;
  function plot(k, c, now) {
    const w = chart.clientWidth, h = chart.clientHeight; if (!w) return;
    const small = w < 520, L = 44, R = small ? 14 : 24, T = 14, B = 46, X = i => L + (w - L - R) * i / 14, Y = v => T + (h - T - B) * (1 - v / 100), INK = '#e2e2e2', SOFT = '#dca9ad';
    box = { L, R, w };
    const line = (v, more) => `<polyline points="${v.map((q, i) => `${X(i).toFixed(1)},${Y(q).toFixed(1)}`).join(' ')}" fill="none" ${more}/>`;
    const say = (x, y, s, more = '') => `<text x="${x}" y="${y}" ${more}>${s}</text>`;
    chart.setAttribute('viewBox', `0 0 ${w} ${h}`);
    chart.innerHTML = [0, 50, 100].map(v => `<rect x="${L}" y="${Y(v) - .5}" width="${w - L - R}" height="1" fill="#9a3a41"/>` + say(L - 9, Y(v) + 5, v + '%', 'text-anchor="end"')).join('')
      + [0, 4, 8, 14].map(i => say(X(i), h - 24, 10 + 5 * i + '%', `text-anchor="${i === 14 ? 'end' : 'middle'}"`)).join('') + say(L + (w - L - R) / 2, h - 4, 'How often each person’s hunch is right', 'text-anchor="middle"')
      + `<rect x="${X(now) - 9}" y="${T}" width="18" height="${h - T - B}" fill="#5e0a10"/>`
      + line(c.swarm.map((_, i) => 10 + 5 * i), `stroke="${SOFT}" stroke-width="2" stroke-dasharray="3 6" stroke-linecap="round"`)
      + line(c.swarm, `stroke="${INK}" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"`)
      + c.vote.map((v, i) => `<circle cx="${X(i)}" cy="${Y(v)}" r="${i === now ? 7 : 5}" fill="#7d0c14" stroke="#ffffff" stroke-width="2"/>`).join('');
  }
  function know(v) {
    v = Math.min(80, Math.max(10, Math.round(v / 5) * 5)) / 100;
    if (v === knows || phase === 'pull') return;
    knows = v;
    if (phase === 'ask') { gather(); draw(); } else measure();
  }
  slider.addEventListener('input', () => know(+slider.value));
  const onChart = e => { if (box && (e.type === 'pointerdown' || e.buttons & 1)) { const r = chart.getBoundingClientRect(); know(10 + 70 * (e.clientX - r.left - box.L) / (box.w - box.L - box.R)); } };
  chart.addEventListener('pointerdown', onChart); chart.addEventListener('pointermove', onChart);
  rerun.addEventListener('click', () => {
    if (phase === 'pull') return;
    ask();
    root.querySelector('.sw-box').scrollIntoView({ block: 'nearest', behavior: reduce ? 'auto' : 'smooth' });
    $('.sw-q').focus({ preventScroll: true });
  });

  ask();
  new ResizeObserver(measure).observe(chart);
  new ResizeObserver(size).observe(canvas);
  document.fonts?.ready.then(draw);
  root.classList.add('ready');
})();
