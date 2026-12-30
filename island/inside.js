/* A look inside the network while it imagines: its 256 units live, and where on the island each one was found to be active. */
function startInside() {
const $ = s => document.querySelector(s), box = $('#inside'), grid = $('#units'), map = $('#field'), g = grid.getContext('2d'), m = map.getContext('2d'), bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const { G, D, R, order, kind, top, place, head } = UNITS, maps = bytes(UNITS.maps), heads = bytes(UNITS.heads), N = order.length, COLS = 16,  SMALL = innerWidth <= 760, S = SMALL ? 12 : 17, F = SMALL ? 124 : 220, Q = F / 220;
const count = k => kind.filter(v => v === k).length; let pick = 0, live = new Float32Array(N), slow = new Float32Array(N);
for (const [c, w, h] of [[grid, COLS * S, N / COLS * S], [map, F, F]]) { c.width = w * 2; c.height = h * 2; c.style.width = w + 'px'; c.getContext('2d').scale(2, 2); }
const dot = (c, x, y, r) => { c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); };
let WINE = '#000', PALE = '#fff'; const inks = () => { const c = getComputedStyle(document.documentElement); WINE = c.getPropertyValue('--ink').trim(); PALE = c.getPropertyValue('--sky').trim(); };
function drawUnits() { g.clearRect(0, 0, 999, 999); g.fillStyle = WINE; for (let i = 0; i < N; i++) { const x = (i % COLS + .5) * S, y = (Math.floor(i / COLS) + .5) * S; dot(g, x, y, S * (.07 + .34 * Math.sqrt(Math.min(1, slow[i])))); if (i === pick) { g.strokeStyle = WINE; g.lineWidth = 2; g.strokeRect(x - S / 2 + 1, y - S / 2 + 1, S - 2, S - 2); } } }
function drawField(at) {
  m.clearRect(0, 0, F, F); m.fillStyle = WINE; const c = F / G;
  if (kind[pick] === 1) { for (let b = 0; b < D; b++) { const a = (b + .5) / D * 2 * Math.PI, v = heads[pick * D + b] / 255; for (let r = 1; r <= 9; r++) if (r / 9 <= v) dot(m, F / 2 + Math.cos(a) * r * 11 * Q, F / 2 - Math.sin(a) * r * 11 * Q, (2 + r * .35) * Q); } }
  else for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) { const v = maps[pick * G * G + y * G + x]; if (v) dot(m, (x + .5) * c, F - (y + .5) * c, .8 + Math.sqrt(v / 255) * c * .47); }
  const px = kind[pick] === 1 ? F / 2 : (at.x / R + 1) / 2 * F, py = kind[pick] === 1 ? F / 2 : F - (at.y / R + 1) / 2 * F;                                  // where the network believes the visitor is, and faces
  m.fillStyle = PALE; dot(m, px, py, 9); m.fillStyle = WINE; dot(m, px, py, 5.5); m.strokeStyle = WINE; m.lineWidth = 3; m.beginPath(); m.moveTo(px, py); m.lineTo(px + Math.cos(at.h) * 17, py - Math.sin(at.h) * 17); m.stroke();
}
function choose(i) { pick = i; const pc = v => Math.round(v * 100) + '%';
  $('#about').textContent = kind[i] === 0 ? `This unit follows where you are. Where you stand explains ${pc(place[i])} of its activity.` : kind[i] === 1 ? `This unit follows which way you face. The way you face explains ${pc(head[i])} of its activity.` : kind[i] === 2 ? `This unit has no single job. Place alone explains ${pc(place[i])} of its activity, direction alone ${pc(head[i])}.` : 'This unit never became active on the test walks.'; }
grid.addEventListener('pointerdown', e => at(e)); grid.addEventListener('pointermove', e => at(e)); function at(e) { const r = grid.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / S) * COLS + Math.floor((e.clientX - r.left) / S); if (i >= 0 && i < N) choose(i); }
const near = k => { let b = -1; for (let i = 0; i < N; i++) if ((k < 0 ? kind[i] < 3 : kind[i] === k) && (b < 0 || slow[i] > slow[b])) b = i; if (b >= 0) choose(b); };
for (const [id, k] of [['#pickPlace', 0], ['#pickWay', 1], ['#pickBusy', -1]]) { const b = $(id); if (k >= 0 && !count(k)) b.remove(); else b.onclick = () => near(k); }
$('#tally').textContent = `${N} units turn its memory into the view. Nobody chose what each one does. ${count(0) ? `Units that clearly follow where you are: ${count(0)}. Which way you face: ${count(1)}.` : `No single unit marks where you are: that is spread across many of them. Units that clearly follow which way you face: ${count(1)}.`} The other ${count(2)} follow a mix of both, or nothing this simple.`;
const show = on => { box.classList.toggle('on', on); box.inert = !on; document.body.classList.toggle('looking', on); $('#look').setAttribute('aria-expanded', on); $('#look').textContent = on ? 'Close its memory' : 'Look inside its memory'; if (on) window.world.start(); }; $('#look').onclick = () => show(!box.classList.contains('on')); show(false); choose(0);
function tick() { requestAnimationFrame(tick); if (!box.classList.contains('on')) return; const u = dream.units(window.world.z); for (let i = 0; i < N; i++) { live[i] = u[order[i]] / top[i]; slow[i] += (live[i] - slow[i]) * .3; } inks(); drawUnits(); drawField(dream.where(window.world.z)); }
tick();
}
