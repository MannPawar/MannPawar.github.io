/* The rules of the swarm, shared by the page (swarm.js) and the measurements behind its chart (training/swarm-curve.mjs).
   A simplified model of a group deciding together. It is not the commercial Swarm AI algorithm, nor the method of any study. */
(() => {
  const CROWD = 49, YOU = 4, LIMIT = 14;
  // where the answers sit, as shares of an arena `ar` times as wide as it is high. Every answer is equally far from the start
  // and pulls at an even angle to the others, so no position has an advantage
  const corners = (k, ar) => (k === 3 ? [[.5, .11], [.5 + .39 / ar, .785], [.5 - .39 / ar, .785]] : [[.12, .15], [.88, .15], [.12, .85], [.88, .85]]);
  const reach = (W, H) => Math.min(W, H) * .09 + 14;
  const puck = k => ({ x: .5, y: k === 3 ? .56 : .5, vx: 0, vy: 0 });

  /** Everyone starts with a private hunch, right with probability `knows`; wrong hunches spread evenly over the other answers. */
  function crowd(k, right, knows, rand = Math.random) {
    return Array.from({ length: CROWD }, () => {
      let o = right;
      if (rand() >= knows) { o = Math.floor(rand() * (k - 1)); if (o >= right) o++; }
      return { o, hunch: o, c: .45 + rand() * .55, give: .25 + rand() * .5 };
    });
  }

  /** One moment of pulling. `s` holds { k, puck, people, t }. The visitor pulls toward answer `you`, or toward `pointer`, or not at all.
      Returns each answer's support, and the answer the puck has reached (-1 while it is still moving). */
  function step(s, dt, W, H, you = null, pointer = null, rand = Math.random) {
    const { k, puck, people } = s, ar = W / H, at = corners(k, ar);
    s.t += dt;
    const toward = (tx, ty) => { const dx = (tx - puck.x) * ar, dy = ty - puck.y, l = Math.hypot(dx, dy) || 1; return [dx / l, dy / l]; };
    const dir = at.map(a => toward(a[0], a[1])), sup = Array(k).fill(0);
    let fx = 0, fy = 0;
    for (const p of people) { fx += dir[p.o][0] * p.c; fy += dir[p.o][1] * p.c; sup[p.o] += p.c; }
    if (pointer || you !== null) { const u = pointer ? toward(pointer.x, pointer.y) : dir[you]; fx += u[0] * YOU; fy += u[1] * YOU; if (!pointer) sup[you] += YOU; }
    const drag = Math.exp(-dt * 2.6);
    puck.vx = puck.vx * drag + fx * .008 * dt; puck.vy = puck.vy * drag + fy * .008 * dt;
    puck.x = Math.min(.95, Math.max(.05, puck.x + puck.vx * dt * 1.6 / ar)); puck.y = Math.min(.92, Math.max(.08, puck.y + puck.vy * dt * 1.6));
    const sp = Math.hypot(puck.vx, puck.vy), now = at.map(a => toward(a[0], a[1]));
    for (const p of people) {
      const going = sp > .004 ? (now[p.o][0] * puck.vx + now[p.o][1] * puck.vy) / sp : 0;
      p.c = Math.min(1, Math.max(0, p.c + (going > .3 ? .1 : going < .15 ? -p.give * .32 : 0) * dt));
      if (p.c < .12) { // gives way to an answer that is winning, in proportion to its support
        let r = rand() * sup.reduce((a, v, i) => a + (i === p.o ? 0 : v * v), 0), o = p.o;
        for (let i = 0; i < k; i++) if (i !== p.o) { r -= sup[i] * sup[i]; if (r <= 0) { o = i; break; } }
        p.o = o; p.c = .5;
      }
    }
    const near = at.map(a => Math.hypot((a[0] - puck.x) * W, (a[1] - puck.y) * H)), best = near.indexOf(Math.min(...near));
    return { sup, reached: near[best] < reach(W, H) || s.t > LIMIT ? best : -1 };
  }

  /** What a plain show of hands would have picked; ties go to chance. */
  function vote(people, k, rand = Math.random) {
    const c = Array(k).fill(0); for (const p of people) c[p.hunch]++;
    const top = Math.max(...c), tied = c.flatMap((v, i) => (v === top ? [i] : []));
    return tied[Math.floor(rand() * tied.length)];
  }

  const api = { CROWD, YOU, LIMIT, corners, reach, puck, crowd, step, vote };
  if (typeof window !== 'undefined') window.SwarmSim = api;
  if (typeof module !== 'undefined') module.exports = api;
})();
