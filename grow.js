/* The home page: a portrait and eight patterns, each grown live by a small network of its own.
   The networks are trained by the scripts in training/ and stored in weights.js. After Mordvintsev et al., "Growing Neural Cellular Automata", Distill, 2020. */
(() => {
const WORK = {
  psychosis: { n: 'Psychosis Conversion', r: 'First-author project at BIDMC, with Dr. Walid Yassine', t: 'Which people at risk of psychosis go on to develop it?', p: ['Some people show early signs of psychosis and never develop it. Others do. I build machine learning models that read brain MRI to tell the two apart.', 'The models work within two groups of patients who think and remember differently, using data from NAPLS-2, a study that follows people at risk.'], end: 'The pattern: the folds of a brain.' },
  grant: { n: 'Grant Central Station', r: 'First author, Pre-ICIS SIGDSA Symposium, Lisbon, 2026', t: 'An AI app that finds grants and helps write the proposals.', p: ['Give it a funding goal. It searches widely, ranks what it finds against an organization\u2019s mission, and drafts the proposal.', 'It grew out of a pipeline I built for The Pad Project. With Pooja Muthuraj (Harvard University) and Rachel Chung (Carnegie Mellon University).'], f: [['2+ hours', 'to draft by hand'], ['Under 30 min', 'with the pipeline']], end: 'The pattern: the waves engraved on banknotes. <a href="https://grantcentralstation.streamlit.app/">Open the app</a>' },
  hive: { n: 'HIVE MIND', r: 'Research student at BIDMC. Data collection under way', t: 'Can clinicians see further when they think together?', p: ['A study of whether a group of clinicians, deciding together as a swarm, can predict outcomes for people at high risk of psychosis.', 'I bring licensed medical professionals into the study and support data collection.'], end: 'The pattern: a honeycomb.' },
  lackey: { n: 'Lackey Clinic', r: 'More than 4,000 free-clinic patients', t: 'Which patients are about to stop coming?', p: ['At a free clinic, a patient who quietly stops coming may have nowhere else to go. I trained a model to flag who was likely to leave.', 'It became a telehealth plan that starts with the people most at risk.'], f: [['81 of 100', 'patients who left, it had flagged']], end: 'The pattern: woven gauze.' },
  steam: { n: 'Steam', r: '141 causes across 47 games', t: 'Why do players quit?', p: ['I took reviews of Steam\u2019s top games, weighted them by hours played, and had a language model on my own machine pull out every reason people gave for leaving.', 'Briefed and reviewed by Kent Rollins (General Intuition, formerly Riot and Epic).'], f: [['40.4%', 'design and progression'], ['34.8%', 'technical stability']], end: 'The pattern: rising steam.' },
  teaching: { n: 'Teaching AI', r: 'AI Student Fellow, William & Mary', t: 'Showing people what these tools can and cannot do.', p: ['I was one of eight students chosen to advise professors on generative AI, and I led the demo team for the university\u2019s AI Day.', 'I also gave a Future of AI keynote and ran LangChain workshops.'], f: [['10+', 'professors advised'], ['5', 'live demos']], end: 'The pattern: the brick walls of campus.' },
  valorant: { n: 'Valorant', r: 'Match data from 2021 to 2026', t: 'What should a team buy this round?', p: ['Before every round, five players decide what they can afford. I built an optimization model that works out the best purchase for the whole team.', 'You ask it in plain language, and it answers from professional match data.'], end: 'The pattern: a chessboard.' },
  about: { n: 'About me', r: 'Preparing for doctoral study', t: 'I\u2019m curious about almost everything, but mostly about people.', p: ['I want to build models that explain people\u2019s decisions as well as predict them.', 'I grew up in Mumbai and moved to the US for my master\u2019s at William & Mary, where I finished first in a class of 60. Now I\u2019m a research student at Beth Israel Deaconess Medical Center, working on psychosis, and I\u2019m preparing for a PhD.', 'Outside of that it\u2019s physics, languages, poetry and a lot of Elder Scrolls lore.'], f: [['4.00', 'GPA'], ['1 of 60', 'class rank']], end: 'The pattern: the sea at Mumbai. <a href="mailto:mannspawar1@gmail.com">mannspawar1@gmail.com</a>' },
};
// Each project's own colors, taken from its subject: the field, the words on it, the dots, and the shade the portrait takes when its name is pointed at.
const HUE = {
  psychosis: ['#7d1d18', '#e6e0d6', '#c79588', '#7d1d18'], // the site's own wine
  grant: ['#37492d', '#e6e0d6', '#a6a46e', '#37492d'],     // banknote green
  hive: ['#dea32b', '#2c0801', '#b2620d', '#7e3d06'],      // honey
  lackey: ['#b5bfbd', '#081a3d', '#6a8692', '#294a69'],    // gauze and clinic blue
  steam: ['#172e4a', '#e6e0d6', '#788f9d', '#172e4a'],     // night, with steam
  teaching: ['#9a3715', '#e6e0d6', '#ce8958', '#9a3715'],  // campus brick
  valorant: ['#3a251a', '#e6e0d6', '#d0be94', '#3a251a'],  // a chessboard
  about: ['#304e5b', '#e6e0d6', '#8e9f93', '#304e5b'],     // the sea at Mumbai
}, rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const MORE = { psychosis: 'psychosis', grant: 'grant-central', hive: 'hive', lackey: 'lackey', steam: 'steam', teaching: 'teaching', valorant: 'valorant', about: 'about' }, ISLE = { psychosis: 'scanner', grant: 'station', hive: 'hive', lackey: 'chair', steam: 'joystick', teaching: 'books', valorant: 'king', about: 'lighthouse' }, OLDER = ['research', 'grant-central', 'work', 'contact']; // sections that used to be on this page
if (OLDER.includes(location.hash.slice(1))) location.replace('read.html' + location.hash);
const $ = s => document.querySelector(s), cv = $('canvas'), gl = cv.getContext('webgl2', { alpha: false }), art = $('article'), calm = matchMedia('(prefers-reduced-motion: reduce)').matches, INTRO = matchMedia('(max-width: 760px)').matches ? 'This portrait is growing from one dot, run by a small neural network I trained.' : 'This portrait is growing from one dot. A small neural network I trained tells each dot what to become, from where it sits and what its neighbors are doing.';
const say = t => { if ($('.say').textContent !== t) $('.say').textContent = t; };
$('nav').innerHTML = Object.entries(WORK).map(([k, w]) => `<a href="#${k}">${w.n}</a>`).join('');
if (!gl || !gl.getExtension('EXT_color_buffer_float')) { location.replace('read.html' + (MORE[location.hash.slice(1)] ? '#' + MORE[location.hash.slice(1)] : '')); throw new Error('no WebGL2 float targets'); }

/* The colony: a grid of cells, each running the same small network. Everything below the line "one step" happens on the graphics chip. */
const QUAD = `#version 300 es
void main(){ gl_Position = vec4(vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3))[gl_VertexID],0,1); }`;
const HEAD = face => `#version 300 es
precision highp float; precision highp int; precision highp sampler2D; uniform ivec2 dim;
uniform sampler2D s0,s1,s2,s3; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; layout(location=2) out vec4 o2; layout(location=3) out vec4 o3;
${face ? 'bool at(inout ivec2 p){ return p.x>=0 && p.y>=0 && p.x<dim.x && p.y<dim.y; }' : 'bool at(inout ivec2 p){ p=(p+dim)%dim; return true; }'}
bool alive(ivec2 c){ ${face ? 'for(int y=-1;y<2;y++) for(int x=-1;x<2;x++){ ivec2 p=c+ivec2(x,y); if(at(p) && texelFetch(s0,p,0).g>.1) return true; } return false;' : 'return true;'} }`;
// One step for one cell: look at the eight neighbors, run the network, change a little. Half the cells sit out each step.
const STEP = (face, H, I) => HEAD(face) + `
uniform sampler2D w; uniform uint tick; uniform float fire; uniform vec3 front; vec4 v[${I / 4}];
mat4 m(int x,int y){ return mat4(texelFetch(w,ivec2(x,y),0),texelFetch(w,ivec2(x+1,y),0),texelFetch(w,ivec2(x+2,y),0),texelFetch(w,ivec2(x+3,y),0)); }
float rnd(uvec3 p){ p=p*1664525u+1013904223u; p.x+=p.y*p.z; p.y+=p.z*p.x; p.z+=p.x*p.y; p^=p>>16u; p.x+=p.y*p.z; p.y+=p.z*p.x; p.z+=p.x*p.y; return float(p.x>>8u)/16777216.; }
void main(){ ivec2 c=ivec2(gl_FragCoord.xy); if(!alive(c) || distance(vec2(c)+.5,front.xy)>front.z){ o0=o1=o2=o3=vec4(0); return; }
  o0=texelFetch(s0,c,0); o1=texelFetch(s1,c,0); o2=texelFetch(s2,c,0); o3=texelFetch(s3,c,0); if(rnd(uvec3(c,tick))>=fire) return;
  for(int i=0;i<16;i++) v[i]=vec4(0); v[0]=o0; v[1]=o1; v[2]=o2; v[3]=o3;
  for(int y=-1;y<2;y++) for(int x=-1;x<2;x++){ ivec2 p=c+ivec2(x,y); if(!at(p)) continue; float sx=float(x)*(y==0?2.:1.)/8., sy=float(y)*(x==0?2.:1.)/8., l=(x==0&&y==0?-12.:(x==0||y==0?2.:1.))/8.;
    vec4 a=texelFetch(s0,p,0),b=texelFetch(s1,p,0),d=texelFetch(s2,p,0),e=texelFetch(s3,p,0); v[4]+=a*sx; v[5]+=b*sx; v[6]+=d*sx; v[7]+=e*sx; v[8]+=a*sy; v[9]+=b*sy; v[10]+=d*sy; v[11]+=e*sy; v[12]+=a*l; v[13]+=b*l; v[14]+=d*l; v[15]+=e*l; }
  ${I > 64 ? 'vec2 q0=(vec2(c)+.5)/vec2(dim)*6.2831853; float k=.5; for(int i=0;i<6;i++){ v[16+i]=vec4(sin(q0.x*k),cos(q0.x*k),sin(q0.y*k),cos(q0.y*k)); k*=2.; }' : ''}
  for(int h=0;h<${H / 4};h++){ vec4 q=texelFetch(w,ivec2(${I},h),0); for(int i=0;i<${I / 4};i++) q+=m(i*4,h)*v[i]; q=max(q,vec4(0)); o0+=m(${I + 1},h)*q; o1+=m(${I + 5},h)*q; o2+=m(${I + 9},h)*q; o3+=m(${I + 13},h)*q; } }`;
// Then whatever the visitor tears is emptied, and in the portrait, dots with nothing living beside them die.
const LIFE = face => HEAD(face) + `
uniform vec4 cut; uniform float rad;
void main(){ ivec2 c=ivec2(gl_FragCoord.xy); vec2 p=vec2(c)+.5, d=cut.zw-cut.xy; float t=clamp(dot(p-cut.xy,d)/max(dot(d,d),1e-4),0.,1.); if(!alive(c)||distance(p,cut.xy+d*t)<rad){ o0=o1=o2=o3=vec4(0); return; } o0=texelFetch(s0,c,0); o1=texelFetch(s1,c,0); o2=texelFetch(s2,c,0); o3=texelFetch(s3,c,0); }`;
const DOTS = `#version 300 es
precision highp float; precision highp int; uniform highp sampler2D s0; uniform vec2 view, org; uniform ivec2 dim, eye; uniform float cell, pulse, side, fade; uniform vec3 flood; uniform vec4 hole[2]; layout(location=0) in vec4 bit; uniform bool loose; out float r;
void main(){ vec2 p; if(loose){ p=bit.xy; r=bit.z; } else { ivec2 c=ivec2(gl_VertexID%dim.x,gl_VertexID/dim.x); r=sqrt(clamp(texelFetch(s0,c,0).r,0.,1.))*.6*cell; if(r<.12*cell) r=0.; if(pulse>0.&&c==eye) r=pulse*cell; p=org+(vec2(c)+.5)*cell;
    if((distance(p,flood.xy)-flood.z)*side<0.) r=0.; for(int i=0;i<2;i++){ r*=smoothstep(0.,fade,length(max(max(hole[i].xy-p,p-hole[i].zw),0.))); } }
  gl_Position=r>.2?vec4(p/view*vec2(2,-2)+vec2(-1,1),0,1):vec4(2,2,2,1); gl_PointSize=r*2.+2.; }`;
const INK = `#version 300 es
precision highp float; in float r; uniform vec3 ink; out vec4 o; void main(){ float d=length(gl_PointCoord-.5)*(r*2.+2.); o=vec4(ink,clamp(r+.5-d,0.,1.)); }`;
const FLOOD = `#version 300 es
precision highp float; uniform vec3 flood, ground; uniform float tall; out vec4 o; void main(){ float d=distance(vec2(gl_FragCoord.x,tall-gl_FragCoord.y),flood.xy); o=vec4(ground,clamp(flood.z-d+.5,0.,1.)); }`;
function prog(a, b) {
  const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, a], [gl.FRAGMENT_SHADER, b]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h)); gl.attachShader(p, h); }
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p)); const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
  gl.useProgram(p); ['s0', 's1', 's2', 's3', 'w'].forEach((n, i) => u[n] && gl.uniform1i(u[n], i)); return { p, u };
}
const F = NETS.face, ANY = NETS.hive, P = { face: { step: prog(QUAD, STEP(true, F.H, F.I)), life: prog(QUAD, LIFE(true)) }, weave: { step: prog(QUAD, STEP(false, ANY.H, ANY.I)), life: prog(QUAD, LIFE(false)) } }, dotsP = prog(DOTS, INK), floodP = prog(QUAD, FLOOD);
function tex(w, h, d) { const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, d); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); return x; }
gl.activeTexture(gl.TEXTURE0); const wTex = {}; for (const [k, n] of Object.entries(NETS)) wTex[k] = tex(n.I + 17, n.H / 4, new Uint16Array(Uint8Array.from(atob(n.data), c => c.charCodeAt(0)).buffer));
const noVao = gl.createVertexArray(), bitVao = gl.createVertexArray(), bitBuf = gl.createBuffer(); gl.bindVertexArray(bitVao); gl.bindBuffer(gl.ARRAY_BUFFER, bitBuf); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 0, 0);
class Colony {
  constructor(name, w, h) { Object.assign(this, { name, w, h, face: name === 'face', org: [0, 0], cell: 1, front: [0, 0, 1e6], ticks: 0, tear: null, owed: 0, touched: 0 }); this.p = this.face ? P.face : P.weave; [this.now, this.next] = [0, 1].map(() => { const t = [0, 1, 2, 3].map(() => tex(w, h, null)), f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); t.forEach((x, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, x, 0)); gl.drawBuffers([0, 1, 2, 3].map(i => gl.COLOR_ATTACHMENT0 + i)); return { t, f }; }); this.clear(); }
  free() { for (const b of [this.now, this.next]) { b.t.forEach(t => gl.deleteTexture(t)); gl.deleteFramebuffer(b.f); } }
  clear() { gl.bindFramebuffer(gl.FRAMEBUFFER, this.now.f); for (let i = 0; i < 4; i++) gl.clearBufferfv(gl.COLOR, i, [0, 0, 0, 0]); this.ticks = 0; this.born = performance.now(); }
  plant(x, y, ink = 0) { this.now.t.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, 1, 1, gl.RGBA, gl.HALF_FLOAT, new Uint16Array([i || ink ? 0x3c00 : 0, 0x3c00, 0x3c00, 0x3c00])); }); }
  bind(b) { b.t.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); }); }
  pass(p, from, to) { gl.bindVertexArray(noVao); this.bind(from); gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, wTex[this.name]); gl.uniform2i(p.u.dim, this.w, this.h); gl.bindFramebuffer(gl.FRAMEBUFFER, to.f); gl.viewport(0, 0, this.w, this.h); gl.disable(gl.BLEND); gl.drawArrays(gl.TRIANGLES, 0, 3); }
  step(fire = .5) {
    let p = this.p.step; gl.useProgram(p.p); gl.uniform1ui(p.u.tick, (Math.random() * 4294967295) >>> 0); gl.uniform1f(p.u.fire, fire); gl.uniform3fv(p.u.front, this.front); this.pass(p, this.now, this.next);
    p = this.p.life; gl.useProgram(p.p); const t = this.tear; gl.uniform1f(p.u.rad, t ? t.r : -1); gl.uniform4fv(p.u.cut, t ? t.s : [0, 0, 0, 0]); this.pass(p, this.next, this.now); this.tear = null; this.ticks++;
  }
  wound(s, r) { const p = this.p.life; gl.useProgram(p.p); gl.uniform1f(p.u.rad, r); gl.uniform4fv(p.u.cut, s); this.pass(p, this.now, this.next); [this.now, this.next] = [this.next, this.now]; } // tearing never runs the network, or moving the mouse would heal it
  read(x = 0, y = 0, w = this.w, h = this.h) { const d = new Float32Array(w * h * 4); gl.bindFramebuffer(gl.FRAMEBUFFER, this.now.f); gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.readPixels(x, y, w, h, gl.RGBA, gl.FLOAT, d); return d; }
  draw(side, ink, hole) { const u = dotsP.u; gl.useProgram(dotsP.p); gl.bindVertexArray(noVao); this.bind(this.now); gl.uniform2i(u.dim, this.w, this.h); gl.uniform2i(u.eye, F.seed[1], F.seed[0]); gl.uniform2f(u.org, this.org[0] * dpr, this.org[1] * dpr); gl.uniform1f(u.cell, this.cell * dpr); gl.uniform1f(u.side, side); gl.uniform1f(u.fade, (small ? 46 : 130) * dpr); gl.uniform4fv(u['hole[0]'], hole.map(v => v * dpr)); gl.uniform1i(u.loose, 0); gl.uniform1f(u.pulse, this.face && this.ticks < 12 ? .9 + .5 * Math.sin(performance.now() / 160) : 0); gl.uniform3fv(u.ink, ink); gl.drawArrays(gl.POINTS, 0, this.w * this.h); }
}

let W, Hh, dpr, small, face = new Colony('face', F.N, F.N), weave = null, open = null, flood = { x: 0, y: 0, r: 0, to: 0 }, hole = [], bits = [], torn = 0, lost = 0, at = null, last = 0, checkAt = 0, from = null, stopped = false, swarming = false;
const WINE = rgb(HUE.psychosis[0]); let tone = WINE, toneTo = WINE;
const NOHOLE = [-9e4, -9e4, -8e4, -8e4, -9e4, -9e4, -8e4, -8e4];
cv.addEventListener('webglcontextlost', e => { e.preventDefault(); stopped = true; }); cv.addEventListener('webglcontextrestored', () => location.reload());
function size() {
  dpr = Math.min(2, devicePixelRatio || 1); W = innerWidth; Hh = innerHeight; small = W <= 760; cv.width = W * dpr; cv.height = Hh * dpr;
  const under = $('.foot').getBoundingClientRect().bottom, S = small ? Math.max(W, Math.min(W * 1.1, (Hh - under) * 1.05)) : Math.min(Hh * .98, W * .64); face.cell = S / F.N; face.org = [small ? (W - S) / 2 : W - S, small ? Math.max(Hh - S, under - S * .04) : Hh - S]; // on a short phone it runs off the bottom rather than under the words
  if (open) { flood.r = flood.to = 2 * Math.hypot(W, Hh); sow(open); weave.front[2] = 1e6; }
}
function sow(k) { const c = small ? 6.5 : 8.5; weave?.free(); weave = new Colony(k, Math.ceil(W / c), Math.ceil(Hh / c)); weave.cell = c; weave.front = [flood.x / c, flood.y / c, 2]; clear(); if (calm) { weave.front[2] = 1e6; for (let i = 0; i < 260; i++) weave.step(); } }
function clear() { // the pattern keeps clear of the words, and fills everything else
  const box = els => { const rs = [...els].map(e => { const g = document.createRange(); g.selectNodeContents(e); return g.getBoundingClientRect(); }); return [-999, Math.min(...rs.map(r => r.top)) - 20, Math.max(...rs.map(r => r.right)) + 26, Math.max(...rs.map(r => r.bottom)) + 20]; }; const a = box(art.querySelectorAll('h2, .role, .lede, .p, .figs p')), b = box(art.querySelectorAll('.end, .back, .try')); a[1] = -999; b[3] = small ? b[3] + 12 : 1e4; if (small || art.scrollHeight > art.clientHeight + 2) { const r = art.getBoundingClientRect(); a[2] = r.right; a[3] = r.bottom; b[2] = r.right; b[3] = r.bottom; if (!small) a[3] = 1e4; } hole = [...a, ...b];
}
function begin() { face.clear(); face.plant(F.seed[1], F.seed[0]); lost = torn = 0; }
function go() { // the address decides which screen is showing, so the back button works
  let k = location.hash.slice(1); const sw = k === 'swarm'; if (sw) k = 'hive'; document.documentElement.classList.toggle('sw', sw);
  if (sw !== swarming) { swarming = sw; if (!sw && open === k) { document.title = WORK[k].n + ', Mann Pawar'; art.querySelector('.try').focus({ preventScroll: true }); } }
  if (!sw || open !== 'hive') show(k); if (sw) { document.title = 'Think with a swarm, Mann Pawar'; $('#swarm').scrollTop = 0; $('#swarm-h').focus({ preventScroll: true }); }
}
function show(k) {
  if (k === open) return; if (!WORK[k]) { if (open) { open = null; document.documentElement.classList.remove('in'); flood.to = 0; document.title = 'Mann Pawar'; $(`nav a[href="#${was}"]`)?.focus({ preventScroll: true }); } if (calm) flood.r = 0; return; }
  const w = WORK[k]; open = was = k; art.style.setProperty('--wine', HUE[k][0]); art.style.setProperty('--pale', HUE[k][1]); document.title = w.n + ', Mann Pawar'; art.innerHTML = `<h2 tabindex="-1">${w.n}</h2><p class="role">${w.r}</p><p class="lede">${w.t}</p>${w.p.map(t => `<p class="p">${t}</p>`).join('')}${w.f ? `<div class="figs">${w.f.map(([b, t]) => `<p><b>${b}</b>${t}</p>`).join('')}</div>` : ''}<p class="end">${w.end} <a href="read.html#${MORE[k]}">Read more</a><br><span class="after">Grown with a method by <a href="https://distill.pub/selforg/2021/textures/">Niklasson et al., 2021</a> (<a href="https://github.com/distillpub/post--selforg-textures">GitHub</a>)</span></p><div class="acts">${k === 'hive' ? '<a class="try" href="#swarm">Think with a swarm</a>' : ''}<button type="button" class="back">Back to the portrait</button><a class="try" href="island/#${ISLE[k]}">See it on the island</a></div>`; art.scrollTop = 0; art.querySelector('.back').onclick = home;
  if (from) [flood.x, flood.y] = from; else { const b = $(`nav a[href="#${k}"]`).getBoundingClientRect(); flood.x = b.left + b.width / 2; flood.y = b.top + b.height / 2; } from = null; flood.to = 2 * Math.hypot(W, Hh); if (calm) flood.r = flood.to; document.documentElement.classList.add('in'); bits = []; sow(k); art.querySelector('h2').focus({ preventScroll: true });
}
const tint = k => { toneTo = rgb(HUE[k || 'psychosis'][3]); document.documentElement.style.setProperty('--wine', HUE[k || 'psychosis'][3]); if (calm) tone = toneTo; }; // pointing at a project's name turns the whole page its color
$('nav').addEventListener('pointerover', e => { const a = e.target.closest('a'); if (a && e.pointerType === 'mouse') tint(a.hash.slice(1)); }); $('nav').addEventListener('pointerleave', () => tint()); $('nav').addEventListener('focusin', e => { if (e.target.matches(':focus-visible')) tint(e.target.hash.slice(1)); }); $('nav').addEventListener('focusout', () => tint());
let was = null; const home = () => { history.pushState(null, '', location.pathname + location.search); go(); };
$('nav').addEventListener('click', e => { if (e.detail) from = [e.clientX, e.clientY]; }); addEventListener('hashchange', go); addEventListener('popstate', go); addEventListener('keydown', e => { if (e.key === 'Escape' && open) { if (swarming) location.hash = 'hive'; else home(); } });
$('.again').onclick = () => { bits = []; begin(); say('One dot again. Every other dot has to be grown.'); };

const top_ = () => open ? weave : face, pos = (c, e) => [(e.clientX - c.org[0]) / c.cell, (e.clientY - c.org[1]) / c.cell];
function rip(c, a, b, r) { // tear along a stroke, measured in cells; torn dots fall
  const x0 = Math.max(0, Math.floor(Math.min(a[0], b[0]) - r)), y0 = Math.max(0, Math.floor(Math.min(a[1], b[1]) - r)), x1 = Math.min(c.w, Math.ceil(Math.max(a[0], b[0]) + r)), y1 = Math.min(c.h, Math.ceil(Math.max(a[1], b[1]) + r)); if (x1 <= x0 || y1 <= y0) return;
  const w = x1 - x0, d = c.read(x0, y0, w, y1 - y0), dx = b[0] - a[0], dy = b[1] - a[1], q = dx * dx + dy * dy || 1, h = c.face ? NOHOLE : hole;
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { const px = x + .5, py = y + .5, t = Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / q)), ink = d[((y - y0) * w + x - x0) * 4]; if (ink < .08 || Math.hypot(px - a[0] - dx * t, py - a[1] - dy * t) >= r) continue; torn++; const X = c.org[0] + px * c.cell, Y = c.org[1] + py * c.cell; if (!calm && bits.length < 5000 && ![0, 4].some(i => X > h[i] && Y > h[i + 1] && X < h[i + 2] && Y < h[i + 3])) bits.push({ x: X, y: Y, r: Math.sqrt(Math.min(1, ink)) * .6 * c.cell, vx: dx * 6 + (Math.random() - .5) * 170, vy: dy * 5 - Math.random() * 190 }); }
  c.wound([...a, ...b], r); c.touched = performance.now();
}
const RAD = () => open ? 6 : small ? 9 : 8;
cv.addEventListener('pointerdown', e => { const c = top_(); at = pos(c, e); try { cv.setPointerCapture(e.pointerId); } catch {} rip(c, at, at, RAD()); });
cv.addEventListener('pointermove', e => { if (!at) return; const c = top_(), p = pos(c, e); rip(c, at, p, RAD()); at = p; });
for (const k of ['pointerup', 'pointercancel']) cv.addEventListener(k, () => { at = null; });
function tend() { // now and then, see how the portrait is doing and say so
  if (open || face.ticks < 20) return; const d = face.read(); let n = 0; for (let i = 1; i < d.length; i += 4) n += d[i] > .1;
  if (n < 30) { if (++lost > 1) { begin(); say('You tore all of it away, so it started again from one dot.'); } }
  else if (torn > 40) { if (!at && performance.now() - face.touched > 5500) { say('It grew back. No picture is stored, only the network and its ' + F.params.toLocaleString() + ' learned numbers.'); torn = 0; } else say('Watch the edges. The dots beside the hole are filling it in.'); }
  else if (face.ticks > 150 && face.ticks < 220) say('Now tear a piece off. Drag across it.');
}
function run(c, rate, dt) { c.owed = Math.min(3, c.owed + rate * dt); while (c.owed >= 1) { c.step(); c.owed--; } }
function frame(t) {
  if (stopped) return; if (swarming) { last = t; requestAnimationFrame(frame); return; } // nothing shows behind the swarm, so nothing runs
  const dt = Math.min(.05, (t - last) / 1000 || 0); last = t; const n = performance.now(); flood.r += (flood.to - flood.r) * (1 - Math.exp(-dt * (flood.to ? 2.6 : 9))); if (!flood.to && flood.r < 3) flood.r = 0;
  if (flood.r < Math.hypot(W, Hh)) { const age = (n - face.born) / 1000, idle = n - Math.max(face.touched, face.born) > 14000; const since = n - face.touched; run(face, age < .9 || at || since < 500 ? 0 : since < 6000 && face.ticks > 150 ? 5 : idle ? (calm ? 0 : 12) : face.ticks < 40 ? 12 + face.ticks * .5 : 34, dt); }
  if (weave && flood.r > 0) { const idle = n - Math.max(weave.touched, weave.born) > 12000; weave.front[2] += dt * 48; run(weave, at || n - weave.touched < 400 ? 0 : idle ? (calm ? 0 : 10) : n - weave.touched < 5000 ? 24 : 44, dt); } else if (weave && !open) { weave.free(); weave = null; }
  bits = bits.filter(b => { b.vy += 1500 * dt; b.x += b.vx * dt; b.y += b.vy * dt; return b.y < Hh + 20; }); if (t > checkAt) { checkAt = t + 700; tend(); }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, cv.width, cv.height); gl.clearColor(0.9020, 0.8784, 0.8392, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); const c = HUE[was || 'psychosis'], ground = rgb(c[0]), dot = rgb(c[2]); if (tone !== toneTo) { tone = tone.map((v, i) => v + (toneTo[i] - v) * (1 - Math.exp(-dt * 7))); if (tone.every((v, i) => Math.abs(v - toneTo[i]) < .002)) tone = toneTo; } const f = [flood.x * dpr, flood.y * dpr, flood.r * dpr];
  gl.useProgram(dotsP.p); gl.uniform2f(dotsP.u.view, cv.width, cv.height); gl.uniform3fv(dotsP.u.flood, f); if (flood.r < 1.5 * Math.hypot(W, Hh)) face.draw(1, tone, NOHOLE);
  if (flood.r > 0) { gl.useProgram(floodP.p); gl.bindVertexArray(noVao); gl.uniform3fv(floodP.u.flood, f); gl.uniform1f(floodP.u.tall, cv.height); gl.uniform3fv(floodP.u.ground, ground); gl.drawArrays(gl.TRIANGLES, 0, 3); weave?.draw(-1, dot, hole); }
  if (bits.length) { gl.useProgram(dotsP.p); gl.bindVertexArray(bitVao); gl.bindBuffer(gl.ARRAY_BUFFER, bitBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(bits.flatMap(b => [b.x * dpr, b.y * dpr, b.r * dpr, 0])), gl.DYNAMIC_DRAW); gl.uniform1i(dotsP.u.loose, 1); gl.uniform3fv(dotsP.u.ink, open ? dot : tone); gl.drawArrays(gl.POINTS, 0, bits.length); }
  requestAnimationFrame(frame);
}
say(INTRO); size(); document.fonts?.ready.then(size); addEventListener('resize', size); begin(); if (calm) for (let i = 0; i < 200; i++) face.step(); go(); requestAnimationFrame(frame);
})();
