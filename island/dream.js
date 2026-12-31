/* An island that exists only inside a neural network. There is no map, no model and no game engine on this page:
   the network keeps a memory of 64 numbers, changes it when you move, and works out for every pixel
   which way the surface faces, how near it is, and what it is. The three views only colour those answers. */
window.dreamReady = (async () => {
const $ = s => document.querySelector(s), cv = $('canvas'), gl = cv.getContext('webgl2', { alpha: false, antialias: false }), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const plain = () => { document.documentElement.classList.add('plain'); return null; };
if (!gl || !gl.getExtension('EXT_color_buffer_float')) return plain();
cv.addEventListener('webglcontextlost', e => e.preventDefault()); cv.addEventListener('webglcontextrestored', () => location.reload());
let bin; try { const r = await fetch('dream.bin'); if (!r.ok) throw 0; const parts = [], from = r.body.getReader(); let got = 0, told = 0;
  for (;;) { const { done, value } = await from.read(); if (done) break; parts.push(value); got += value.length; const mb = Math.floor(got / 1e6); if (mb > told) { told = mb; $('.say').textContent = `Waking the network up: ${mb} of 7 MB.`; } } bin = await new Blob(parts).arrayBuffer(); } catch { return plain(); }
const GW = 320, GH = 192, D = DREAM, Z = D.Z, floats = (at, n) => new Float32Array(bin, at, n);

/* the half of the network that remembers and walks runs on the processor */
const lin = l => { const n = l.i * l.o; let w; if (l.f !== undefined) w = floats(l.f, n); else { const q = new Int8Array(bin, l.q, n), s = floats(l.s, l.o); w = new Float32Array(n); for (let r = 0; r < l.o; r++) for (let c = 0; c < l.i; c++) w[r * l.i + c] = q[r * l.i + c] * s[r]; } return { i: l.i, o: l.o, w, b: floats(l.b, l.o) }; };
const [G1, G2, G3, F0, M1, M2, FC, W1, W2] = ['g1', 'g2', 'g3', 'f0', 'm1', 'm2', 'fc', 'w1', 'w2'].map(k => lin(D[k])), TILT = D.tilt.map(lin);
function mul(l, x, relu) { const y = new Float32Array(l.o), { w, b, i: n } = l; for (let r = 0, k = 0; r < l.o; r++) { let s = b[r]; for (let c = 0; c < n; c++) s += w[k++] * x[c]; y[r] = relu && s < 0 ? 0 : s; } return y; }
const join = (v, a) => { const o = new Float32Array(v.length + 2); o.set(v); o[v.length] = a[0]; o[v.length + 1] = a[1]; return o; };
const push = (z, a) => mul(G3, mul(G2, join(mul(G1, join(z, a), true), a), true));
const norm = z => z.map(v => Math.max(-6, Math.min(6, v)));
let still = null, stillFor = null;
function step(z, a) { if (stillFor !== z) { still = push(z, [0, 0]); stillFor = z; } const d = push(z, a); return norm(z.map((v, i) => v + d[i] - still[i])); }
function where(z) { const y = mul(W2, mul(W1, z, true)); return { x: y[0] * 10, y: y[1] * 10, h: Math.atan2(y[3], y[2]) }; }   // asks the network's memory where it thinks you are

/* the half that sees runs on the graphics chip */
const QUAD = `#version 300 es
void main(){ gl_Position=vec4(vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3))[gl_VertexID],0,1); }`;
const CONV = `#version 300 es
precision highp float; precision highp int; uniform highp sampler2D s,w,t; uniform ivec2 src; uniform int gi,up,relu; out vec4 o;
void main(){ ivec2 q=ivec2(gl_FragCoord.xy); int h=src.y*up, g=q.y/h; q.y-=g*h; o=texelFetch(w,ivec2(gi*36,g),0); ivec2 lim=src*up;
  for(int k=0;k<9;k++){ ivec2 p=q+ivec2(k%3-1,k/3-1); if(p.x<0||p.y<0||p.x>=lim.x||p.y>=lim.y) continue; p/=up;
    for(int i=0;i<gi;i++){ vec4 v=texelFetch(s,ivec2(p.x,p.y+i*src.y),0); int x=(i*9+k)*4; o+=texelFetch(w,ivec2(x,g),0)*v.x+texelFetch(w,ivec2(x+1,g),0)*v.y+texelFetch(w,ivec2(x+2,g),0)*v.z+texelFetch(w,ivec2(x+3,g),0)*v.w; } }
  if(relu==1){ vec2 u=(vec2(q)+.5)/vec2(lim)*2.-1.; o=max(o+texelFetch(t,ivec2(g,0),0)+texelFetch(t,ivec2(g,1),0)*u.x+texelFetch(t,ivec2(g,2),0)*u.y,vec4(0)); } }`;      // the memory lays a slanted plane under every channel: that is where straight edges come from
const hex = s => 'vec3(' + [0, 2, 4].map(i => (parseInt(s.slice(i, i + 2), 16) / 255).toFixed(3)).join() + ')', list = (n, a) => `const vec3 ${n}[${a.length}]=vec3[${a.length}](${a.map(hex).join()});`;
const PAINT = `#version 300 es
precision highp float; precision highp int; uniform highp sampler2D s; uniform vec2 org; uniform float scale,high,wipe; uniform int now,was; out vec4 o;
${list('HEAT', ['051027', '2a1f2c', '6f2523', '932e16', 'a74317', 'c76d20', 'ddab46', 'e5d8b2'])}
${list('KIND', ['172e4a', '28415b', '44553f', '476a8c', '887f58', '9e8a62', '545d2a', 'e6e0d6', 'ab6a30', '912b25', 'ab451c', 'd0bf98', 'a2b2b8', '8c926e', 'dea32b', 'cc9b8e', '8c8577', 'b05616', 'e5d9b8', '010104'])}
vec3 dye(vec3 d){ return pow(vec3(0.7913,0.7454,0.6724)*pow(vec3(0.4084,0.0311,0.0238),vec3(d.x))*pow(vec3(0.9325,0.5116,0.0330),vec3(d.y))*pow(vec3(0.0293,0.1049,0.2997),vec3(d.z)),vec3(1./2.2)); }
vec3 heat(float v){ v=clamp(v,0.,1.)*7.; int i=min(int(v),6); return mix(HEAT[i],HEAT[i+1],v-float(i)); }
vec3 colour(int k,vec4 a,vec4 e,int mode){ vec3 n=normalize(a.xyz+1e-5); float near=clamp(a.w,0.,1.),shade=clamp(e.x,0.,1.),dark=smoothstep(.3,.7,e.y),lit=max(0.,dot(n,normalize(vec3(.35,.62,.7)))); bool thing=k>=6; vec3 c;
  if(mode==0){ vec3 sky=${hex('d8d6cb')}; if(k==0) return sky; if(k==1) return ${hex('a6aeaa')}; // three dyes on one wool: what faces you takes madder, what faces up takes weld, what faces aside takes indigo
    vec3 d=vec3(.16+.62*max(n.z,0.),.12+.95*max(n.y,0.),.04+.62*max(n.x,0.)+.20*max(-n.x,0.)); if(k==2) d=vec3(.03,.34,.3); if(k==3) d=vec3(0.,.04,.36); if(k==4) d=vec3(.04,.26,.03); if(k==5) d=vec3(.08,.2,.08);
    d+=vec3(.55,.5,.85)*dark; d*=1.18-.18*shade; c=dye(d); return mix(sky,c,clamp(near*5.,0.,1.)); }
  if(mode==1){ if(k==0) return heat(.0); if(k==1) return ${hex('11182b')}; c=heat(near*.94+.02+(k==5?.05:0.)-.07*dark); if(thing) return c*(.80+.26*lit); float x=near*22.,g=fwidth(x),l=abs(x-floor(x+.5)); if(g<.6) c*=1.-.3*(1.-smoothstep(.0,1.,(l-.03)/max(g,1e-3)))*(1.-smoothstep(.3,.6,g)); return c; }
  c=KIND[k]; if(k==19) return mix(${hex('dea32b')},${hex('010104')},dark); return thing?c*(1.-.6*dark)*(.86+.14*lit):c*(.84+.16*shade); }
void main(){ vec2 px=vec2(gl_FragCoord.x,high-gl_FragCoord.y),uv=(px-org)/scale; float above=clamp(1.-uv.y/14.,0.,1.); if(org.y<1.) above=0.; uv=clamp(uv,vec2(.5),vec2(${GW - .5},${GH - .5}));
  vec2 q=uv-.5,f=fract(q); ivec2 b=ivec2(q); vec4 S[5]=vec4[5](vec4(0),vec4(0),vec4(0),vec4(0),vec4(0)),L[20],A[4],E[4]; float W[4],M[4];
  for(int i=0;i<4;i++){ ivec2 c=min(b+ivec2(i&1,i>>1),ivec2(${GW - 1},${GH - 1})); W[i]=((i&1)==1?f.x:1.-f.x)*((i>>1)==1?f.y:1.-f.y); M[i]=-1e9; for(int t=0;t<5;t++){ vec4 l=texelFetch(s,ivec2(c.x,c.y+t*${GH}),0); L[i*5+t]=l; S[t]+=l*W[i]; M[i]=max(M[i],max(max(l.x,l.y),max(l.z,l.w))); } A[i]=texelFetch(s,ivec2(c.x,c.y+5*${GH}),0); E[i]=texelFetch(s,ivec2(c.x,c.y+6*${GH}),0); }
  int k1=0,k2=0; float v1=-1e9,v2=-1e9; for(int k=0;k<20;k++){ float v=S[k>>2][k&3]; if(v>v1){ v2=v1; k2=k1; v1=v; k1=k; } else if(v>v2){ v2=v; k2=k; } }
  float d=v1-v2,m=.5*clamp(1.-d/max(fwidth(d)*.8,1e-4),0.,1.); int mode=px.x<wipe?now:was; vec3 r[2];
  for(int j=0;j<2;j++){ int k=j==0?k1:k2; vec4 a=vec4(0),e=vec4(0); float t=0.; for(int i=0;i<4;i++){ float g=W[i]*(exp(clamp(L[i*5+(k>>2)][k&3]-M[i],-12.,0.))+1e-4)+1e-7; a+=A[i]*g; e+=E[i]*g; t+=g; } r[j]=colour(k,a/t,e/t,mode); }   // each kind of thing only borrows from its own pixels, which keeps edges crisp
  vec3 c=mix(r[0],r[1],m); o=vec4(mix(c,colour(0,vec4(0,0,1,0),vec4(1,0,0,0),mode),above),1); }`;
function prog(a, b) { const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, a], [gl.FRAGMENT_SHADER, b]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h)); gl.attachShader(p, h); } gl.linkProgram(p); const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); } gl.useProgram(p); u.s && gl.uniform1i(u.s, 0); u.w && gl.uniform1i(u.w, 1); u.t && gl.uniform1i(u.t, 2); return { p, u }; }
function tex(w, h, d = null) { const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.FLOAT, d); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST); for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE); return x; }
const conv = prog(QUAD, CONV), show = prog(QUAD, PAINT), B4 = D.BASE / 4; gl.bindVertexArray(gl.createVertexArray()); gl.activeTexture(gl.TEXTURE0);
const seed = tex(5, 3 * B4); let sw = 5, sh = 3, last = seed;
const layers = D.conv.map((c, n) => { const go = c.o / 4, gi = c.i / 4, wide = gi * 36 + 1, d = new Float32Array(wide * go * 4), exact = c.f !== undefined, q = exact ? floats(c.f, c.o * c.i * 9) : new Int8Array(bin, c.q, c.o * c.i * 9), s = exact ? null : floats(c.s, c.o), b = floats(c.b, c.o);
  for (let y = 0; y < c.o; y++) { const row = (y >> 2) * wide * 4 + (y & 3); for (let x = 0; x < c.i; x++) for (let k = 0; k < 9; k++) d[row + (((x >> 2) * 9 + k) * 4 + (x & 3)) * 4] = q[(y * c.i + x) * 9 + k] * (exact ? 1 : s[y]); d[row + gi * 36 * 4] = b[y]; }
  const up = c.up, w = tex(wide, go, d), t = tex(sw * up, sh * up * go), tilt = TILT[n] && tex(go, 3), f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); const l = { up, w, t, tilt, plane: new Float32Array(go * 12), f, gi, go, from: last, sw, sh, relu: n < D.conv.length - 1 ? 1 : 0 }; sw *= up; sh *= up; last = t; return l; }), end = layers.at(-1);
const pack = new Float32Array(15 * D.BASE);
function imagine(z) {
  const f0 = mul(F0, z, true), f1 = mul(M2, mul(M1, f0, true), true), f = new Float32Array(f0.length + f1.length); f.set(f0); f.set(f1, f0.length); const x = mul(FC, f, true); for (let c = 0; c < D.BASE; c++) for (let i = 0; i < 15; i++) pack[((c >> 2) * 15 + i) * 4 + (c & 3)] = x[c * 15 + i];
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, seed); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 5, 3 * B4, gl.RGBA, gl.FLOAT, pack); gl.useProgram(conv.p);
  for (const [n, l] of layers.entries()) { gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, l.tilt || layers[0].tilt); if (l.tilt) { l.plane.set(mul(TILT[n], f)); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, l.go, 3, gl.RGBA, gl.FLOAT, l.plane); } gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, l.w); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, l.from); gl.uniform2i(conv.u.src, l.sw, l.sh); gl.uniform1i(conv.u.gi, l.gi); gl.uniform1i(conv.u.up, l.up); gl.uniform1i(conv.u.relu, l.relu); gl.bindFramebuffer(gl.FRAMEBUFFER, l.f); gl.viewport(0, 0, l.sw * l.up, l.sh * l.up * l.go); gl.drawArrays(gl.TRIANGLES, 0, 3); }
}
function read() { const d = new Float32Array(GW * GH * 7 * 4), o = new Float32Array(GW * GH * 28); gl.bindFramebuffer(gl.FRAMEBUFFER, end.f); gl.readPixels(0, 0, GW, GH * 7, gl.RGBA, gl.FLOAT, d); for (let c = 0; c < 28; c++) for (let i = 0; i < GW * GH; i++) o[c * GW * GH + i] = d[((c >> 2) * GW * GH + i) * 4 + (c & 3)]; return o; }
const spot = new Float32Array(4);
function guess(x, y) {                          // what does the network think is at this pixel, and how sure is it?
  if (x < 0 || y < 0 || x >= GW || y >= GH) return null; gl.bindFramebuffer(gl.FRAMEBUFFER, end.f); const l = []; for (let t = 0; t < 5; t++) { gl.readPixels(x | 0, (y | 0) + t * GH, 1, 1, gl.RGBA, gl.FLOAT, spot); l.push(...spot); }
  const v = l.slice(0, D.kinds.length), m = Math.max(...v); return { kind: D.kinds[v.indexOf(m)], sure: 1 / v.reduce((s, q) => s + Math.exp(q - m), 0) };
}
return window.dream = { units: z => mul(F0, z, true), step, where, imagine, read, norm, guess, GW, GH, mem: Object.fromEntries(Object.entries(D.mem).map(([k, v]) => [k, floats(v, Z)])),
  paint(o) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, cv.width, cv.height); gl.useProgram(show.p); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, last); gl.uniform2f(show.u.org, o.x, o.y); gl.uniform1f(show.u.scale, o.scale); gl.uniform1f(show.u.high, cv.height); gl.uniform1f(show.u.wipe, o.wipe); gl.uniform1i(show.u.now, o.now); gl.uniform1i(show.u.was, o.was); gl.drawArrays(gl.TRIANGLES, 0, 3); },
  proof() { const r = {}; for (const [k, want] of Object.entries(D.probe)) { let z = window.dream.mem[k] || window.dream.mem.start; if (k === 'walk') for (let i = 0; i < 60; i++) z = step(z, [1, i < 30 ? .5 : -.5]); imagine(z); const g = read(); r[k] = Math.max(...want.map((v, i) => Math.abs(v - g[i * 9973]))).toFixed(3); } return r; }, gl, calm };
})();