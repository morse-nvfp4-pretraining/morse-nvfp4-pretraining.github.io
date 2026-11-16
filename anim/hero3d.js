/* Morse blog, hero: one block of an actual gradient through the Morse-4d backward encoder, in 3D (three.js r128).
   Mount: MorseViz.hero3d(el[, { time, autoplay }]). Values come from MORSE_DATA.actualGroup.block64 (64 BF16 values,
   4 groups of 16) and are shown divided by the block RMS. The encoder below mirrors nvfp4_benchmark/morse.py
   (quantize, _steps, _round_m3): Haar(64) rotation, scale dither 2^-u, best of four E4M3 microscales per group,
   E2M1 round-to-nearest (ties to the even code, saturating at 6), decode 2^u / c and the inverse rotation. */
(function () {
  'use strict';
  const MV = (window.MorseViz = window.MorseViz || {});
  const P = 'mv-hero3d-';
  const MINUS = '−';

  // ================================================================ encoder math (pure; mirrors morse.py)
  const FP4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5];
  const OFFSETS_4D = [-1, 0, 4, 5];
  const CONSTANTS = { '2d': 0.9966345677880483, '4d': 0.991114841504787 };
  const SIXTH = Math.fround(1 / 6);
  const F32 = new Float32Array(1), I32 = new Int32Array(F32.buffer);

  // non-negative FP32 to 3 mantissa bits, nearest-even, FP32 exponent range (morse._round_m3)
  function roundM3(v) {
    F32[0] = v;
    const b = I32[0];
    I32[0] = (b + (0x7ffff + ((b >> 20) & 1))) & -(1 << 20);
    return F32[0];
  }
  // k consecutive E4M3-grid values (3-mantissa-bit patterns) from s; zero stays zero (morse._steps)
  function gridStep(s, k) {
    F32[0] = s;
    const i = I32[0] >> 20;
    if (i <= 0) return 0;
    I32[0] = Math.max(i + k, 0) << 20;
    return F32[0];
  }
  // E2M1 magnitude code, round to nearest with ties to the even code, saturating (quartet2_backward._codes_rne)
  function fp4Code(m) {
    let c = 0;
    while (c < 7 && m > BOUNDS[c]) c++;
    if ((c & 1) && m === BOUNDS[Math.min(c, 6)]) c++;
    return c;
  }
  const fp4 = (x) => (x < 0 ? -FP4[fp4Code(-x)] : FP4[fp4Code(x)]);

  // one 16-group g (rotated FP32 values) with dither base = 2^u: every candidate's scale, codes, squared error
  function encodeGroup(g, base, invBase, rule) {
    let amax = 0;
    for (let i = 0; i < g.length; i++) amax = Math.max(amax, Math.abs(g[i]));
    const unit = Math.fround(amax * invBase);
    let scales;
    if (rule === '4d') {
      const nearest = roundM3(Math.fround(unit * SIXTH));
      scales = OFFSETS_4D.map((k) => gridStep(nearest, k));
    } else if (rule === '2d') scales = [roundM3(Math.fround(unit * SIXTH)), roundM3(Math.fround(unit * 0.25))];
    else scales = [roundM3(Math.fround(unit * SIXTH))];
    const cands = scales.map((s) => {
      const step = Math.fround(s * base), inv = step > 0 ? Math.fround(1 / step) : 0;
      const q = new Float64Array(g.length);
      let err = 0;
      for (let i = 0; i < g.length; i++) {
        q[i] = fp4(Math.fround(g[i] * inv));
        const d = Math.fround(g[i] - Math.fround(q[i] * step)); // FP32 products as in the reference
        err += d * d;
      }
      return { s, step, q, err };
    });
    let best = 0;
    for (let k = 1; k < cands.length; k++) if (cands[k].err < cands[best].err) best = k;
    return { cands, best, amax };
  }

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng) {
    let spare = null;
    return function () {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let a = 0;
      while (a === 0) a = rng();
      const b = rng(), r = Math.sqrt(-2 * Math.log(a));
      spare = r * Math.sin(2 * Math.PI * b);
      return r * Math.cos(2 * Math.PI * b);
    };
  }
  // Haar-random n x n orthogonal matrix: Gram-Schmidt (twice) on the columns of a Gaussian matrix, which is the QR
  // factor with positive diag(R). Column j is stored at Q[j*n .. j*n+n): entry R_ij = Q[j*n + i].
  function haar(n, gauss) {
    const Q = new Float64Array(n * n);
    for (let k = 0; k < n * n; k++) Q[k] = gauss();
    for (let j = 0; j < n; j++) {
      const cj = j * n;
      for (let pass = 0; pass < 2; pass++) {
        for (let k = 0; k < j; k++) {
          const ck = k * n;
          let d = 0;
          for (let i = 0; i < n; i++) d += Q[ck + i] * Q[cj + i];
          for (let i = 0; i < n; i++) Q[cj + i] -= d * Q[ck + i];
        }
      }
      let s = 0;
      for (let i = 0; i < n; i++) s += Q[cj + i] * Q[cj + i];
      s = 1 / Math.sqrt(s);
      for (let i = 0; i < n; i++) Q[cj + i] *= s;
    }
    return Q;
  }
  // Morse encode + decode of one 64-block z (row vector) for a given rotation R and dither u
  function encodeBlock(z, R, u, rule) {
    const n = z.length, c = CONSTANTS[rule];
    const y = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      let s = 0;
      const o = j * n;
      for (let i = 0; i < n; i++) s += z[i] * R[o + i];
      y[j] = Math.fround(s);
    }
    const base = Math.fround(Math.pow(2, u)), invBase = Math.fround(Math.pow(2, -u));
    const groups = [], yhat = new Float64Array(n);
    for (let g = 0; g < n / 16; g++) {
      const enc = encodeGroup(y.subarray(16 * g, 16 * g + 16), base, invBase, rule);
      const b = enc.cands[enc.best];
      for (let i = 0; i < 16; i++) yhat[16 * g + i] = Math.fround(b.q[i] * b.step);
      groups.push(enc);
    }
    const zhat = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      const v = yhat[j] / c, o = j * n;
      if (v !== 0) for (let i = 0; i < n; i++) zhat[i] += v * R[o + i];
    }
    return { u, base, invBase, c, y, yhat, zhat, groups };
  }
  // Precomputed playback: draw 0 in full detail, then the running mean of 256 independent draws.
  const DRAWS = 256;
  const STATE = 39; // PRNG state of the illustrated draw; the averaging continues the same stream
  function prepare(raw) {
    const n = 64;
    const zr = Float64Array.from(raw.slice(0, n), (v) => Math.fround(v));
    let ss = 0;
    for (const v of zr) ss += v * v;
    const rms = Math.sqrt(ss / n), norm = Math.sqrt(ss);
    const gauss = gaussian(mulberry32(STATE));
    const dither = mulberry32(STATE ^ 0x5bd1e995);
    const R0 = haar(n, gauss), u0 = dither();
    const d0 = encodeBlock(zr, R0, u0, '4d');
    const sc = (a) => Float64Array.from(a, (v) => v / rms);
    const S = {
      rms, n, z: sc(zr), y: sc(d0.y), u: u0, base: d0.base, invBase: d0.invBase, c: d0.c,
      yS: Float64Array.from(d0.y, (v) => (v * d0.invBase) / rms),
      yhatS: Float64Array.from(d0.yhat, (v) => (v * d0.invBase) / rms),
      v: Float64Array.from(d0.yhat, (v) => v / d0.c / rms),
      zhat: sc(d0.zhat),
      // per group: the four candidate microscales in displayed (stretched) units, their codes and squared errors
      groups: d0.groups.map((G) => ({ best: G.best, s: G.cands.map((C) => C.s / rms), q: G.cands.map((C) => C.q),
        err: G.cands.map((C) => C.err) })),
      means: new Float32Array(DRAWS * n), relErr: new Float64Array(DRAWS), drawErr2: new Float64Array(DRAWS), ready: 0,
    };
    S.groups.forEach((G, g) => {
      let g2 = 0;
      for (let i = 0; i < 16; i++) g2 += d0.y[16 * g + i] * d0.y[16 * g + i];
      G.rel = G.err.map((e) => e / g2);
    });
    const sum = new Float64Array(n);
    const push = (zh) => {
      const k = S.ready;
      let e2 = 0, m2 = 0;
      for (let i = 0; i < n; i++) {
        sum[i] += zh[i];
        const m = sum[i] / (k + 1);
        S.means[k * n + i] = m / rms;
        e2 += (zh[i] - zr[i]) ** 2;
        m2 += (m - zr[i]) ** 2;
      }
      S.drawErr2[k] = e2 / ss;
      S.relErr[k] = Math.sqrt(m2) / norm;
      S.ready = k + 1;
    };
    push(d0.zhat);
    S.more = (count) => {
      for (let c = 0; c < count && S.ready < DRAWS; c++) push(encodeBlock(zr, haar(n, gauss), dither(), '4d').zhat);
      return S.ready >= DRAWS;
    };
    let mz = 0, my = 0;
    for (let i = 0; i < n; i++) { mz = Math.max(mz, Math.abs(S.z[i])); my = Math.max(my, Math.abs(S.y[i])); }
    S.maxZ = mz; S.maxY = my;
    S.drawRel = Math.sqrt(S.drawErr2[0]);
    return S;
  }

  // ================================================================ timeline (seconds)
  const LOOP = 18.2;
  const PH = [0, 3.0, 4.6, 9.8, 13.0, LOOP]; // phase starts
  const REP = [2.75, 4.45, 9.55, 12.75, 17.3]; // representative still frame of each step
  const CAND_AT = [4.9, 5.7, 6.5, 7.3], MOVE = 0.32, BEST_AT = 8.5, SNAP0 = 8.6, SNAP1 = 9.25;
  const STEPS = [
    { short: 'Rotate', label: 'Rotate' },
    { short: 'Stretch', label: 'Stretch' },
    { short: 'Round', label: 'Round: best of 4 microscales' },
    { short: 'Rotate back', label: 'Rotate back' },
    { short: 'Average', label: 'Average draws' },
  ];
  const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
  const ease = (v) => { v = clamp01(v); return v < 0.5 ? 4 * v * v * v : 1 - Math.pow(-2 * v + 2, 3) / 2; };
  const seg = (t, a, b) => ease((t - a) / (b - a));
  const phaseOf = (t) => { for (let p = 4; p >= 0; p--) if (t >= PH[p]) return p; return 0; };

  function slerp(a, b, t, out) {
    let ab = 0, aa = 0, bb = 0;
    for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
    const cos = Math.max(-1, Math.min(1, ab / Math.sqrt(aa * bb))), th = Math.acos(cos);
    if (th < 1e-4) { for (let i = 0; i < a.length; i++) out[i] = a[i] + (b[i] - a[i]) * t; return out; }
    const s = Math.sin(th), wa = Math.sin((1 - t) * th) / s, wb = Math.sin(t * th) / s;
    for (let i = 0; i < a.length; i++) out[i] = wa * a[i] + wb * b[i];
    return out;
  }

  // ================================================================ styles
  function injectStyle() {
    if (document.getElementById('mv-style-hero3d')) return;
    const st = document.createElement('style');
    st.id = 'mv-style-hero3d';
    st.textContent = `
.${P}root { font-family: var(--font-ui); color: var(--ink); width: 100%; min-width: 0; }
.${P}bar { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; justify-content: space-between; margin: 0 0 10px; }
.${P}seg { display: inline-flex; border: 1px solid var(--rule-strong); border-radius: 7px; overflow: hidden; background: var(--bg); max-width: 100%; }
.${P}seg button { appearance: none; border: 0; background: transparent; color: var(--muted); font-family: var(--font-ui);
  font-size: 12.5px; padding: 6px 12px; cursor: pointer; line-height: 1.2; min-height: 32px; display: inline-flex;
  align-items: center; gap: 6px; white-space: nowrap; }
.${P}seg button + button { border-left: 1px solid var(--rule-strong); }
.${P}seg button[aria-pressed="true"] { background: var(--ink); color: var(--bg); }
.${P}seg button:hover:not([aria-pressed="true"]) { background: var(--surface); color: var(--ink); }
.${P}seg .${P}no { font-family: var(--font-mono); font-size: 11.5px; opacity: 0.72; }
.${P}play { padding: 6px 11px; }
.${P}play svg { width: 10px; height: 10px; display: block; fill: currentColor; }
.${P}body { display: grid; grid-template-columns: minmax(0, 1fr) 244px; gap: 0 22px; }
.${P}stage { position: relative; height: 360px; min-width: 0; touch-action: pan-y; cursor: grab; outline-offset: 2px; }
.${P}stage.${P}drag { cursor: grabbing; }
.${P}stage canvas { display: block; width: 100%; height: 100%; }
.${P}labels { position: absolute; inset: 0; pointer-events: none; overflow: hidden; }
.${P}lab { position: absolute; left: 0; top: 0; white-space: nowrap; font-family: var(--font-mono); font-size: 11px;
  line-height: 1; color: var(--faint); will-change: transform; }
.${P}lab.${P}ui { font-family: var(--font-ui); font-size: 11.5px; color: var(--muted); }
.${P}read { min-width: 0; border-left: 1px solid var(--rule); padding: 2px 0 0 20px; display: flex; flex-direction: column; }
.${P}h { font-size: 13px; font-weight: 600; color: var(--ink); margin: 0 0 10px; display: flex; gap: 8px; align-items: baseline; }
.${P}h span { font-family: var(--font-mono); font-size: 12px; font-weight: 500; color: var(--faint); }
.${P}f { font-family: var(--font-display); font-style: italic; font-size: 14px; color: var(--ink); margin: 0 0 4px; line-height: 1.35; }
.${P}f sup { font-size: 0.72em; }
.${P}f sub { font-size: 0.66em; font-style: normal; font-family: var(--font-ui); }
.${P}f .${P}up { font-style: normal; }
.${P}sub { font-size: 12px; color: var(--muted); margin: 0 0 12px; line-height: 1.4; }
.${P}kv { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 5px 12px; margin: 0 0 12px; align-items: baseline; }
.${P}kv dt { font-size: 12px; color: var(--muted); line-height: 1.35; }
.${P}kv dd { margin: 0; font-family: var(--font-mono); font-size: 13px; color: var(--ink); text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.${P}kv dd i { font-style: normal; color: var(--faint); }
.${P}t { border-collapse: collapse; width: 100%; table-layout: fixed; font-variant-numeric: tabular-nums; margin: 0 0 6px; }
.${P}t col.${P}c0 { width: 54px; }
.${P}t th, .${P}t td { padding: 3px 0 3px 4px; border-bottom: 1px solid var(--rule); text-align: right; font-weight: 400; }
.${P}t thead th { font-family: var(--font-mono); font-size: 11px; color: var(--faint); border-bottom-color: var(--rule-strong); }
.${P}t thead th:first-child { text-align: left; font-family: var(--font-ui); padding-left: 0; }
.${P}t tbody th { text-align: left; font-size: 12px; color: var(--muted); padding-left: 0; white-space: nowrap; }
.${P}t td { font-family: var(--font-mono); font-size: 12px; color: var(--muted); white-space: nowrap; }
.${P}t td.${P}cur, .${P}t th.${P}cur { background: var(--surface); }
.${P}t td, .${P}t thead th { padding-right: 2px; }
.${P}t td.${P}best { color: var(--ink); font-weight: 500; }
.${P}t td.${P}best::before { content: ""; display: inline-block; width: 5px; height: 5px; border-radius: 1px;
  background: var(--morse4); margin-right: 4px; vertical-align: 1px; }
.${P}note { font-size: 11px; color: var(--faint); line-height: 1.4; margin: 0; }
.${P}spark { display: block; width: 100%; overflow: visible; margin-top: 2px; }
.${P}spark text { font-family: var(--font-mono); font-size: 11px; fill: var(--faint); }
.${P}spark .${P}sl { fill: var(--muted); font-family: var(--font-ui); font-size: 11px; }
.${P}spark .${P}slm { fill: var(--muted); font-family: var(--font-mono); font-size: 11px; }
.${P}legend .${P}src { margin-left: auto; font-size: 11px; color: var(--faint); white-space: normal; min-width: 0; }
.${P}fallback .${P}legend .${P}src { margin-left: 0; }
.${P}legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12px; color: var(--muted); margin-top: 10px; align-items: center; }
.${P}legend span { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.${P}legend i { display: inline-block; width: 10px; height: 10px; border-radius: 1px; background: var(--c); }
.${P}legend i.${P}o { background: transparent; box-shadow: inset 0 0 0 1.5px var(--c); }
.${P}legend i.${P}ln { height: 0; width: 16px; border-top: 1.5px solid var(--c); border-radius: 0; background: none; }
.${P}narrow .${P}body { grid-template-columns: minmax(0, 1fr); }
.${P}narrow .${P}stage { margin-bottom: 6px; }
.${P}narrow .${P}read { border-left: 0; border-top: 1px solid var(--rule); padding: 12px 0 0; }
.${P}narrow .${P}read > * { max-width: 520px; }
.${P}narrow .${P}legend .${P}src { margin-left: 0; }
.${P}compact .${P}sub { display: none; }
.${P}compact .${P}seg button { padding: 6px 11px; }
.${P}compact .${P}seg .${P}lbl { display: none; }
.${P}compact .${P}seg .${P}no { opacity: 1; }
.${P}fallback svg { display: block; width: 100%; height: auto; overflow: visible; }
.${P}fallback text { font-family: var(--font-ui); font-size: 11.5px; fill: var(--muted); }
.${P}fallback .${P}num { font-family: var(--font-mono); font-size: 11px; fill: var(--faint); }
`;
    document.head.appendChild(st);
  }

  // ================================================================ helpers
  const fmt = (v, d) => (v < 0 ? MINUS : '') + Math.abs(v).toFixed(d);
  const pct = (v, d) => (100 * v).toFixed(d) + '%';
  function h(tag, cls, html) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html != null) e.innerHTML = html;
    return e;
  }
  function cssVars() {
    const cs = getComputedStyle(document.documentElement);
    const get = (n, f) => (cs.getPropertyValue(n) || '').trim() || f;
    return {
      bg: get('--bg', '#fdfdfc'), surface: get('--surface', '#f4f3f0'), surface2: get('--surface-2', '#eceae5'),
      ink: get('--ink', '#111214'), muted: get('--muted', '#52514e'), faint: get('--faint', '#8a8984'),
      rule: get('--rule', '#e4e3df'), ruleStrong: get('--rule-strong', '#c9c7c1'), morse4: get('--morse4', '#23408e'),
      bf16: get('--bf16', '#0b0b0b'),
    };
  }
  function sourceText(AG) {
    const m = /layers\.(\d+)\.self_attention\.linear_proj/.exec(AG.module || '');
    const where = m ? `layer ${m[1]} attention output projection` : AG.module || '';
    return `Actual output gradient, Qwen3.5-0.8B, ${where}${AG.update != null ? `, update ${AG.update}` : ''}`;
  }

  // ================================================================ mount
  MV.hero3d = function (el, opts) {
    opts = opts || {};
    injectStyle();
    const D = window.MORSE_DATA || {};
    const AG = D.actualGroup;
    if (!AG || !AG.block64 || AG.block64.length < 64) {
      el.textContent = '';
      return { destroy() {} };
    }
    const S = prepare(AG.block64);
    const reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    const root = h('div', P + 'root');
    root.setAttribute('role', 'region');
    root.setAttribute('aria-label', 'Morse-4d on one block of an actual gradient: rotate, stretch, round with the best of four microscales, rotate back, and average independent draws');
    el.appendChild(root);

    let webgl = false;
    if (window.THREE) {
      try {
        const c = document.createElement('canvas');
        webgl = !!(c.getContext('webgl') || c.getContext('experimental-webgl'));
      } catch (e) { webgl = false; }
    }
    if (!webgl) return fallback(root, S, AG);
    try {
      return scene3d(root, S, AG, opts, reduced);
    } catch (e) {
      // a context that cannot be created after all (blocked GPU, context limit): the static frame instead
      root.textContent = '';
      return fallback(root, S, AG);
    }
  };

  // ================================================================ static fallback: the step-4 comparison frame
  function fallback(root, S, AG) {
    root.classList.add(P + 'fallback');
    const NS = 'http://www.w3.org/2000/svg';
    const wrap = h('div');
    wrap.setAttribute('role', 'img');
    wrap.setAttribute('aria-label', 'One Morse-4d draw of an actual gradient block, decoded, against the input values, value / RMS');
    root.appendChild(wrap);
    const legend = h('div', P + 'legend', `<span><i style="--c:var(--morse4)"></i>Morse-4d, one draw</span><span><i class="${P}o" style="--c:var(--bf16)"></i>input</span><span class="${P}src">${sourceText(AG)}</span>`);
    root.appendChild(legend);
    const draw = () => {
      const w = Math.max(300, Math.floor(root.getBoundingClientRect().width));
      const lim = Math.max(3.3, S.maxZ * 1.06), rowH = w < 560 ? 64 : 84, gap = 22, top = 24, left = 30, iw = w - left - 4;
      const H = top + 4 * rowH + 3 * gap + 4;
      const svg = document.createElementNS(NS, 'svg');
      svg.setAttribute('viewBox', `0 0 ${w} ${H}`);
      const add = (tag, at, text) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); if (text != null) e.textContent = text; svg.appendChild(e); return e; };
      add('text', { x: 0, y: 11 }, 'value / RMS');
      const pitch = iw / 16, bw = Math.max(3, Math.min(22, pitch * 0.42));
      for (let r = 0; r < 4; r++) {
        const y0 = top + r * (rowH + gap), yz = y0 + rowH / 2, k = rowH / 2 / lim;
        add('text', { x: left + iw, y: y0 - 6, 'text-anchor': 'end' }, `group ${r + 1}`);
        [-2, 2].forEach((v) => {
          add('line', { x1: left, x2: left + iw, y1: yz - v * k, y2: yz - v * k, style: 'stroke:var(--rule)' });
          add('text', { x: left - 6, y: yz - v * k + 3.5, 'text-anchor': 'end', class: P + 'num' }, fmt(v, 0));
        });
        add('text', { x: left - 6, y: yz + 3.5, 'text-anchor': 'end', class: P + 'num' }, '0');
        add('line', { x1: left, x2: left + iw, y1: yz, y2: yz, style: 'stroke:var(--rule-strong)' });
        for (let c = 0; c < 16; c++) {
          const i = 16 * r + c, cx = left + pitch * (c + 0.5), a = S.zhat[i], b = S.z[i];
          add('rect', { x: cx - bw / 2, width: bw, y: a > 0 ? yz - a * k : yz, height: Math.max(0.8, Math.abs(a) * k), style: 'fill:var(--morse4)' });
          add('rect', { x: cx - bw / 2 - 2, width: bw + 4, y: b > 0 ? yz - b * k : yz, height: Math.max(0.8, Math.abs(b) * k), style: 'fill:none;stroke:var(--bf16);stroke-width:1.1' });
        }
      }
      wrap.replaceChildren(svg);
    };
    const ro = new ResizeObserver(draw);
    ro.observe(root);
    draw();
    return { destroy() { ro.disconnect(); root.remove(); } };
  }

  // ================================================================ the 3D scene
  function scene3d(root, S, AG, opts, reduced) {
    const T3 = window.THREE;
    const N = 64, PITCH = 1, ROW = 1.45, BAR = 0.44;
    let HS = 1; // world height per unit of value / RMS (taller on phones, where the field is narrow)
    const colX = (c) => (c - 7.5) * PITCH, rowZ = (r) => (r - 1.5) * ROW;
    const LEVELS = [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6];

    // ---------------------------------------------------------------- DOM
    const bar = h('div', P + 'bar');
    const steps = h('div', P + 'seg');
    steps.setAttribute('role', 'group');
    steps.setAttribute('aria-label', 'Steps of the encoder');
    const stepBtns = STEPS.map((s, i) => {
      const b = h('button', null, `<span class="${P}no">${i + 1}</span><span class="${P}lbl">${s.short}</span>`);
      b.type = 'button';
      b.setAttribute('aria-label', `Step ${i + 1}: ${s.label}`);
      b.setAttribute('aria-pressed', 'false');
      b.addEventListener('click', () => jump(i));
      steps.appendChild(b);
      return b;
    });
    const playSeg = h('div', P + 'seg');
    const playBtn = h('button', P + 'play');
    playBtn.type = 'button';
    playSeg.appendChild(playBtn);
    bar.append(steps, playSeg);

    const body = h('div', P + 'body');
    const stage = h('div', P + 'stage');
    stage.tabIndex = 0;
    stage.setAttribute('role', 'img');
    stage.setAttribute('aria-label', 'Bars of the 64 values, four rows of 16 that each share one microscale, height value / RMS; drag or use the arrow keys to turn the view');
    const labels = h('div', P + 'labels');
    labels.setAttribute('aria-hidden', 'true');
    const read = h('div', P + 'read');
    body.append(stage, read);
    const legend = h('div', P + 'legend',
      `<span><i style="--c:var(--bf16)"></i>input, BF16</span>` +
      `<span><i style="--c:var(--muted)"></i>rotated</span>` +
      `<span><i style="--c:var(--morse4)"></i>Morse-4d</span>` +
      `<span><i class="${P}ln" style="--c:var(--muted)"></i>FP4 levels × s</span>` +
      `<span><i class="${P}o" style="--c:var(--morse4)"></i>rounds to</span>` +
      `<span><i class="${P}o" style="--c:var(--bf16)"></i>input outline</span>` +
      `<span class="${P}src">${sourceText(AG)}</span>`);
    root.append(bar, body, legend);

    // ---------------------------------------------------------------- renderer, camera
    const renderer = new T3.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
    renderer.setClearColor(0x000000, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    stage.append(renderer.domElement, labels);
    const scene = new T3.Scene();
    const camera = new T3.OrthographicCamera(-10, 10, 5, -5, 0.1, 400);

    const VS_BAR = `
attribute float shade; attribute vec3 aColor; varying vec3 vColor; varying float vShade;
void main() { vColor = aColor; vShade = shade; gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0); }`;
    const FS_BAR = `
uniform vec3 uBg; uniform vec3 uInk; uniform float uOpacity; uniform float uDark; varying vec3 vColor; varying float vShade;
void main() {
  // vShade is the face's light: top 1, front 0.5 (the identity color), sides 0.2. Light theme: the top lifts toward
  // the page ground and the sides deepen toward the ink; dark theme: the top keeps the color, other faces sink to the ground.
  vec3 c = vColor;
  if (uDark > 0.5) c = mix(c, uBg, 0.42 * (1.0 - vShade));
  else if (vShade > 0.5) c = mix(c, uBg, 0.64 * (vShade - 0.5));
  else c = mix(c, uInk, 0.36 * (0.5 - vShade));
  gl_FragColor = vec4(c, uOpacity);
}`;
    const VS_FLAT = `void main() { gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0); }`;
    const FS_FLAT = `uniform vec3 uColor; uniform float uOpacity; void main() { gl_FragColor = vec4(uColor, uOpacity); }`;

    const disposables = [];
    function boxGeom(withShade, count) {
      const g = new T3.BoxGeometry(1, 1, 1);
      if (withShade) {
        // light per face: +x, -x, +y, -y, +z, -z (4 vertices each); a fixed light from the top front
        const f = [0.2, 0.2, 1, 0, 0.5, 0.5], a = new Float32Array(24);
        for (let k = 0; k < 24; k++) a[k] = f[Math.floor(k / 4)];
        g.setAttribute('shade', new T3.BufferAttribute(a, 1));
        g.setAttribute('aColor', new T3.InstancedBufferAttribute(new Float32Array(count * 3), 3));
      }
      disposables.push(g);
      return g;
    }
    function shaderMat(vs, fs, uniforms, transparent, under) {
      const m = new T3.ShaderMaterial({ uniforms, vertexShader: vs, fragmentShader: fs, transparent: !!transparent, depthWrite: !transparent && !under });
      disposables.push(m);
      return m;
    }
    function instanced(geom, mat, count, order) {
      const m = new T3.InstancedMesh(geom, mat, count);
      m.frustumCulled = false;
      m.instanceMatrix.setUsage(T3.DynamicDrawUsage);
      if (order != null) m.renderOrder = order;
      scene.add(m);
      return m;
    }
    function setBox(mesh, i, x, y, z, sx, sy, sz) {
      const e = mesh.instanceMatrix.array, o = 16 * i;
      e[o] = sx; e[o + 1] = 0; e[o + 2] = 0; e[o + 3] = 0;
      e[o + 4] = 0; e[o + 5] = sy; e[o + 6] = 0; e[o + 7] = 0;
      e[o + 8] = 0; e[o + 9] = 0; e[o + 10] = sz; e[o + 11] = 0;
      e[o + 12] = x; e[o + 13] = y; e[o + 14] = z; e[o + 15] = 1;
    }

    // bars and rounding caps
    const barMat = shaderMat(VS_BAR, FS_BAR, { uBg: { value: new T3.Color() }, uInk: { value: new T3.Color() }, uOpacity: { value: 1 }, uDark: { value: 0 } }, false);
    const bars = instanced(boxGeom(true, N), barMat, N);
    const barColors = bars.geometry.attributes.aColor;

    // edge layers: axis-aligned thin boxes whose thickness is a fixed number of screen pixels
    function edgeLayer(count, order, under) {
      // under: an opaque layer drawn before the bars without depth writes, so bars always cover it
      const mat = shaderMat(VS_FLAT, FS_FLAT, { uColor: { value: new T3.Color() }, uOpacity: { value: 1 } }, !under, under);
      const mesh = instanced(boxGeom(false), mat, count, order);
      const ends = new Float32Array(count * 6);
      let used = 0;
      return {
        mesh, mat,
        reset() { used = 0; },
        add(x0, y0, z0, x1, y1, z1) { ends.set([x0, y0, z0, x1, y1, z1], 6 * used); used++; },
        commit(th) {
          for (let i = 0; i < used; i++) {
            const o = 6 * i, x0 = ends[o], y0 = ends[o + 1], z0 = ends[o + 2], x1 = ends[o + 3], y1 = ends[o + 4], z1 = ends[o + 5];
            setBox(mesh, i, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, Math.abs(x1 - x0) + th, Math.abs(y1 - y0) + th, Math.abs(z1 - z0) + th);
          }
          mesh.count = used;
          mesh.instanceMatrix.needsUpdate = true;
        },
      };
    }
    const ghost = edgeLayer(N * 12, 4);
    const collars = edgeLayer(N * 4, 5); // where each value rounds to under the current microscale
    // the FP4 levels of each group run through the middle of its row, under the bars (they never stripe a bar)
    const levels = edgeLayer(4 * LEVELS.length, -1, true);
    const frame = edgeLayer(4 * 4 + 1 + 13, -1, true);

    // a floor strip per group, drawn under the bars (its color is pre-blended with the page ground), and the
    // translucent level planes
    const floorMat = new T3.MeshBasicMaterial({ depthWrite: false, side: T3.DoubleSide });
    disposables.push(floorMat);
    const floors = [];
    for (let r = 0; r < 4; r++) {
      const g = new T3.PlaneGeometry(16 * PITCH, 1);
      g.rotateX(-Math.PI / 2);
      disposables.push(g);
      const m = new T3.Mesh(g, floorMat);
      m.position.set(0, 0, rowZ(r));
      m.renderOrder = -2;
      scene.add(m);
      floors.push(m);
    }
    const planeMat = new T3.MeshBasicMaterial({ transparent: true, depthWrite: false, opacity: 0.05, side: T3.DoubleSide });
    disposables.push(planeMat);
    const planeGeom = new T3.BufferGeometry();
    const planePos = new Float32Array(4 * LEVELS.length * 4 * 3), planeIdx = [];
    for (let q = 0; q < 4 * LEVELS.length; q++) planeIdx.push(4 * q, 4 * q + 1, 4 * q + 2, 4 * q, 4 * q + 2, 4 * q + 3);
    planeGeom.setAttribute('position', new T3.BufferAttribute(planePos, 3).setUsage(T3.DynamicDrawUsage));
    planeGeom.setIndex(planeIdx);
    disposables.push(planeGeom);
    const planes = new T3.Mesh(planeGeom, planeMat);
    planes.frustumCulled = false;
    planes.renderOrder = 2;
    scene.add(planes);

    // static geometry: floor outlines, value axis, input ghost outlines
    // the value axis stands at the left corner of the field nearest the viewer's left: front-left, or back-left when
    // the view is turned far enough that the back rows reach further left (it never runs through the bars)
    const AX = colX(0) - 1.1, AZ_FRONT = rowZ(3) + 0.5, AZ_BACK = rowZ(0) - 0.5, TICKS = [-3, -2, -1, 0, 1, 2, 3];
    let AZ = AZ_FRONT;
    function buildFrame() {
      frame.reset();
      const x0 = colX(0) - 0.5, x1 = colX(15) + 0.5;
      for (let r = 0; r < 4; r++) {
        const z0 = rowZ(r) - 0.5, z1 = rowZ(r) + 0.5;
        frame.add(x0, 0, z0, x1, 0, z0); frame.add(x0, 0, z1, x1, 0, z1);
        frame.add(x0, 0, z0, x0, 0, z1); frame.add(x1, 0, z0, x1, 0, z1);
      }
      frame.add(AX, TICKS[0] * HS, AZ, AX, TICKS[TICKS.length - 1] * HS, AZ);
      TICKS.forEach((v) => frame.add(AX - 0.22, v * HS, AZ, AX, v * HS, AZ));
    }
    function buildGhost() {
      ghost.reset();
      const w = BAR / 2 + 0.05;
      for (let i = 0; i < N; i++) {
        const x = colX(i % 16), z = rowZ(Math.floor(i / 16)), y = S.z[i] * HS;
        const xa = x - w, xb = x + w, za = z - w, zb = z + w;
        [[xa, za], [xb, za], [xb, zb], [xa, zb]].forEach(([px, pz], k, A) => {
          const [qx, qz] = A[(k + 1) % 4];
          ghost.add(px, y, pz, qx, y, qz); // top (or bottom) rectangle at the input value
          ghost.add(px, 0, pz, qx, 0, qz);
          ghost.add(px, 0, pz, px, y, pz);
        });
      }
    }
    buildFrame();
    buildGhost();

    // HTML labels projected from 3D
    const tickLabs = TICKS.map((v) => { const s = h('span', P + 'lab'); s.textContent = fmt(v, 0); labels.appendChild(s); return s; });
    const axisTitle = h('span', P + 'lab ' + P + 'ui');
    axisTitle.textContent = 'value / RMS';
    labels.appendChild(axisTitle);
    const groupLabs = [0, 1, 2, 3].map((r) => { const s = h('span', P + 'lab ' + P + 'ui'); s.textContent = `group ${r + 1}`; labels.appendChild(s); return s; });

    // ---------------------------------------------------------------- colors
    let C = {};
    const col = (s) => new T3.Color().setStyle(s);
    function readColors() {
      const v = cssVars();
      C = { bg: col(v.bg), bf16: col(v.bf16), muted: col(v.muted), morse4: col(v.morse4), ruleStrong: col(v.ruleStrong),
        surface2: col(v.surface2), faint: col(v.faint), ink: col(v.ink) };
      barMat.uniforms.uBg.value.copy(C.bg);
      barMat.uniforms.uInk.value.copy(C.ink);
      collars.mat.uniforms.uColor.value.copy(C.morse4);
      ghost.mat.uniforms.uColor.value.copy(C.bf16);
      frame.mat.uniforms.uColor.value.copy(C.ruleStrong);
      floorMat.color.copy(C.surface2).lerp(C.bg, 0.5);
      planeMat.color.copy(C.muted);
      dark = (C.bg.r + C.bg.g + C.bg.b) / 3 < 0.5;
      barMat.uniforms.uDark.value = dark ? 1 : 0;
    }
    let dark = false;

    // ---------------------------------------------------------------- state at time t
    const H = new Float64Array(N), tmp = new Float64Array(N);
    const capY = new Float64Array(N), mix1 = new Float64Array(N), mix2 = new Float64Array(N);
    const rowScale = new Float64Array(4);
    const st = { phase: 0, cand: -1, revealed: 0, bestShown: false, capOp: 0, planeOp: 0, levelMix: 0, ghostOp: 0, Nf: 1 };

    function candAt(t) {
      // which candidate the planes show, as (from, to, e)
      if (t < CAND_AT[0]) return [0, 0, 0];
      for (let k = 1; k < 4; k++) if (t < CAND_AT[k]) return t < CAND_AT[k] - MOVE ? [k - 1, k - 1, 0] : [k - 1, k, seg(t, CAND_AT[k] - MOVE, CAND_AT[k])];
      if (t < BEST_AT - MOVE) return [3, 3, 0];
      return [3, 'best', seg(t, BEST_AT - MOVE, BEST_AT)];
    }

    function compute(t) {
      const p = phaseOf(t);
      st.phase = p;
      st.capOp = 0; st.planeOp = 0; st.ghostOp = 0; st.levelMix = 0; st.revealed = 0; st.cand = -1; st.bestShown = false;
      mix1.fill(0); mix2.fill(0);
      if (p === 0) {
        const e = seg(t, 0.9, 2.6);
        slerp(S.z, S.y, e, H);
        mix1.fill(e);
      } else if (p === 1) {
        const e = seg(t, 3.1, 4.1), k = 1 + (S.invBase - 1) * e;
        for (let i = 0; i < N; i++) H[i] = S.y[i] * k;
        mix1.fill(1);
      } else if (p === 2) {
        mix1.fill(1);
        const [a, b, e] = candAt(t);
        st.planeOp = seg(t, PH[2], PH[2] + 0.35);
        st.capOp = st.planeOp * (1 - seg(t, SNAP1 - 0.1, SNAP1 + 0.25));
        st.revealed = CAND_AT.filter((x) => t >= x).length;
        st.cand = b === 'best' ? -1 : (e > 0.5 ? b : a);
        st.bestShown = t >= BEST_AT;
        st.levelMix = b === 'best' ? e : 0;
        for (let r = 0; r < 4; r++) {
          const G = S.groups[r], bi = b === 'best' ? G.best : b;
          rowScale[r] = Math.exp(Math.log(Math.max(G.s[a], 1e-30)) * (1 - e) + Math.log(Math.max(G.s[bi], 1e-30)) * e);
          for (let c = 0; c < 16; c++) {
            const i = 16 * r + c;
            const qa = G.q[a][c], qb = G.q[bi][c];
            capY[i] = rowScale[r] * (qa + (qb - qa) * e);
            // snap: a left-to-right wave
            const es = seg(t, SNAP0 + c * 0.018, SNAP0 + c * 0.018 + 0.42);
            H[i] = S.yS[i] + (S.yhatS[i] - S.yS[i]) * es;
            mix2[i] = es;
          }
        }
      } else if (p === 3) {
        mix1.fill(1); mix2.fill(1);
        st.planeOp = 1 - seg(t, PH[3], PH[3] + 0.35);
        st.levelMix = 1;
        for (let r = 0; r < 4; r++) rowScale[r] = S.groups[r].s[S.groups[r].best];
        const e1 = seg(t, 9.9, 10.5);
        const k = 1 + (S.base / S.c - 1) * e1;
        for (let i = 0; i < N; i++) tmp[i] = S.yhatS[i] * k;
        const e2 = seg(t, 10.65, 12.3);
        if (e2 > 0) slerp(S.v, S.zhat, e2, H); else H.set(tmp);
        st.ghostOp = seg(t, 10.3, 10.85);
      } else {
        mix1.fill(1); mix2.fill(1);
        st.ghostOp = 1;
        const e = seg(t, 13.35, 16.9);
        let Nf = Math.pow(2, 8 * e);
        const have = S.ready;
        Nf = Math.min(Nf, have);
        st.Nf = Nf;
        const n0 = Math.max(1, Math.floor(Nf)), fr = Nf - n0, n1 = Math.min(n0 + 1, have);
        for (let i = 0; i < N; i++) {
          const a = S.means[(n0 - 1) * N + i], b = S.means[(n1 - 1) * N + i];
          H[i] = a + (b - a) * fr;
        }
        // back to the input to start the next loop
        const er = seg(t, 17.55, 18.15);
        if (er > 0) {
          for (let i = 0; i < N; i++) H[i] += (S.z[i] - H[i]) * er;
          mix1.fill(1 - er); mix2.fill(1 - er);
          st.ghostOp = 1 - er;
        }
      }
    }

    // ---------------------------------------------------------------- apply state to the scene
    const cTmp = new T3.Color();
    function apply() {
      const ca = barColors.array;
      for (let i = 0; i < N; i++) {
        const x = colX(i % 16), z = rowZ(Math.floor(i / 16)), v = H[i] * HS;
        const hh = Math.max(Math.abs(v), 0.02);
        setBox(bars, i, x, v >= 0 ? hh / 2 : -hh / 2, z, BAR, hh, BAR);
        cTmp.copy(C.bf16).lerp(C.muted, mix1[i]).lerp(C.morse4, mix2[i]);
        ca[3 * i] = cTmp.r; ca[3 * i + 1] = cTmp.g; ca[3 * i + 2] = cTmp.b;
      }
      bars.instanceMatrix.needsUpdate = true;
      barColors.needsUpdate = true;
      collars.mesh.visible = st.capOp > 0.001;
      if (collars.mesh.visible) {
        collars.reset();
        const w = BAR / 2 + 0.1;
        for (let i = 0; i < N; i++) {
          const x = colX(i % 16), z = rowZ(Math.floor(i / 16)), y = capY[i] * HS;
          collars.add(x - w, y, z - w, x + w, y, z - w); collars.add(x - w, y, z + w, x + w, y, z + w);
          collars.add(x - w, y, z - w, x - w, y, z + w); collars.add(x + w, y, z - w, x + w, y, z + w);
        }
        collars.commit(pxWorld * 1.7);
        collars.mat.uniforms.uOpacity.value = st.capOp;
      }
      ghost.mesh.visible = st.ghostOp > 0.001;
      ghost.mat.uniforms.uOpacity.value = (dark ? 0.7 : 0.62) * st.ghostOp;
      // level planes and their edges
      const showPlanes = st.planeOp > 0.001;
      planes.visible = showPlanes;
      levels.mesh.visible = showPlanes;
      if (showPlanes) {
        levels.reset();
        const x0 = colX(0) - 0.5, x1 = colX(15) + 0.5;
        let o = 0;
        for (let r = 0; r < 4; r++) {
          const z0 = rowZ(r) - 0.5, z1 = rowZ(r) + 0.5;
          for (const L of LEVELS) {
            const y = rowScale[r] * L * HS;
            planePos.set([x0, y, z0, x1, y, z0, x1, y, z1, x0, y, z1], o);
            o += 12;
            if (L !== 0) levels.add(x0, y, rowZ(r), x1, y, rowZ(r));
          }
        }
        planeGeom.attributes.position.needsUpdate = true;
        levels.commit(pxWorld * 1.0);
        planeMat.opacity = (dark ? 0.035 : 0.022) * st.planeOp;
        // an opaque layer under the bars: its fade is pre-blended with the page ground
        cTmp.copy(C.faint).lerp(C.morse4, st.levelMix);
        levels.mat.uniforms.uColor.value.copy(C.bg).lerp(cTmp, (dark ? 0.55 : 0.46) * st.planeOp);
      }
    }

    // ---------------------------------------------------------------- camera fit and labels
    const BASE_AZ = 0.40, BASE_EL = 0.46, SWAY = 0.08, AZ_RANGE = 0.7, EL_MIN = 0.2, EL_MAX = 0.95; // radians
    const baseEl = () => (narrow ? 0.5 : BASE_EL);
    let az = BASE_AZ, el = BASE_EL, userAz = 0, userEl = 0, swayT = 0;
    let W = 1, Hh = 1, pxWorld = 0.03, baseScale = 0, narrow = false, compact = false, extraR = 0;
    const center = new T3.Vector3(0, 0, 0);
    // the fit covers every place a bar, cap or level plane reaches during the loop, so the zoom never breathes
    const corners = [], barHi = new Float64Array(N), barLo = new Float64Array(N);
    function buildCorners() {
      corners.length = 0;
      const hi = barHi.fill(0), lo = barLo.fill(0);
      const take = (a) => { for (let i = 0; i < N; i++) { hi[i] = Math.max(hi[i], a[i]); lo[i] = Math.min(lo[i], a[i]); } };
      [S.z, S.y, S.yS, S.yhatS, S.v, S.zhat].forEach(take);
      const pts = [];
      for (let k = 0; k <= 32; k++) { const tt = PH[0] + (PH[1] - PH[0]) * k / 32; take(slerp(S.z, S.y, ease((tt - 0.9) / 1.7), new Float64Array(N))); }
      for (let k = 0; k <= 32; k++) take(slerp(S.v, S.zhat, k / 32, new Float64Array(N)));
      for (let r = 0; r < 4; r++) {
        const G = S.groups[r], top = 6 * Math.max(...G.s);
        for (let c = 0; c < 16; c++) for (let k = 0; k < 4; k++) { const v = G.s[k] * G.q[k][c]; hi[16 * r + c] = Math.max(hi[16 * r + c], v); lo[16 * r + c] = Math.min(lo[16 * r + c], v); }
        // the level planes reach 6 s of the largest candidate
        [colX(0) - 0.5, colX(15) + 0.5].forEach((x) => [-top, top].forEach((y) => [rowZ(r) - 0.5, rowZ(r) + 0.5].forEach((z) => pts.push([x, y, z]))));
      }
      for (let i = 0; i < N; i++) {
        const x = colX(i % 16), z = rowZ(Math.floor(i / 16));
        [x - 0.3, x + 0.3].forEach((xx) => [z - 0.3, z + 0.3].forEach((zz) => { pts.push([xx, hi[i] * 1.04 * HS, zz]); pts.push([xx, lo[i] * 1.04 * HS, zz]); }));
      }
      [colX(0) - 0.5, colX(15) + 0.5].forEach((x) => [rowZ(0) - 0.5, rowZ(3) + 0.5].forEach((z) => pts.push([x, 0, z])));
      pts.forEach((p) => corners.push(new T3.Vector3(p[0], p[1], p[2])));
    }
    buildCorners();
    const vTmp = new T3.Vector3();
    function margins() { return compact ? { l: 24, r: 18 + extraR, t: 22, b: 4 } : { l: 30, r: 60 + extraR, t: 26, b: 8 }; }
    function orient(a, e) {
      const d = 80;
      camera.position.set(center.x + d * Math.sin(a) * Math.cos(e), center.y + d * Math.sin(e), center.z + d * Math.cos(a) * Math.cos(e));
      camera.up.set(0, 1, 0);
      camera.lookAt(center);
      camera.updateMatrixWorld();
    }
    function axisZ() {
      const inv = camera.matrixWorldInverse;
      const xf = vTmp.set(AX, 0, AZ_FRONT).applyMatrix4(inv).x, xb = vTmp.set(AX, 0, AZ_BACK).applyMatrix4(inv).x;
      const keep = AZ === AZ_BACK ? xb : xf, other = AZ === AZ_BACK ? xf : xb;
      return other < keep - 0.3 ? (AZ === AZ_BACK ? AZ_FRONT : AZ_BACK) : AZ;
    }
    function extent(zAxis) {
      const inv = camera.matrixWorldInverse;
      let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
      const take = () => { x0 = Math.min(x0, vTmp.x); x1 = Math.max(x1, vTmp.x); y0 = Math.min(y0, vTmp.y); y1 = Math.max(y1, vTmp.y); };
      for (const c of corners) { vTmp.copy(c).applyMatrix4(inv); take(); }
      const za = zAxis == null ? axisZ() : zAxis;
      for (const y of [-3, 3]) { vTmp.set(AX - 0.3, y * HS, za).applyMatrix4(inv); take(); }
      return { x0, x1, y0, y1 };
    }
    function scaleFor(E) {
      const m = margins();
      return Math.max((E.x1 - E.x0) / Math.max(40, W - m.l - m.r), (E.y1 - E.y0) / Math.max(40, Hh - m.t - m.b));
    }
    function computeBaseScale() {
      let s = 0;
      for (let k = 0; k <= 8; k++) {
        orient(BASE_AZ + SWAY * (2 * k / 8 - 1), baseEl());
        s = Math.max(s, scaleFor(extent()));
      }
      baseScale = s;
    }
    function placeCamera() {
      orient(az, el);
      const za = axisZ();
      if (za !== AZ) { AZ = za; buildFrame(); lastPx = 0; }
      const E = extent(AZ), m = margins();
      const s = Math.max(baseScale, scaleFor(E));
      pxWorld = s;
      const cx = (E.x0 + E.x1) / 2 - ((m.l - m.r) / 2) * s, cy = (E.y0 + E.y1) / 2 + ((m.t - m.b) / 2) * s;
      camera.left = cx - (W * s) / 2; camera.right = cx + (W * s) / 2;
      camera.top = cy + (Hh * s) / 2; camera.bottom = cy - (Hh * s) / 2;
      camera.updateProjectionMatrix();
      // edge thickness is a fixed number of screen pixels
      if (Math.abs(pxWorld - lastPx) / pxWorld > 0.01) {
        lastPx = pxWorld;
        ghost.commit(pxWorld * 1.0);
        frame.commit(pxWorld * 1.0);
      }
    }
    let lastPx = 0;
    function project(x, y, z) {
      vTmp.set(x, y, z).project(camera);
      return [((vTmp.x + 1) / 2) * W, ((1 - vTmp.y) / 2) * Hh];
    }
    function placeLabels() {
      const spacing = Math.abs(project(AX, 0, AZ)[1] - project(AX, HS, AZ)[1]);
      TICKS.forEach((v, k) => {
        const show = spacing >= 17 || v % 2 === 0;
        const [x, y] = project(AX - 0.22, v * HS, AZ);
        tickLabs[k].style.display = show ? '' : 'none';
        tickLabs[k].style.transform = `translate(${(x - 5).toFixed(1)}px, ${y.toFixed(1)}px) translate(-100%, -50%)`;
      });
      const [tx, ty] = project(AX, TICKS[TICKS.length - 1] * HS, AZ);
      axisTitle.style.transform = `translate(${Math.max(0, tx - 20).toFixed(1)}px, ${(ty - 12).toFixed(1)}px) translate(0, -100%)`;
      // group labels right of each row, pushed out until clear of every bar's reach over the loop
      const rects = [];
      for (let i = 0; i < N; i++) {
        const x = colX(i % 16), z = rowZ(Math.floor(i / 16));
        let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
        for (const dx of [-BAR / 2, BAR / 2]) for (const dz of [-BAR / 2, BAR / 2]) for (const yy of [barLo[i] * HS, barHi[i] * HS]) {
          const [px, py] = project(x + dx, yy, z + dz);
          x0 = Math.min(x0, px); x1 = Math.max(x1, px); y0 = Math.min(y0, py); y1 = Math.max(y1, py);
        }
        rects.push([x0 - 3, y0 - 2, x1 + 3, y1 + 2]);
      }
      const hit = (a) => rects.some((b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1]);
      let over = 0;
      const boxAt = (r, d) => { const [x, y] = project(colX(15) + 0.5 + d, 0, rowZ(r)); return [x, y - 7, x + labW[r], y + 7]; };
      // one common offset from the row ends (the smallest that clears every row's bars), so the labels line up
      let D = 0.35;
      groupLabs.forEach((s, r) => {
        const text = compact ? `${r + 1}` : `group ${r + 1}`;
        if (s.textContent !== text) { s.textContent = text; labW[r] = 0; }
        if (!labW[r]) labW[r] = s.offsetWidth || text.length * 6.5;
        let d = 0.35;
        while (d < 4 && hit(boxAt(r, d))) d += 0.2;
        if (d < 4) D = Math.max(D, d);
      });
      // the offset only grows while the view sways (settleLabels primes it over the whole sway), so the labels never hop
      D = Math.max(D, labD);
      if (!dragging) labD = D;
      groupLabs.forEach((s, r) => {
        let x = 0, y = 0, free = false;
        for (let d = D; d < 4.2 && !free; d += 0.2) {
          const box = boxAt(r, d);
          [x, y] = [box[0], box[1] + 7];
          if (!hit(box)) { rects.push(box); free = true; }
        }
        // a view turned far enough to stack the rows hides a label rather than overlap it
        s.style.visibility = free ? '' : 'hidden';
        s.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(0, -50%)`;
        if (free) over = Math.max(over, x + labW[r] - (W - 3));
      });
      // a label pushed past the stage edge widens the right margin (grows only, until the next resize)
      if (over > 0.5 && extraR < 160) { extraR += Math.ceil(over); computeBaseScale(); dirty = true; kick(); }
    }
    const labW = [0, 0, 0, 0];
    let labD = 0;
    // the label offset for the whole sway around the current view, found once instead of hopping mid-loop
    function settleLabels() {
      labD = 0;
      const a0 = BASE_AZ + userAz;
      el = Math.max(EL_MIN, Math.min(EL_MAX, baseEl() + userEl));
      for (let k = 0; k <= 8; k++) {
        az = a0 + (reduced ? 0 : SWAY * (2 * k / 8 - 1));
        placeCamera();
        placeLabels();
      }
    }

    // ---------------------------------------------------------------- readout panel
    let readKey = '';
    const sup = (s) => `<sup>${s}</sup>`;
    function renderRead() {
      const p = st.phase, s = STEPS[p];
      let key = `${p}|${narrow}`;
      if (p === 2) key += `|${st.revealed}|${st.cand}|${st.bestShown}`;
      if (p === 4) key += `|${Math.floor(st.Nf)}`;
      if (key === readKey) return;
      const full = !readKey.startsWith(`${p}|${narrow}`) || p !== 4;
      readKey = key;
      const head = `<p class="${P}h"><span>${p + 1}</span>${s.label}</p>`;
      if (p === 0) {
        read.innerHTML = head +
          `<p class="${P}f">y = z R</p><p class="${P}sub">R Haar-random orthogonal, 64 × 64; keeps ‖z‖</p>` +
          `<dl class="${P}kv"><dt>largest |value| / RMS, input</dt><dd>${S.maxZ.toFixed(2)}</dd>` +
          `<dt>rotated</dt><dd>${S.maxY.toFixed(2)}</dd></dl>`
      } else if (p === 1) {
        read.innerHTML = head +
          `<p class="${P}f">y ← 2${sup(`${MINUS}u`)} y</p><p class="${P}sub">one dither u ~ U[0, 1) per encode</p>` +
          `<dl class="${P}kv"><dt>u</dt><dd>${S.u.toFixed(3)}</dd><dt>2<sup>${MINUS}u</sup></dt><dd>${S.invBase.toFixed(3)}</dd></dl>`
      } else if (p === 2) {
        const cols = ['−1', '0', '+4', '+5'];
        let rows = '';
        S.groups.forEach((G, r) => {
          rows += `<tr><th>group ${r + 1}</th>` + G.rel.map((e, k) => {
            const shown = k < st.revealed;
            const cls = [st.cand === k ? P + 'cur' : '', st.bestShown && G.best === k ? P + 'best' : ''].join(' ').trim();
            return `<td class="${cls}">${shown ? (100 * e).toFixed(2) : '·'}</td>`;
          }).join('') + '</tr>';
        });
        read.innerHTML = head +
          `<p class="${P}f">ŷ = s q,&ensp;q = round<sub>FP4</sub>(g / s)</p><p class="${P}sub">s: round(amax / 6) moved −1, 0, +4, +5 E4M3 steps; lowest error kept</p>` +
          `<table class="${P}t"><colgroup><col class="${P}c0"><col><col><col><col></colgroup><thead><tr><th>step</th>${cols.map((c, k) => `<th class="${st.cand === k ? P + 'cur' : ''}">${c}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table>` +
          `<p class="${P}note">error ‖g − s q‖² / ‖g‖², %</p>`
      } else if (p === 3) {
        read.innerHTML = head +
          `<p class="${P}f">ẑ = 2${sup('u')} ŷ R${sup('<span class="' + P + 'up">T</span>')} / c</p><p class="${P}sub">c = E⟨ŷ, y⟩ / E‖y‖², measured once</p>` +
          `<dl class="${P}kv"><dt>c</dt><dd>${S.c.toFixed(5)}</dd><dt>‖ẑ − z‖ / ‖z‖, this draw</dt><dd>${pct(S.drawRel, 1)}</dd></dl>`
      } else {
        const n = Math.max(1, Math.floor(st.Nf));
        if (full || !read.querySelector('.' + P + 'spark')) {
          read.innerHTML = head +
            `<p class="${P}sub">fresh R and u for every draw</p>` +
            `<dl class="${P}kv"><dt>draws averaged, N</dt><dd class="${P}nv"></dd><dt>‖mean − z‖ / ‖z‖</dt><dd class="${P}ev"></dd></dl>` +
            `<svg class="${P}spark" role="img" aria-label="Error of the mean against N, log scales, with a 1 over square root of N reference"></svg>`
        }
        read.querySelector('.' + P + 'nv').textContent = String(n);
        read.querySelector('.' + P + 'ev').textContent = pct(S.relErr[n - 1], 2);
        drawSpark(read.querySelector('.' + P + 'spark'), n);
      }
    }
    function measureRead() {
      read.style.minHeight = '';
      if (!narrow) return;
      const keep = Object.assign({}, st);
      let m = 0;
      for (let p = 0; p < 5; p++) {
        Object.assign(st, { phase: p, revealed: 4, cand: 1, bestShown: true, Nf: S.ready });
        readKey = '';
        renderRead();
        m = Math.max(m, read.offsetHeight);
      }
      Object.assign(st, keep);
      readKey = '';
      read.style.minHeight = `${m}px`;
    }
    function drawSpark(svg, n) {
      const w = Math.max(180, Math.floor(read.getBoundingClientRect().width) - (narrow ? 0 : 20)), hgt = compact ? 104 : 118;
      const l = 32, r = 8, t = 26, b = 18, iw = w - l - r, ih = hgt - t - b;
      const lx = (v) => l + (Math.log2(v) / 8) * iw;
      const e1 = Math.sqrt(S.drawErr2.slice(0, S.ready).reduce((a, v) => a + v, 0) / S.ready);
      const lo = Math.log10(Math.min(e1 / 16, S.relErr[S.ready - 1]) * 0.75), hi = Math.log10(Math.max(e1, S.relErr[0]) * 1.25);
      const ly = (v) => t + ih * (1 - (Math.log10(v) - lo) / (hi - lo));
      let d = '';
      for (let k = 1; k <= n; k++) d += `${k === 1 ? 'M' : 'L'}${lx(k).toFixed(1)},${ly(S.relErr[k - 1]).toFixed(1)}`;
      const ref = `M${lx(1)},${ly(e1).toFixed(1)}L${lx(256)},${ly(e1 / 16).toFixed(1)}`;
      const yt = [0.01, 0.1].filter((v) => Math.log10(v) > lo && Math.log10(v) < hi);
      svg.setAttribute('viewBox', `0 0 ${w} ${hgt}`);
      svg.setAttribute('height', hgt);
      svg.innerHTML =
        `<line x1="0" x2="16" y1="7" y2="7" style="stroke:var(--morse4);stroke-width:2;stroke-linecap:round"/><text class="${P}sl" x="22" y="10.5">Morse-4d</text>` +
        `<line x1="88" x2="104" y1="7" y2="7" style="stroke:var(--bound);stroke-width:1.1;stroke-dasharray:4 3"/><text class="${P}slm" x="110" y="10.5">∝ 1/√N</text>` +
        yt.map((v) => `<line x1="${l}" x2="${l + iw}" y1="${ly(v).toFixed(1)}" y2="${ly(v).toFixed(1)}" style="stroke:var(--rule)"/><text x="${l - 6}" y="${(ly(v) + 3.5).toFixed(1)}" text-anchor="end">${v * 100}%</text>`).join('') +
        [1, 16, 256].map((v, k) => `<text x="${lx(v)}" y="${hgt - 3}" text-anchor="${k === 0 ? 'start' : k === 2 ? 'end' : 'middle'}">${v}</text>`).join('') +
        `<path d="${ref}" style="fill:none;stroke:var(--bound);stroke-width:1.1;stroke-dasharray:4 3"/>` +
        `<path d="${d}" style="fill:none;stroke:var(--morse4);stroke-width:2;stroke-linejoin:round;stroke-linecap:round"/>` +
        `<circle cx="${lx(n).toFixed(1)}" cy="${ly(S.relErr[n - 1]).toFixed(1)}" r="3.5" style="fill:var(--morse4);stroke:var(--bg);stroke-width:1.5"/>`;
    }

    // ---------------------------------------------------------------- loop, controls
    let t = typeof opts.time === 'number' ? ((opts.time % LOOP) + LOOP) % LOOP : reduced ? REP[3] : 0;
    let playing = opts.autoplay === false || typeof opts.time === 'number' ? false : !reduced;
    let visible = false, raf = 0, last = 0, dirty = true, dragging = null, destroyed = false;

    function setPlayIcon() {
      playBtn.innerHTML = playing
        ? `<svg viewBox="0 0 10 10" aria-hidden="true"><rect x="1" y="0.5" width="2.8" height="9" rx="0.5"/><rect x="6.2" y="0.5" width="2.8" height="9" rx="0.5"/></svg><span class="${P}lbl">Pause</span>`
        : `<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M1.5 0.6 L9.2 5 L1.5 9.4 Z"/></svg><span class="${P}lbl">Play</span>`;
      playBtn.setAttribute('aria-label', playing ? 'Pause animation' : 'Play animation');
    }
    playBtn.addEventListener('click', () => { playing = !playing; setPlayIcon(); kick(); });
    function jump(i) {
      t = playing ? PH[i] + 0.001 : REP[i];
      dirty = true;
      kick();
    }

    function render() {
      az = BASE_AZ + userAz + (reduced ? 0 : SWAY * Math.sin((2 * Math.PI * swayT) / 28));
      el = Math.max(EL_MIN, Math.min(EL_MAX, baseEl() + userEl));
      compute(t);
      apply();
      placeCamera();
      placeLabels();
      stepBtns.forEach((b, i) => b.setAttribute('aria-pressed', String(i === st.phase)));
      renderRead();
      renderer.render(scene, camera);
      dirty = false;
    }
    function frameLoop(now) {
      raf = 0;
      if (destroyed) return;
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
      last = now;
      if (playing && visible) {
        t = (t + dt) % LOOP;
        if (!reduced) swayT += dt;
        dirty = true;
      }
      if (dirty) render();
      if (visible && (playing || dragging)) raf = requestAnimationFrame(frameLoop);
      else last = 0;
    }
    function kick() { if (!raf && !destroyed) { raf = requestAnimationFrame(frameLoop); } dirty = true; }

    // drag to orbit (horizontal drags; vertical drags with a mouse also tilt)
    stage.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      dragging = { x: e.clientX, y: e.clientY, az: userAz, el: userEl, mouse: e.pointerType === 'mouse' };
      stage.setPointerCapture(e.pointerId);
      stage.classList.add(P + 'drag');
      kick();
    });
    stage.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      userAz = Math.max(-AZ_RANGE, Math.min(AZ_RANGE, dragging.az - (e.clientX - dragging.x) * 0.006));
      if (dragging.mouse) userEl = Math.max(EL_MIN - baseEl(), Math.min(EL_MAX - baseEl(), dragging.el + (e.clientY - dragging.y) * 0.005));
      dirty = true;
      kick();
    });
    const endDrag = () => { if (!dragging) return; dragging = null; stage.classList.remove(P + 'drag'); settleLabels(); kick(); };
    stage.addEventListener('pointerup', endDrag);
    stage.addEventListener('pointercancel', endDrag);
    stage.addEventListener('keydown', (e) => {
      const k = e.key;
      if (k === 'ArrowLeft' || k === 'ArrowRight') userAz = Math.max(-AZ_RANGE, Math.min(AZ_RANGE, userAz + (k === 'ArrowLeft' ? 0.08 : -0.08)));
      else if (k === 'ArrowUp' || k === 'ArrowDown') userEl = Math.max(EL_MIN - baseEl(), Math.min(EL_MAX - baseEl(), userEl + (k === 'ArrowUp' ? 0.06 : -0.06)));
      else return;
      e.preventDefault();
      settleLabels();
      kick();
    });

    // size, visibility, theme
    let lastW = -1, pendingResize = 0;
    function resize() {
      const w = Math.floor(root.getBoundingClientRect().width);
      if (!w || w === lastW) return;
      lastW = w;
      // stacked below 860px (readout under the stage); compact below 560px (numbered steps, short labels)
      narrow = w < 860;
      compact = w < 560;
      root.classList.toggle(P + 'narrow', narrow);
      root.classList.toggle(P + 'compact', compact);
      const hs = narrow ? Math.max(1.3, Math.min(1.9, 1.9 - (w - 343) * 0.0012)) : 1;
      if (hs !== HS) { HS = hs; buildFrame(); buildGhost(); buildCorners(); lastPx = 0; }
      stage.style.height = narrow ? `${Math.round(Math.max(250, Math.min(380, w * 0.6)))}px` : '';
      extraR = 0;
      measureRead();
      const r = stage.getBoundingClientRect();
      W = Math.max(1, Math.floor(r.width)); Hh = Math.max(1, Math.floor(r.height));
      renderer.setSize(W, Hh, false);
      labW.fill(0);
      computeBaseScale();
      settleLabels();
      readKey = '';
      dirty = true;
      render();
    }
    setPlayIcon();
    readColors();
    // layout changes run in the next frame, outside the observer callback (no observer loop)
    const ro = new ResizeObserver(() => { if (!pendingResize) pendingResize = requestAnimationFrame(() => { pendingResize = 0; resize(); }); });
    ro.observe(root);
    const io = new IntersectionObserver((es) => {
      visible = es.some((e) => e.isIntersecting);
      if (visible) kick();
    }, { threshold: 0.05 });
    io.observe(stage);
    const mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    const onTheme = () => { readColors(); dirty = true; render(); };
    if (mq) (mq.addEventListener ? mq.addEventListener('change', onTheme) : mq.addListener(onTheme));
    const mo = new MutationObserver(onTheme);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class'] });
    resize();
    // the remaining averaging draws, off the critical path (about 0.5 ms each)
    const fill = () => { if (destroyed) return; if (!S.more(6)) fillTimer = setTimeout(fill, 4); else if (st.phase === 4) { dirty = true; render(); } };
    let fillTimer = setTimeout(fill, 30);


    return {
      seek(time) { t = ((time % LOOP) + LOOP) % LOOP; dirty = true; kick(); render(); },
      play() { playing = true; setPlayIcon(); kick(); },
      pause() { playing = false; setPlayIcon(); },
      destroy() {
        destroyed = true;
        if (raf) cancelAnimationFrame(raf);
        clearTimeout(fillTimer);
        cancelAnimationFrame(pendingResize);
        ro.disconnect(); io.disconnect(); mo.disconnect();
        if (mq) (mq.removeEventListener ? mq.removeEventListener('change', onTheme) : mq.removeListener(onTheme));
        disposables.forEach((d) => d.dispose && d.dispose());
        renderer.dispose();
        if (renderer.forceContextLoss) renderer.forceContextLoss();
        root.remove();
      },
    };
  }

  // the pure encoder, for tests
  MV.hero3d.core = { roundM3, gridStep, fp4, encodeGroup, encodeBlock, haar, gaussian, mulberry32, prepare, CONSTANTS, OFFSETS_4D };
})();
