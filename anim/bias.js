/* Morse blog: bias figures. Two mounts, plain script, no build.
     MorseViz.averaging(el, opts)  live mean of N independent encodings of one block: SR vs Morse-4d
     MorseViz.coverage(el, opts)   which GEMMs of an illustrative 24-layer transformer run in 4 bits, per recipe
   Encoders follow nvfp4_benchmark/morse.py (quantize, _steps, _round_m3): E2M1 codes round to nearest (ties to the
   even code, saturating at 6), 3-mantissa-bit microscales with an unbounded exponent, FP32 tensor scale ignored. */
(function () {
  'use strict';
  const MV = window.MorseViz = window.MorseViz || {};
  const MINUS = '−';
  const minus = (s) => String(s).replace(/-/g, MINUS);
  const reducedMotion = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  function injectStyle(id, css) {
    if (document.getElementById(id)) return;
    const s = document.createElement('style');
    s.id = id;
    s.textContent = css;
    document.head.appendChild(s);
  }
  function make(tag, cls, parent, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }
  // Segmented control: the page's .seg look, 32px tall, wraps cleanly (1px gaps over a rule-colored ground).
  const segCss = (p) => `
.${p}-seg { display: inline-flex; flex-wrap: wrap; gap: 1px; max-width: 100%; background: var(--rule-strong);
  border: 1px solid var(--rule-strong); border-radius: 4px; overflow: hidden; vertical-align: middle; }
.${p}-seg button { appearance: none; -webkit-appearance: none; border: 0; margin: 0; border-radius: 0; flex: 1 1 auto;
  background: var(--bg); color: var(--muted); font-family: var(--font-ui); font-size: 12.5px; line-height: 1.2;
  padding: 6px 12px; min-height: 32px; cursor: pointer; white-space: nowrap; font-variant-numeric: tabular-nums;
  -webkit-tap-highlight-color: transparent; }
.${p}-seg button[aria-pressed="true"] { background: var(--ink); color: var(--bg); }
.${p}-seg button:hover:not([aria-pressed="true"]) { background: var(--surface); color: var(--ink); }
.${p}-seg button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }`;
  function seg(parent, cls, label, items, onPick) {
    const g = make('div', cls, parent);
    g.setAttribute('role', 'group');
    g.setAttribute('aria-label', label);
    const buttons = items.map((it) => {
      const b = make('button', '', g, it.label);
      b.type = 'button';
      if (it.aria) b.setAttribute('aria-label', it.aria);
      if (it.toggle !== false) b.setAttribute('aria-pressed', 'false');
      b.addEventListener('click', () => onPick(it.key, b));
      b._key = it.key;
      return b;
    });
    return {
      el: g, buttons,
      set(key) { buttons.forEach((b) => { if (b.hasAttribute('aria-pressed')) b.setAttribute('aria-pressed', String(b._key === key)); }); },
    };
  }
  function watchVisible(el, cb) {
    if (!('IntersectionObserver' in window)) { cb(true); return null; }
    const io = new IntersectionObserver((es) => es.forEach((e) => cb(e.isIntersecting)), { threshold: 0.2 });
    io.observe(el);
    return io;
  }

  // ================================================================ encoders
  const LV = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const BD = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5];
  const CONST = { '4d': 0.991114841504787, '2d': 0.9966345677880483 };
  const F32 = new Float32Array(1), I32 = new Int32Array(F32.buffer);
  // morse._round_m3: non-negative FP32 to 3 mantissa bits, nearest-even, FP32 exponent range
  function roundM3(v) {
    F32[0] = v;
    const b = I32[0];
    I32[0] = (b + (0x7FFFF + ((b >> 20) & 1))) & -(1 << 20);
    return F32[0];
  }
  // morse._steps: move a 3-mantissa-bit scale by k E4M3 grid steps (consecutive bit patterns); zero stays zero
  function stepM3(s, k) {
    F32[0] = s;
    const i = I32[0] >> 20;
    if (i <= 0) return 0;
    I32[0] = Math.max(i + k, 0) << 20;
    return F32[0];
  }
  // E2M1 round to nearest, ties to the even code, saturating at +-6 (quartet2_backward._codes_rne)
  function fp4(v) {
    const m = v < 0 ? -v : v;
    let c = 0;
    while (c < 7 && BD[c] < m) c++;
    if ((c & 1) && c < 7 && m === BD[c]) c++;
    return v < 0 ? -LV[c] : LV[c];
  }

  // sfc32 (Small Fast Counting), state drawn from Math.random: the draws need speed, not reproducibility
  function sfc32() {
    let a = (Math.random() * 4294967296) | 0, b = (Math.random() * 4294967296) | 0;
    let c = (Math.random() * 4294967296) | 0, d = 1;
    const int = () => {
      const t = (((a + b) | 0) + d) | 0;
      d = (d + 1) | 0; a = b ^ (b >>> 9); b = (c + (c << 3)) | 0; c = (c << 21) | (c >>> 11); c = (c + t) | 0;
      return t;   // signed 32-bit
    };
    for (let i = 0; i < 15; i++) int();
    return int;
  }

  function makeCodec(rand) {
    const n = 64, G = 16;
    const int = sfc32();
    rand = rand || (() => (int() >>> 0) * 2.3283064365386963e-10);   // U[0, 1)
    const W = new Float64Array(2079), off = new Int32Array(n - 1), d = new Float64Array(n);
    const t = new Float64Array(n), q = new Float64Array(n), cand = new Float64Array(4);
    for (let k = 0, p = 0; k < n - 1; k++) { off[k] = p; p += n - k; }
    let spare = 0, has = false;
    function gauss() {   // Marsaglia polar method: standard normal pairs
      if (has) { has = false; return spare; }
      let u, v, q;
      do { u = int() * 4.656612873077393e-10; v = int() * 4.656612873077393e-10; q = u * u + v * v; } while (q >= 1 || q === 0);
      const f = Math.sqrt(-2 * Math.log(q) / q);
      spare = v * f; has = true;
      return u * f;
    }
    // Haar O(64): Householder QR of a 64x64 Gaussian matrix with columns sign-fixed by diag(R). Each step's column
    // is a fresh Gaussian vector given the earlier reflections, so sampling them directly (Stewart 1980) gives the
    // same law as forming the matrix, at O(n^2) per draw. R = H_1 ... H_63 D, D = diag(sign R_kk).
    function haar() {
      for (let k = 0; k < n - 1; k++) {
        const m = n - k, p = off[k];
        let ss = 0;
        for (let i = 0; i < m; i++) { const g = gauss(); W[p + i] = g; ss += g * g; }
        const nv = Math.sqrt(ss), v0 = W[p], s = v0 >= 0 ? 1 : -1;
        W[p] = v0 + s * nv;
        const inv = 1 / Math.sqrt(2 * nv * (nv + Math.abs(v0)));
        for (let i = 0; i < m; i++) W[p + i] *= inv;
        d[k] = -s;   // H_k maps the column to -s ||v|| e_k, so sign(R_kk) = -s
      }
      d[n - 1] = gauss() >= 0 ? 1 : -1;
    }
    function reflect(vec, k) {
      const m = n - k, p = off[k];
      let dot = 0;
      for (let i = 0; i < m; i++) dot += vec[k + i] * W[p + i];
      dot *= 2;
      for (let i = 0; i < m; i++) vec[k + i] -= dot * W[p + i];
    }
    function times(vec) { for (let k = 0; k < n - 1; k++) reflect(vec, k); for (let i = 0; i < n; i++) vec[i] *= d[i]; }
    function timesT(vec) { for (let i = 0; i < n; i++) vec[i] *= d[i]; for (let k = n - 2; k >= 0; k--) reflect(vec, k); }

    // morse.quantize on one 64-value row: per 16-group pick the candidate scale with the lowest squared error
    function quantize(y, out, rule) {
      for (let o = 0; o < n; o += G) {
        let amax = 0;
        for (let i = 0; i < G; i++) { const a = Math.abs(y[o + i]); if (a > amax) amax = a; }
        if (amax === 0) { for (let i = 0; i < G; i++) out[o + i] = 0; continue; }
        const near = roundM3(amax / 6);
        let nc;
        if (rule === '4d') { cand[0] = stepM3(near, -1); cand[1] = near; cand[2] = stepM3(near, 4); cand[3] = stepM3(near, 5); nc = 4; }
        else if (rule === '2d') { cand[0] = near; cand[1] = roundM3(amax / 4); nc = 2; }
        else { cand[0] = near; nc = 1; }
        let best = 0, bestE = Infinity;
        for (let c = 0; c < nc; c++) {
          const s = cand[c];
          if (!(s > 0)) continue;
          let e = 0;
          for (let i = 0; i < G; i++) { const v = y[o + i], r = v - s * fp4(v / s); e += r * r; }
          if (e < bestE) { bestE = e; best = s; }   // strict: the earlier candidate wins ties
        }
        for (let i = 0; i < G; i++) out[o + i] = best > 0 ? best * fp4(y[o + i] / best) : 0;
      }
    }
    // Morse-nd backward encode of one 64-value block: rotate, dither 2^-u, quantize, undo, divide by c.
    function morse(z, out, rule) {
      rule = rule || '4d';
      haar();
      for (let i = 0; i < n; i++) t[i] = z[i];
      times(t);
      const u = rand(), down = Math.pow(2, -u), up = Math.pow(2, u) / CONST[rule];
      for (let i = 0; i < n; i++) t[i] *= down;
      quantize(t, q, rule);
      for (let i = 0; i < n; i++) q[i] *= up;
      timesT(q);
      for (let i = 0; i < n; i++) out[i] = q[i];
    }
    // Transformer Engine stochastic rounding: nearest microscale amax/6 (can round down, then the top values clip)
    function srScales(x, s) {
      for (let g = 0; g < n / G; g++) {
        let amax = 0;
        for (let i = 0; i < G; i++) amax = Math.max(amax, Math.abs(x[g * G + i]));
        s[g] = amax > 0 ? roundM3(amax / 6) : 0;
      }
      return s;
    }
    function sr(x, s, out) {
      for (let i = 0; i < n; i++) {
        const sc = s[i >> 4];
        if (!(sc > 0)) { out[i] = 0; continue; }
        const v = x[i] / sc, m = v < 0 ? -v : v;
        let qv;
        if (m >= 6) qv = 6;
        else {
          let c = 0;
          while (LV[c + 1] <= m) c++;
          const lo = LV[c], hi = LV[c + 1];
          qv = (m - lo) > rand() * (hi - lo) ? hi : lo;
        }
        out[i] = (v < 0 ? -qv : qv) * sc;
      }
    }
    // E[SR(x)] exactly: unbiased inside the range, clipped to +-6s outside it
    function srMean(x, s, out) { for (let i = 0; i < n; i++) { const c = 6 * s[i >> 4]; out[i] = Math.max(-c, Math.min(c, x[i])); } }
    return { morse, sr, srScales, srMean, quantize, haar, times, timesT };
  }

  // Deterministic heavy-tailed block: Student-t with 3 degrees of freedom (normal over sqrt(chi^2_3 / 3)).
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function studentT3(n, k) {
    const r = mulberry32(k);
    const g = () => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const z = g(), a = g(), b = g(), c = g();
      out[i] = z / Math.sqrt((a * a + b * b + c * c) / 3);
    }
    return out;
  }

  function buildInputs() {
    const D = window.MORSE_DATA || {};
    const list = [];
    const A = D.actualGroup;
    if (A && Array.isArray(A.block64) && A.block64.length === 64) {
      const raw = Float64Array.from(A.block64);
      let gi = -1;
      if (Array.isArray(A.group16)) {
        for (let g = 0; g < 4 && gi < 0; g++) {
          let same = true;
          for (let i = 0; i < 16; i++) if (raw[g * 16 + i] !== A.group16[i]) { same = false; break; }
          if (same) gi = g;
        }
      }
      list.push({ key: 'actual', label: 'actual gradient', raw, group: gi });
    }
    if (!list.length) list.push({ key: 'heavy', label: 'heavy-tailed', raw: studentT3(64, 1), group: -1 });   // fallback only: Student-t, 3 dof
    for (const inp of list) {
      // compute on a power-of-two rescale (keeps every microscale's mantissa, so the rounding is the raw block's);
      // display divides by the block's RMS (labelled "value")
      let ss = 0;
      for (const v of inp.raw) ss += v * v;
      const rms = Math.sqrt(ss / 64), k = Math.round(-Math.log2(rms)), p = Math.pow(2, k);
      inp.x = Float64Array.from(inp.raw, (v) => v * p);
      inp.rms = rms * p;
      inp.norm2 = ss * p * p;
    }
    return list;
  }

  // ================================================================ (a) averaging
  const PA = 'mv-averaging';
  const CSS_A = segCss(PA) + `
.${PA}-root { font-family: var(--font-ui); color: var(--ink); min-width: 0; }
.${PA}-controls { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px 10px; }
.${PA}-legend { display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 18px; font-size: 12.5px; color: var(--ink); margin: 14px 0 12px; }
.${PA}-legend > span { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.${PA}-legend svg { width: 26px; height: 10px; overflow: visible; flex: none; }
.${PA}-n { font-family: var(--font-display); font-style: italic; font-size: 14px; }
.${PA}-panels { display: grid; grid-template-columns: minmax(0, 1fr); max-width: 760px; margin: 0 auto; }
.${PA}-narrow .${PA}-panels { grid-template-columns: minmax(0, 1fr); gap: 20px; }
.${PA}-panel { min-width: 0; }
.${PA}-tag { font-size: 12.5px; color: var(--ink); margin: 0 0 4px; }
.${PA}-tag b { font-weight: 600; margin-right: 6px; }
.${PA}-chart { position: relative; width: 100%; }
.${PA}-chart svg { display: block; width: 100%; height: auto; overflow: visible; }
.${PA}-chart text { font-family: var(--font-ui); font-size: 11.5px; fill: var(--muted); }
.${PA}-chart .${PA}-num { font-family: var(--font-mono); font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
.${PA}-chart .${PA}-lab { fill: var(--ink); font-size: 12px; }
.${PA}-chart .${PA}-faint { fill: var(--faint); }
.${PA}-chart .${PA}-var { font-family: var(--font-display); font-style: italic; font-size: 13.5px; }
.${PA}-chart .${PA}-count { font-family: var(--font-mono); font-size: 12px; fill: var(--ink); font-variant-numeric: tabular-nums; }
.${PA}-chart .${PA}-count .${PA}-var { fill: var(--muted); font-size: 14px; }
.${PA}-grid line { stroke: var(--rule); stroke-width: 1; }
.${PA}-axis { stroke: var(--rule-strong); stroke-width: 1; fill: none; }
.${PA}-zero { stroke: var(--rule-strong); stroke-width: 1; }
.${PA}-band { fill: var(--surface); }
.${PA}-true { fill: none; stroke: var(--muted); stroke-width: 1; shape-rendering: crispEdges; }
.${PA}-dot { stroke: var(--bg); stroke-width: 1.5; }
.${PA}-dot.${PA}-off { fill: var(--bg) !important; stroke-width: 1.4; }
.${PA}-sr { fill: var(--slate); }
.${PA}-dot.${PA}-sr.${PA}-off { stroke: var(--slate); }
.${PA}-m4 { fill: var(--morse4); }
.${PA}-dot.${PA}-m4.${PA}-off { stroke: var(--morse4); }
.${PA}-exp { stroke: var(--slate); stroke-width: 1.4; stroke-dasharray: 3 2.5; }
.${PA}-line { fill: none; stroke-linejoin: round; stroke-linecap: round; }
.${PA}-line.${PA}-sr { fill: none; stroke: var(--slate); stroke-width: 1.8; }
.${PA}-line.${PA}-m4 { fill: none; stroke: var(--morse4); stroke-width: 2.6; }
.${PA}-ref { fill: none; stroke: var(--bound); stroke-width: 1.1; stroke-dasharray: 5 3.5; }
.${PA}-floor { fill: none; stroke: var(--slate); stroke-width: 1.1; stroke-dasharray: 1 3; stroke-linecap: round; }
.${PA}-legend .${PA}-sw-sr { stroke: var(--slate); stroke-width: 2; fill: none; }
.${PA}-legend .${PA}-sw-m4 { stroke: var(--morse4); stroke-width: 2.6; fill: none; }
.${PA}-legend .${PA}-swd-sr { fill: var(--slate); stroke: var(--bg); stroke-width: 1.5; }
.${PA}-legend .${PA}-swd-m4 { fill: var(--morse4); stroke: var(--bg); stroke-width: 1.5; }
.${PA}-legend .${PA}-sw-true { fill: none; stroke: var(--muted); stroke-width: 1; }
.${PA}-legend .${PA}-sw-ref { stroke: var(--bound); stroke-width: 1.4; stroke-dasharray: 5 3; fill: none; }
.${PA}-legend .${PA}-sw-floor { stroke: var(--slate); stroke-width: 1.4; stroke-dasharray: 1 3; stroke-linecap: round; fill: none; }
@media (max-width: 520px) { .${PA}-chart text { font-size: 11px; } }`;

  const NMAX = 4096;
  const SAMPLES = (() => {   // log-spaced N at which the curves keep a point (every N up to 24)
    const s = new Set();
    for (let i = 1; i <= 24; i++) s.add(i);
    for (let j = 0; j <= 12 * 32; j++) s.add(Math.round(Math.pow(2, j / 32)));
    return Array.from(s).filter((v) => v <= NMAX).sort((a, b) => a - b);
  })();
  const SUPD = { '-': '⁻', 0: '⁰', 1: '¹', 2: '²', 3: '³', 4: '⁴', 5: '⁵', 6: '⁶', 7: '⁷', 8: '⁸', 9: '⁹' };

  MV.averaging = function (el, opts) {
    opts = opts || {};
    const d3 = window.d3;
    if (!d3 || !el) return { destroy() {} };
    injectStyle('mv-style-averaging', CSS_A);
    const inputs = buildInputs();
    const codec = makeCodec();
    const reduce = reducedMotion();

    // ------------------------------------------------ state
    let inp = inputs.find((i) => i.key === opts.input) || inputs[0];
    const speed = opts.speed > 0 ? +opts.speed : 10;   // draws per frame once ramped in (the former x10 setting)
    let want = opts.autoplay !== false && !reduce;   // the viewer's play intent
    let visible = false, raf = 0, last = 0, acc = 0, destroyed = false, pending = 0;
    let N = 0, si = 0;
    const sumSR = new Float64Array(64), sumM = new Float64Array(64), tmp = new Float64Array(64), sScale = new Float64Array(4);
    const recN = [], recSR = [], recM = [];
    let curSR = NaN, curM = NaN;

    function prepare(i) {
      if (i.ready) return;
      codec.srScales(i.x, sScale);
      i.scales = Float64Array.from(sScale);
      i.expSR = new Float64Array(64);
      codec.srMean(i.x, i.scales, i.expSR);
      let b2 = 0;
      for (let k = 0; k < 64; k++) b2 += (i.expSR[k] - i.x[k]) ** 2;
      i.floor = b2 / i.norm2;          // bias^2: ||E[SR(x)] - x||^2 / ||x||^2, exact
      i.bias = Math.sqrt(i.floor);
      if (i.group < 0) {               // show the group SR clips most
        let best = -1, gi = 0;
        for (let g = 0; g < 4; g++) {
          let e = 0;
          for (let k = 0; k < 16; k++) e += (i.expSR[g * 16 + k] - i.x[g * 16 + k]) ** 2;
          if (e > best) { best = e; gi = g; }
        }
        i.group = gi;
      }
      // the 1/N reference: Morse-4d's expected error of one encoding, estimated once from 320 encodings
      let e1 = 0;
      const R1 = 320;
      for (let r = 0; r < R1; r++) {
        codec.morse(i.x, tmp, '4d');
        let e = 0;
        for (let k = 0; k < 64; k++) e += (tmp[k] - i.x[k]) ** 2;
        e1 += e / i.norm2;
      }
      i.e1 = Math.sqrt(e1 / R1);   // root of Morse-4d's expected squared error of one encoding: the 1/sqrt(N) reference starts here
      i.maxClip = 0;
      for (let k = 0; k < 16; k++) i.maxClip = Math.max(i.maxClip, Math.abs(i.expSR[i.group * 16 + k] - i.x[i.group * 16 + k]) / i.rms);
      i.ready = true;
    }

    function resetRun() {
      pending++;   // cancels a fast-forward in flight
      N = 0; si = 0; acc = 0; last = 0;
      sumSR.fill(0); sumM.fill(0);
      recN.length = 0; recSR.length = 0; recM.length = 0;
      curSR = NaN; curM = NaN;
    }
    // error of the average, ||mean - x|| / ||x|| (not squared): an unbiased encoder's falls as 1/sqrt(N)
    function errOf(sum) {
      let e = 0;
      for (let k = 0; k < 64; k++) { const r = sum[k] / N - inp.x[k]; e += r * r; }
      return Math.sqrt(e / inp.norm2);
    }
    function step() {
      codec.sr(inp.x, inp.scales, tmp);
      for (let k = 0; k < 64; k++) sumSR[k] += tmp[k];
      codec.morse(inp.x, tmp, '4d');
      for (let k = 0; k < 64; k++) sumM[k] += tmp[k];
      N++;
      curSR = errOf(sumSR); curM = errOf(sumM);
      if (SAMPLES[si] === N) { recN.push(N); recSR.push(curSR); recM.push(curM); si++; }
    }

    // ------------------------------------------------ DOM
    el.replaceChildren();
    const root = make('div', `${PA}-root`, el);
    root.setAttribute('role', 'region');
    root.setAttribute('aria-label', 'Averaging N independent encodings of the same actual gradient block: stochastic rounding (SR) against Morse-4d. ' +
      'Relative error of the mean against N, log-log, with a 1 over square root of N reference.');
    const controls = make('div', `${PA}-controls`, root);
    let inSeg = null;
    if (inputs.length > 1) {
      inSeg = seg(controls, `${PA}-seg`, 'Input block', inputs.map((i) => ({ key: i.key, label: i.label })), (key) => {
        if (key === inp.key) return;
        inp = inputs.find((i) => i.key === key);
        inSeg.set(key);
        prepare(inp);
        resetRun();
        build(true);
        if (reduce && !want) fastForward(); else { want = true; sync(); }
      });
      inSeg.set(inp.key);
    }
    const play = seg(controls, `${PA}-seg`, 'Playback', [{ key: 'play', label: 'Pause', toggle: false }, { key: 'reset', label: 'Reset', toggle: false }], (key) => {
      if (key === 'reset') { resetRun(); draw(); want = true; sync(); return; }
      if (N >= NMAX) { resetRun(); draw(); want = true; }
      else { pending++; want = !want; }   // a reduced-motion fill in flight yields to the viewer's choice
      sync();
    });
    const playBtn = play.buttons[0];
    playBtn.style.minWidth = '5.4em';
    const legend = make('div', `${PA}-legend`, root);
    legend.setAttribute('aria-hidden', 'true');
    legend.innerHTML =
      `<span><svg viewBox="0 0 26 10"><line x1="1" y1="5" x2="25" y2="5" class="${PA}-sw-sr"/><circle cx="13" cy="5" r="3.6" class="${PA}-swd-sr"/></svg>SR</span>` +
      `<span><svg viewBox="0 0 26 10"><line x1="1" y1="5" x2="25" y2="5" class="${PA}-sw-m4"/><circle cx="13" cy="5" r="3.6" class="${PA}-swd-m4"/></svg>Morse-4d</span>` +
      `<span><svg viewBox="0 0 26 10"><line x1="1" y1="5" x2="25" y2="5" class="${PA}-sw-ref"/></svg><span>1/√<i class="${PA}-n">N</i> reference</span></span>` +
      `<span><svg viewBox="0 0 26 10"><line x1="1" y1="5" x2="25" y2="5" class="${PA}-sw-floor"/></svg>SR bias</span>`;
    const panels = make('div', `${PA}-panels`, root);
    const pB = make('div', `${PA}-panel`, panels);
    const hostA = null, hostB = make('div', `${PA}-chart`, pB);   // one chart: the error of the average (the running-mean panel is retired)

    // ------------------------------------------------ charts
    let A = null, B = null, width = 0;
    const NS = 'http://www.w3.org/2000/svg';
    function supTick(sel, e) {
      sel.text('10');
      sel.append('tspan').attr('dy', '-0.42em').style('font-size', '0.78em').text(minus(String(e)));
    }

    function buildA(animate) {
      hostA.replaceChildren();
      const narrow = root.classList.contains(`${PA}-narrow`);
      const w = Math.max(240, Math.floor(hostA.getBoundingClientRect().width));
      const m = { l: 38, r: 4, t: 20 };
      const ih1 = narrow ? 128 : 146, gap = 34, ih2 = narrow ? 58 : 66, bot = 6;
      const h = m.t + ih1 + gap + ih2 + bot, iw = w - m.l - m.r;
      const svg = d3.select(hostA).append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', w).attr('height', h)
        .attr('role', 'img').attr('aria-label', `Running means of SR and Morse-4d for the 16 values of one group, against the true values; below, mean minus true value, magnified. SR's largest value clips at 6 times its microscale, so its mean stops short of the true value.`);
      const g = svg.append('g').attr('transform', `translate(${m.l},${m.t})`);
      const gi = inp.group, xs = Array.from({ length: 16 }, (_, k) => inp.x[gi * 16 + k] / inp.rms);
      const x = d3.scaleBand().domain(d3.range(16)).range([0, iw]).paddingInner(0.22).paddingOuter(0.08);
      const lo = Math.min(0, d3.min(xs)), hi = Math.max(0, d3.max(xs));
      const pad = (hi - lo) * 0.07;
      const y = d3.scaleLinear().domain([lo - (lo < 0 ? pad : 0), hi + (hi > 0 ? pad : 0)]).range([ih1, 0]);
      const R = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1].find((v) => v >= inp.maxClip * 1.6) || 1;
      const y2 = d3.scaleLinear().domain([-R, R]).range([gap + ih1 + ih2, gap + ih1]);
      // clipped elements: SR's mean converges to clip(x) != x
      const clipped = d3.range(16).filter((k) => Math.abs(inp.expSR[gi * 16 + k] - inp.x[gi * 16 + k]) > 1e-12 * inp.rms);
      clipped.forEach((k) => {
        g.append('rect').attr('class', `${PA}-band`).attr('x', x(k) - x.step() * x.paddingInner() / 2).attr('width', x.step())
          .attr('y', gap + ih1 - 4).attr('height', ih2 + 8);
      });
      // value axis
      const span = y.domain()[1] - y.domain()[0], st = span > 12 ? 4 : span > 6 ? 2 : span > 2.5 ? 1 : 0.5;
      const ty = d3.range(Math.ceil(y.domain()[0] / st) * st, y.domain()[1] + 1e-9, st);
      const grid = g.append('g').attr('class', `${PA}-grid`);
      ty.forEach((v) => grid.append('line').attr('x1', 0).attr('x2', iw).attr('y1', y(v)).attr('y2', y(v)));
      ty.forEach((v) => g.append('text').attr('class', `${PA}-num`).attr('x', -8).attr('y', y(v)).attr('dy', '0.32em')
        .attr('text-anchor', 'end').text(minus(d3.format('~g')(v))));
      g.append('text').attr('class', `${PA}-lab`).attr('x', -m.l).attr('y', -10).text('value');
      // residual strip
      const y2t = [-R, 0, R];
      const grid2 = g.append('g').attr('class', `${PA}-grid`);
      [-R, R].forEach((v) => grid2.append('line').attr('x1', 0).attr('x2', iw).attr('y1', y2(v)).attr('y2', y2(v)));
      y2t.forEach((v) => g.append('text').attr('class', `${PA}-num`).attr('x', -8).attr('y', y2(v)).attr('dy', '0.32em')
        .attr('text-anchor', 'end').text(minus(d3.format('~g')(v))));
      const resLab = g.append('text').attr('class', `${PA}-lab`).attr('x', -m.l).attr('y', gap + ih1 - 10).text('mean − true');
      g.append('line').attr('class', `${PA}-zero`).attr('x1', 0).attr('x2', iw).attr('y1', y2(0)).attr('y2', y2(0));
      // true values
      const bw = x.bandwidth(), y0 = y(0);
      g.append('line').attr('class', `${PA}-zero`).attr('x1', 0).attr('x2', iw).attr('y1', y0).attr('y2', y0);
      const bars = g.append('g').selectAll('rect').data(xs).join('rect').attr('class', `${PA}-true`)
        .attr('x', (_, k) => Math.round(x(k)) + 0.5).attr('width', Math.max(1, Math.round(bw) - 1))
        .attr('y', y0).attr('height', 0);
      const setBar = (s) => s.attr('y', (v) => Math.min(y(v), y0)).attr('height', (v) => Math.abs(y(v) - y0));
      if (animate && !reduce) bars.transition().duration(520).ease(d3.easeCubicInOut).call(setBar);
      else setBar(bars);
      // where SR's mean must end: clip(x) - x, dashed
      clipped.forEach((k) => {
        const r = (inp.expSR[gi * 16 + k] - inp.x[gi * 16 + k]) / inp.rms;
        g.append('line').attr('class', `${PA}-exp`).attr('x1', x(k) - 2).attr('x2', x(k) + bw + 2).attr('y1', y2(r)).attr('y2', y2(r));
      });
      if (clipped.length) {
        const k = clipped[0], cx = x(k) + bw / 2;
        const t = g.append('text').attr('class', `${PA}-faint`).attr('y', gap + ih1 - 10).text('SR clips at 6 × microscale');
        const tw = t.node().getComputedTextLength ? t.node().getComputedTextLength() : 80;
        const lw = resLab.node().getComputedTextLength ? resLab.node().getComputedTextLength() : 80;
        let tx = cx - tw / 2;
        tx = Math.min(tx, iw + m.r - tw);
        tx = Math.max(tx, -m.l + lw + 14);
        t.attr('x', tx);
      }
      // dots: SR left of the bar's center, Morse-4d right
      const r = Math.max(2.6, Math.min(4.2, bw * 0.16)), dx = Math.min(bw * 0.24, r + 1.2);
      const mk = (cls, sx) => d3.range(16).map((k) => {
        const c = document.createElementNS(NS, 'circle');
        c.setAttribute('class', `${PA}-dot ${cls}`);
        c.setAttribute('r', r);
        c.setAttribute('cx', x(k) + bw / 2 + sx);
        c.style.display = 'none';
        return c;
      });
      const layer = g.append('g').node();
      const dots = { sr: mk(`${PA}-sr`, -dx), m4: mk(`${PA}-m4`, dx), sr2: mk(`${PA}-sr`, -dx), m42: mk(`${PA}-m4`, dx) };
      Object.values(dots).forEach((arr) => arr.forEach((c) => layer.appendChild(c)));
      return { y, y2, R, gi, dots, ih1 };
    }

    function buildB() {
      hostB.replaceChildren();
      const narrow = root.classList.contains(`${PA}-narrow`);
      const w = Math.max(240, Math.floor(hostB.getBoundingClientRect().width));
      const m = { l: 40, r: 20, t: 20, b: 40 };
      const ih = narrow ? 200 : 214, iw = w - m.l - m.r, h = m.t + ih + m.b;
      const svg = d3.select(hostB).append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', w).attr('height', h)
        .attr('role', 'img').attr('aria-label', `Relative error of the mean of N encodings, N from 1 to 4096, log-log. Morse-4d falls as 1 over square root of N; SR levels off at its bias, ${(inp.bias * 100).toFixed(2)} percent.`);
      const g = svg.append('g').attr('transform', `translate(${m.l},${m.t})`);
      const x = d3.scaleLog().domain([1, NMAX]).range([0, iw]);
      const y = d3.scaleLog().domain([6e-4, 0.25]).range([ih, 0]).clamp(true);
      const yt = [1e-3, 1e-2, 1e-1];
      const xt = iw < 300 ? [1, 16, 256, 4096] : [1, 4, 16, 64, 256, 1024, 4096];
      const grid = g.append('g').attr('class', `${PA}-grid`);
      yt.forEach((v) => grid.append('line').attr('x1', 0).attr('x2', iw).attr('y1', y(v)).attr('y2', y(v)));
      yt.forEach((v) => g.append('text').attr('class', `${PA}-num`).attr('x', -8).attr('y', y(v)).attr('dy', '0.32em')
        .attr('text-anchor', 'end').text(v >= 0.01 ? `${Math.round(v * 100)}%` : `${v * 100}%`));
      g.append('line').attr('class', `${PA}-axis`).attr('x1', 0).attr('x2', iw).attr('y1', ih).attr('y2', ih);
      xt.forEach((v) => {
        g.append('line').attr('class', `${PA}-axis`).attr('x1', x(v)).attr('x2', x(v)).attr('y1', ih).attr('y2', ih + 4);
        g.append('text').attr('class', `${PA}-num`).attr('x', x(v)).attr('y', ih + 16).attr('text-anchor', 'middle')
          .text(d3.format(',')(v));
      });
      const xl = g.append('text').attr('class', `${PA}-lab`).attr('x', iw / 2).attr('y', ih + 35).attr('text-anchor', 'middle');
      xl.append('tspan').text('encodings averaged, ');
      xl.append('tspan').attr('class', `${PA}-var`).text('N');
      // ‖(1/N) Σ Qᵢ(x) − x‖ / ‖x‖, with the italic letters spaced off the norm bars
      const yl = g.append('text').attr('class', `${PA}-lab`).attr('x', -m.l).attr('y', -10);
      const part = (t, dx, v) => { const s = yl.append('tspan').text(t); if (dx) s.attr('dx', dx); if (v) s.attr('class', `${PA}-var`); };
      part('‖(1/'); part('N', 0, true); part(') Σ', 0.6); part('Q', 4, true); part('ᵢ', 0.4); part('(', 0.6); part('x', 0, true);
      part(') − ', 0.8); part('x', 0, true); part('‖ / ‖', 1.6); part('x', 0.8, true); part('‖', 1.6);
      // live count, right-aligned on the label line
      const nT = g.append('text').attr('class', `${PA}-count`).attr('x', iw).attr('y', -10).attr('text-anchor', 'end');
      nT.append('tspan').attr('class', `${PA}-var`).text('N');
      const nV = nT.append('tspan').text(' = 0').node();
      const id = `mv-averaging-clip-${Math.random().toString(36).slice(2, 8)}`;
      svg.append('defs').append('clipPath').attr('id', id).append('rect').attr('x', -4).attr('y', -4).attr('width', iw + 8).attr('height', ih + 8);
      const plot = g.append('g').attr('clip-path', `url(#${id})`);
      // 1/sqrt(N) through Morse-4d's one-encoding error; SR's floor is its bias
      const ref = plot.append('path').attr('class', `${PA}-ref`).attr('d', `M${x(1)},${y(inp.e1)}L${x(NMAX)},${y(inp.e1 / Math.sqrt(NMAX))}`);
      const fl = plot.append('line').attr('class', `${PA}-floor`).attr('x1', 0).attr('x2', iw).attr('y1', y(inp.bias)).attr('y2', y(inp.bias));
      const fLab = g.append('text').attr('class', `${PA}-faint`).attr('x', iw).attr('y', y(inp.bias) + 15).attr('text-anchor', 'end');
      // this block's own bias (a 64-value draw, not the bias table's 128-value input). Under the floor, right-aligned;
      // the longest wording whose left end clears Morse-4d's 1/N path (it crosses the floor further left on phones)
      const pct = `${(inp.bias * 100).toFixed(2)}%`;
      const wordings = [['SR bias ', ''], ['', ' bias']];
      for (const [pre, post] of wordings) {
        fLab.selectAll('tspan').remove();
        if (pre) fLab.append('tspan').text(pre);
        fLab.append('tspan').attr('class', `${PA}-num`).style('fill', 'var(--faint)').text(pct);
        fLab.append('tspan').text(post);
        const tw = fLab.node().getComputedTextLength ? fLab.node().getComputedTextLength() : 0;
        const nLeft = x.invert(Math.max(0, iw - tw - 6));
        if (y(inp.e1 / Math.sqrt(nLeft)) - y(inp.bias) >= 28) break;
      }
      void ref; void fl;   // the legend names both reference lines
      const pSR = plot.append('path').attr('class', `${PA}-line ${PA}-sr`).node();
      const pM = plot.append('path').attr('class', `${PA}-line ${PA}-m4`).node();
      const hSR = g.append('circle').attr('class', `${PA}-dot ${PA}-sr`).attr('r', 3.6).style('display', 'none').node();
      const hM = g.append('circle').attr('class', `${PA}-dot ${PA}-m4`).attr('r', 4.2).style('display', 'none').node();
      return { x, y, pSR, pM, hSR, hM, nV };
    }

    function build(animate) {
      const w = Math.floor(root.getBoundingClientRect().width);
      width = w;
      root.classList.toggle(`${PA}-narrow`, w < 730);   // the page's .panels stack at the same width
      A = null;
      B = buildB();
      draw();
    }

    function path(xs, ys, extraN, extraY) {
      let s = '';
      for (let k = 0; k < xs.length; k++) s += (k ? 'L' : 'M') + B.x(xs[k]).toFixed(1) + ',' + B.y(ys[k]).toFixed(1);
      if (extraN && extraN !== xs[xs.length - 1]) s += (s ? 'L' : 'M') + B.x(extraN).toFixed(1) + ',' + B.y(extraY).toFixed(1);
      return s;
    }
    function draw() {
      if (!B) return;
      B.nV.textContent = ` = ${d3.format(',')(N)}`;
      const show = N > 0;
      const base = A ? A.gi * 16 : 0;
      const place = (arr, sums, resid) => {
        for (let k = 0; k < 16; k++) {
          const c = arr[k];
          if (!show) { c.style.display = 'none'; continue; }
          c.style.display = '';
          const mean = sums[base + k] / N;
          if (!resid) { c.setAttribute('cy', A.y(mean / inp.rms)); continue; }
          const r = (mean - inp.x[base + k]) / inp.rms, rc = Math.max(-A.R, Math.min(A.R, r));
          c.setAttribute('cy', A.y2(rc));
          c.classList.toggle(`${PA}-off`, rc !== r);   // open dot: off the magnified scale
        }
      };
      if (A) {
        place(A.dots.sr, sumSR, false); place(A.dots.m4, sumM, false);
        place(A.dots.sr2, sumSR, true); place(A.dots.m42, sumM, true);
      }
      B.pSR.setAttribute('d', show ? path(recN, recSR, N, curSR) : '');
      B.pM.setAttribute('d', show ? path(recN, recM, N, curM) : '');
      [[B.hSR, curSR], [B.hM, curM]].forEach(([c, v]) => {
        c.style.display = show ? '' : 'none';
        if (show) { c.setAttribute('cx', B.x(N)); c.setAttribute('cy', B.y(v)); }
      });
      playBtn.textContent = N >= NMAX ? 'Replay' : want ? 'Pause' : 'Play';
    }

    // ------------------------------------------------ loop
    function frame(ts) {
      raf = 0;
      if (destroyed || !want || !visible) return;
      const dt = last ? Math.min(ts - last, 50) : 1000 / 60;
      last = ts;
      // speed draws per frame, ramped in from 1/3 and growing with N, so each early decade of the log axis
      // takes visible time (the first two decades take about a second instead of 10 frames)
      const rate = Math.min(speed, Math.max(1 / 3, N / 16));
      acc = Math.min(acc + rate * dt / (1000 / 60), 2 * speed);
      // draws owed this frame, within a ~9 ms budget so slow devices keep their frame rate
      const t0 = performance.now();
      while (acc >= 1 && N < NMAX) {
        step(); acc -= 1;
        if ((N & 7) === 0 && performance.now() - t0 > 9) break;
      }
      draw();
      if (N >= NMAX) { want = false; draw(); return; }
      raf = requestAnimationFrame(frame);
    }
    function sync() {
      if (want && visible && N < NMAX) { if (!raf) { last = 0; raf = requestAnimationFrame(frame); } }
      else if (raf) { cancelAnimationFrame(raf); raf = 0; }
      draw();
    }
    // reduced motion / test jump: compute to a target N in slices without drawing the intermediate frames
    function fastForward(target) {
      target = Math.min(NMAX, target || NMAX);
      const token = ++pending;
      const slice = () => {
        if (destroyed || token !== pending) return;
        const end = Math.min(target, N + 256);
        while (N < end) step();
        if (N < target) setTimeout(slice, 0); else draw();
      };
      slice();
    }

    prepare(inp);
    build(false);
    // rebuild on the next frame, outside the observer callback (a rebuild changes the height it observes)
    let rq = 0;
    const ro = new ResizeObserver(() => {
      if (rq) return;
      rq = requestAnimationFrame(() => {
        rq = 0;
        const w = Math.floor(root.getBoundingClientRect().width);
        if (!destroyed && w && w !== width) { width = w; build(false); }
      });
    });
    ro.observe(root);
    // labels are placed by measured text width; measure again once the page's fonts are in
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (!destroyed) build(false); });
    const io = watchVisible(root, (v) => { visible = v; sync(); });
    if (!io) { visible = true; }
    const startN = opts.initialN != null ? Math.max(0, Math.min(NMAX, opts.initialN | 0)) : (reduce ? NMAX : 0);
    if (startN > 0) {
      // synchronous for an explicit jump (tests, screenshots); reduced motion fills in slices
      if (opts.initialN != null) { while (N < startN) step(); draw(); } else fastForward(startN);
    }
    sync();

    return {
      destroy() {
        destroyed = true;
        if (raf) cancelAnimationFrame(raf);
        if (rq) cancelAnimationFrame(rq);
        ro.disconnect();
        if (io) io.disconnect();
        el.replaceChildren();
      },
    };
  };
  MV.averaging.codec = makeCodec;   // exposed for numerical checks only

  // ================================================================ (b) coverage
  const PC = 'mv-coverage';
  const CSS_C = segCss(PC) + `
.${PC}-root { font-family: var(--font-ui); color: var(--ink); min-width: 0; }
.${PC}-top { display: flex; justify-content: center; }
.${PC}-legend { display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 18px; font-size: 12.5px; color: var(--ink); margin: 0 0 12px; }
.${PC}-legend span { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.${PC}-legend i { display: inline-block; width: 12px; height: 12px; border-radius: 2px; border: 1px solid; box-sizing: border-box; }
.${PC}-read { display: grid; grid-template-columns: 168px minmax(0, 560px); justify-content: center; align-items: center;
  column-gap: 18px; margin: 18px 0 16px; }
.${PC}-big { font-family: var(--font-display); font-weight: 500; font-size: 46px; line-height: 1; letter-spacing: -0.02em; text-align: right;
  color: var(--ink); font-variant-numeric: lining-nums tabular-nums; white-space: nowrap; }
.${PC}-big small { font-size: 0.5em; letter-spacing: 0; color: var(--muted); margin-left: 2px; }
.${PC}-rt { display: flex; flex-direction: column; justify-content: center; gap: 3px; min-width: 0; }
.${PC}-r1 { font-size: 13.5px; color: var(--ink); line-height: 1.3; }
.${PC}-r2 { font-size: 12.5px; color: var(--muted); line-height: 1.35; text-wrap: pretty; }
.${PC}-r3 { font-size: 11.5px; color: var(--faint); line-height: 1.35; text-wrap: pretty; }
.${PC}-seg.${PC}-two { display: grid; width: 100%; }
.${PC}-root .${PC}-seg.${PC}-two button { padding-left: 4px; padding-right: 4px; overflow: hidden; text-overflow: ellipsis; }
.${PC}-r3:empty { display: none; }
.${PC}-r3 a { color: inherit; text-decoration: underline; text-decoration-color: var(--rule-strong); text-underline-offset: 2px; }
.${PC}-r3 a:hover { color: var(--muted); }
.${PC}-grid { display: grid; column-gap: 3px; row-gap: 3px; align-items: center; }
.${PC}-narrow .${PC}-grid { column-gap: 1.5px; row-gap: 2px; }
.${PC}-narrow .${PC}-seg button { padding: 6px 8px; }
.${PC}-pass { font-size: 12.5px; color: var(--ink); white-space: nowrap; padding-right: 14px; align-self: center; line-height: 1.25; }
.${PC}-pass small { display: block; font-size: 11.5px; color: var(--faint); }
.${PC}-narrow .${PC}-pass { padding: 6px 0 1px; font-size: 12px; }
.${PC}-row { font-size: 12px; color: var(--muted); white-space: nowrap; padding-right: 10px; }
.${PC}-narrow .${PC}-row { font-size: 11px; padding-right: 6px; }
.${PC}-tick { font-family: var(--font-mono); font-size: 11px; color: var(--faint); text-align: center; line-height: 1;
  font-variant-numeric: tabular-nums; padding-bottom: 3px; white-space: nowrap; overflow: visible; }
.${PC}-tick.${PC}-lab { font-family: var(--font-ui); text-align: left; padding-right: 10px; }
.${PC}-cell { height: 22px; border-radius: 2px; border: 1px solid; box-sizing: border-box; min-width: 0;
  transition: background-color 0.24s cubic-bezier(.65,0,.35,1), border-color 0.24s cubic-bezier(.65,0,.35,1); }
.${PC}-narrow .${PC}-cell { height: 16px; border-radius: 1.5px; }
.${PC}-still .${PC}-cell { transition: none; }
.${PC}-nv { background: var(--morse4); border-color: var(--morse4); }
.${PC}-x4 { background: var(--accent-soft); background: color-mix(in srgb, var(--morse4) 36%, var(--bg)); border-color: var(--morse4); }
.${PC}-mx { background: var(--mxfp8); border-color: var(--faint); }
.${PC}-bf { background: var(--surface-2); border-color: var(--rule-strong); }
.${PC}-nd { background: transparent; border: 1px dashed var(--rule-strong); }
.${PC}-legend i.${PC}-nd { border-style: dashed; border-color: var(--faint); }
.${PC}-gap { height: 6px; }
@media (max-width: 520px) { .${PC}-big { font-size: 38px; } .${PC}-read { grid-template-columns: 128px minmax(0, 1fr); column-gap: 14px; } }`;

  const ROWS = [
    { pass: 0, name: 'attention', short: 'attn' }, { pass: 0, name: 'MLP / experts', short: 'MLP' },
    { pass: 1, name: 'attention', short: 'attn' }, { pass: 1, name: 'MLP / experts', short: 'MLP' },
    { pass: 2, name: 'attention', short: 'attn' }, { pass: 2, name: 'MLP / experts', short: 'MLP' },
  ];
  const PASSES = [
    { name: 'Forward', sub: null, short: 'Forward' },
    { name: 'Backward', sub: 'data gradient (dgrad)', short: 'Backward, data gradient (dgrad)' },
    { name: 'Backward', sub: 'weight gradient (wgrad)', short: 'Backward, weight gradient (wgrad)' },
  ];
  // last 4 of 24 layers = 16.7%: NVIDIA mixed as run here, ~15% humans&, 16.6% Inkling 2 Small, 15% Nemotron 3 Super
  const LAYERS = 24, LAST = 4;
  // row index: 0 attn fwd, 1 MLP fwd, 2 attn dgrad, 3 MLP dgrad, 4 attn wgrad, 5 MLP wgrad; layer 1..24.
  // Cell states: nv NVFP4, mx MXFP8, bf BF16, nd not disclosed. Ordered by 4-bit schematic coverage, the tour's order.
  const RECIPES = [
    { key: 'bf16', label: 'BF16', short: 'BF16', desc: 'Every GEMM in BF16', cell: () => 'bf' },
    { key: 'humans', label: 'humans& NVFP4 RL', short: 'humans&',
      desc: 'NVFP4 forward in routed experts only (Qwen3-30B-A3B); backward, attention, and the last ~15% of layers in BF16',
      src: ['humans&, The 4-bitter Lesson, 2026', 'ref-humans2026'],
      cell: (r, l) => (r === 1 && l <= LAYERS - LAST ? 'nv' : 'bf') },
    { key: 'inkling', label: 'Inkling 2 Small', short: 'Inkling 2',
      desc: 'NVFP4 forward in expert layers only; the rest stays in MXFP8, its baseline, including the backward pass and the last 16.6% of layers',
      src: ['Thinking Machines, End-to-End 4-Bit Training, 2026', 'ref-tm4bit'],
      cell: (r, l) => (r === 1 && l <= LAYERS - LAST ? 'nv' : 'mx') },
    // Cursor, Composer 2 Technical Report (arXiv 2603.24477), Sec. 6.1 Kernels: during RL the MoE forward pass uses an
    // NVFP4 variant and the MoE backward pass MXFP8; Sec. 3.1: continued pretraining in MXFP8. Attention and dense layers
    // are not described, so they are drawn as not disclosed
    { key: 'composer', label: 'Composer 2', short: 'Composer',
      desc: 'During RL: NVFP4 in the expert forward pass and MXFP8 in the expert backward pass; attention not disclosed; pretraining in MXFP8',
      src: ['Cursor, Composer 2 Technical Report, Sec. 6.1, 2026', 'ref-composer2'],
      cell: (r) => (r === 1 ? 'nv' : r === 3 || r === 5 ? 'mx' : 'nd') },
    { key: 'nemotron', label: 'Nemotron 3 Super', short: 'Nemotron',
      desc: 'NVFP4 forward and backward in experts; attention and the last 15% of layers in BF16',
      src: ['NVIDIA, Nemotron 3 Super, Table 3, 2026', 'ref-nemotron3super'],
      cell: (r, l) => (r % 2 === 1 && l <= LAYERS - LAST ? 'nv' : 'bf') },
    { key: 'nemotron-ultra', label: 'Nemotron 3 Ultra', short: 'Ultra',
      desc: 'NVFP4 forward and backward in experts; attention and the last 15% of layers in BF16',
      src: ['NVIDIA, Nemotron 3 Ultra Technical Report, 2026', 'ref-nemotron3ultra'],
      cell: (r, l) => (r % 2 === 1 && l <= LAYERS - LAST ? 'nv' : 'bf') },
    { key: 'nvidia', label: 'NVIDIA NVFP4 recipe (2025)', short: 'NVIDIA 2025',
      desc: 'Foundational NVFP4 forward and backward recipe; keeps about 15% of layers in BF16 for stability at 10T-token scale',
      src: ['NVIDIA, Pretraining Large Language Models with NVFP4, 2025', 'ref-nvidia2025'],
      cell: (r, l) => (l > LAYERS - LAST ? 'bf' : 'nv') },
    { key: 'morse', label: 'Morse', short: 'Morse', desc: 'NVFP4 forward and backward in every layer', cell: () => 'nv' },
  ];
  const STATE_NAME = { nv: 'NVFP4', mx: 'MXFP8', bf: 'BF16', nd: 'not disclosed' };
  const FOUR = { nv: true };   // 4-bit states
  const pctOf = (rec) => {
    let k = 0;
    for (let r = 0; r < ROWS.length; r++) for (let l = 1; l <= LAYERS; l++) if (FOUR[rec.cell(r, l)]) k++;
    return (100 * k) / (ROWS.length * LAYERS);
  };
  const hasNd = (rec) => {
    for (let r = 0; r < ROWS.length; r++) for (let l = 1; l <= LAYERS; l++) if (rec.cell(r, l) === 'nd') return true;
    return false;
  };
  const fmtPct = (v) => { const s = (Math.round(v * 10) / 10).toFixed(1); return s.endsWith('.0') ? s.slice(0, -2) : s; };

  MV.coverage = function (el, opts) {
    opts = opts || {};
    if (!el) return { destroy() {} };
    injectStyle('mv-style-coverage', CSS_C);
    const d3 = window.d3;
    const reduce = reducedMotion();
    const syncTableId = el.dataset.syncTable || null;
    const syncTable = syncTableId ? document.getElementById(syncTableId) : null;
    const syncRows = syncTable ? [...syncTable.querySelectorAll('tbody tr[data-recipe]')] : [];
    // When embedded under Table 1, default cleanly to Morse with no auto-tour so rows stay steady until clicked.
    let auto = !syncTable && opts.autoplay !== false && !reduce && opts.recipe == null;
    let cur = RECIPES.find((r) => r.key === (opts.recipe || el.dataset.defaultRecipe))
      || RECIPES.find((r) => r.key === (syncTable ? 'morse' : (auto ? 'bf16' : 'nvidia')));
    let shownPct = pctOf(cur), touched = false, destroyed = false, timer = 0, tourAt = auto ? 0 : -1, visible = false;

    el.replaceChildren();
    const root = make('div', `${PC}-root`, el);
    root.setAttribute('role', 'region');
    root.setAttribute('aria-label', 'Which linear-layer GEMMs run in 4 bits, per training recipe, for an illustrative 24-layer transformer');
    let sg = null;
    let syncedTitle = null;
    let bf16Btn = null;
    if (syncTable) {
      const head = make('div', 'embedded-cov-head', root);
      const labelSpan = make('span', 'rev', head);
      labelSpan.append('24-layer transformer view — showing ');
      syncedTitle = make('b', '', labelSpan, cur.label);
      labelSpan.append(' (click any row in the table above to switch)');
      bf16Btn = make('button', 'cov-bf16-btn rev', head, 'Compare: BF16 baseline');
      bf16Btn.type = 'button';
      bf16Btn.setAttribute('aria-pressed', 'false');
      bf16Btn.addEventListener('click', () => {
        touched = true; stopTour();
        pick(cur.key === 'bf16' ? 'morse' : 'bf16', true);
      });
      syncRows.forEach((tr) => {
        tr.tabIndex = 0;
        const choose = () => { touched = true; stopTour(); pick(tr.dataset.recipe, true); };
        tr.addEventListener('click', (ev) => {
          if (ev.target && ev.target.closest('a')) return;
          choose();
        });
        tr.addEventListener('keydown', (ev) => {
          if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); choose(); }
        });
      });
    } else {
      const top = make('div', `${PC}-top`, root);
      sg = seg(top, `${PC}-seg`, 'Recipe', RECIPES.map((r) => ({ key: r.key, label: r.label })), (key) => {
        touched = true; stopTour();
        pick(key, true);
      });
      sg.buttons.forEach((b, i) => { if (RECIPES[i].src) b.title = RECIPES[i].src[0]; });
    }
    const read = make('div', `${PC}-read`, root);
    const big = make('div', `${PC}-big`, read);
    const rt = make('div', `${PC}-rt`, read);
    const r1 = make('div', `${PC}-r1`, rt);
    const r2 = make('div', `${PC}-r2`, rt);
    const r3 = make('div', `${PC}-r3`, rt);
    const legend = make('div', `${PC}-legend`, root);
    legend.setAttribute('aria-hidden', 'true');
    legend.innerHTML = ['nv', 'mx', 'bf', 'nd'].map((s) => `<span><i class="${PC}-${s}"></i>${STATE_NAME[s]}</span>`).join('');
    const live = make('div', '', root);
    live.setAttribute('aria-live', 'polite');
    live.style.cssText = 'position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;';
    const grid = make('div', `${PC}-grid`, root);
    grid.setAttribute('role', 'img');

    const cells = [];   // [row][layer-1]
    let mode = '';
    function layoutGrid(force) {
      const w = Math.floor(root.getBoundingClientRect().width) || 800;
      const narrow = w < 600;
      const next = narrow ? 'narrow' : 'wide';
      root.classList.toggle(`${PC}-narrow`, narrow);
      fitButtons();
      if (force || w !== readW) fitRead(w);
      if (!force && next === mode) { setTicks(w); return; }
      mode = next;
      grid.classList.add(`${PC}-still`);
      grid.replaceChildren();
      cells.length = 0;
      const lc = narrow ? 1 : 2;   // label columns
      grid.style.gridTemplateColumns = `${narrow ? 'max-content' : 'max-content max-content'} repeat(${LAYERS}, minmax(0, 1fr))`;
      let row = 1;
      const put = (n, r, c0, c1) => { n.style.gridRow = String(r); n.style.gridColumn = `${c0} / ${c1}`; grid.appendChild(n); return n; };
      // layer ticks
      put(make('div', `${PC}-tick ${PC}-lab`, null, 'layer'), row, 1, lc + 1);
      const ticks = [];
      for (let l = 1; l <= LAYERS; l++) ticks.push(put(make('div', `${PC}-tick`, null, String(l)), row, lc + l, lc + l + 1));
      grid._ticks = ticks;
      row++;
      PASSES.forEach((p, pi) => {
        if (narrow) {
          const h = put(make('div', `${PC}-pass`), row, 1, -1);
          h.textContent = p.short;
          row++;
        } else if (pi > 0) {
          put(make('div', `${PC}-gap`), row, 1, -1);
          row++;
        }
        const r0 = row;
        ROWS.forEach((rw, ri) => {
          if (rw.pass !== pi) return;
          const lab = make('div', `${PC}-row`, null, narrow ? rw.short : rw.name);
          put(lab, row, lc, lc + 1);
          cells[ri] = [];
          for (let l = 1; l <= LAYERS; l++) {
            const c = put(make('div', `${PC}-cell`), row, lc + l, lc + l + 1);
            c.style.transitionDelay = `${(l - 1) * 13 + (ri % 2) * 18 + pi * 22}ms`;
            cells[ri][l - 1] = c;
          }
          row++;
        });
        if (!narrow) {
          const pl = make('div', `${PC}-pass`);
          pl.innerHTML = p.sub ? `${p.name}<small>${p.sub}</small>` : p.name;
          put(pl, `${r0} / ${row}`, 1, 2);
        }
      });
      paint();
      setTicks(w);
      void grid.offsetWidth;   // commit without transitions, then re-enable them
      requestAnimationFrame(() => grid.classList.remove(`${PC}-still`));
    }
    // full recipe names when they fit on one line, else the short names; short names that still wrap split evenly
    // over two rows (4 + 3), so no button is left alone on a row
    function fitButtons() {
      if (!sg) return;
      const bs = sg.buttons, n = bs.length, g = sg.el;
      const oneRow = () => bs.every((b) => b.offsetTop === bs[0].offsetTop);
      g.classList.remove(`${PC}-two`);
      g.style.gridTemplateColumns = '';
      bs.forEach((b, i) => { b.style.gridColumn = ''; b.textContent = RECIPES[i].label; });
      if (oneRow()) return;
      bs.forEach((b, i) => { b.textContent = RECIPES[i].short; });
      if (oneRow()) return;
      const k = Math.ceil(n / 2);
      g.classList.add(`${PC}-two`);
      g.style.gridTemplateColumns = `repeat(${k * (n - k)}, minmax(0, 1fr))`;
      bs.forEach((b, i) => { b.style.gridColumn = `span ${i < k ? n - k : k}`; });
    }
    function setTicks(w) {
      const ticks = grid._ticks || [];
      const cellW = ticks.length ? ticks[0].getBoundingClientRect().width : w / 30;
      const show = cellW >= 17 ? null : cellW >= 9 ? [1, 6, 12, 18, 24] : [1, 12, 24];
      ticks.forEach((t, i) => { t.style.visibility = !show || show.includes(i + 1) ? 'visible' : 'hidden'; });
    }
    function paint() {
      for (let r = 0; r < ROWS.length; r++) {
        for (let l = 1; l <= LAYERS; l++) {
          const c = cells[r] && cells[r][l - 1];
          if (!c) continue;
          const s = cur.cell(r, l);
          c.className = `${PC}-cell ${PC}-${s}`;
        }
      }
      const counts = { nv: 0, mx: 0, bf: 0, nd: 0 };
      for (let r = 0; r < ROWS.length; r++) for (let l = 1; l <= LAYERS; l++) counts[cur.cell(r, l)]++;
      const parts = Object.keys(counts).filter((s) => counts[s]).map((s) => `${counts[s]} ${STATE_NAME[s]}`).join(', ');
      const pre = hasNd(cur) ? '≥' : '';
      grid.setAttribute('aria-label', `${cur.label}: ${pre}${fmtPct(pctOf(cur))}% of 144 schematic GEMM slots in NVFP4 (${parts}). ${cur.desc}.` +
        (cur.src ? ` Source: ${cur.src[0]}.` : ''));
    }
    function setBig(v, pre) { shownPct = v; big.innerHTML = `${pre || ''}${fmtPct(v)}<small>%</small>`; }
    function setText(rec) {
      r1.textContent = hasNd(rec)
        ? 'of schematic GEMM slots confirmed in NVFP4 (attention undisclosed)'
        : 'of schematic GEMM slots in NVFP4';
      r2.textContent = rec.desc;
      r3.replaceChildren();
      if (rec.src) {
        r3.append('Source: ');
        const a = make('a', '', r3, rec.src[0]);
        a.href = `#${rec.src[1]}`;
      }
    }
    // the readout keeps the height of its tallest recipe at this width, so the grid never jumps during the tour
    let readW = -1;
    function fitRead(w) {
      readW = w;
      rt.style.minHeight = '';
      let h = 0;
      RECIPES.forEach((rec) => { setText(rec); h = Math.max(h, rt.offsetHeight); });
      setText(cur);
      rt.style.minHeight = `${h}px`;
    }
    function pick(key, animate) {
      cur = RECIPES.find((r) => r.key === key) || cur;
      if (sg) sg.set(cur.key);
      if (syncTable) {
        syncRows.forEach((tr) => tr.classList.toggle('is-picked', tr.dataset.recipe === cur.key));
        if (syncedTitle) syncedTitle.textContent = cur.label;
        if (bf16Btn) bf16Btn.setAttribute('aria-pressed', String(cur.key === 'bf16'));
      }
      setText(cur);
      paint();
      const to = pctOf(cur), from = shownPct, pre = hasNd(cur) ? '≥' : '';
      live.textContent = `${cur.label}: ${pre}${fmtPct(to)}% of schematic GEMM slots in NVFP4`;
      if (animate && !reduce && d3 && from !== to) {
        d3.select(big).interrupt().transition().duration(560).ease(d3.easeCubicInOut)
          .tween('text', () => { const i = d3.interpolateNumber(from, to); return (t) => setBig(i(t), pre); });
      } else { if (d3) d3.select(big).interrupt(); setBig(to, pre); }
    }
    // one guided pass through the recipes while visible, in order of 4-bit coverage, until the viewer picks one; ends on Morse
    const TOUR = RECIPES.map((r) => r.key);
    function stopTour() { auto = false; if (timer) clearTimeout(timer); timer = 0; }
    function tourStep() {
      timer = 0;
      if (!auto || destroyed || !visible) return;
      tourAt++;
      if (tourAt >= TOUR.length) { auto = false; return; }
      pick(TOUR[tourAt], true);
      if (tourAt < TOUR.length - 1) timer = setTimeout(tourStep, tourAt === 0 ? 1500 : 2300);
      else auto = false;
    }
    function syncTour() {
      if (!auto || touched) return;
      if (visible && !timer) timer = setTimeout(tourStep, tourAt < 0 ? 700 : 1200);
      else if (!visible && timer) { clearTimeout(timer); timer = 0; }
    }

    layoutGrid(true);
    pick(cur.key, false);
    // lay out on the next frame, outside the observer callback (a relayout changes the height it observes)
    let rq = 0;
    const ro = new ResizeObserver(() => { if (!rq) rq = requestAnimationFrame(() => { rq = 0; if (!destroyed) layoutGrid(false); }); });
    ro.observe(root);
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (!destroyed) { fitButtons(); fitRead(readW); } });
    const io = watchVisible(root, (v) => { visible = v; syncTour(); });
    // a theme switch recolors the cells at once (their color transitions are for recipe sweeps only)
    const instant = () => {
      grid.classList.add(`${PC}-still`);
      void grid.offsetWidth;
      requestAnimationFrame(() => requestAnimationFrame(() => { if (!destroyed) grid.classList.remove(`${PC}-still`); }));
    };
    const mo = new MutationObserver(instant);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    const mq = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
    if (mq) { if (mq.addEventListener) mq.addEventListener('change', instant); else if (mq.addListener) mq.addListener(instant); }

    return {
      destroy() {
        destroyed = true;
        stopTour();
        if (rq) cancelAnimationFrame(rq);
        ro.disconnect();
        if (io) io.disconnect();
        mo.disconnect();
        if (mq) { if (mq.removeEventListener) mq.removeEventListener('change', instant); else if (mq.removeListener) mq.removeListener(instant); }
        if (d3) d3.select(big).interrupt();
        el.replaceChildren();
      },
    };
  };
})();
