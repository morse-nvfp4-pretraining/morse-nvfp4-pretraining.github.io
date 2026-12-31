/* Morse blog, hero: one block of an actual gradient through the Morse-4d backward encoder, in 3D (three.js r128).
   Mount: MorseViz.hero3d(el[, { time, autoplay }]). Values come from MORSE_DATA.actualGroup.block64 (64 BF16 values,
   4 groups of 16) and are drawn divided by the block RMS (the axis reads "value"). One encoding runs in four steps;
   the averaging of many encodings afterwards (unbiasedness) is set apart from them. The encoder below mirrors
   nvfp4_benchmark/morse.py (quantize, _steps, _round_m3): Haar(64) rotation, scale dither 2^-u, best of four E4M3
   microscales per group, E2M1 round-to-nearest (ties to the even code, saturating at 6), decode 2^u / c and the inverse rotation. */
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
  const DRAWS = 256, EARLY = 8; // the first EARLY draws are made at once (they choose the value the averaging follows)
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
      // per group: the four candidate microscales in displayed (stretched) units, their codes, and the squared error
      // that picks one (err: as the encoder computes it; errD: the same in displayed units, err 2^-2u / rms^2)
      groups: d0.groups.map((G) => ({ best: G.best, s: G.cands.map((C) => C.s / rms), q: G.cands.map((C) => C.q),
        err: G.cands.map((C) => C.err), errD: G.cands.map((C) => (C.err * d0.invBase * d0.invBase) / (rms * rms)) })),
      means: new Float32Array(DRAWS * n), relErr: new Float64Array(DRAWS), drawErr2: new Float64Array(DRAWS), ready: 0,
    };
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
    S.more(EARLY - 1);
    let mz = 0, my = 0, imax = 0;
    for (let i = 0; i < n; i++) {
      if (Math.abs(S.z[i]) > mz) { mz = Math.abs(S.z[i]); imax = i; }
      my = Math.max(my, Math.abs(S.y[i]));
    }
    S.maxZ = mz; S.maxY = my; S.imax = imax;
    // error of this encoding, ||z_hat - z|| / ||z||, the averaging's N = 1
    S.drawRel = Math.sqrt(S.drawErr2[0]);
    // the group the Round step walks through: the one nearest the viewer whose pick is not the nominal microscale
    // (step 0, candidate 1), else group 1
    S.hg = 0;
    for (let r = 3; r >= 0; r--) if (S.groups[r].best !== 1) { S.hg = r; break; }
    // the value the averaging closes in on: in the front group (nothing stands before it), positive and clearly
    // above the floor, the one furthest from its input over the first four running means
    let zi = -1, far = -1;
    for (let pass = 0; pass < 2 && zi < 0; pass++) {
      for (let i = 48; i < 64; i++) {
        if (S.z[i] <= (pass ? 0 : 0.25)) continue;
        let d = 0;
        for (let k = 0; k < 4; k++) d += Math.abs(S.means[k * n + i] - S.z[i]);
        if (d > far) { far = d; zi = i; }
      }
    }
    if (zi < 0) zi = 48;
    S.zi = zi;
    let top = Math.abs(S.z[zi]);
    for (let k = 0; k < EARLY; k++) top = Math.max(top, Math.abs(S.means[k * n + zi]));
    S.zTop = top * Math.sign(S.z[zi] || 1);
    return S;
  }

  // ================================================================ timeline (seconds)
  // Phases 0-3 are one Morse-4d encoding; phase 4, after a dimmed break, averages many encodings (unbiasedness).
  const LOOP = 30;
  const PH = [0, 4.6, 7.4, 16.2, 20.6, LOOP]; // phase starts
  const REP = [3.9, 6.9, 15.9, 20.3, 27.7]; // representative still frame of each phase
  const ROT_IN = [0.9, 3.7], STRETCH = [5.0, 6.6];
  // Round: one group tries its four microscales in turn (its bars snap to each FP4 grid), keeps the lowest squared
  // error, then every group settles to its own pick
  const FOCUS = [7.4, 7.9], CAND_AT = [8.0, 9.45, 10.9, 12.35], MOVE = 0.45, PICK_AT = 13.8;
  const SETTLE = 14.7, SNAP_COL = 0.03, SNAP_DUR = 0.6;
  const BACK_SCALE = [16.5, 17.4], GHOST_IN = [17.2, 17.9], ROT_OUT = [17.6, 19.9];
  // Unbiasedness: a break, the view closes in on one value, N grows 1 to 256, the view opens again, back to the input
  const DIP = [20.6, 20.85, 21.05, 21.45], ZOOM_IN = [21.25, 22.45], SPARK_IN = [22.1, 22.6], AVG = [22.7, 27.4];
  const ZOOM_OUT = [28.0, 28.8], RESET = [29.0, 29.8];
  const SWAY_PERIOD = 56;
  const STEPS = [
    { short: 'Rotate', label: 'Rotate' },
    { short: 'Rescale', label: 'Random rescaling' },
    { short: 'Round', label: 'Round: best of 4 microscales' },
    { short: 'Rotate back', label: 'Rotate back' },
    { short: 'Average', label: 'Unbiasedness: average many encodings' },
  ];
  const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
  const ease = (v) => { v = clamp01(v); return v < 0.5 ? 4 * v * v * v : 1 - Math.pow(-2 * v + 2, 3) / 2; };
  const seg = (t, a, b) => ease((t - a) / (b - a));
  const phaseOf = (t) => { for (let p = 4; p >= 0; p--) if (t >= PH[p]) return p; return 0; };
  const dimAt = (t) => (t < DIP[0] || t >= DIP[3] ? 0 : t < DIP[1] ? seg(t, DIP[0], DIP[1]) : t < DIP[2] ? 1 : 1 - seg(t, DIP[2], DIP[3]));
  // draws averaged at time t: N doubles at a steady pace that eases off toward the last draws
  const drawsAt = (t) => Math.pow(2, 8 * (1 - Math.pow(1 - clamp01((t - AVG[0]) / (AVG[1] - AVG[0])), 1.3)));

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
.${P}nav { position: relative; display: flex; justify-content: center; align-items: flex-end; gap: 10px; margin: 0 0 6px; }
.${P}groups { display: flex; align-items: flex-end; gap: 0 30px; min-width: 0; }
.${P}grp { display: flex; flex-direction: column; align-items: stretch; gap: 6px; min-width: 0; }
.${P}cap { display: flex; align-items: center; gap: 7px; font-size: 12px; line-height: 1.2; color: var(--faint); white-space: nowrap; }
.${P}cap::before, .${P}cap::after { content: ""; flex: 1 1 0; min-width: 6px; border-top: 1px solid var(--rule-strong); }
.${P}cg .${P}cap { justify-content: center; }
.${P}cg .${P}cap::before, .${P}cg .${P}cap::after { content: none; }
.${P}cap .${P}sh { display: none; }
.${P}seg { display: inline-flex; align-self: center; border: 1px solid var(--rule-strong); border-radius: 4px; overflow: hidden; background: var(--bg); }
.${P}seg button, .${P}chk, .${P}play { appearance: none; border: 0; background: transparent; color: var(--muted); font-family: var(--font-ui);
  font-size: 12.5px; line-height: 1.2; min-height: 32px; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.${P}seg button { padding: 6px 12px; }
.${P}seg button + button { border-left: 1px solid var(--rule-strong); }
.${P}seg button[aria-pressed="true"] { background: var(--surface-2); color: var(--ink); }
.${P}seg button:hover:not([aria-pressed="true"]), .${P}chk:hover:not([aria-pressed="true"]) { background: var(--surface); color: var(--ink); }
.${P}seg .${P}no { font-family: var(--font-mono); font-size: 11.5px; color: var(--faint); }
.${P}seg button[aria-pressed="true"] .${P}no { color: var(--muted); }
.${P}chk { align-self: center; padding: 6px 14px; border: 1px dashed var(--rule-strong); border-radius: 4px; }
.${P}chk[aria-pressed="true"] { background: var(--surface-2); color: var(--ink); }
.${P}play { position: absolute; right: 0; bottom: 0; justify-content: center; width: 32px; padding: 0; border: 1px solid transparent;
  border-radius: 4px; color: var(--faint); }
.${P}play:hover { color: var(--ink); border-color: var(--rule-strong); }
.${P}play svg { width: 10px; height: 10px; display: block; fill: currentColor; }
.${P}stage { position: relative; height: 390px; min-width: 0; overflow: hidden; touch-action: pan-y; cursor: grab; outline-offset: 2px; }
.${P}stage.${P}drag { cursor: grabbing; }
.${P}stage canvas { display: block; width: 100%; height: 100%; }
.${P}labels { position: absolute; inset: 0; pointer-events: none; overflow: hidden; }
.${P}lab { position: absolute; left: 0; top: 0; white-space: nowrap; font-family: var(--font-mono); font-size: 11px;
  line-height: 1; color: var(--faint); will-change: transform; transition: opacity 0.25s ease; }
.${P}lab.${P}ui { font-family: var(--font-ui); font-size: 11.5px; color: var(--muted); }
.${P}lab.${P}hl { color: var(--ink); }
.${P}lab.${P}zl { font-family: var(--font-ui); font-size: 12px; color: var(--muted); transition: none;
  text-shadow: 0 0 2px var(--bg), 0 0 4px var(--bg), 0 0 7px var(--bg); }
.${P}zl b { font-family: var(--font-mono); font-weight: 500; color: var(--ink); }
.${P}zl.${P}za b { color: var(--morse4); }
.${P}spk { position: absolute; top: 8px; right: 8px; pointer-events: none; }
.${P}spk::before { content: ""; position: absolute; inset: 0; background: var(--bg); opacity: 0.9; border: 1px solid var(--rule-strong); border-radius: 4px; }
.${P}spk svg { position: relative; display: block; overflow: visible; }
.${P}spk text { font-family: var(--font-mono); font-size: 10.5px; fill: var(--faint); }
.${P}spk .${P}sl { font-family: var(--font-ui); font-size: 11.5px; fill: var(--muted); }
.${P}spk .${P}sv { font-family: var(--font-mono); font-size: 12px; fill: var(--ink); }
.${P}spk .${P}mi { font-family: var(--font-math, var(--font-display)); font-style: italic; font-size: 13px; fill: var(--muted); }
.${P}line { display: flex; flex-wrap: wrap; justify-content: center; align-content: flex-start; align-items: baseline; gap: 4px 18px; margin: 20px auto 8px;
  max-width: 760px; text-align: center; line-height: 1.35; transition: opacity 0.24s ease; }
.${P}line.${P}out { opacity: 0; }
.${P}br { flex-basis: 100%; height: 0; }
.${P}nm { font-size: 16px; font-weight: 600; color: var(--ink); }
.${P}eq { font-family: var(--font-math, var(--font-display)); font-size: 22px; color: var(--ink); }
.${P}eq i, .${P}x i, .${P}tl i { font-family: var(--font-math, var(--font-display)); font-style: italic; }
.${P}eq sup { font-size: 0.7em; line-height: 0; }
.${P}up { font-style: normal; }
.${P}hat { position: relative; display: inline-block; }
.${P}hat > span { position: absolute; left: 0; right: 0; top: 0; text-align: center; font-style: normal; line-height: inherit;
  transform: translateX(0.12em); pointer-events: none; }
.${P}x { font-size: 14.5px; color: var(--muted); }
.${P}x i { font-size: 17px; }
.${P}eq .${P}tx { font-family: var(--font-ui); font-size: 16px; }
.${P}x b { font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; }
.${P}x b.${P}nv { display: inline-block; text-align: left; }
.${P}tbl { display: inline-grid; grid-template-columns: auto repeat(4, auto); align-items: baseline; margin-top: 3px; }
.${P}tl { font-size: 13.5px; color: var(--muted); text-align: right; padding-right: 10px; white-space: nowrap; }
.${P}tl i { font-size: 16px; }
.${P}tv { font-family: var(--font-mono); font-size: 14px; color: var(--ink); text-align: right; min-width: 6ch; padding: 1px 7px;
  font-variant-numeric: tabular-nums; white-space: nowrap; box-sizing: content-box; }
.${P}ts { border-radius: 3px 3px 0 0; padding-top: 2px; }
.${P}te { border-radius: 0 0 3px 3px; padding-bottom: 2px; }
.${P}tv.${P}em, .${P}tv.${P}off { color: var(--faint); }
.${P}tv.${P}cur { background: var(--surface-2); }
.${P}tv.${P}pk { background: var(--surface-2); color: var(--morse4); font-weight: 600; }
.${P}tt { font-size: 12.5px; line-height: 1.3; color: var(--faint); text-align: right; padding: 1px 7px 0; min-height: 1.3em; white-space: nowrap; }
.${P}tt.${P}pk { color: var(--morse4); font-weight: 600; }
.${P}legend { display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 18px; font-size: 12px; color: var(--muted); margin-top: 12px; align-items: center; }
.${P}legend span { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.${P}legend i { display: inline-block; width: 10px; height: 10px; border-radius: 1px; background: var(--c); }
.${P}legend i.${P}o { background: transparent; box-shadow: inset 0 0 0 1.5px var(--c); }
.${P}legend i.${P}ln { height: 0; width: 16px; border-top: 1.5px solid var(--c); border-radius: 0; background: none; }
.${P}legend em { font-family: var(--font-math, var(--font-display)); font-size: 14px; }
.${P}compact .${P}nav { gap: 8px; }
.${P}compact .${P}groups { gap: 0 14px; }
.${P}compact .${P}seg button { padding: 6px 11px; }
.${P}compact .${P}seg .${P}lbl { display: none; }
.${P}compact .${P}seg .${P}no { color: var(--muted); }
.${P}compact .${P}seg button[aria-pressed="true"] .${P}no { color: var(--ink); }
.${P}compact .${P}cap .${P}lg { display: none; }
.${P}compact .${P}cap .${P}sh { display: inline; }
.${P}compact .${P}chk { padding: 6px 11px; }
.${P}compact .${P}play { position: static; flex: none; }
.${P}compact .${P}line { gap: 3px 12px; margin-top: 16px; }
.${P}compact .${P}nm { font-size: 15px; }
.${P}compact .${P}eq { font-size: 20px; }
.${P}compact .${P}eq .${P}tx { font-size: 15px; }
.${P}compact .${P}x { font-size: 13.5px; }
.${P}compact .${P}tl { font-size: 12.5px; padding-right: 6px; }
.${P}compact .${P}tv { font-size: 12.5px; padding: 1px 5px; }
.${P}compact .${P}tv { font-size: 12px; padding: 1px 5px; }
.${P}compact .${P}tt { font-size: 11px; padding: 1px 5px 0; }
.${P}compact .${P}cap { justify-content: center; }
.${P}compact .${P}cap::before, .${P}compact .${P}cap::after { content: none; }
.${P}compact .${P}spk .${P}sl { font-size: 11px; }
.${P}compact .${P}zl { font-size: 11.5px; }
.${P}compact .${P}legend { gap: 5px 14px; }
.${P}fallback svg { display: block; width: 100%; height: auto; overflow: visible; }
.${P}fallback text { font-family: var(--font-ui); font-size: 11.5px; fill: var(--muted); }
.${P}fallback .${P}num { font-family: var(--font-mono); font-size: 11px; fill: var(--faint); }
@media (prefers-reduced-motion: reduce) { .${P}line, .${P}lab { transition: none; } }
`;
    document.head.appendChild(st);
  }

  // ================================================================ helpers
  const fmt = (v, d) => (v < 0 ? MINUS : '') + Math.abs(v).toFixed(d);
  const pct = (v) => (100 * v).toPrecision(2) + '%';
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
      bf16: get('--bf16', '#0b0b0b'), mseden: get('--mseden', '#c65f3c'),
    };
  }
  // math typography for the step line: italic letters, hats, upright transpose
  const I = (s) => `<i>${s}</i>`;
  const HAT = (s) => `<span class="${P}hat"><i>${s}</i><span aria-hidden="true">ˆ</span></span>`;
  function lineHTML(p, S, compact) {
    const eq = (s) => `<span class="${P}eq">${s}</span>`, nm = (s) => `<span class="${P}nm">${s}</span>`;
    if (p === 0) return nm('Rotate') + eq(`${I('y')} = ${I('z')}${I('R')}`) +
      `<span class="${P}br"></span><span class="${P}x rev">A random rotation spreads outlier bars evenly across all 64 values.</span>`;
    if (p === 1) return `<span class="${P}nm rev">Rescale</span>` + eq(`${I('y')} ← 2<sup>${MINUS}${I('u')}</sup>&thinsp;${I('y')}`) +
      `<span class="${P}br"></span><span class="${P}x rev">Dividing by a random number between 1 and 2 ensures every block sits on the scale grid the same way on average.</span>`;
    if (p === 2) {
      // the walked group's four candidates: microscale and squared error, filled in as each is tested
      const cells = (cls) => [0, 1, 2, 3].map((k) => `<span class="${cls}" data-k="${k}"></span>`).join('');
      return nm('Round') + eq(`${HAT('y')}<span class="${P}tx">: best of 4 microscales</span>`) +
        `<span class="${P}x rev">Each 16-value group tests 4 scales and picks the one with the lowest rounding error.</span>` + `<span class="${P}br"></span>` +
        `<span class="${P}tbl">` +
        `<span class="${P}tl">microscale ${I('s')} (E4M3)</span>${cells(`${P}tv ${P}ts`)}` +
        `<span class="${P}tl">squared error</span>${cells(`${P}tv ${P}te`)}` +
        `<span></span>${cells(`${P}tt`)}</span>`;
    }
    if (p === 3) return nm('Rotate back') + eq(`${HAT('z')} = 2<sup>${I('u')}</sup>&thinsp;${HAT('y')}&thinsp;${I('R')}<sup class="${P}up">T</sup> / ${I('c')}`) +
      `<span class="${P}br"></span><span class="${P}x rev">Undoing the rotation and dividing by one fixed number c ≈ 0.991 removes the small shrinkage from rounding.</span>`;
    return nm('Unbiasedness') + eq(`<span class="${P}tx">average of </span>${I('N')}<span class="${P}tx"> encodings</span>`) +
      `<span class="${P}x">${I('N')} = <b class="${P}nv"></b></span>` +
      `<span class="${P}br"></span><span class="${P}x rev">Each draw uses a fresh rotation and rescale on the same input, so their average converges to the exact value.</span>`;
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
    root.setAttribute('aria-label', 'One Morse-4d encoding of a block of an actual gradient: rotate, stretch, round with the best of four microscales, rotate back; then, set apart, the average of many encodings converging to the input (unbiasedness)');
    el.appendChild(root);

    let webgl = false;
    if (window.THREE) {
      try {
        const c = document.createElement('canvas'), gl = c.getContext('webgl') || c.getContext('experimental-webgl');
        webgl = !!gl;
        // release the probe context at once (browsers cap live WebGL contexts per page)
        const lose = gl && gl.getExtension('WEBGL_lose_context');
        if (lose) lose.loseContext();
      } catch (e) { webgl = false; }
    }
    if (!webgl) return fallback(root, S);
    try {
      return scene3d(root, S, opts, reduced);
    } catch (e) {
      // a context that cannot be created after all (blocked GPU, context limit): the static frame instead
      root.textContent = '';
      return fallback(root, S);
    }
  };

  // ================================================================ static fallback: one encoding against the input
  function fallback(root, S) {
    root.classList.add(P + 'fallback');
    const NS = 'http://www.w3.org/2000/svg';
    const wrap = h('div');
    wrap.setAttribute('role', 'img');
    wrap.setAttribute('aria-label', 'One Morse-4d encoding of an actual gradient block, decoded, against the input values');
    root.appendChild(wrap);
    const legend = h('div', P + 'legend', `<span><i style="--c:var(--morse4)"></i>Morse-4d, one encoding</span><span><i class="${P}o" style="--c:var(--bf16)"></i>input</span>`);
    root.appendChild(legend);
    const draw = () => {
      const w = Math.max(300, Math.floor(root.getBoundingClientRect().width));
      const lim = Math.max(3.3, S.maxZ * 1.06), rowH = w < 560 ? 64 : 84, gap = 22, top = 24, left = 30, iw = w - left - 4;
      const H = top + 4 * rowH + 3 * gap + 4;
      const svg = document.createElementNS(NS, 'svg');
      svg.setAttribute('viewBox', `0 0 ${w} ${H}`);
      const add = (tag, at, text) => { const e = document.createElementNS(NS, tag); for (const k in at) e.setAttribute(k, at[k]); if (text != null) e.textContent = text; svg.appendChild(e); return e; };
      add('text', { x: 0, y: 11 }, 'value');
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
  function scene3d(root, S, opts, reduced) {
    const T3 = window.THREE;
    const N = 64, PITCH = 1, ROW = 1.45, BAR = 0.44;
    let HS = 1; // world height per unit of value (taller on phones, where the field is narrow)
    const colX = (c) => (c - 7.5) * PITCH, rowZ = (r) => (r - 1.5) * ROW;
    const LEVELS = [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6];

    // ---------------------------------------------------------------- DOM
    // step indicator: the four encoder steps grouped as one encoding, the averaging set apart with its own style
    const nav = h('div', P + 'nav');
    const groups = h('div', P + 'groups');
    const encGrp = h('div', P + 'grp', `<div class="${P}cap"><span class="${P}lg">One Morse-4d encoding</span><span class="${P}sh">Morse-4d encoding</span></div>`);
    const steps = h('div', P + 'seg');
    steps.setAttribute('role', 'group');
    steps.setAttribute('aria-label', 'Steps of one Morse-4d encoding');
    const stepBtns = STEPS.slice(0, 4).map((s, i) => {
      const b = h('button', null, `<span class="${P}no">${i + 1}</span><span class="${P}lbl">${s.short}</span>`);
      b.type = 'button';
      b.setAttribute('aria-label', `Step ${i + 1}: ${s.label}`);
      b.addEventListener('click', () => jump(i));
      b.addEventListener('pointerenter', (ev) => { if (ev.pointerType !== 'touch') jump(i); });
      steps.appendChild(b);
      return b;
    });
    encGrp.appendChild(steps);
    const chkGrp = h('div', P + 'grp ' + P + 'cg', `<div class="${P}cap">Unbiasedness</div>`);
    const chkBtn = h('button', P + 'chk', STEPS[4].short);
    chkBtn.type = 'button';
    chkBtn.setAttribute('aria-label', STEPS[4].label);
    chkBtn.addEventListener('click', () => jump(4));
    chkBtn.addEventListener('pointerenter', (ev) => { if (ev.pointerType !== 'touch') jump(4); });
    chkGrp.appendChild(chkBtn);
    stepBtns.push(chkBtn);
    stepBtns.forEach((b) => b.setAttribute('aria-pressed', 'false'));
    groups.append(encGrp, chkGrp);
    const playBtn = h('button', P + 'play');
    playBtn.type = 'button';
    nav.append(groups, playBtn);

    const stage = h('div', P + 'stage');
    stage.tabIndex = 0;
    stage.setAttribute('role', 'img');
    stage.setAttribute('aria-label', 'Bars of the 64 values, four rows of 16 that each share one microscale; drag or use the arrow keys to turn the view');
    const labels = h('div', P + 'labels');
    labels.setAttribute('aria-hidden', 'true');
    // the error of the average against N, over the stage's top right corner during the averaging
    const sparkBox = h('div', P + 'spk');
    sparkBox.setAttribute('aria-hidden', 'true');
    const sparkSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    sparkBox.appendChild(sparkSvg);
    const line = h('div', P + 'line');
    const legend = h('div', P + 'legend',
      `<span><i style="--c:var(--bf16)"></i>input</span>` +
      `<span><i style="--c:var(--mseden)"></i><span class="rev">largest outlier</span></span>` +
      `<span><i style="--c:var(--muted)"></i>rotated</span>` +
      `<span><i style="--c:var(--morse4)"></i>Morse-4d</span>` +
      `<span><i class="${P}ln" style="--c:var(--muted)"></i>FP4 levels × <em>s</em></span>` +
      `<span><i class="${P}o" style="--c:var(--muted)"></i>before rounding</span>`);
    root.append(nav, line, stage, legend);

    // ---------------------------------------------------------------- renderer, camera
    const renderer = new T3.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
    renderer.setClearColor(0x000000, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    stage.append(renderer.domElement, labels, sparkBox);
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

    // bars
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
        // the four edges of a horizontal square of half-width w around (x, y, z)
        square(x, y, z, w) {
          this.add(x - w, y, z - w, x + w, y, z - w); this.add(x - w, y, z + w, x + w, y, z + w);
          this.add(x - w, y, z - w, x - w, y, z + w); this.add(x + w, y, z - w, x + w, y, z + w);
        },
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
    const collars = edgeLayer(16 * 4, 5); // the walked group's values before rounding
    const mark = edgeLayer(4, 6); // the input value of the bar the averaging closes in on
    // the FP4 levels of each group run through the middle of its row, under the bars (they never stripe a bar)
    const levelRows = [0, 1, 2, 3].map(() => edgeLayer(LEVELS.length, -1, true));
    const frame = edgeLayer(4 * 4 + 1 + 13, -1, true);

    // a floor strip per group, drawn under the bars (its color is pre-blended with the page ground), and the
    // translucent level planes
    const floorMat = new T3.MeshBasicMaterial({ depthWrite: false, side: T3.DoubleSide });
    disposables.push(floorMat);
    for (let r = 0; r < 4; r++) {
      const g = new T3.PlaneGeometry(16 * PITCH, 1);
      g.rotateX(-Math.PI / 2);
      disposables.push(g);
      const m = new T3.Mesh(g, floorMat);
      m.position.set(0, 0, rowZ(r));
      m.renderOrder = -2;
      scene.add(m);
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
    axisTitle.textContent = 'value';
    labels.appendChild(axisTitle);
    const groupLabs = [0, 1, 2, 3].map((r) => { const s = h('span', P + 'lab ' + P + 'ui'); s.textContent = `group ${r + 1}`; labels.appendChild(s); return s; });
    // the averaged value, in close-up: its input and its running average
    const zlIn = h('span', P + 'lab ' + P + 'zl', 'input <b></b>');
    const zlAvg = h('span', P + 'lab ' + P + 'zl ' + P + 'za', 'average <b></b>');
    labels.append(zlIn, zlAvg);
    zlIn.querySelector('b').textContent = fmt(S.z[S.zi], 3);

    // ---------------------------------------------------------------- colors
    let C = {};
    const col = (s) => new T3.Color().setStyle(s);
    function readColors() {
      const v = cssVars();
      C = { bg: col(v.bg), bf16: col(v.bf16), muted: col(v.muted), morse4: col(v.morse4), ruleStrong: col(v.ruleStrong),
        surface2: col(v.surface2), faint: col(v.faint), ink: col(v.ink), mseden: col(v.mseden) };
      barMat.uniforms.uBg.value.copy(C.bg);
      barMat.uniforms.uInk.value.copy(C.ink);
      collars.mat.uniforms.uColor.value.copy(C.muted);
      ghost.mat.uniforms.uColor.value.copy(C.bf16);
      mark.mat.uniforms.uColor.value.copy(C.bf16);
      frame.mat.uniforms.uColor.value.copy(C.ruleStrong);
      floorMat.color.copy(C.surface2).lerp(C.bg, 0.5);
      planeMat.color.copy(C.muted);
      dark = (C.bg.r + C.bg.g + C.bg.b) / 3 < 0.5;
      barMat.uniforms.uDark.value = dark ? 1 : 0;
    }
    let dark = false;

    // ---------------------------------------------------------------- state at time t
    const H = new Float64Array(N), tmp = new Float64Array(N);
    const capY = new Float64Array(N), mix1 = new Float64Array(N), mix2 = new Float64Array(N), fade = new Float64Array(N);
    const rowScale = new Float64Array(4), levelOp = new Float64Array(4), levelMix = new Float64Array(4);
    // shown / cur / picked: the walked group's candidates tested so far, the one on screen, whether the pick is made
    const st = { phase: 0, capOp: 0, ghostOp: 0, Nf: 1, dim: 0, focus: 0, zoom: 0, sparkOp: 0, shown: 0, cur: -1, picked: false };

    function compute(t) {
      const p = phaseOf(t);
      st.phase = p;
      st.capOp = 0; st.ghostOp = 0; st.dim = 0; st.Nf = 1; st.focus = 0; st.zoom = 0; st.sparkOp = 0;
      st.shown = 0; st.cur = -1; st.picked = false;
      mix1.fill(0); mix2.fill(0); fade.fill(0); levelOp.fill(0); levelMix.fill(0);
      if (p === 0) {
        const e = seg(t, ROT_IN[0], ROT_IN[1]);
        slerp(S.z, S.y, e, H);
        mix1.fill(e);
      } else if (p === 1) {
        const e = seg(t, STRETCH[0], STRETCH[1]), k = 1 + (S.invBase - 1) * e;
        for (let i = 0; i < N; i++) H[i] = S.y[i] * k;
        mix1.fill(1);
      } else if (p === 2) {
        mix1.fill(1);
        // the walked group: its bars snap to each candidate's FP4 grid in turn, then to the pick
        const hg = S.hg, G = S.groups[hg];
        st.focus = seg(t, FOCUS[0], FOCUS[1]) * (1 - seg(t, SETTLE, SETTLE + 0.5));
        let from = -1, to = -1, e = 0; // candidate indices (-1: the value before rounding), progress of the move
        for (let k = 0; k < 4; k++) if (t >= CAND_AT[k]) { from = k - 1; to = k; e = seg(t, CAND_AT[k], CAND_AT[k] + MOVE); st.shown = k + 1; }
        if (t >= PICK_AT) { from = 3; to = G.best; e = seg(t, PICK_AT, PICK_AT + MOVE); st.picked = true; }
        st.cur = to;
        const sa = G.s[Math.max(from, 0)], sb = G.s[Math.max(to, 0)];
        rowScale[hg] = Math.exp(Math.log(Math.max(sa, 1e-30)) * (1 - e) + Math.log(Math.max(sb, 1e-30)) * e);
        levelOp[hg] = seg(t, FOCUS[0], FOCUS[1]);
        levelMix[hg] = st.picked ? e : 0;
        for (let c = 0; c < 16; c++) {
          const i = 16 * hg + c;
          const va = from < 0 ? S.yS[i] : G.s[from] * G.q[from][c], vb = to < 0 ? S.yS[i] : G.s[to] * G.q[to][c];
          H[i] = va + (vb - va) * e;
          mix2[i] = to < 0 ? 0 : from < 0 ? e : 1;
          capY[i] = S.yS[i];
        }
        st.capOp = seg(t, CAND_AT[0], CAND_AT[0] + MOVE) * (1 - seg(t, SETTLE, SETTLE + 0.4));
        // the other groups step back, then settle to their own picks in a left-to-right wave
        for (let r = 0; r < 4; r++) {
          if (r === hg) continue;
          const Gr = S.groups[r];
          rowScale[r] = Gr.s[Gr.best];
          levelOp[r] = seg(t, SETTLE, SETTLE + 0.5);
          levelMix[r] = 1;
          for (let c = 0; c < 16; c++) {
            const i = 16 * r + c, es = seg(t, SETTLE + c * SNAP_COL, SETTLE + c * SNAP_COL + SNAP_DUR);
            H[i] = S.yS[i] + (S.yhatS[i] - S.yS[i]) * es;
            mix2[i] = es;
            fade[i] = st.focus;
          }
        }
      } else if (p === 3) {
        mix1.fill(1); mix2.fill(1);
        const op = 1 - seg(t, PH[3], PH[3] + 0.6);
        for (let r = 0; r < 4; r++) { rowScale[r] = S.groups[r].s[S.groups[r].best]; levelOp[r] = op; levelMix[r] = 1; }
        const e1 = seg(t, BACK_SCALE[0], BACK_SCALE[1]);
        const k = 1 + (S.base / S.c - 1) * e1;
        for (let i = 0; i < N; i++) tmp[i] = S.yhatS[i] * k;
        const e2 = seg(t, ROT_OUT[0], ROT_OUT[1]);
        if (e2 > 0) slerp(S.v, S.zhat, e2, H); else H.set(tmp);
        st.ghostOp = seg(t, GHOST_IN[0], GHOST_IN[1]);
      } else {
        // unbiasedness: a break (the stage dims and returns), then the running mean of independent encodings, in
        // close-up on one value
        mix1.fill(1); mix2.fill(1);
        st.ghostOp = 1;
        st.dim = dimAt(t);
        st.zoom = seg(t, ZOOM_IN[0], ZOOM_IN[1]) * (1 - seg(t, ZOOM_OUT[0], ZOOM_OUT[1]));
        st.sparkOp = seg(t, SPARK_IN[0], SPARK_IN[1]) * (1 - seg(t, ZOOM_OUT[0], ZOOM_OUT[0] + 0.5));
        for (let i = 0; i < N; i++) fade[i] = i === S.zi ? 0 : st.zoom;
        const have = S.ready, Nf = Math.min(drawsAt(t), have);
        st.Nf = Nf;
        const n0 = Math.max(1, Math.floor(Nf)), fr = Nf - n0, n1 = Math.min(n0 + 1, have);
        for (let i = 0; i < N; i++) {
          const a = S.means[(n0 - 1) * N + i], b = S.means[(n1 - 1) * N + i];
          H[i] = a + (b - a) * fr;
        }
        // back to the input to start the next loop
        const er = seg(t, RESET[0], RESET[1]);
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
      const ca = barColors.array, fadeTo = dark ? 0.6 : 0.66;
      for (let i = 0; i < N; i++) {
        const x = colX(i % 16), z = rowZ(Math.floor(i / 16)), v = H[i] * HS;
        const hh = Math.max(Math.abs(v), 0.02);
        setBox(bars, i, x, v >= 0 ? hh / 2 : -hh / 2, z, BAR, hh, BAR);
        const baseCol = (i === S.imax && st.phase === 0) ? C.mseden : C.bf16;
        cTmp.copy(baseCol).lerp(C.muted, mix1[i]).lerp(C.morse4, mix2[i]);
        if (fade[i] > 0) cTmp.lerp(C.bg, fadeTo * fade[i]);
        ca[3 * i] = cTmp.r; ca[3 * i + 1] = cTmp.g; ca[3 * i + 2] = cTmp.b;
      }
      bars.instanceMatrix.needsUpdate = true;
      barColors.needsUpdate = true;
      // the walked group's values before rounding
      collars.mesh.visible = st.capOp > 0.001;
      if (collars.mesh.visible) {
        collars.reset();
        for (let c = 0; c < 16; c++) {
          const i = 16 * S.hg + c;
          collars.square(colX(c), capY[i] * HS, rowZ(S.hg), BAR / 2 + 0.1);
        }
        collars.commit(pxWorld * 1.7);
        collars.mat.uniforms.uOpacity.value = st.capOp;
      }
      ghost.mesh.visible = st.ghostOp > 0.001;
      ghost.mat.uniforms.uOpacity.value = (dark ? 0.7 : 0.62) * st.ghostOp * (1 - 0.45 * st.zoom);
      mark.mesh.visible = st.zoom > 0.001;
      if (mark.mesh.visible) {
        const i = S.zi;
        mark.reset();
        mark.square(colX(i % 16), S.z[i] * HS, rowZ(Math.floor(i / 16)), BAR / 2 + 0.06);
        mark.commit(pxWorld * 2.2);
        mark.mat.uniforms.uOpacity.value = st.zoom;
      }
      // level planes and their edges, per group
      const x0 = colX(0) - 0.5, x1 = colX(15) + 0.5;
      let o = 0, pmax = 0;
      for (let r = 0; r < 4; r++) {
        const op = levelOp[r], lr = levelRows[r], z0 = rowZ(r) - 0.5, z1 = rowZ(r) + 0.5;
        for (const L of LEVELS) {
          const y = rowScale[r] * L * HS;
          if (op > 0.001) planePos.set([x0, y, z0, x1, y, z0, x1, y, z1, x0, y, z1], o); else planePos.fill(0, o, o + 12);
          o += 12;
        }
        lr.mesh.visible = op > 0.001;
        if (!lr.mesh.visible) continue;
        pmax = Math.max(pmax, op);
        lr.reset();
        for (const L of LEVELS) if (L !== 0) lr.add(x0, rowScale[r] * L * HS, rowZ(r), x1, rowScale[r] * L * HS, rowZ(r));
        lr.commit(pxWorld * 1.0);
        // an opaque layer under the bars: its fade is pre-blended with the page ground
        cTmp.copy(C.faint).lerp(C.morse4, levelMix[r]);
        lr.mat.uniforms.uColor.value.copy(C.bg).lerp(cTmp, (dark ? 0.55 : 0.46) * op);
      }
      planes.visible = pmax > 0.001;
      if (planes.visible) {
        planeGeom.attributes.position.needsUpdate = true;
        planeMat.opacity = (dark ? 0.035 : 0.022) * pmax;
      }
      stage.style.opacity = st.dim > 0.001 ? (1 - 0.78 * st.dim).toFixed(3) : '';
    }

    // ---------------------------------------------------------------- camera fit and labels
    // default view: low and a little to the side, more side-on than top-down; drag to turn it
    const BASE_AZ = 0.40, BASE_EL = 0.34, NARROW_EL = 0.38, SWAY = 0.08, AZ_RANGE = 0.7, EL_MIN = 0.12, EL_MAX = 0.95; // radians
    const baseEl = () => (narrow ? NARROW_EL : BASE_EL);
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
      for (let k = 0; k <= 32; k++) take(slerp(S.z, S.y, k / 32, new Float64Array(N)));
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
    // the close-up: where the averaged bar (floor to its highest reach) sits on the stage, as fractions of its size
    const ZOOM_MAX = 3.4;
    function closeUp() { return compact ? { fx: 0.31, top: 0.5, bot: 0.92 } : { fx: 0.36, top: 0.34, bot: 0.86 }; }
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
      let s = Math.max(baseScale, scaleFor(E));
      let cx = (E.x0 + E.x1) / 2 - ((m.l - m.r) / 2) * s, cy = (E.y0 + E.y1) / 2 + ((m.t - m.b) / 2) * s;
      if (st.zoom > 0.0005) {
        // close in on the averaged bar: the scale moves geometrically and the bar slides to its close-up place
        const inv = camera.matrixWorldInverse, i = S.zi, x = colX(i % 16), z = rowZ(Math.floor(i / 16)), Z = closeUp();
        vTmp.set(x, 0, z).applyMatrix4(inv);
        const bx = vTmp.x, b0 = vTmp.y;
        const b1 = vTmp.set(x, S.zTop * HS, z).applyMatrix4(inv).y, hi = Math.max(b0, b1), lo = Math.min(b0, b1);
        const sz = Math.max(s / ZOOM_MAX, Math.min(s, (hi - lo) / Math.max(20, (Z.bot - Z.top) * Hh)));
        const px0 = (bx - (cx - (W * s) / 2)) / s, py0 = (cy + (Hh * s) / 2 - hi) / s;
        const e = st.zoom, se = Math.exp(Math.log(s) * (1 - e) + Math.log(sz) * e);
        const px = px0 + (Z.fx * W - px0) * e, py = py0 + (Z.top * Hh - py0) * e;
        cx = bx - px * se + (W * se) / 2;
        cy = hi + py * se - (Hh * se) / 2;
        s = se;
      }
      pxWorld = s;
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
    let zlKey = '';
    function placeLabels() {
      // the close-up labels: the input value left of the averaged bar, its running average right of its top
      const zo = st.phase === 4 ? st.zoom : 0, zop = clamp01((zo - 0.55) / 0.45);
      zlIn.style.opacity = zlAvg.style.opacity = zop.toFixed(3);
      if (zop > 0.001) {
        const i = S.zi, x = colX(i % 16), z = rowZ(Math.floor(i / 16)), w = BAR / 2 + 0.06;
        const n = Math.max(1, Math.floor(st.Nf)), m = fmt(S.means[(n - 1) * N + i], 3);
        if (m !== zlKey) { zlKey = m; zlAvg.querySelector('b').textContent = m; }
        const [ax, ay] = project(x - w, S.z[i] * HS, z), [bx, by] = project(x + w, H[i] * HS, z);
        zlIn.style.transform = `translate(${(ax - 8).toFixed(1)}px, ${ay.toFixed(1)}px) translate(-100%, -50%)`;
        zlAvg.style.transform = `translate(${(bx + 8).toFixed(1)}px, ${by.toFixed(1)}px) translate(0, -50%)`;
      }
      // the axis and group labels step aside in the close-up
      const away = zo > 0.001;
      [...tickLabs, axisTitle, ...groupLabs].forEach((s) => { s.style.opacity = away ? '0' : ''; });
      if (away) return;
      const spacing = Math.abs(project(AX, 0, AZ)[1] - project(AX, HS, AZ)[1]);
      TICKS.forEach((v, k) => {
        const show = spacing >= 17 || v % 2 === 0;
        const [x, y] = project(AX - 0.22, v * HS, AZ);
        tickLabs[k].style.display = show ? '' : 'none';
        tickLabs[k].style.transform = `translate(${(x - 5).toFixed(1)}px, ${y.toFixed(1)}px) translate(-100%, -50%)`;
      });
      const [tx, ty] = project(AX, TICKS[TICKS.length - 1] * HS, AZ);
      axisTitle.style.transform = `translate(${Math.max(0, tx - 20).toFixed(1)}px, ${(ty - 12).toFixed(1)}px) translate(0, -100%)`;
      // phones: no group labels (the four row ends sit a few pixels apart, so bare numbers there read as exponents)
      if (compact) { groupLabs.forEach((s) => { s.style.visibility = 'hidden'; }); return; }
      // the walked group's label is marked while it tries its microscales
      groupLabs.forEach((s, r) => s.classList.toggle(P + 'hl', st.phase === 2 && r === S.hg && st.focus > 0.5));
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
        if (!labW[r]) labW[r] = s.offsetWidth || s.textContent.length * 6.5;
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
      const a0 = BASE_AZ + userAz, keep = { zoom: st.zoom, phase: st.phase };
      st.zoom = 0; st.phase = 0;
      el = Math.max(EL_MIN, Math.min(EL_MAX, baseEl() + userEl));
      for (let k = 0; k <= 8; k++) {
        az = a0 + (reduced ? 0 : SWAY * (2 * k / 8 - 1));
        placeCamera();
        placeLabels();
      }
      Object.assign(st, keep);
    }

    // ---------------------------------------------------------------- the error of the average against N
    let SPK = { w: 268, h: 134 }, sparkKey = '';
    function sizeSpark() {
      SPK = compact ? { w: 172, h: 106 } : narrow ? { w: 236, h: 124 } : { w: 268, h: 134 };
      sparkBox.style.width = `${SPK.w}px`;
      sparkBox.style.height = `${SPK.h}px`;
      sparkSvg.setAttribute('width', SPK.w);
      sparkSvg.setAttribute('height', SPK.h);
      sparkKey = '';
    }
    function drawSpark(n) {
      const w = SPK.w, hg = SPK.h, pad = 8;
      const l = pad + 26, r = pad + 4, t = pad + 20, b = pad + 15, iw = w - l - r, ih = hg - t - b, yb = t + ih;
      const have = S.ready, lx = (v) => l + (Math.log2(v) / 8) * iw;
      // reference: the error of one encoding (over all the draws), falling as 1/sqrt(N)
      let s2 = 0;
      for (let k = 0; k < have; k++) s2 += S.drawErr2[k];
      const e1 = Math.sqrt(s2 / have);
      const lo = Math.log10(Math.min(e1 / 16, S.relErr[have - 1]) * 0.75), hi = Math.log10(Math.max(e1, S.relErr[0]) * 1.3);
      const ly = (v) => t + ih * (1 - (Math.log10(v) - lo) / (hi - lo));
      let d = '';
      for (let k = 1; k <= n; k++) d += `${k === 1 ? 'M' : 'L'}${lx(k).toFixed(1)},${ly(S.relErr[k - 1]).toFixed(1)}`;
      const ref = `M${lx(1).toFixed(1)},${ly(e1).toFixed(1)}L${lx(256).toFixed(1)},${ly(e1 / 16).toFixed(1)}`;
      const yt = [0.01, 0.1].filter((v) => Math.log10(v) > lo && Math.log10(v) < hi);
      const dash = 'stroke:var(--bound);stroke-width:1.1;stroke-dasharray:4 3';
      sparkSvg.setAttribute('viewBox', `0 0 ${w} ${hg}`);
      sparkSvg.setAttribute('width', w);
      sparkSvg.setAttribute('height', hg);
      sparkSvg.innerHTML =
        `<text class="${P}sl" x="${pad}" y="${pad + 10}">error of the average</text>` +
        `<text class="${P}sv" x="${w - pad}" y="${pad + 10}" text-anchor="end">${pct(S.relErr[n - 1])}</text>` +
        yt.map((v) => `<line x1="${l}" x2="${l + iw}" y1="${ly(v).toFixed(1)}" y2="${ly(v).toFixed(1)}" style="stroke:var(--rule)"/>` +
          `<text x="${l - 5}" y="${(ly(v) + 3.5).toFixed(1)}" text-anchor="end">${v * 100}%</text>`).join('') +
        [1, 16, 256].map((v, k) => `<text x="${lx(v).toFixed(1)}" y="${hg - pad}" text-anchor="${k === 0 ? 'start' : k === 2 ? 'end' : 'middle'}">${v}</text>`).join('') +
        `<text class="${P}mi" x="${lx(4).toFixed(1)}" y="${hg - pad}" text-anchor="middle">N</text>` +
        `<line x1="${l + 4}" x2="${l + 18}" y1="${yb - 7}" y2="${yb - 7}" style="${dash}"/>` +
        `<text class="${P}sl" x="${l + 23}" y="${yb - 3}">1/√<tspan class="${P}mi">N</tspan></text>` +
        `<path d="${ref}" style="fill:none;${dash}"/>` +
        `<path d="${d}" style="fill:none;stroke:var(--morse4);stroke-width:2;stroke-linejoin:round;stroke-linecap:round"/>` +
        `<circle cx="${lx(n).toFixed(1)}" cy="${ly(S.relErr[n - 1]).toFixed(1)}" r="3.5" style="fill:var(--morse4);stroke:var(--bg);stroke-width:1.5"/>`;
    }
    function renderSpark() {
      const op = st.phase === 4 ? st.sparkOp : 0;
      sparkBox.style.opacity = op.toFixed(3);
      sparkBox.style.visibility = op > 0.001 ? '' : 'hidden';
      if (op <= 0.001) return;
      const n = Math.max(1, Math.min(S.ready, Math.floor(st.Nf)));
      const key = `${n}:${S.ready}:${SPK.w}`;
      if (key !== sparkKey) { sparkKey = key; drawSpark(n); }
    }

    // ---------------------------------------------------------------- step line: name and equation, fading per step
    let lineP = -1, lineShown = -1, fadeTimer = 0, tbl = null, nvW = 0;
    function fillLine(p) {
      line.innerHTML = lineHTML(p, S, compact);
      tbl = null;
      if (p === 2) {
        const all = (c) => [...line.querySelectorAll('.' + P + c)];
        tbl = { s: all('ts'), e: all('te'), tag: all('tt'), key: '' };
      }
      if (p === 4) line.querySelector('.' + P + 'nv').style.minWidth = nvW ? `${nvW}px` : '';
      lineShown = p;
      lineDyn();
    }
    function lineDyn() {
      if (lineShown === 2 && tbl) {
        const key = `${st.shown}:${st.cur}:${st.picked}`;
        if (key === tbl.key) return;
        tbl.key = key;
        const G = S.groups[S.hg];
        for (let k = 0; k < 4; k++) {
          const on = k < st.shown, pk = st.picked && k === G.best, cur = !st.picked && k === st.cur, off = st.picked && !pk;
          tbl.s[k].textContent = on ? G.s[k].toFixed(3) : '–';
          tbl.e[k].textContent = on ? G.errD[k].toPrecision(3) : '–';
          for (const c of [tbl.s[k], tbl.e[k]]) {
            c.classList.toggle(P + 'em', !on); c.classList.toggle(P + 'cur', cur);
            c.classList.toggle(P + 'pk', pk); c.classList.toggle(P + 'off', off);
          }
          tbl.tag[k].textContent = cur ? 'testing' : pk ? 'picked' : '';
          tbl.tag[k].classList.toggle(P + 'pk', pk);
        }
      } else if (lineShown === 4) {
        line.querySelector('.' + P + 'nv').textContent = String(Math.max(1, Math.floor(st.Nf)));
      }
    }
    function renderLine(instant) {
      const p = st.phase;
      if (p !== lineP) {
        lineP = p;
        if (instant || reduced) {
          clearTimeout(fadeTimer); fadeTimer = 0;
          line.classList.remove(P + 'out');
          fillLine(p);
        } else if (!fadeTimer) {
          // fade out, swap to the latest step, fade in
          line.classList.add(P + 'out');
          fadeTimer = setTimeout(() => { fadeTimer = 0; if (destroyed) return; fillLine(lineP); line.classList.remove(P + 'out'); }, 240);
        }
      }
      if (lineShown === p) lineDyn();
    }
    // the line keeps the height of its tallest step at this width, so nothing below it moves
    function measureLine() {
      line.style.minHeight = '';
      const keep = Object.assign({}, st);
      let m = 0;
      for (let p = 0; p < 5; p++) {
        Object.assign(st, { phase: p, Nf: S.ready, shown: 4, cur: S.groups[S.hg].best, picked: true });
        fillLine(p);
        if (p === 4) {
          // the widest counter: three tabular digits
          const e = line.querySelector('.' + P + 'nv');
          e.style.minWidth = '';
          e.textContent = '0'.repeat(String(DRAWS).length);
          nvW = Math.ceil(e.getBoundingClientRect().width);
          e.style.minWidth = `${nvW}px`;
        }
        m = Math.max(m, Math.ceil(line.getBoundingClientRect().height));
      }
      Object.assign(st, keep);
      line.style.minHeight = `${m}px`;
      fillLine(lineP < 0 ? st.phase : lineP);
    }

    // ---------------------------------------------------------------- loop, controls
    let t = typeof opts.time === 'number' ? ((opts.time % LOOP) + LOOP) % LOOP : reduced ? REP[3] : 0;
    let playing = opts.autoplay === false || typeof opts.time === 'number' ? false : !reduced;
    let visible = false, raf = 0, last = 0, dirty = true, dragging = null, destroyed = false;

    function setPlayIcon() {
      playBtn.innerHTML = playing
        ? `<svg viewBox="0 0 10 10" aria-hidden="true"><rect x="1.2" y="0.8" width="2.6" height="8.4" rx="0.4"/><rect x="6.2" y="0.8" width="2.6" height="8.4" rx="0.4"/></svg>`
        : `<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M2 0.8 L9 5 L2 9.2 Z"/></svg>`;
      playBtn.setAttribute('aria-label', playing ? 'Pause animation' : 'Play animation');
      playBtn.title = playing ? 'Pause' : 'Play';
    }
    playBtn.addEventListener('click', () => { playing = !playing; setPlayIcon(); kick(); });
    function jump(i) {
      t = playing ? PH[i] + 0.001 : REP[i];
      dirty = true;
      kick();
    }

    function render(instant) {
      az = BASE_AZ + userAz + (reduced ? 0 : SWAY * Math.sin((2 * Math.PI * swayT) / SWAY_PERIOD));
      el = Math.max(EL_MIN, Math.min(EL_MAX, baseEl() + userEl));
      compute(t);
      placeCamera();
      apply();
      placeLabels();
      renderSpark();
      stepBtns.forEach((b, i) => b.setAttribute('aria-pressed', String(i === st.phase)));
      renderLine(instant);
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
      else if (k === ' ' || k === 'k') { playing = !playing; setPlayIcon(); }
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
      // narrow below 860px (taller bars, a slightly higher view); compact below 560px (numbered steps, short labels)
      narrow = w < 860;
      compact = w < 560;
      root.classList.toggle(P + 'narrow', narrow);
      root.classList.toggle(P + 'compact', compact);
      const hs = narrow ? Math.max(1.3, Math.min(1.9, 1.9 - (w - 343) * 0.0012)) : 1;
      if (hs !== HS) { HS = hs; buildFrame(); buildGhost(); buildCorners(); lastPx = 0; }
      stage.style.height = `${Math.round(narrow ? Math.max(260, Math.min(380, w * 0.8)) : Math.max(340, Math.min(420, w * 0.36)))}px`;
      extraR = 0;
      sizeSpark();
      measureLine();
      const r = stage.getBoundingClientRect();
      W = Math.max(1, Math.floor(r.width)); Hh = Math.max(1, Math.floor(r.height));
      renderer.setSize(W, Hh, false);
      labW.fill(0);
      computeBaseScale();
      settleLabels();
      dirty = true;
      render(true);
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
    // text widths (line height, number boxes, group labels) change once the web fonts arrive: measure again then
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { if (!destroyed) { lastW = -1; resize(); } });
    // the remaining averaging draws, off the critical path (about 0.5 ms each)
    const fill = () => { if (destroyed) return; if (!S.more(6)) fillTimer = setTimeout(fill, 4); else if (st.phase === 4) { dirty = true; render(); } };
    let fillTimer = setTimeout(fill, 30);

    return {
      seek(time) { t = ((time % LOOP) + LOOP) % LOOP; dirty = true; kick(); render(true); },
      play() { playing = true; setPlayIcon(); kick(); },
      pause() { playing = false; setPlayIcon(); },
      destroy() {
        destroyed = true;
        if (raf) cancelAnimationFrame(raf);
        clearTimeout(fillTimer);
        clearTimeout(fadeTimer);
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
  MV.hero3d.timeline = { LOOP, PH, REP, CAND_AT, PICK_AT, SETTLE, ZOOM_IN, AVG, ZOOM_OUT, RESET, drawsAt };
})();
