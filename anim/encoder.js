/* Morse-4d, step by step, on one actual output-gradient block (MV.encoder), and the error of one group against its
   microscale (MV.microscale). The arithmetic mirrors nvfp4_benchmark/morse.py (quantize, _steps, _round_m3): E2M1 codes
   rounded to nearest (ties to the even code, saturating at 6), 3-mantissa-bit microscales with an unbounded exponent,
   Haar(64) rotations from the QR of a Gaussian matrix with a positive diag(R), the dither 2^-u and the constant 1/c. */
(function () {
  'use strict';
  const MV = (window.MorseViz = window.MorseViz || {});

  // ================================================================ arithmetic
  const LEVELS = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5];
  const OFFSETS = [-1, 0, 4, 5];
  const C4 = 0.991114841504787;
  const C2 = 0.9966345677880483;
  const N = 64, G = 16;

  // nearest FP4 (E2M1) value, ties to the even code, clamped to +-6 (torch.bucketize + the even fix of _codes_rne)
  function roundFP4(v) {
    const a = Math.abs(v);
    let c = 0;
    while (c < 7 && a > BOUNDS[c]) c++;
    if (c < 7 && (c & 1) && a === BOUNDS[c]) c++;
    return v < 0 ? -LEVELS[c] : LEVELS[c];
  }
  // exponent e and 3-bit mantissa index of a positive value already on the grid 2^e (1 + m/8)
  function octave(v) {
    let e = Math.floor(Math.log2(v));
    if (2 ** e > v) e--;
    else if (2 ** (e + 1) <= v) e++;
    return e;
  }
  // nearest 3-mantissa-bit value, ties to even mantissa, unbounded exponent
  function roundM3(v) {
    if (!(v > 0)) return 0;
    const e = octave(v), p = 2 ** e;
    const t = (v / p - 1) * 8;
    let f = Math.floor(t);
    const d = t - f;
    if (d > 0.5 || (d === 0.5 && (f & 1))) f++;
    return p * (1 + f / 8);
  }
  const gridIndex = (s) => { const e = octave(s); return 8 * e + Math.round((s / 2 ** e - 1) * 8); };
  const fromIndex = (i) => { const e = Math.floor(i / 8); return 2 ** e * (1 + (i - 8 * e) / 8); };
  // k consecutive E4M3 grid values from s (moving across octaves), as _steps
  const step = (s, k) => (s > 0 ? fromIndex(gridIndex(s) + k) : 0);

  function sse(g, s) {
    let e = 0;
    for (let i = 0; i < g.length; i++) { const r = g[i] - s * roundFP4(g[i] / s); e += r * r; }
    return e;
  }
  const amaxOf = (g) => g.reduce((m, v) => Math.max(m, Math.abs(v)), 0);

  // one group through a candidate rule: every candidate's scale, codes, error; the lowest error wins (earlier on ties)
  function roundGroup(g, rule) {
    const amax = amaxOf(g);
    const n6 = roundM3(amax / 6);
    const scales = rule === '2d' ? [n6, roundM3(amax / 4)] : OFFSETS.map((k) => step(n6, k));
    const cands = scales.map((s) => {
      const q = g.map((v) => (s > 0 ? roundFP4(v / s) : 0));
      let err = 0;
      q.forEach((c, i) => { const r = g[i] - s * c; err += r * r; });
      return { s, q, err, hat: q.map((c) => s * c) };
    });
    let best = 0;
    cands.forEach((c, i) => { if (c.err < cands[best].err) best = i; });
    return { amax, n6, cands, best };
  }

  // small fast PRNG (sfc32) and Box-Muller normals
  function rng(a, b, c, d) {
    return function () {
      a |= 0; b |= 0; c |= 0; d |= 0;
      const t = (((a + b) | 0) + d) | 0;
      d = (d + 1) | 0; a = b ^ (b >>> 9); b = (c + (c << 3)) | 0; c = (c << 21) | (c >>> 11); c = (c + t) | 0;
      return (t >>> 0) / 4294967296;
    };
  }
  function normals(rand, n) {
    const out = new Float64Array(n);
    for (let i = 0; i < n; i += 2) {
      let u1 = rand(); while (u1 <= 0) u1 = rand();
      const r = Math.sqrt(-2 * Math.log(u1)), th = 2 * Math.PI * rand();
      out[i] = r * Math.cos(th);
      if (i + 1 < n) out[i + 1] = r * Math.sin(th);
    }
    return out;
  }
  // Haar n x n (row-major R[i*n+j]): Gram-Schmidt (twice) on the columns of a Gaussian matrix. Gram-Schmidt gives
  // diag(R_qr) > 0, which is the sign-fixed Q of the QR.
  function haar(rand, n) {
    const a = normals(rand, n * n);
    const col = (j) => { const c = new Float64Array(n); for (let i = 0; i < n; i++) c[i] = a[i * n + j]; return c; };
    const Q = [];
    for (let j = 0; j < n; j++) {
      const v = col(j);
      for (let pass = 0; pass < 2; pass++) {
        for (const q of Q) {
          let d = 0; for (let i = 0; i < n; i++) d += q[i] * v[i];
          for (let i = 0; i < n; i++) v[i] -= d * q[i];
        }
      }
      let nr = 0; for (let i = 0; i < n; i++) nr += v[i] * v[i];
      nr = Math.sqrt(nr);
      for (let i = 0; i < n; i++) v[i] /= nr;
      Q.push(v);
    }
    const R = new Float64Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) R[i * n + j] = Q[j][i];
    return R;
  }
  function makeDraw(state) {
    const rand = rng(0x9e3779b9, 0x243f6a88, state >>> 0, 0xb7e15162);
    for (let i = 0; i < 12; i++) rand();
    const R = haar(rand, N);
    return { R, u: rand(), state };
  }
  const norm = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));

  // the whole Morse-4d encode and decode of one 64-value block, every intermediate kept for display
  function encodeBlock(z, draw, rule) {
    rule = rule || '4d';
    const c = rule === '2d' ? C2 : C4;
    const { R, u } = draw;
    const y = new Array(N).fill(0);
    for (let j = 0; j < N; j++) { let t = 0; for (let i = 0; i < N; i++) t += z[i] * R[i * N + j]; y[j] = t; }
    const ys = y.map((v) => v * 2 ** -u);
    const groups = [];
    for (let k = 0; k < N / G; k++) groups.push(roundGroup(ys.slice(G * k, G * k + G), rule));
    const yhat = [].concat(...groups.map((gr) => gr.cands[gr.best].hat));
    const w = yhat.map((v) => (v * 2 ** u) / c);
    const zhat = new Array(N).fill(0);
    for (let i = 0; i < N; i++) { let t = 0; for (let j = 0; j < N; j++) t += w[j] * R[i * N + j]; zhat[i] = t; }
    const diff = zhat.map((v, i) => v - z[i]);
    return { z, y, ys, groups, yhat, zhat, u, c, rel: norm(diff) / norm(z) };
  }

  // ||g - s round(g/s)||^2 exactly: one parabola per constant code vector between breakpoints |g_i| / boundary
  function errorCurve(g, lo, hi) {
    const bps = [lo, hi];
    g.forEach((v) => { const a = Math.abs(v); if (a > 0) BOUNDS.forEach((b) => { const s = a / b; if (s > lo && s < hi) bps.push(s); }); });
    bps.sort((p, q) => p - q);
    const gg = g.reduce((s, v) => s + v * v, 0);
    const pieces = [];
    let opt = { s: lo, err: Infinity };
    for (let k = 0; k + 1 < bps.length; k++) {
      const s0 = bps[k], s1 = bps[k + 1];
      if (s1 - s0 < 1e-12) continue;
      const sm = 0.5 * (s0 + s1);
      const q = g.map((v) => roundFP4(v / sm));
      let gq = 0, qq = 0;
      q.forEach((c, i) => { gq += g[i] * c; qq += c * c; });
      const f = (s) => gg - 2 * s * gq + s * s * qq;
      const vtx = qq > 0 ? gq / qq : sm;
      [s0, s1].concat(vtx > s0 && vtx < s1 ? [vtx] : []).forEach((s) => { const e = f(s); if (e < opt.err) opt = { s, err: e }; });
      pieces.push({ s0, s1, gg, gq, qq, f, vtx });
    }
    return { pieces, opt };
  }

  MV._morseMath = { roundFP4, roundM3, step, sse, roundGroup, haar, makeDraw, encodeBlock, errorCurve, rng, normals,
    C4, C2, OFFSETS, LEVELS };

  if (typeof document === 'undefined') return;

  // ================================================================ shared view helpers
  const SVGNS = 'http://www.w3.org/2000/svg';
  const MINUS = '−';
  const fx = (v, d) => (v < 0 ? MINUS : '') + Math.abs(v).toFixed(d);
  const offName = (k) => (k > 0 ? '+' + k : k < 0 ? MINUS + -k : '0');
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

  function css(id, text) {
    if (document.getElementById(id)) return;
    const s = document.createElement('style');
    s.id = id;
    s.textContent = text;
    document.head.appendChild(s);
  }
  function h(tag, attrs, parent) {
    const e = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach((k) => (k === 'text' ? (e.textContent = attrs[k]) : e.setAttribute(k, attrs[k])));
    if (parent) parent.appendChild(e);
    return e;
  }
  function s(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    if (attrs) Object.keys(attrs).forEach((k) => (k === 'text' ? (e.textContent = attrs[k]) : e.setAttribute(k, attrs[k])));
    if (parent) parent.appendChild(e);
    return e;
  }
  // text with ^{...} superscripts as tspans
  function rich(el, text) {
    while (el.firstChild) el.removeChild(el.firstChild);
    const parts = String(text).split(/(\^\{[^}]*\})/);
    let up = false;
    parts.forEach((p) => {
      if (!p) return;
      if (p.startsWith('^{')) {
        s('tspan', { dy: '-0.42em', 'font-size': '0.74em', text: p.slice(2, -1) }, el);
        up = true;
      } else {
        const t = s('tspan', { text: p }, el);
        if (up) { t.setAttribute('dy', '0.42em'); up = false; }
      }
    });
  }
  function actualBlock() {
    const A = (window.MORSE_DATA || {}).actualGroup;
    if (!A || !A.block64 || A.block64.length !== 64) return null;
    const raw = A.block64.map(Number);
    const rms = Math.sqrt(raw.reduce((t, v) => t + v * v, 0) / raw.length);
    const gi = Math.max(0, Math.min(3, A.group_index_in_row | 0));
    return { raw, rms, z: raw.map((v) => v / rms), gi, g: raw.slice(16 * gi, 16 * gi + 16).map((v) => v / rms) };
  }
  // visible-only playback
  function watchVisible(el, onChange) {
    if (!('IntersectionObserver' in window)) { onChange(true); return { disconnect() {} }; }
    const io = new IntersectionObserver((es) => es.forEach((e) => onChange(e.isIntersecting && e.intersectionRatio >= 0.3)),
      { threshold: [0, 0.3, 0.6] });
    io.observe(el);
    return io;
  }
  function sci(v) {
    const e = Math.floor(Math.log10(Math.abs(v)));
    return { m: (v / 10 ** e).toFixed(2), e };
  }

  // A tiny scene animator: every element is a keyed spec of numbers (interpolated), colours (token names, cross-faded
  // through their resolved values, then left as var(--token) so a theme switch applies at once) and fixed attributes.
  function Animator(svg, layers) {
    const nodes = new Map();
    let from = null, to = null, t0 = 0, dur = 0, raf = 0, cache = {};
    // resolved token colours and their interpolators, once per transition
    function resolve(tok) {
      if (!tok || tok === 'none') return null;
      if (!(tok in cache)) cache[tok] = getComputedStyle(document.documentElement).getPropertyValue('--' + tok).trim() || null;
      return cache[tok];
    }
    function mixer(a, b) {
      const k = a + '>' + b;
      if (!(k in cache)) {
        const ca = resolve(a), cb = resolve(b);
        cache[k] = ca && cb && window.d3 && d3.interpolateRgb ? d3.interpolateRgb(ca, cb) : null;
      }
      return cache[k];
    }
    function apply(node, spec, num, mix) {
      const e = node.el;
      const n = num;
      if (spec.tag === 'rect') {
        const top = Math.min(n.top, n.base), ht = Math.abs(n.top - n.base);
        e.setAttribute('x', (n.x - n.w / 2).toFixed(2));
        e.setAttribute('width', Math.max(0, n.w).toFixed(2));
        e.setAttribute('y', top.toFixed(2));
        e.setAttribute('height', Math.max(spec.minH || 0, ht).toFixed(2));
        if (spec.minH && ht < spec.minH) e.setAttribute('y', (n.base - spec.minH / 2).toFixed(2));
      } else if (spec.tag === 'line') {
        e.setAttribute('x1', n.x1.toFixed(2)); e.setAttribute('x2', n.x2.toFixed(2));
        e.setAttribute('y1', n.y1.toFixed(2)); e.setAttribute('y2', n.y2.toFixed(2));
      } else if (spec.tag === 'text' || spec.tag === 'g') {
        if (spec.tag === 'text') { e.setAttribute('x', n.x.toFixed(2)); e.setAttribute('y', n.y.toFixed(2)); }
        else e.setAttribute('transform', `translate(${n.x.toFixed(2)},${n.y.toFixed(2)})`);
      } else if (spec.tag === 'circle') {
        e.setAttribute('cx', n.x.toFixed(2)); e.setAttribute('cy', n.y.toFixed(2)); e.setAttribute('r', Math.max(0, n.r).toFixed(2));
      }
      e.style.opacity = Math.max(0, Math.min(1, n.op)).toFixed(3);
      ['fill', 'stroke'].forEach((k) => {
        const a = node.col && node.col[k], b = spec[k];
        const f = mix < 1 && a && b && a !== b && a !== 'none' && b !== 'none' ? mixer(a, b) : null;
        if (f) e.style[k] = f(mix);
        else e.style[k] = b ? (b === 'none' ? 'none' : `var(--${b})`) : '';
      });
    }
    function create(spec) {
      const e = s(spec.tag, null, layers[spec.layer] || svg);
      if (spec.cls) e.setAttribute('class', spec.cls);
      return { el: e, spec: null, num: null, col: null };
    }
    function setStatic(node, spec) {
      const e = node.el;
      if (spec.cls !== (node.spec && node.spec.cls)) e.setAttribute('class', spec.cls || '');
      if (spec.tag === 'text') {
        if (!node.spec || node.spec.text !== spec.text) rich(e, spec.text);
        e.setAttribute('text-anchor', spec.anchor || 'start');
      }
      if (spec.sw != null) e.style.strokeWidth = spec.sw;
      if (spec.dash != null) e.style.strokeDasharray = spec.dash;
      if (spec.rx != null) e.setAttribute('rx', spec.rx);
      if (spec.fop != null) e.style.fillOpacity = spec.fop; else e.style.fillOpacity = '';
    }
    function numOf(spec) {
      const n = {};
      Object.keys(spec.n).forEach((k) => (n[k] = spec.n[k]));
      n.op = spec.op == null ? 1 : spec.op;
      return n;
    }
    // the clock is performance.now(), not the rAF timestamp: the two can disagree (a frame stamped before the click)
    function frame() {
      const now = performance.now();
      const p = dur > 0 ? Math.max(0, Math.min(1, (now - t0) / dur)) : 1;
      const e = ease(p);
      nodes.forEach((node, key) => {
        const target = to.get(key);
        const spec = target || node.spec;
        const a = from.get(key) || node.num || numOf(spec);
        const b = target ? numOf(target) : Object.assign({}, a, { op: 0 });
        const n = {};
        Object.keys(b).forEach((k) => {
          const va = a && a[k] != null ? a[k] : b[k];
          let f = e;
          // appearing elements fade in late, disappearing ones fade out early: no two labels share a frame
          if (k === 'op' && va < 0.02 && b[k] > va) f = ease(Math.max(0, (p - 0.42) / 0.58));
          else if (k === 'op' && b[k] < 0.02 && va > b[k]) f = ease(Math.min(1, p / 0.4));
          n[k] = va + (b[k] - va) * f;
        });
        node.num = n;
        apply(node, spec, n, e);
      });
      if (p < 1) raf = requestAnimationFrame(frame);
      else {
        raf = 0;
        nodes.forEach((node, key) => {
          if (!to.has(key)) { node.el.remove(); nodes.delete(key); } else node.col = { fill: to.get(key).fill, stroke: to.get(key).stroke };
        });
      }
    }
    return {
      set(list, duration) {
        if (raf) cancelAnimationFrame(raf);
        raf = 0;
        cache = {};
        from = new Map();
        nodes.forEach((node, key) => from.set(key, node.num || (node.spec ? numOf(node.spec) : null)));
        to = new Map();
        list.forEach((spec) => {
          to.set(spec.key, spec);
          let node = nodes.get(spec.key), fresh = false;
          if (!node) {
            fresh = true;
            node = create(spec);
            nodes.set(spec.key, node);
            const start = numOf(spec);
            if (spec.enter) Object.assign(start, spec.enter);
            else start.op = 0;
            from.set(spec.key, start);
            node.num = start;
            node.col = { fill: spec.fill, stroke: spec.stroke };
          } else if (node.spec && node.spec.layer !== spec.layer && layers[spec.layer]) layers[spec.layer].appendChild(node.el);
          setStatic(node, spec);
          if (node.col && node.spec) node.col = { fill: node.spec.fill, stroke: node.spec.stroke };
          node.spec = spec;
          if (fresh) apply(node, spec, node.num, 1);   // placed (and transparent) before the first frame
        });
        // no frames run in a hidden tab: jump straight to the end state there
        dur = document.hidden ? 0 : duration || 0;
        t0 = performance.now();
        if (dur > 0) raf = requestAnimationFrame(frame);
        else frame();
      },
      busy: () => !!raf,
      destroy() { if (raf) cancelAnimationFrame(raf); nodes.forEach((n) => n.el.remove()); nodes.clear(); },
    };
  }

  // ================================================================ (a) Morse-4d step by step
  const STEPS = [
    { name: 'Input', head: 'input block' },
    { name: 'Rotate', head: 'rotated, y = z R' },
    { name: 'Stretch', head: 'stretched, y × 2^{−u}' },
    { name: 'Round', head: 'rounded, best of 4 microscales per group' },
    { name: 'Rotate back', head: 'rotated back, × 2^{u} / c' },
  ];

  css('mv-style-encoder', `
.mv-encoder-root { font-family: var(--font-ui); color: var(--ink); width: 100%; min-width: 0; }
.mv-encoder-bar { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; justify-content: space-between; margin: 0 0 6px; }
.mv-encoder-bar .seg button { min-height: 32px; min-width: 32px; font-variant-numeric: tabular-nums; }
.mv-encoder-right { display: flex; flex-wrap: wrap; gap: 8px; }
.mv-encoder-steps button .mv-encoder-no { font-family: var(--font-mono); font-size: 11.5px; margin-right: 6px; opacity: .75; }
.mv-encoder-narrow .mv-encoder-steps button .mv-encoder-nm { display: none; }
.mv-encoder-narrow .mv-encoder-steps button .mv-encoder-no { margin-right: 0; opacity: 1; font-size: 12.5px; }
.mv-encoder-narrow .mv-encoder-steps button { padding-inline: 13px; }
.mv-encoder-svg { display: block; width: 100%; height: auto; overflow: visible; user-select: none; -webkit-user-select: none; }
.mv-encoder-svg text { font-family: var(--font-ui); font-size: 11.5px; fill: var(--muted); }
.mv-encoder-svg .mv-encoder-ink { fill: var(--ink); }
.mv-encoder-svg .mv-encoder-faint { fill: var(--faint); }
.mv-encoder-svg .mv-encoder-head { fill: var(--ink); font-size: 12.5px; }
.mv-encoder-svg .mv-encoder-strong { fill: var(--ink); font-size: 12px; font-weight: 600; }
.mv-encoder-svg .mv-encoder-num { font-family: var(--font-mono); font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
.mv-encoder-svg .mv-encoder-val { font-family: var(--font-mono); font-size: 13.5px; fill: var(--ink); font-variant-numeric: tabular-nums; }
.mv-encoder-svg .mv-encoder-math { font-family: var(--font-display); font-style: italic; font-size: 14px; fill: var(--ink); }
.mv-encoder-legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12px; color: var(--muted); margin-top: 8px; }
.mv-encoder-legend span { display: inline-flex; align-items: center; gap: 6px; }
.mv-encoder-legend i { width: 12px; height: 12px; border-radius: 2px; display: inline-block; }
`);

  MV.encoder = function (el, opts) {
    opts = opts || {};
    const B = actualBlock();
    if (!B) { el.textContent = ''; return { destroy() {} }; }
    const root = h('div', { class: 'mv-encoder-root', role: 'region',
      'aria-label': 'Morse-4d encoding one actual 64-value gradient block, step by step: input, rotation, stretch, rounding with the best of four microscales, decoding' }, el);
    const bar = h('div', { class: 'mv-encoder-bar' }, root);
    const stepSeg = h('div', { class: 'seg mv-encoder-steps', role: 'group', 'aria-label': 'Step' }, bar);
    const stepBtns = STEPS.map((st, i) => {
      const b = h('button', { type: 'button', 'aria-pressed': 'false', 'aria-label': `Step ${i + 1}: ${st.name}` }, stepSeg);
      h('span', { class: 'mv-encoder-no', text: String(i + 1) }, b);
      h('span', { class: 'mv-encoder-nm', text: st.name }, b);
      return b;
    });
    const right = h('div', { class: 'mv-encoder-right' }, bar);
    const tSeg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Playback' }, right);
    const bPrev = h('button', { type: 'button', 'aria-label': 'Previous step', text: 'Prev' }, tSeg);
    const bPlay = h('button', { type: 'button', 'aria-pressed': 'false', text: 'Play' }, tSeg);
    const bNext = h('button', { type: 'button', 'aria-label': 'Next step', text: 'Next' }, tSeg);
    const dSeg = h('div', { class: 'seg' }, right);
    const bDraw = h('button', { type: 'button', 'aria-label': 'New draw of the rotation R and the stretch u', text: 'New draw' }, dSeg);

    const svg = s('svg', { class: 'mv-encoder-svg', role: 'img' }, root);
    const desc = s('desc', null, svg);
    const layers = {};
    ['back', 'grid', 'bars', 'lines', 'text'].forEach((k) => (layers[k] = s('g', null, svg)));
    const anim = Animator(svg, layers);
    const live = h('p', { 'aria-live': 'polite', style: 'position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);margin:0' }, root);
    const legend = h('div', { class: 'mv-encoder-legend', 'aria-hidden': 'true' }, root);
    // one key per step: what the filled bars are, and what the outlines are
    const KEYS = [
      [['faint', 'input values']],
      [['faint', 'rotated values']],
      [['faint', 'stretched values']],
      [['morse4', 'rounded, s × FP4 value'], ['outline', 'before rounding']],
      [['morse4', 'Morse-4d output'], ['outline', 'input']],
    ];
    function setLegend(i) {
      legend.innerHTML = KEYS[i].map(([k, t]) => `<span><i style="${k === 'outline' ? 'box-shadow:inset 0 0 0 1.5px var(--ink)' : `background:var(--${k})`}"></i>${t}</span>`).join('');
    }

    let drawState = opts.draw != null ? (opts.draw >>> 0) : 3;
    let E = encodeBlock(B.z, makeDraw(drawState));
    let stepIx = Math.max(0, Math.min(4, (opts.step || (reduced() ? 4 : 1)) - 1));
    let W = 0, Lh = null;
    let playing = false, userPaused = !!reduced() || opts.autoplay === false, timer = 0;

    const D = () => {
      const all = B.z.concat(E.y, E.zhat).map(Math.abs);
      return Math.max(3.5, 1.06 * Math.max.apply(null, all));
    };

    function layout(w) {
      const narrow = w < 560, below = w < 900;   // two-by-two slots; readout under the detail
      const L = narrow ? 26 : 34;
      const L0 = {};
      L0.narrow = narrow; L0.below = below; L0.w = w; L0.L = L;
      // strip
      L0.headY = 13;
      L0.sTop = 30; L0.sH = narrow ? 70 : 92;
      L0.sBot = L0.sTop + L0.sH;
      const gap = narrow ? 6 : 12;
      const pitch = (w - L - 3 * gap) / 64;
      L0.sx = (i) => L + (Math.floor(i / 16) * gap) + (i + 0.5) * pitch;
      L0.sbw = Math.max(1.6, pitch * (narrow ? 0.62 : 0.6));
      L0.gx0 = (k) => L + k * gap + 16 * k * pitch;
      L0.gx1 = (k) => L + k * gap + 16 * (k + 1) * pitch;
      L0.glabY = L0.sBot + 16;
      // detail
      L0.dTop = L0.glabY + (narrow ? 34 : 34);
      const readW = below ? 0 : Math.max(250, Math.min(330, w * 0.3));
      L0.dx0 = L;
      L0.dx1 = below ? w - 2 : w - readW - 36;
      L0.gut = narrow ? 68 : 84;                    // label gutter right of the single chart
      L0.dHead = 18;
      L0.dH = narrow ? 240 : 206;
      L0.dBot = L0.dTop + L0.dH;
      // readout
      L0.rx = below ? L : w - readW;
      L0.rTop = below ? L0.dBot + 26 : L0.dTop;
      L0.rw = below ? w - L : readW;
      L0.H = below ? L0.rTop + 116 : L0.dBot + 8;
      // single chart geometry
      L0.single = { x0: L0.dx0, x1: L0.dx1 - L0.gut, top: L0.dTop + L0.dHead + 4, bot: L0.dBot - 6 };
      // four slots: one row of four (wide) or two by two (narrow)
      const sl = [];
      const sg = narrow ? 14 : 18;
      if (narrow) {
        const sw = (L0.dx1 - L0.dx0 - sg) / 2, sh = (L0.dH - 10) / 2;
        for (let c = 0; c < 4; c++) {
          const x0 = L0.dx0 + (c % 2) * (sw + sg), y0 = L0.dTop + Math.floor(c / 2) * (sh + 10);
          sl.push({ x0, x1: x0 + sw, head: y0 + 11, top: y0 + 22, bot: y0 + sh - 18, foot: y0 + sh - 4 });
        }
      } else {
        const sw = (L0.dx1 - L0.dx0 - 3 * sg) / 4;
        for (let c = 0; c < 4; c++) {
          const x0 = L0.dx0 + c * (sw + sg);
          sl.push({ x0, x1: x0 + sw, head: L0.dTop + 11, top: L0.dTop + L0.dHead + 8, bot: L0.dBot - 24, foot: L0.dBot - 6 });
        }
      }
      L0.slots = sl;
      return L0;
    }

    function scene(stepI) {
      const Ly = Lh, out = [];
      const dom = D();
      const sy = (v) => Ly.sTop + Ly.sH / 2 - (v / dom) * (Ly.sH / 2);
      const sBase = sy(0);
      const gi = B.gi, gr = E.groups[gi];
      const best = gr.best;
      const strong = (k) => (Math.floor(k / 16) === gi ? 1 : 0.55);
      // strip axis: ticks and zero line
      const tks = dom > 4.5 ? [-4, 0, 4] : [-3, 0, 3];
      tks.forEach((t) => {
        out.push({ key: `s-grid${t}`, tag: 'line', layer: 'grid', stroke: t ? 'rule' : 'rule-strong', sw: 1,
          n: { x1: Ly.L - 4, x2: Ly.w, y1: sy(t), y2: sy(t) } });
        out.push({ key: `s-tick${t}`, tag: 'text', layer: 'text', cls: 'mv-encoder-num', anchor: 'end', text: fx(t, 0),
          n: { x: Ly.L - 8, y: sy(t) + 3.5 } });
      });
      out.push({ key: 's-band', tag: 'rect', layer: 'back', fill: 'surface', stroke: 'none', rx: 4,
        n: { x: (Ly.gx0(gi) + Ly.gx1(gi)) / 2, w: Ly.gx1(gi) - Ly.gx0(gi) + (Ly.narrow ? 6 : 10), top: Ly.sTop - 6, base: Ly.glabY + 6 } });
      out.push({ key: 's-title', tag: 'text', layer: 'text', cls: 'mv-encoder-head', text: Ly.narrow ? 'value / RMS' : 'actual gradient block, 64 values · value / RMS',
        n: { x: 0, y: Ly.headY } });
      out.push({ key: `s-step${stepI}`, tag: 'text', layer: 'text', cls: '', anchor: 'end', text: STEPS[stepI].head,
        n: { x: Ly.w, y: Ly.headY } });
      for (let k = 0; k < 4; k++) {
        const lab = Ly.narrow ? `${k + 1}` : `group ${k + 1}`;
        out.push({ key: `s-glab${k}`, tag: 'text', layer: 'text', cls: k === gi ? 'mv-encoder-ink' : 'mv-encoder-faint', anchor: 'middle',
          text: k === gi ? (Ly.narrow ? `group ${k + 1}` : `group ${k + 1} · detail`) : lab, n: { x: (Ly.gx0(k) + Ly.gx1(k)) / 2, y: Ly.glabY } });
      }
      // strip bars: value per step, colour per step
      const sv = [B.z, E.y, E.ys, E.yhat, E.zhat][stepI];
      const cmp = stepI === 3 ? E.ys : stepI === 4 ? B.z : null;
      const fp4 = stepI >= 3;
      for (let i = 0; i < 64; i++) {
        out.push({ key: `sb${i}`, tag: 'rect', layer: 'bars', fill: fp4 ? 'morse4' : 'faint', stroke: 'none',
          op: strong(i), n: { x: Ly.sx(i), w: Ly.sbw, top: sy(sv[i]), base: sBase } });
        out.push({ key: `so${i}`, tag: 'rect', layer: 'lines', fill: 'none', stroke: 'ink', sw: Ly.narrow ? 0.7 : 0.9,
          op: cmp ? strong(i) : 0, n: { x: Ly.sx(i), w: Ly.sbw, top: sy(cmp ? cmp[i] : sv[i]), base: sBase } });
      }
      // zoom connectors
      const four = stepI === 3;
      const dx1 = four ? Ly.slots[Ly.narrow ? 1 : 3].x1 : Ly.single.x1;
      out.push({ key: 'z-l', tag: 'line', layer: 'grid', stroke: 'rule-strong', sw: 1, n: { x1: Ly.gx0(gi) - (Ly.narrow ? 3 : 5), y1: Ly.glabY + 6, x2: Ly.dx0, y2: Ly.dTop - 8 } });
      out.push({ key: 'z-r', tag: 'line', layer: 'grid', stroke: 'rule-strong', sw: 1, n: { x1: Ly.gx1(gi) + (Ly.narrow ? 3 : 5), y1: Ly.glabY + 6, x2: dx1, y2: Ly.dTop - 8 } });

      // detail: four copies of the group; merged into one chart except in the rounding step
      const gv = (arr) => arr.slice(16 * gi, 16 * gi + 16);
      const vals = gv([B.z, E.y, E.ys, E.ys, E.zhat][stepI]);
      const amaxS = gr.amax;
      for (let c = 0; c < 4; c++) {
        let x0, x1, top, bot, dmax;
        if (four) { const sl = Ly.slots[c]; x0 = sl.x0; x1 = sl.x1; top = sl.top; bot = sl.bot; dmax = 1.14 * amaxS; }
        else { x0 = Ly.single.x0; x1 = Ly.single.x1; top = Ly.single.top; bot = Ly.single.bot; dmax = dom; }
        const yv = (v) => (top + bot) / 2 - (v / dmax) * ((bot - top) / 2);
        const pitch = (x1 - x0) / 16;
        const bw = pitch * (four ? 0.62 : 0.56);
        const vis = four ? 1 : c === best ? 1 : 0;
        const cand = gr.cands[c];
        for (let j = 0; j < 16; j++) {
          const xj = x0 + (j + 0.5) * pitch;
          const v = four ? cand.hat[j] : vals[j];
          const isFP = four || stepI === 4;
          out.push({ key: `db${c}-${j}`, tag: 'rect', layer: 'bars', fill: isFP ? 'morse4' : 'faint', stroke: 'none',
            op: vis * (four && c !== best ? 0.34 : 1), n: { x: xj, w: bw, top: yv(v), base: yv(0) } });
          const cv = four ? E.ys[16 * gi + j] : stepI === 4 ? B.g[j] : vals[j];
          out.push({ key: `do${c}-${j}`, tag: 'rect', layer: 'lines', fill: 'none', stroke: 'ink', sw: 1,
            op: (four || stepI === 4) ? vis * (four && c !== best ? 0.6 : 1) : 0, n: { x: xj, w: bw, top: yv(cv), base: yv(0) } });
        }
        // zero line of each copy
        out.push({ key: `dz${c}`, tag: 'line', layer: 'grid', stroke: 'rule-strong', sw: 1, op: vis,
          n: { x1: x0, x2: x1, y1: yv(0), y2: yv(0) } });
        if (four) {
          // the candidate's FP4 grid: +-s * levels inside the panel
          LEVELS.slice(1).forEach((lv, li) => [-1, 1].forEach((sg) => {
            const v = sg * lv * cand.s;
            if (Math.abs(v) > dmax) return;
            out.push({ key: `dg${c}-${sg}-${li}`, tag: 'line', layer: 'grid', stroke: 'rule-strong', sw: lv === 6 ? 1 : 0.7,
              dash: lv === 6 ? '3 2' : null, op: 1, n: { x1: x0, x2: x1, y1: yv(v), y2: yv(v) } });
          }));
          const sl = Ly.slots[c];
          const isBest = c === best;
          out.push({ key: `dh${c}`, tag: 'text', layer: 'text', cls: isBest ? 'mv-encoder-strong' : '',
            text: `step ${offName(OFFSETS[c])}${isBest ? '  · best' : ''}`, n: { x: x0, y: sl.head } });
          out.push({ key: `df${c}`, tag: 'text', layer: 'text', cls: 'mv-encoder-num', text: `s = ${cand.s.toFixed(Ly.narrow ? 3 : 4)}`,
            n: { x: x0, y: sl.foot } });
          if (isBest) out.push({ key: `dmark${c}`, tag: 'line', layer: 'grid', stroke: 'morse4', sw: 2,
            n: { x1: x0, x2: x1, y1: sl.head + 5, y2: sl.head + 5 } });
        }
      }
      // value ticks of the single detail chart, the strip's tick values
      {
        const sc = Ly.single;
        const yv = (v) => (sc.top + sc.bot) / 2 - (v / dom) * ((sc.bot - sc.top) / 2);
        tks.forEach((t) => out.push({ key: `d-tick${t}`, tag: 'text', layer: 'text', cls: 'mv-encoder-num', anchor: 'end', text: fx(t, 0),
          op: four ? 0 : 1, n: { x: Ly.L - 8, y: yv(t) + 3.5 } }));
      }
      // single-chart labels: amax lines in the right gutter
      if (!four) {
        const sc = Ly.single, dmax = dom;
        const yv = (v) => (sc.top + sc.bot) / 2 - (v / dmax) * ((sc.bot - sc.top) / 2);
        const am = [amaxOf(gv(B.z)), amaxOf(gv(E.y)), amaxS, null, null][stepI];
        const ghost = [null, amaxOf(gv(B.z)), amaxOf(gv(E.y)), null, null][stepI];
        out.push({ key: 'd-head', tag: 'text', layer: 'text', cls: 'mv-encoder-head',
          text: `group ${gi + 1}, 16 values`, n: { x: sc.x0, y: Ly.dTop + 11 } });
        if (am != null) {
          let ya = yv(am), yg = ghost != null ? yv(ghost) : null;
          [1, -1].forEach((sg) => {
            out.push({ key: `d-am${sg}`, tag: 'line', layer: 'lines', stroke: 'ink', sw: 1, dash: '4 3',
              n: { x1: sc.x0 - 2, x2: sc.x1 + 4, y1: yv(sg * am), y2: yv(sg * am) } });
            out.push({ key: `d-gh${sg}`, tag: 'line', layer: 'grid', stroke: 'faint', sw: 1, dash: '2 3', op: ghost != null ? 1 : 0,
              n: { x1: sc.x0 - 2, x2: sc.x1 + 4, y1: yv(sg * (ghost != null ? ghost : am)), y2: yv(sg * (ghost != null ? ghost : am)) } });
          });
          let la = ya + 4, lg = yg != null ? yg + 4 : null;
          if (lg != null && Math.abs(la - lg) < 14) { if (la > lg) la = lg + 14; else lg = la + 14; }
          const lx = Ly.below ? Ly.w : sc.x1 + Ly.gut;
          out.push({ key: `d-amlab${stepI}`, tag: 'text', layer: 'text', cls: 'mv-encoder-ink', anchor: 'end', text: `amax ${am.toFixed(2)}`,
            n: { x: lx, y: la } });
          out.push({ key: `d-ghlab${stepI}`, tag: 'text', layer: 'text', cls: 'mv-encoder-faint', anchor: 'end', text: `was ${ghost != null ? ghost.toFixed(2) : ''}`,
            op: ghost != null ? 1 : 0, n: { x: lx, y: lg != null ? lg : la } });
        }
        if (stepI === 0) {
          const zj = gv(B.z), jm = zj.reduce((m, v, j) => (Math.abs(v) > Math.abs(zj[m]) ? j : m), 0);
          const pitch = (sc.x1 - sc.x0) / 16;
          const up = zj[jm] >= 0;
          out.push({ key: 'd-out', tag: 'text', layer: 'text', cls: 'mv-encoder-ink', anchor: 'middle', text: 'outlier',
            n: { x: sc.x0 + (jm + 0.5) * pitch, y: up ? yv(zj[jm]) - 18 : yv(zj[jm]) + 30 } });
        }
      }
      // readout
      const R = [];
      const rx = Ly.rx, ry = Ly.rTop;
      const row = (key, label, value, x, y, cls) => {
        R.push({ key: `r-${key}-l`, tag: 'text', layer: 'text', cls: '', text: label, n: { x, y } });
        R.push({ key: `r-${key}-v`, tag: 'text', layer: 'text', cls: cls || 'mv-encoder-val', text: value, n: { x, y: y + 19 } });
      };
      const cols = Ly.narrow ? 2 : 3, colW = Ly.rw / cols;
      const pos = (i) => (Ly.below ? [rx + (i % cols) * colW, ry + Math.floor(i / cols) * 48] : [rx, ry + 11 + i * 50]);
      const amIn = amaxOf(gv(B.z)), amRot = amaxOf(gv(E.y));
      const rmsS = sci(B.rms);
      if (stepI === 0) {
        row('0a', 'amax, group ' + (gi + 1), amIn.toFixed(2), ...pos(0));
        row('0b', 'block RMS', `${rmsS.m} × 10^{${rmsS.e < 0 ? MINUS + -rmsS.e : rmsS.e}}`, ...pos(1));
      } else if (stepI === 1) {
        row('1a', 'amax, before → after', `${amIn.toFixed(2)} → ${amRot.toFixed(2)}`, ...pos(0));
        row('1b', 'R', 'Haar, 64 × 64', ...pos(1));
      } else if (stepI === 2) {
        row('2a', 'u ~ U[0, 1)', E.u.toFixed(3), ...pos(0));
        row('2b', 'stretch 2^{−u}', (2 ** -E.u).toFixed(3), ...pos(1));
        row('2c', 'amax, before → after', `${amRot.toFixed(2)} → ${amaxS.toFixed(2)}`, ...pos(2));
      } else if (stepI === 4) {
        const gz = gv(B.z), gh = gv(E.zhat);
        const gre = norm(gh.map((v, j) => v - gz[j])) / norm(gz);
        row('4a', 'relative error, this draw', E.rel.toFixed(3), ...pos(0));
        row('4b', `group ${gi + 1} only`, gre.toFixed(3), ...pos(1));
        row('4c', 'scale back', `2^{${E.u.toFixed(3)}} / ${C4.toFixed(5)}`, ...pos(2));
      }
      if (stepI === 3) {
        // four bars: each candidate's squared error, common baseline
        const top = ry + (Ly.below ? 0 : 11);
        R.push({ key: 'r-3-t', tag: 'text', layer: 'text', cls: '', text: Ly.below ? 'squared error, group ' + (gi + 1) : 'squared error per microscale', n: { x: rx, y: top } });
        const lw = Ly.narrow ? 58 : 64, nw = 56;
        const bx0 = rx + lw, bx1 = bx0 + Math.min(360, Ly.rw - lw - nw);
        const emax = Math.max.apply(null, gr.cands.map((c) => c.err)) || 1;
        gr.cands.forEach((cd, c) => {
          const yy = top + 14 + c * (Ly.below ? 24 : 30);
          const isBest = c === best;
          R.push({ key: `r-3-l${c}`, tag: 'text', layer: 'text', cls: isBest ? 'mv-encoder-strong' : '', text: `step ${offName(OFFSETS[c])}`,
            n: { x: rx, y: yy + 12 } });
          const bwid = Math.max(1.5, ((bx1 - bx0) * cd.err) / emax);
          R.push({ key: `r-3-b${c}`, tag: 'rect', layer: 'bars', fill: 'morse4', stroke: 'none', rx: 1.5, op: isBest ? 1 : 0.34,
            n: { x: bx0 + bwid / 2, w: bwid, top: yy + 1, base: yy + 15 } });
          R.push({ key: `r-3-v${c}`, tag: 'text', layer: 'text', cls: isBest ? 'mv-encoder-val' : 'mv-encoder-num', text: cd.err.toFixed(4),
            n: { x: bx0 + bwid + 6, y: yy + 12 } });
        });
      }
      return out.concat(R);
    }

    function describe() {
      const gr = E.groups[B.gi];
      const txt = [
        `Step 1, input: the actual 64-value block; group ${B.gi + 1} has amax ${amaxOf(B.g).toFixed(2)} times the block RMS.`,
        `Step 2, rotated by a Haar-random 64 by 64 orthogonal matrix: the group's amax goes from ${amaxOf(B.g).toFixed(2)} to ${amaxOf(E.y.slice(16 * B.gi, 16 * B.gi + 16)).toFixed(2)}.`,
        `Step 3, stretched by 2 to the minus u with u = ${E.u.toFixed(3)}.`,
        `Step 4, four microscales tried for the group; squared errors ${gr.cands.map((c, i) => `step ${offName(OFFSETS[i])}: ${c.err.toFixed(4)}`).join(', ')}; the best is step ${offName(OFFSETS[gr.best])}.`,
        `Step 5, rotated back and scaled by 2 to the u over c: relative error ${E.rel.toFixed(3)} for this draw.`,
      ][stepIx];
      desc.textContent = txt;
      svg.setAttribute('aria-label', txt);
      if (!playing) live.textContent = txt;   // announce reader-driven changes only, not autoplay
    }

    function render(animate) {
      const w = Math.floor(root.getBoundingClientRect().width);
      if (!w) return;
      if (w !== W) { W = w; Lh = layout(w); root.classList.toggle('mv-encoder-narrow', w < 560); animate = false; }
      svg.setAttribute('viewBox', `0 0 ${W} ${Lh.H}`);
      svg.setAttribute('height', Lh.H);
      anim.set(scene(stepIx), animate && !reduced() ? 820 : 0);
      stepBtns.forEach((b, i) => b.setAttribute('aria-pressed', String(i === stepIx)));
      setLegend(stepIx);
      describe();
    }

    function go(i, animate) { stepIx = (i + 5) % 5; render(animate !== false); }
    function newDraw() {
      drawState = (Math.random() * 4294967296) >>> 0;
      E = encodeBlock(B.z, makeDraw(drawState));
      render(true);
    }
    const DWELL = [2600, 2600, 2400, 4200, 3600];
    function schedule() {
      clearTimeout(timer);
      if (!playing) return;
      timer = setTimeout(() => {
        if (!playing) return;
        if (stepIx === 4) { drawState = (Math.random() * 4294967296) >>> 0; E = encodeBlock(B.z, makeDraw(drawState)); go(0); }
        else go(stepIx + 1);
        schedule();
      }, DWELL[stepIx]);
    }
    function setPlaying(on) {
      playing = on;
      bPlay.textContent = on ? 'Pause' : 'Play';
      bPlay.setAttribute('aria-pressed', String(on));
      schedule();
    }
    const stopUser = () => { userPaused = true; setPlaying(false); };
    stepBtns.forEach((b, i) => b.addEventListener('click', () => { stopUser(); go(i); }));
    bPrev.addEventListener('click', () => { stopUser(); go(stepIx - 1); });
    bNext.addEventListener('click', () => { stopUser(); go(stepIx + 1); });
    bPlay.addEventListener('click', () => { if (playing) stopUser(); else { userPaused = false; setPlaying(true); } });
    bDraw.addEventListener('click', () => { newDraw(); if (playing) schedule(); });

    // only a width change re-lays out (a height change, e.g. the legend wrapping, must not cut a transition short)
    let roRaf = 0;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(roRaf);
      roRaf = requestAnimationFrame(() => { if (Math.floor(root.getBoundingClientRect().width) !== W) render(false); });
    });
    ro.observe(root);
    const io = watchVisible(root, (v) => {
      if (v && !userPaused && !playing) setPlaying(true);
      else if (!v && playing) setPlaying(false);
    });
    render(false);

    return {
      destroy() { clearTimeout(timer); cancelAnimationFrame(roRaf); ro.disconnect(); io.disconnect(); anim.destroy(); root.remove(); },
      step: (i) => { stopUser(); go(i - 1, false); },
    };
  };
  // ================================================================ (b) error against the microscale
  css('mv-style-microscale', `
.mv-microscale-root { font-family: var(--font-ui); color: var(--ink); width: 100%; min-width: 0; }
.mv-microscale-bar { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; justify-content: space-between; margin: 0 0 6px; }
.mv-microscale-bar .seg button { min-height: 32px; }
.mv-microscale-narrow .mv-microscale-bar .seg button { padding-inline: 9px; }
.mv-microscale-svg { display: block; width: 100%; height: auto; overflow: visible; user-select: none; -webkit-user-select: none; }
.mv-microscale-svg text { font-family: var(--font-ui); font-size: 11.5px; fill: var(--muted); }
.mv-microscale-svg .mv-microscale-ink { fill: var(--ink); }
.mv-microscale-svg .mv-microscale-faint { fill: var(--faint); }
.mv-microscale-svg .mv-microscale-axis { fill: var(--ink); font-size: 12px; }
.mv-microscale-svg .mv-microscale-num { font-family: var(--font-mono); font-size: 11px; fill: var(--muted); font-variant-numeric: tabular-nums; }
.mv-microscale-svg .mv-microscale-halo { paint-order: stroke; stroke: var(--bg); stroke-width: 4px; stroke-linejoin: round; }
.mv-microscale-svg .mv-microscale-val { font-family: var(--font-mono); font-size: 12.5px; fill: var(--ink); font-variant-numeric: tabular-nums; }
.mv-microscale-hit { fill: transparent; cursor: ew-resize; touch-action: pan-y; }
.mv-microscale-handle { cursor: ew-resize; outline: none; touch-action: pan-y; }
.mv-microscale-handle .mv-microscale-ring { fill: none; stroke: var(--accent); stroke-width: 2; opacity: 0; }
.mv-microscale-handle:focus-visible .mv-microscale-ring { opacity: 1; }
.mv-microscale-legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12px; color: var(--muted); margin-top: 8px; }
.mv-microscale-legend span { display: inline-flex; align-items: center; gap: 6px; }
.mv-microscale-legend svg { width: 16px; height: 12px; overflow: visible; }
`);

  MV.microscale = function (el, opts) {
    opts = opts || {};
    const B = actualBlock();
    if (!B) { el.textContent = ''; return { destroy() {} }; }
    const g = B.g, amax = amaxOf(g);
    const n6 = roundM3(amax / 6), n4 = roundM3(amax / 4);
    const c4 = OFFSETS.map((k) => step(n6, k)).map((sv) => ({ s: sv, err: sse(g, sv) }));
    let b4 = 0; c4.forEach((c, i) => { if (c.err < c4[b4].err) b4 = i; });
    const c2 = [n6, n4].map((sv) => ({ s: sv, err: sse(g, sv) }));
    const b2 = c2[1].err < c2[0].err ? 1 : 0;
    const LO = 0.75 * amax / 6, HI_W = 1.4 * amax / 4, HI_N = 1.2 * amax / 4;
    const curve = errorCurve(g, LO, HI_W);
    const opt = curve.opt;
    const e4m3 = [];
    for (let i = gridIndex(roundM3(LO)) - 1; fromIndex(i) <= HI_W * 1.01; i++) { const v = fromIndex(i); if (v >= LO && v <= HI_W) e4m3.push(v); }
    let bestGrid = e4m3.reduce((b, v) => (sse(g, v) < sse(g, b) ? v : b), e4m3[0]);
    const onGrid = (v) => v > 0 && Math.abs(fromIndex(gridIndex(v)) - v) < 1e-12;
    const presets = [
      { id: 'six', label: 'amax/6', s: n6 },
      { id: 'four', label: 'amax/4', s: n4 },
      { id: 'best', label: 'Morse-4d best', s: c4[b4].s },
      { id: 'opt', label: 'optimum', s: opt.s },
    ];

    const root = h('div', { class: 'mv-microscale-root', role: 'region',
      'aria-label': 'Squared error of one actual gradient group against its microscale, with a slider on the microscale' }, el);
    const bar = h('div', { class: 'mv-microscale-bar' }, root);
    const seg = h('div', { class: 'seg', role: 'group', 'aria-label': 'Jump to a microscale' }, bar);
    const pbtn = presets.map((p) => {
      const b = h('button', { type: 'button', 'aria-pressed': 'false', text: p.label }, seg);
      b.addEventListener('click', () => { active = p.id; glideTo(p.s); });
      return b;
    });
    const svg = s('svg', { class: 'mv-microscale-svg' }, root);
    const legend = h('div', { class: 'mv-microscale-legend', 'aria-hidden': 'true' }, root);
    const sw = (body) => `<svg viewBox="0 0 16 12">${body}</svg>`;
    legend.innerHTML =
      `<span>${sw('<circle cx="8" cy="6" r="4.6" style="fill:var(--bg);stroke:var(--morse4);stroke-width:1.8"/>')}Morse-4d candidates</span>` +
      `<span>${sw('<circle cx="8" cy="6" r="4.6" style="fill:var(--bg);stroke:var(--morse2);stroke-width:1.8"/>')}Morse-2d candidates</span>` +
      `<span>${sw('<circle cx="8" cy="6" r="4.6" style="fill:var(--morse4);stroke:var(--bg);stroke-width:1.5"/>')}filled: kept, lowest error</span>` +
      `<span>${sw('<path d="M8,0.6 L13.4,6 L8,11.4 L2.6,6 Z" style="fill:var(--ink);stroke:var(--bg);stroke-width:1.2"/>')}optimum, any s</span>` +
      `<span>${sw('<circle cx="8" cy="6" r="3.4" style="fill:var(--ink);stroke:var(--bg);stroke-width:1.2"/>')}rounded, s × FP4</span>`;

    let cur = opts.s != null ? +opts.s : n6;
    let active = opts.s != null ? null : 'six';   // the preset last chosen; amax/6 and Morse-4d best can coincide
    const bestE = sse(g, bestGrid);
    let W = 0, G0 = null, raf = 0;
    const st = {};

    function niceTicks(lo, hi, n) { return window.d3 ? d3.ticks(lo, hi, n) : [lo, hi]; }

    function build(w) {
      svg.textContent = '';
      const narrow = w < 560;
      root.classList.toggle('mv-microscale-narrow', narrow);
      const hi = narrow ? HI_N : HI_W;
      const m = { l: narrow ? 64 : 70, r: 16 };
      const iw = w - m.l - m.r;
      const top = narrow ? 46 : 32, ph = narrow ? 144 : 132;
      const axisY = top + ph;
      const rail4 = axisY + 54, rail2 = rail4 + 18;
      const vHead = rail2 + 32;
      const vTop = vHead + (narrow ? 36 : 22), vH = 90;
      const vBot = vTop + vH;
      const rTop = vBot + 8, rH = 30;
      const H = rTop + rH + 4;
      svg.setAttribute('viewBox', `0 0 ${w} ${H}`);
      svg.setAttribute('height', H);
      const x = (v) => m.l + ((v - LO) / (hi - LO)) * iw;
      const xinv = (px) => LO + ((px - m.l) / iw) * (hi - LO);
      const emaxC = Math.max.apply(null, c4.concat(c2).map((c) => c.err));
      const ymax = 3.1 * emaxC;
      const y = (e) => axisY - (Math.min(e, ymax * 1.3) / ymax) * ph;
      const gr = s('g', null, svg);
      // y axis
      niceTicks(0, ymax, 3).forEach((t) => {
        s('line', { x1: m.l, x2: m.l + iw, y1: y(t), y2: y(t), style: `stroke:var(${t ? '--rule' : '--rule-strong'});stroke-width:1` }, gr);
        s('text', { class: 'mv-microscale-num', x: m.l - 8, y: y(t) + 3.5, 'text-anchor': 'end', text: (+t.toFixed(2)).toString() }, gr);
      });
      const yl = s('text', { class: 'mv-microscale-axis', x: 0, y: 12 }, gr);
      s('tspan', { text: `squared error, group ${B.gi + 1}` }, yl);
      s('tspan', { class: 'mv-microscale-faint', text: '  ↓ better' }, yl);
      // clip region for the curve
      const cid = 'mv-microscale-clip-' + Math.random().toString(36).slice(2, 8);
      const cp = s('clipPath', { id: cid }, s('defs', null, svg));
      s('rect', { x: m.l - 1, y: top - 6, width: iw + 2, height: ph + 6 }, cp);
      const plot = s('g', { 'clip-path': `url(#${cid})` }, svg);
      // fixed-code parabolas, then their envelope: the error rounding actually gives
      const pathOf = (f, a, b, k) => { let d = ''; for (let i = 0; i <= k; i++) { const sv = a + ((b - a) * i) / k; d += (i ? 'L' : 'M') + x(sv).toFixed(2) + ',' + y(f(sv)).toFixed(2); } return d; };
      curve.pieces.forEach((p) => {
        if (p.s1 < LO || p.s0 > hi) return;
        const span = (hi - LO) * 0.22;
        s('path', { d: pathOf(p.f, Math.max(LO, p.s0 - span), Math.min(hi, p.s1 + span), 40), style: 'fill:none;stroke:var(--rule-strong);stroke-width:0.7' }, plot);
      });
      let d = '';
      curve.pieces.forEach((p) => {
        if (p.s1 < LO || p.s0 > hi) return;
        const a = Math.max(LO, p.s0), b = Math.min(hi, p.s1);
        const k = Math.max(2, Math.ceil(((x(b) - x(a)) / 2)));
        for (let i = 0; i <= k; i++) { const sv = a + ((b - a) * i) / k; d += (d ? 'L' : 'M') + x(sv).toFixed(2) + ',' + y(p.f(sv)).toFixed(2); }
      });
      s('path', { d, style: 'fill:none;stroke:var(--bf16);stroke-width:2;stroke-linejoin:round' }, plot);
      // the highest point between the two lowest basins: where the curve stops being convex
      const mins = [], maxs = [];
      const pts = [];
      curve.pieces.forEach((p) => { if (p.s1 > LO && p.s0 < hi) pts.push([p.s0, p.f(p.s0)]); });
      for (let i = 1; i + 1 < pts.length; i++) { if (pts[i][1] > pts[i - 1][1] && pts[i][1] > pts[i + 1][1]) maxs.push(pts[i]); }
      const hump = maxs.filter((q) => q[0] > opt.s).sort((a, b) => a[0] - b[0])[0];
      if (hump && hump[1] < ymax) {
        s('text', { class: 'mv-microscale-ink mv-microscale-halo', x: x(hump[0]) + 8, y: y(hump[1]) + 4, text: 'not convex' }, gr);
      }
      // amax/6 and amax/4 guides
      [[amax / 6, 'amax/6'], [amax / 4, 'amax/4']].forEach(([v, lab]) => {
        if (v < LO || v > hi) return;
        s('line', { x1: x(v), x2: x(v), y1: top - 2, y2: axisY, style: 'stroke:var(--bound);stroke-width:1.1;stroke-dasharray:4 3' }, gr);
        s('text', { x: x(v), y: top - 8, 'text-anchor': 'middle', text: lab }, gr);
      });
      // x axis with E4M3 ticks; labels placed greedily, roundest values first
      s('line', { x1: m.l, x2: m.l + iw, y1: axisY, y2: axisY, style: 'stroke:var(--rule-strong);stroke-width:1' }, gr);
      const vis = e4m3.filter((v) => v <= hi);
      vis.forEach((v) => s('line', { x1: x(v), x2: x(v), y1: axisY, y2: axisY + 5, style: 'stroke:var(--faint);stroke-width:1' }, gr));
      const bitsOf = (v) => { const mi = gridIndex(v) & 7; return mi === 0 ? 0 : mi % 4 === 0 ? 1 : mi % 2 === 0 ? 2 : 3; };
      const placed = [];
      vis.slice().sort((a, b) => bitsOf(a) - bitsOf(b) || a - b).forEach((v) => {
        const txt = String(+v.toFixed(5));
        const half = txt.length * 3.4 + 7;
        const px = x(v);
        if (px - half < m.l - 14 || px + half > m.l + iw + m.r) return;
        if (placed.some((q) => Math.abs(q.px - px) < q.half + half)) return;
        placed.push({ px, half });
        s('text', { class: 'mv-microscale-num', x: px, y: axisY + 18, 'text-anchor': 'middle', text: txt }, gr);
      });
      const xl = s('text', { class: 'mv-microscale-axis', x: m.l + iw / 2, y: axisY + 36, 'text-anchor': 'middle' }, gr);
      s('tspan', { text: 'microscale s' }, xl);
      s('tspan', { class: 'mv-microscale-faint', text: narrow ? '  · ticks: E4M3' : '  · ticks: E4M3 values' }, xl);
      // every E4M3 microscale on the curve
      vis.forEach((v) => { const e = sse(g, v); if (e <= ymax * 1.02) s('circle', { cx: x(v), cy: y(e), r: 3, style: 'fill:var(--bound);stroke:var(--bg);stroke-width:1.3' }, gr); });
      // slider line and ring sit under the markers
      const sl = s('g', { 'pointer-events': 'none' }, svg);
      const sLine = s('line', { y1: axisY, y2: axisY, style: 'stroke:var(--ink);stroke-width:1' }, sl);
      const sDot = s('circle', { r: 8.5, style: 'fill:none;stroke:var(--ink);stroke-width:1.4' }, sl);
      const gm = s('g', null, svg);
      // rails: what each rule tries
      const railLab = (yy, t) => s('text', { x: m.l - 10, y: yy + 4, 'text-anchor': 'end', class: 'mv-microscale-ink', text: t }, gm);
      railLab(rail4, 'Morse-4d'); railLab(rail2, 'Morse-2d');
      [rail4, rail2].forEach((yy) => s('line', { x1: m.l, x2: m.l + iw, y1: yy, y2: yy, style: 'stroke:var(--rule);stroke-width:1' }, gm));
      const diamond = (cx, cy) => s('path', { d: 'M0,-6.2 L6.2,0 L0,6.2 L-6.2,0 Z', transform: `translate(${cx},${cy})`,
        style: 'fill:var(--ink);stroke:var(--bg);stroke-width:1.4' }, gm);
      const ring = (cx, cy, k, filled, r) => s('circle', { cx, cy, r: r || 4.6,
        style: filled ? `fill:var(--${k});stroke:var(--bg);stroke-width:1.5` : `fill:var(--bg);stroke:var(--${k});stroke-width:1.8` }, gm);
      c2.forEach((c, i) => ring(x(c.s), rail2, 'morse2', i === b2));
      c4.forEach((c, i) => ring(x(c.s), rail4, 'morse4', i === b4));
      // candidates on the curve with their grid steps, then the optimum
      diamond(x(opt.s), y(opt.err));
      // step labels sit on the open side of the curve: up-right where it falls, up-left where it rises, else above
      const labs = [];
      const centre = (L) => Object.assign(L, { x: L.px, y: L.py - 14, a: 'middle', x0: L.px - L.tw / 2, x1: L.px + L.tw / 2 });
      c4.forEach((c, i) => {
        if (c.err > ymax) return;
        const px = x(c.s), py = y(c.err);
        ring(px, py, 'morse4', i === b4, i === b4 ? 5.4 : 4.8);
        const ds = (6 / iw) * (hi - LO);
        const slope = (y(sse(g, c.s + ds)) - y(sse(g, c.s - ds))) / 12;
        const txt = offName(OFFSETS[i]), tw = 6.7 * txt.length, L = { px, py, txt, tw };
        if (slope > 0.7) Object.assign(L, { x: px + 9, y: py - 9, a: 'start', x0: px + 9, x1: px + 9 + tw });
        else if (slope < -0.7) Object.assign(L, { x: px - 9, y: py - 9, a: 'end', x0: px - 9 - tw, x1: px - 9 });
        else centre(L);
        labs.push(L);
      });
      for (let i = 0; i + 1 < labs.length; i++) {
        const A = labs[i], Bq = labs[i + 1];
        if (A.x1 + 3 > Bq.x0 && Math.abs(A.y - Bq.y) < 13) { centre(A); centre(Bq); }
      }
      labs.forEach((L) => s('text', { class: 'mv-microscale-num mv-microscale-halo', x: L.x, y: L.y, 'text-anchor': L.a, text: L.txt }, gm));

      // slider: line, point on the curve, knob on the axis
      const hit = s('rect', { class: 'mv-microscale-hit', x: m.l - 6, y: top - 4, width: iw + 12, height: axisY - top + 14 }, svg);
      const knob = s('g', { class: 'mv-microscale-handle', tabindex: '0', role: 'slider', 'aria-label': 'Microscale s',
        'aria-valuemin': LO.toFixed(4), 'aria-valuemax': hi.toFixed(4) }, svg);
      s('circle', { class: 'mv-microscale-ring', r: 11 }, knob);
      s('circle', { r: 7.5, style: 'fill:var(--bg);stroke:var(--ink);stroke-width:1.6' }, knob);
      s('rect', { x: -12, y: -12, width: 24, height: 24, style: 'fill:transparent' }, knob);

      // the 16 values at s
      const head = s('g', null, svg);
      const rd1 = s('text', { class: 'mv-microscale-axis', x: 0, y: vHead }, head);
      const rd2 = s('text', { x: narrow ? 0 : w, y: narrow ? vHead + 19 : vHead, 'text-anchor': narrow ? 'start' : 'end' }, head);
      const vx0 = m.l, vx1 = w - (narrow ? 34 : 44);
      const vdom = 1.1 * amax;
      const vy = (v) => (vTop + vBot) / 2 - (v / vdom) * (vH / 2);
      const vg = s('g', null, svg);
      const pitch = (vx1 - vx0) / 16;
      const vbw = Math.min(26, pitch * 0.56);
      s('text', { class: 'mv-microscale-num', x: m.l - 8, y: vy(0) + 3.5, 'text-anchor': 'end', text: '0' }, svg);
      s('text', { x: m.l - 8, y: vTop + 4, 'text-anchor': 'end', text: 'value' }, svg);
      s('text', { x: m.l - 8, y: vTop + 18, 'text-anchor': 'end', text: '/ RMS' }, svg);
      const gridG = s('g', null, vg);
      s('line', { x1: vx0 - 4, x2: vx1 + 4, y1: vy(0), y2: vy(0), style: 'stroke:var(--rule-strong);stroke-width:1' }, vg);
      const bars = [], res = [], dots = [];
      g.forEach((v, j) => {
        const cx = vx0 + (j + 0.5) * pitch;
        bars.push(s('rect', { x: cx - vbw / 2, width: vbw, y: Math.min(vy(v), vy(0)), height: Math.abs(vy(v) - vy(0)), style: 'fill:var(--faint);opacity:0.55' }, vg));
      });
      // residuals g - s q, magnified on their own row
      const rdom = 0.4, ry0 = rTop + rH / 2;
      const ry = (r) => ry0 - (Math.max(-rdom, Math.min(rdom, r)) / rdom) * (rH / 2);
      s('line', { x1: vx0 - 4, x2: vx1 + 4, y1: ry0, y2: ry0, style: 'stroke:var(--rule-strong);stroke-width:1' }, vg);
      s('text', { x: m.l - 8, y: ry0 + 4, 'text-anchor': 'end', text: 'residual' }, svg);
      [rdom, -rdom].forEach((t) => s('text', { class: 'mv-microscale-num', x: vx1 + 8, y: ry(t) + (t > 0 ? 8 : 0), text: fx(t, 1) }, vg));
      g.forEach((v, j) => res.push(s('rect', { x: vx0 + (j + 0.5) * pitch - vbw / 2, width: vbw, style: 'fill:var(--spike)' }, vg)));
      // a residual beyond the row's range ends in a small arrowhead instead of a flat cut
      const over = g.map((v, j) => s('path', { transform: `translate(${vx0 + (j + 0.5) * pitch},0)`, style: 'fill:var(--spike)' }, vg));
      g.forEach((v, j) => dots.push(s('circle', { cx: vx0 + (j + 0.5) * pitch, r: narrow ? 2.8 : 3.4, style: 'fill:var(--ink);stroke:var(--bg);stroke-width:1.2' }, vg)));
      const six = [1, -1].map((sg) => s('text', { x: vx1 + 8, class: 'mv-microscale-num', text: sg > 0 ? '6s' : MINUS + '6s' }, vg));
      const clipLab = s('text', { class: 'mv-microscale-ink mv-microscale-halo', text: 'clipped' }, vg);

      G0 = { w, narrow, hi, x, xinv, y, ymax, top, axisY, sLine, sDot, knob, hit, rd1, rd2, gridG, vx0, vx1, vy, vdom, res, ry, rdom, over, vbw, dots, six, clipLab, pitch, vTop, vBot };
      bindPointer();
      knob.addEventListener('keydown', onKey);
    }

    function update() {
      const P = G0;
      if (!P) return;
      cur = Math.max(LO, Math.min(P.hi, cur));
      const e = sse(g, cur);
      const px = P.x(cur);
      P.sLine.setAttribute('x1', px); P.sLine.setAttribute('x2', px);
      P.sLine.setAttribute('y1', Math.max(P.top - 4, P.y(e) + (e <= P.ymax * 1.3 ? 8.5 : 0)).toFixed(2));
      P.sDot.setAttribute('cx', px); P.sDot.setAttribute('cy', P.y(e));
      P.sDot.style.display = e <= P.ymax * 1.3 ? '' : 'none';
      P.knob.setAttribute('transform', `translate(${px.toFixed(2)},${P.axisY})`);
      const grid = onGrid(cur);
      const pct = (e / bestE - 1) * 100, isBest = grid && Math.abs(e - bestE) < 1e-12;
      const vs = isBest ? 'best E4M3' : `${pct < 0 ? MINUS : '+'}${Math.abs(pct).toFixed(0)}% vs best E4M3`;
      const txt = `s = ${cur.toFixed(4)}, ${grid ? 'an E4M3 value' : 'not an E4M3 value'}; squared error ${e.toFixed(4)}, ${isBest ? 'the best E4M3 microscale' : `${Math.abs(pct).toFixed(0)}% ${pct < 0 ? 'below' : 'above'} the best E4M3 microscale`}`;
      P.knob.setAttribute('aria-valuenow', cur.toFixed(4));
      P.knob.setAttribute('aria-valuetext', txt);
      svg.setAttribute('aria-label', `Squared error of group ${B.gi + 1} against its microscale. ${txt}.`);
      rich(P.rd1, '');
      s('tspan', { text: P.narrow ? 's ' : '16 values at s = ' }, P.rd1);
      s('tspan', { class: 'mv-microscale-val', text: cur.toFixed(4) }, P.rd1);
      s('tspan', { class: 'mv-microscale-faint', text: grid ? '  E4M3' : '  not E4M3' }, P.rd1);
      rich(P.rd2, '');
      s('tspan', { text: 'squared error ' }, P.rd2);
      s('tspan', { class: 'mv-microscale-val', text: e.toFixed(4) }, P.rd2);
      s('tspan', { class: isBest ? 'mv-microscale-ink' : '', text: `   ${vs}` }, P.rd2);
      // FP4 grid at s
      P.gridG.textContent = '';
      LEVELS.slice(1).forEach((lv) => [1, -1].forEach((sg) => {
        const v = sg * lv * cur;
        if (Math.abs(v) > P.vdom) return;
        s('line', { x1: P.vx0 - 4, x2: P.vx1 + 4, y1: P.vy(v), y2: P.vy(v),
          style: lv === 6 ? 'stroke:var(--faint);stroke-width:1;stroke-dasharray:3 2' : 'stroke:var(--rule-strong);stroke-width:0.7' }, P.gridG);
      }));
      P.six.forEach((t, k) => {
        const v = (k ? -6 : 6) * cur;
        t.style.display = Math.abs(v) <= P.vdom ? '' : 'none';
        t.setAttribute('y', P.vy(v) + 3.5);
      });
      let clipJ = -1;
      g.forEach((v, j) => {
        const q = cur * roundFP4(v / cur);
        const r = v - q, a = P.ry(r), b = P.ry(0);
        P.res[j].setAttribute('y', Math.min(a, b)); P.res[j].setAttribute('height', Math.max(Math.abs(a - b), r ? 0.8 : 0));
        const hw = P.vbw / 2;
        P.over[j].setAttribute('d', Math.abs(r) <= P.rdom ? '' : r > 0 ? `M${-hw},${a} L0,${a - 5} L${hw},${a} Z` : `M${-hw},${a} L0,${a + 5} L${hw},${a} Z`);
        P.dots[j].setAttribute('cy', P.vy(q));
        if (Math.abs(v) > 6 * cur && (clipJ < 0 || Math.abs(v) > Math.abs(g[clipJ]))) clipJ = j;
      });
      if (clipJ >= 0) {
        const v = g[clipJ];
        P.clipLab.style.display = '';
        // beside the clipped value at the 6s line, on the side with room
        const cx = P.vx0 + (clipJ + 0.5) * P.pitch, right = clipJ < 12;
        P.clipLab.setAttribute('text-anchor', right ? 'start' : 'end');
        P.clipLab.setAttribute('x', cx + (right ? 1 : -1) * (P.vbw / 2 + 5));
        P.clipLab.setAttribute('y', P.vy(Math.sign(v) * 6 * cur) + 4);
      } else P.clipLab.style.display = 'none';
      presets.forEach((p, i) => pbtn[i].setAttribute('aria-pressed', String(p.id === active && Math.abs(p.s - cur) < 1e-9)));
    }

    function glideTo(target) {
      cancelAnimationFrame(raf);
      const a = cur, b = Math.max(LO, Math.min(G0 ? G0.hi : HI_W, target));
      if (reduced() || Math.abs(a - b) < 1e-12) { cur = b; update(); return; }
      const t0 = performance.now(), dur = 520;
      const tick = () => {
        const p = Math.max(0, Math.min(1, (performance.now() - t0) / dur));
        cur = p < 1 ? a + (b - a) * ease(p) : b;
        update();
        if (p < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    }
    function fromPointer(ev) {
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * G0.w;
      cancelAnimationFrame(raf);
      active = null;
      cur = G0.xinv(px);
      update();
    }
    function bindPointer() {
      let drag = false, sx = 0, sy = 0, decided = false, target = null;
      const down = (ev) => {
        if (ev.button != null && ev.button !== 0) return;
        drag = true; decided = ev.pointerType !== 'touch'; sx = ev.clientX; sy = ev.clientY; target = ev.currentTarget;
        if (decided) { target.setPointerCapture && target.setPointerCapture(ev.pointerId); fromPointer(ev); }
        if (ev.currentTarget === G0.knob) G0.knob.focus({ preventScroll: true });
      };
      const move = (ev) => {
        if (!drag) return;
        if (!decided) {
          const dx = Math.abs(ev.clientX - sx), dy = Math.abs(ev.clientY - sy);
          if (dx < 4 && dy < 4) return;
          if (dy > dx) { drag = false; return; }
          decided = true;
          target.setPointerCapture && target.setPointerCapture(ev.pointerId);
        }
        fromPointer(ev);
      };
      const up = (ev) => { if (drag && !decided) fromPointer(ev); drag = false; };
      [G0.hit, G0.knob].forEach((t) => {
        t.addEventListener('pointerdown', down);
        t.addEventListener('pointermove', move);
        t.addEventListener('pointerup', up);
        t.addEventListener('pointercancel', () => (drag = false));
      });
    }
    function onKey(ev) {
      const k = ev.key;
      const fine = (G0.hi - LO) / 240;
      let nv = null;
      const gi = onGrid(cur) ? gridIndex(cur) : null;
      if (k === 'ArrowRight' || k === 'ArrowUp') nv = ev.shiftKey ? cur + fine : gi != null ? fromIndex(gi + 1) : fromIndex(gridIndex(roundM3(cur)) + (roundM3(cur) > cur ? 0 : 1));
      else if (k === 'ArrowLeft' || k === 'ArrowDown') nv = ev.shiftKey ? cur - fine : gi != null ? fromIndex(gi - 1) : fromIndex(gridIndex(roundM3(cur)) - (roundM3(cur) < cur ? 0 : 1));
      else if (k === 'PageUp') nv = cur + 10 * fine;
      else if (k === 'PageDown') nv = cur - 10 * fine;
      else if (k === 'Home') nv = LO;
      else if (k === 'End') nv = G0.hi;
      if (nv == null) return;
      ev.preventDefault();
      cancelAnimationFrame(raf);
      active = null;
      cur = nv;
      update();
    }

    function render() {
      const w = Math.floor(root.getBoundingClientRect().width);
      if (!w || w === W) return;
      W = w;
      build(w);
      update();
    }
    let roRaf = 0;
    const ro = new ResizeObserver(() => { cancelAnimationFrame(roRaf); roRaf = requestAnimationFrame(render); });
    ro.observe(root);
    render();
    return {
      destroy() { cancelAnimationFrame(raf); cancelAnimationFrame(roRaf); ro.disconnect(); root.remove(); },
      set: (v) => { active = null; cancelAnimationFrame(raf); cur = v; update(); },
      info: () => ({ amax, n6, n4, c4, b4, c2, b2, opt, bestGrid }),
    };
  };
})();
