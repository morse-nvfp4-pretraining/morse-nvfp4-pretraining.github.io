/* Morse blog: three figures mounted by the page (plain script, no build).
   MorseViz.formats(el)   BF16, FP8, MXFP8, NVFP4: bit layout, bits per value, year, GB300 dense throughput.
   MorseViz.snap(el)      one actual 16-value gradient group rounded onto the FP4 grid of each Morse-4d candidate
                          microscale, then a fixed amax/6 scale with nearest rounding and with stochastic rounding.
   MorseViz.timeline(el)  low-precision training, 2015 to 2026, in three lanes; citation anchors left empty.
   Every color is a CSS custom property of style.css, so both themes work without a redraw. */
(function () {
  'use strict';
  const MV = (window.MorseViz = window.MorseViz || {});
  const MINUS = '−';
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const lerp = (a, b, u) => a + (b - a) * u;
  const ease = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2); // cubic in-out
  const reducedMotion = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const SVGNS = 'http://www.w3.org/2000/svg';

  function addStyle(id, css) {
    if (document.getElementById(id)) return;
    const s = document.createElement('style');
    s.id = id;
    s.textContent = css;
    document.head.appendChild(s);
  }
  function make(tag, cls, text, parent) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function svg(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  // ================================================================ (a) number formats
  const FORMATS = [
    { name: 'BF16', year: '2017', by: 'Google Brain', fields: [1, 8, 7], note: 'E8M7', bpv: '16', pf: 2.5, x: '1×',
      aria: '1 sign, 8 exponent and 7 mantissa bits' },
    { name: 'FP8', year: '2022', by: 'NVIDIA, Arm, Intel', fields: [1, 4, 3], tensor: true,
      note: 'E4M3 (also E5M2), FP32 scale', bpv: '8', pf: 5, x: '2×',
      aria: '1 sign, 4 exponent and 3 mantissa bits (E4M3; E5M2 also used for gradients), plus one FP32 scale per tensor' },
    { name: 'MXFP8', year: '2023', by: 'OCP microscaling', fields: [1, 4, 3], scale: [0, 8, 0], per: 32,
      note: 'E4M3 (or E5M2) values, E8M0 scale', bpv: '8.25', pf: 5, x: '2×',
      aria: '1 sign, 4 exponent and 3 mantissa bits, plus one 8-bit E8M0 scale per 32 values' },
    { name: 'MXFP4', year: '2023', by: 'OCP microscaling', fields: [1, 2, 1], scale: [0, 8, 0], per: 32,
      note: 'E2M1 values, E8M0 scale', bpv: '4.25', pf: 15, x: '6×',
      aria: '1 sign, 2 exponent and 1 mantissa bit, plus one 8-bit E8M0 scale per 32 values' },
    { name: 'NVFP4', year: '2024–25', by: 'NVIDIA Blackwell', fields: [1, 2, 1], scalePad: 1, scale: [0, 4, 3], per: 16, tensor: true,
      note: 'E2M1 values, UE4M3 scale, FP32 scale', bpv: '4.5', pf: 15, x: '6×', hi: true,
      aria: '1 sign, 2 exponent and 1 mantissa bit, plus one 8-bit unsigned E4M3 (UE4M3) scale per 16 values and one FP32 scale per tensor' },
  ];
  const PF_MAX = 15;

  const FORMATS_CSS = `
.mv-formats { font-family: var(--font-ui); color: var(--ink); --mv-formats-cols: minmax(152px, 1fr) minmax(0, 2.5fr) minmax(92px, .55fr) minmax(170px, 1.5fr); }
.mv-formats-legend { display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 12px; color: var(--muted); margin: 0 0 12px; --h: var(--muted); }
.mv-formats-legend > span { display: inline-flex; align-items: center; gap: 7px; }
.mv-formats-legend .mv-formats-scale { height: 22px; padding: 0 3px; }
.mv-formats-row { display: grid; grid-template-columns: var(--mv-formats-cols); column-gap: 24px; align-items: center;
  padding: 11px 12px; border-bottom: 1px solid var(--rule); --h: var(--muted); }
.mv-formats-head { padding-top: 0; padding-bottom: 7px; border-bottom-color: var(--rule-strong); }
.mv-formats-th { font-size: 12px; font-weight: 600; color: var(--muted); }
.mv-formats-row:not(.mv-formats-head):hover { background: var(--surface); }
.mv-formats-row.mv-formats-is-hi, .mv-formats-row.mv-formats-is-hi:hover { background: var(--accent-soft); border-bottom-color: var(--accent); --h: var(--accent); }
.mv-formats-name { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
.mv-formats-name b { font-size: 14px; font-weight: 600; line-height: 1.3; }
.mv-formats-name span { font-size: 12px; color: var(--muted); line-height: 1.35; }
.mv-formats-row.mv-formats-is-hi .mv-formats-name b { color: var(--accent); }
.mv-formats-bits { min-width: 0; display: flex; flex-direction: column; gap: 6px; }
.mv-formats-boxes { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.mv-formats-fields { display: inline-flex; gap: 4px; flex: none; }
.mv-formats-f { display: inline-flex; gap: 2px; }
.mv-formats-b { display: block; width: 11px; height: 16px; border-radius: 2px; flex: none; }
.mv-formats-s { background: var(--h); }
.mv-formats-e { background: var(--h); opacity: .42; }
.mv-formats-m { box-shadow: inset 0 0 0 1.25px var(--h); }
.mv-formats-z { border: 1px dashed var(--h); opacity: .55; box-sizing: border-box; }
.mv-formats-unit { display: inline-flex; align-items: center; gap: 6px; flex: none; }
.mv-formats-plus { font-family: var(--font-mono); font-size: 12px; color: var(--faint); }
.mv-formats-scale, .mv-formats-tensor { display: inline-flex; align-items: center; gap: 7px; height: 24px; padding: 0 8px 0 3px;
  border: 1px solid var(--rule-strong); border-radius: 4px; background: var(--bg); flex: none; }
.mv-formats-tensor { padding: 0 8px; }
.mv-formats-per, .mv-formats-tensor { font-family: var(--font-mono); font-size: 11px; color: var(--muted); white-space: nowrap; }
.mv-formats-note { font-family: var(--font-mono); font-size: 11px; color: var(--faint); line-height: 1.35; }
.mv-formats-bpv { font-family: var(--font-mono); font-size: 14px; font-variant-numeric: tabular-nums; white-space: nowrap; }
.mv-formats-row.mv-formats-is-hi .mv-formats-bpv .mv-formats-v { color: var(--accent); font-weight: 500; }
.mv-formats-tp { min-width: 0; --lab: 66px; }
.mv-formats-track { position: relative; height: 18px; }
.mv-formats-track i { position: absolute; left: 0; top: 4px; height: 10px; border-radius: 2px; background: var(--faint);
  width: calc((100% - var(--lab)) * var(--f)); }
.mv-formats-row.mv-formats-is-hi .mv-formats-track i { background: var(--accent); }
.mv-formats-lab { position: absolute; top: 0; line-height: 18px; left: calc((100% - var(--lab)) * var(--f) + 8px); white-space: nowrap;
  font-family: var(--font-mono); font-size: 12.5px; font-variant-numeric: tabular-nums; color: var(--ink); }
.mv-formats-lab em { font-style: normal; color: var(--muted); margin-left: 8px; }
.mv-formats-row.mv-formats-is-hi .mv-formats-lab em { color: var(--accent); font-weight: 500; }
.mv-formats-u { display: none; }
.mv-formats.mv-formats-is-narrow .mv-formats-head { display: none; }
.mv-formats.mv-formats-is-narrow .mv-formats-row { grid-template-columns: 132px minmax(0, 1fr); grid-template-areas: "name name" "bits bits" "bpv tp";
  row-gap: 9px; column-gap: 18px; padding: 12px 10px; }
.mv-formats.mv-formats-is-narrow .mv-formats-name { grid-area: name; flex-direction: row; align-items: baseline; flex-wrap: wrap; gap: 2px 10px; }
.mv-formats.mv-formats-is-narrow .mv-formats-bits { grid-area: bits; }
.mv-formats.mv-formats-is-narrow .mv-formats-bpv { grid-area: bpv; font-size: 12.5px; }
.mv-formats.mv-formats-is-narrow .mv-formats-tp { grid-area: tp; --lab: 92px; }
.mv-formats.mv-formats-is-narrow .mv-formats-u { display: inline; font-family: var(--font-ui); font-size: 11.5px; color: var(--muted); margin-left: 5px; }
.mv-formats.mv-formats-is-narrow .mv-formats-b { width: 10px; }
`;

  function fieldBoxes(fields, pad) {
    const wrap = make('span', 'mv-formats-fields');
    if (pad) {
      const f = make('span', 'mv-formats-f', null, wrap);
      for (let k = 0; k < pad; k++) make('i', 'mv-formats-b mv-formats-z', null, f);
    }
    ['s', 'e', 'm'].forEach((kind, i) => {
      if (!fields[i]) return;
      const f = make('span', 'mv-formats-f', null, wrap);
      for (let k = 0; k < fields[i]; k++) make('i', `mv-formats-b mv-formats-${kind}`, null, f);
    });
    return wrap;
  }

  MV.formats = function (host) {
    addStyle('mv-style-formats', FORMATS_CSS);
    const root = make('div', 'mv-formats', null, host);

    const legend = make('div', 'mv-formats-legend', null, root);
    legend.setAttribute('aria-hidden', 'true');
    [['s', 'sign'], ['e', 'exponent'], ['m', 'mantissa'], ['z', 'unused (0)']].forEach(([k, t]) => {
      const sp = make('span', null, null, legend);
      make('i', `mv-formats-b mv-formats-${k}`, null, sp);
      sp.appendChild(document.createTextNode(t));
    });
    const sc = make('span', null, null, legend);
    const pill = make('span', 'mv-formats-scale', null, sc);
    make('i', 'mv-formats-b mv-formats-e', null, pill);
    sc.appendChild(document.createTextNode('shared scale'));

    const table = make('div', 'mv-formats-table', null, root);
    table.setAttribute('role', 'table');
    table.setAttribute('aria-label', 'Number formats: bit layout, bits per value, year introduced, and peak dense matrix throughput per Blackwell Ultra (B300) GPU');
    const head = make('div', 'mv-formats-row mv-formats-head', null, table);
    head.setAttribute('role', 'row');
    ['Format', 'Bit layout', 'Bits per value', 'Dense PFLOPS, B300'].forEach((t) => make('div', 'mv-formats-th', t, head).setAttribute('role', 'columnheader'));

    FORMATS.forEach((f) => {
      const row = make('div', `mv-formats-row${f.hi ? ' mv-formats-is-hi' : ''}`, null, table);
      row.setAttribute('role', 'row');
      const name = make('div', 'mv-formats-name', null, row);
      name.setAttribute('role', 'rowheader');
      make('b', null, f.name, name);
      make('span', null, `${f.year}, ${f.by}`, name);

      const bits = make('div', 'mv-formats-bits', null, row);
      bits.setAttribute('role', 'cell');
      const boxes = make('div', 'mv-formats-boxes', null, bits);
      boxes.setAttribute('role', 'img');
      boxes.setAttribute('aria-label', f.aria);
      boxes.appendChild(fieldBoxes(f.fields));
      if (f.scale) {
        const unit = make('span', 'mv-formats-unit', null, boxes);
        make('span', 'mv-formats-plus', '+', unit);
        const p = make('span', 'mv-formats-scale', null, unit);
        p.appendChild(fieldBoxes(f.scale, f.scalePad));
        make('span', 'mv-formats-per', `per ${f.per}`, p);
      }
      if (f.tensor) {
        const unit = make('span', 'mv-formats-unit', null, boxes);
        make('span', 'mv-formats-plus', '+', unit);
        make('span', 'mv-formats-tensor', 'FP32 per tensor', unit);
      }
      make('div', 'mv-formats-note', f.note, bits);

      const bpv = make('div', 'mv-formats-bpv', null, row);
      bpv.setAttribute('role', 'cell');
      make('span', 'mv-formats-v', f.bpv, bpv);
      make('span', 'mv-formats-u', 'bits per value', bpv);

      const tp = make('div', 'mv-formats-tp', null, row);
      tp.setAttribute('role', 'cell');
      const track = make('div', 'mv-formats-track', null, tp);
      track.style.setProperty('--f', String(f.pf / PF_MAX));
      make('i', null, null, track);
      const lab = make('span', 'mv-formats-lab', null, track);
      lab.appendChild(document.createTextNode(String(f.pf)));
      make('span', 'mv-formats-u', 'PF', lab);
      make('em', null, f.x, lab);
      tp.setAttribute('aria-label', `${f.pf} PFLOPS, ${f.x} BF16`);
    });

    let frame = 0;
    const fit = () => {
      frame = 0;
      const w = root.getBoundingClientRect().width;
      if (w) root.classList.toggle('mv-formats-is-narrow', w < 820);
    };
    fit();
    const ro = new ResizeObserver(() => { if (!frame) frame = requestAnimationFrame(fit); });
    ro.observe(root);
    return { destroy() { if (frame) cancelAnimationFrame(frame); ro.disconnect(); root.remove(); } };
  };

  // ================================================================ NVFP4 arithmetic (morse.py's reference rules)
  const F32 = new Float32Array(1);
  const I32 = new Int32Array(F32.buffer);
  const f32 = Math.fround;
  // Non-negative FP32 rounded to 3 mantissa bits, nearest-even, unbounded exponent (morse._round_m3).
  function roundM3(v) {
    F32[0] = v;
    const b = I32[0];
    I32[0] = (b + (0x7FFFF + ((b >> 20) & 1))) & -(1 << 20);
    return F32[0];
  }
  // Move a 3-mantissa-bit scale by E4M3 grid steps; zero stays zero (morse._steps).
  function gridStep(s, offset) {
    F32[0] = s;
    const index = I32[0] >> 20;
    if (index <= 0) return 0;
    I32[0] = Math.max(index + offset, 0) << 20;
    return F32[0];
  }
  const LEVELS = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5];
  // Nearest FP4 E2M1 value, ties to the even code, saturating at 6 (quartet2_backward._codes_rne).
  function fp4(v) {
    const m = Math.abs(v);
    let c = 0;
    while (c < 7 && m > BOUNDS[c]) c++;
    if (c < 7 && c % 2 === 1 && m === BOUNDS[c]) c++;
    return v < 0 ? -LEVELS[c] : LEVELS[c];
  }
  function encodeGroup(x, s) {
    const inv = s > 0 ? f32(1 / s) : 0;
    const q = x.map((v) => fp4(f32(v * inv)));
    const err = x.reduce((a, v, i) => a + (v - q[i] * s) ** 2, 0);
    return { s, q, pos: q.map((c) => c * s), err };
  }
  // Stochastic rounding of v / s onto its two neighbouring FP4 values, clipped at +-6.
  function srNeighbours(a) {
    if (a >= 6) return [6, 6];
    let i = 0;
    while (i < 7 && LEVELS[i + 1] <= a) i++;
    return [LEVELS[i], LEVELS[i + 1]];
  }
  function srExpectedError(x, s) {
    return x.reduce((acc, v) => {
      const a = Math.abs(v / s);
      if (a >= 6) return acc + ((a - 6) * s) ** 2;
      const [l, h] = srNeighbours(a);
      return acc + (a - l) * (h - a) * s * s;
    }, 0);
  }
  function mulberry(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // ================================================================ (b) one actual group snapping to the FP4 grid
  const SNAP_CSS = `
.mv-snap { font-family: var(--font-ui); color: var(--ink); --mv-snap-c: var(--morse4); }
.mv-snap-bar { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; justify-content: space-between; margin: 0 0 12px; }
.mv-snap-seg { display: inline-flex; border: 1px solid var(--rule-strong); border-radius: 4px; overflow: hidden; background: var(--bg); }
.mv-snap-seg button, .mv-snap-btn { appearance: none; border: 0; background: transparent; color: var(--muted); font-family: var(--font-ui);
  font-size: 12.5px; padding: 6px 12px; min-height: 32px; cursor: pointer; line-height: 1.2; margin: 0; }
.mv-snap-seg button + button { border-left: 1px solid var(--rule-strong); }
.mv-snap-seg button[aria-pressed="true"] { background: var(--ink); color: var(--bg); }
.mv-snap-seg button:hover:not([aria-pressed="true"]) { background: var(--surface); color: var(--ink); }
.mv-snap-btn { border: 1px solid var(--rule-strong); border-radius: 4px; background: var(--bg); display: inline-flex; align-items: center; gap: 7px; min-width: 82px; justify-content: center; }
.mv-snap-btn:hover { background: var(--surface); color: var(--ink); }
.mv-snap-btn svg { width: 12px; height: 12px; display: block; }
.mv-snap-btn svg path { fill: currentColor; stroke: none; }
.mv-snap-body { display: grid; grid-template-columns: minmax(0, 1fr) 292px; gap: 18px 40px; align-items: start; }
.mv-snap.mv-snap-is-narrow .mv-snap-body { grid-template-columns: minmax(0, 1fr); }
.mv-snap.mv-snap-is-narrow .mv-snap-read { max-width: 520px; }
.mv-snap-plot { min-width: 0; }
.mv-snap-plot > svg { display: block; width: 100%; overflow: visible; }
.mv-snap-plot text { font-family: var(--font-ui); font-size: 11.5px; fill: var(--muted); }
.mv-snap-plot .mv-snap-mono { font-family: var(--font-mono); font-size: 11px; }
.mv-snap-plot .mv-snap-axis { fill: var(--ink); font-size: 12px; }
.mv-snap-plot .mv-snap-status { fill: var(--ink); font-family: var(--font-mono); font-size: 12px; }
.mv-snap-plot .mv-snap-code { fill: var(--faint); }
.mv-snap-plot .mv-snap-note { fill: var(--muted); paint-order: stroke; stroke: var(--bg); stroke-width: 4px; stroke-linejoin: round; }
.mv-snap-plot .mv-snap-faint { fill: var(--faint); }
.mv-snap-grid { stroke: var(--rule-strong); stroke-width: 1; }
.mv-snap-grid.mv-snap-is-zero { stroke: var(--faint); }
.mv-snap-grid.mv-snap-is-edge { stroke: var(--faint); stroke-dasharray: 3 3; }
.mv-snap-stem { stroke: var(--rule-strong); stroke-width: 1.25; }
.mv-snap-res { stroke: var(--mv-snap-c); stroke-width: 1.6; transition: stroke .35s; }
.mv-snap-enc { stroke: var(--mv-snap-c); stroke-width: 3; stroke-linecap: round; transition: stroke .35s; }
.mv-snap-val0 { fill: var(--ink); stroke: var(--bg); stroke-width: 1; }
.mv-snap-read { font-size: 12.5px; min-width: 0; padding-top: 2px; }
.mv-snap-ch, .mv-snap-row { display: grid; grid-template-columns: minmax(0, 1fr) 58px minmax(0, 1.3fr); column-gap: 10px; align-items: center; }
.mv-snap-ch { font-size: 11.5px; color: var(--faint); min-height: 22px; padding-bottom: 4px; border-bottom: 1px solid var(--rule-strong); }
.mv-snap-ch span:nth-child(2) { font-family: var(--font-mono); }
.mv-snap-key { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 18px; min-height: 22px; margin: 0 0 4px; font-size: 12px; color: var(--muted); }
.mv-snap-key > span { display: inline-flex; align-items: center; gap: 7px; white-space: nowrap; }
.mv-snap-key svg { width: 16px; height: 12px; display: block; overflow: visible; }
.mv-snap-key .mv-snap-kg { stroke: var(--rule-strong); stroke-width: 1; }
.mv-snap-gh { font-size: 12px; font-weight: 600; color: var(--ink); margin: 10px 0 2px; }
.mv-snap-row + .mv-snap-gh { margin-top: 14px; }
.mv-snap-row { min-height: 26px; }
.mv-snap-row .mv-snap-rl { color: var(--muted); white-space: nowrap; transition: color .2s; }
.mv-snap-row.mv-snap-is-active .mv-snap-rl, .mv-snap-row.mv-snap-is-best .mv-snap-rl { color: var(--ink); }
.mv-snap-row .mv-snap-rs { font-family: var(--font-mono); font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
.mv-snap-track { position: relative; height: 18px; --lab: 46px; }
.mv-snap-fill { position: absolute; left: 0; top: 5px; height: 8px; border-radius: 2px; background: var(--c); }
.mv-snap-val { position: absolute; top: 0; line-height: 18px; font-family: var(--font-mono); font-size: 11.5px; color: var(--muted);
  font-variant-numeric: tabular-nums; white-space: nowrap; }
.mv-snap-row.mv-snap-is-best .mv-snap-val { color: var(--ink); font-weight: 500; }
.mv-snap-foot { margin-top: 12px; display: flex; flex-wrap: wrap; gap: 2px 16px; font-family: var(--font-mono); font-size: 11px; color: var(--faint); line-height: 1.5; }
`;

  MV.snap = function (host, opts) {
    opts = opts || {};
    addStyle('mv-style-snap', SNAP_CSS);
    const AG = window.MORSE_DATA && window.MORSE_DATA.actualGroup;
    if (!AG || !AG.group16 || !AG.block64) return { destroy() {} };

    // ---------------------------------------------------------------- the numbers
    const rms = Math.sqrt(AG.block64.reduce((a, v) => a + v * v, 0) / AG.block64.length);
    const X = AG.group16.map((v) => f32(v / rms));
    const N = X.length;
    let imax = 0;
    X.forEach((v, i) => { if (Math.abs(v) > Math.abs(X[imax])) imax = i; });
    const amax = Math.abs(X[imax]);
    const sixth = f32(amax * f32(1 / 6));
    const base = roundM3(sixth);
    const OFFS = [-1, 0, 4, 5];
    const cands = OFFS.map((o) => Object.assign({ off: o }, encodeGroup(X, gridStep(base, o))));
    let best = 0;
    cands.forEach((c, k) => { if (c.err < cands[best].err) best = k; }); // earlier candidate on ties
    const near = encodeGroup(X, base);
    const srErr = srExpectedError(X, base);
    const rand = mulberry(0x5f3759df);
    const srDraw = () => X.map((v) => {
      const a = Math.abs(v / base);
      const [l, h] = srNeighbours(a);
      const q = h === l ? l : (rand() < (a - l) / (h - l) ? h : l);
      return (v < 0 ? -q : q) * base;
    });
    const ROWS = cands.map((c, k) => ({ key: `c${k}`, label: `step ${c.off > 0 ? '+' : c.off < 0 ? MINUS : ''}${Math.abs(c.off)}`, s: c.s, err: c.err, c: 'var(--morse4)' }))
      .concat([{ key: 'near', label: 'nearest', s: base, err: near.err, c: 'var(--bound)' },
        { key: 'sr', label: 'SR, mean', s: base, err: srErr, c: 'var(--slate)' }]);
    const ERR_MAX = Math.max.apply(null, ROWS.map((r) => r.err));
    const MODE_COLOR = { morse: 'var(--morse4)', nearest: 'var(--bound)', sr: 'var(--slate)' };
    const MODE_KEY = { morse: `c${best}`, nearest: 'near', sr: 'sr' };
    const fmtS = (v) => String(+v.toPrecision(6));
    MV.snap.check = { rms, x: X, amax, sixth, base, cands: cands.map((c) => ({ off: c.off, s: c.s, err: c.err })), best, nearErr: near.err, srErr };

    // ---------------------------------------------------------------- DOM
    const root = make('div', 'mv-snap', null, host);
    root.setAttribute('role', 'region');
    root.setAttribute('aria-label', 'An actual gradient group rounded onto the NVFP4 grid');
    const bar = make('div', 'mv-snap-bar', null, root);
    const seg = make('div', 'mv-snap-seg', null, bar);
    seg.setAttribute('role', 'group');
    seg.setAttribute('aria-label', 'Rounding rule');
    const modeButtons = {};
    [['morse', 'Morse-4d'], ['nearest', 'Nearest'], ['sr', 'SR']].forEach(([m, t]) => {
      const b = make('button', null, t, seg);
      b.type = 'button';
      b.setAttribute('aria-pressed', 'false');
      b.addEventListener('click', () => pick(m));
      modeButtons[m] = b;
    });
    // one Play / Pause toggle: Pause freezes the loop where it is, Play resumes it (or starts it over after a rule pick)
    const toggle = make('button', 'mv-snap-btn', null, bar);
    toggle.type = 'button';
    const ICON_PAUSE = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 1.5h2.4v9H2.5zM7.1 1.5h2.4v9H7.1z"/></svg>';
    const ICON_PLAY = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 1.3l7.2 4.7L3 10.7z"/></svg>';
    let shownPlaying = null;
    function syncToggle() {
      const on = playing && inLoop;
      if (on === shownPlaying) return;
      shownPlaying = on;
      toggle.innerHTML = (on ? ICON_PAUSE : ICON_PLAY) + (on ? 'Pause' : 'Play');
      toggle.setAttribute('aria-label', on ? 'Pause the animation' : 'Play the animation');
    }
    toggle.addEventListener('click', () => {
      touched = true;
      if (playing && inLoop) pause();
      else if (inLoop && script.length) resume();
      else start(true);
    });

    const body = make('div', 'mv-snap-body', null, root);
    const plot = make('div', 'mv-snap-plot', null, body);
    const key = make('div', 'mv-snap-key', null, plot);
    key.setAttribute('aria-hidden', 'true');
    [['value', '<circle cx="8" cy="6" r="3" class="mv-snap-val0"/>'],
      ['rounded', '<line x1="2" x2="14" y1="6" y2="6" class="mv-snap-enc"/>'],
      ['error', '<line x1="8" x2="8" y1="0.5" y2="11.5" class="mv-snap-res"/>'],
      ['FP4 grid × s', '<line x1="0" x2="16" y1="6" y2="6" class="mv-snap-kg"/>']].forEach(([t, mark]) => {
      const sp = make('span', null, null, key);
      sp.innerHTML = `<svg viewBox="0 0 16 12">${mark}</svg>`;
      sp.appendChild(document.createTextNode(t));
    });
    plot.setAttribute('role', 'img');
    plot.setAttribute('aria-label', `Sixteen values of an actual output-gradient group, `
      + `rounded onto the FP4 grid of each candidate microscale. Morse-4d tries ${cands.map((c) => fmtS(c.s)).join(', ')} `
      + `and keeps ${fmtS(cands[best].s)}, squared error ${cands[best].err.toFixed(3)}; nearest rounding with the amax/6 scale `
      + `gives ${near.err.toFixed(3)}, stochastic rounding ${srErr.toFixed(3)} on average.`);
    const read = make('div', 'mv-snap-read', null, body);
    const rowEls = {};
    const colHead = make('div', 'mv-snap-ch', null, read);
    ['rule', 's', 'squared error'].forEach((t) => make('span', null, t, colHead));
    make('div', 'mv-snap-gh', 'Morse-4d candidates', read);
    ROWS.forEach((r, i) => {
      if (i === 4) make('div', 'mv-snap-gh', 'Fixed scale, amax/6', read);
      const row = make('div', 'mv-snap-row', null, read);
      row.style.setProperty('--c', r.c);
      make('span', 'mv-snap-rl', r.label, row);
      make('span', 'mv-snap-rs', fmtS(r.s), row);
      const track = make('span', 'mv-snap-track', null, row);
      const fill = make('span', 'mv-snap-fill', null, track);
      const val = make('span', 'mv-snap-val', r.err.toFixed(3), track);
      rowEls[r.key] = { row, fill, val, r };
    });
    const foot = make('div', 'mv-snap-foot', null, read);
    make('span', null, `amax ${amax.toFixed(3)}`, foot);
    make('span', null, `amax/6 ${sixth.toFixed(3)} → E4M3 ${fmtS(base)}`, foot);

    const sv = svg('svg', { 'aria-hidden': 'true' }, plot);
    const DOM_Y = [-1.8, 5.05];
    const QS = [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6];
    const PRIORITY = [0, 6, -6, 4, -4, 2, -2, 1, -1, 3, -3, 1.5, -1.5, 0.5, -0.5];
    let L = null; // layout

    function layout() {
      const W = Math.floor(root.getBoundingClientRect().width);
      if (!W || (L && L.W === W)) return false;
      const narrow = W < 800;
      root.classList.toggle('mv-snap-is-narrow', narrow);
      const pw = narrow ? W : W - 292 - 40;
      const H = narrow ? 268 : 312;
      const m = { t: 30, r: 46, b: 12, l: 34 };
      const iw = pw - m.l - m.r, ih = H - m.t - m.b;
      sv.replaceChildren();
      sv.setAttribute('viewBox', `0 0 ${pw} ${H}`);
      sv.setAttribute('width', pw);
      sv.setAttribute('height', H);
      const g = svg('g', { transform: `translate(${m.l},${m.t})` }, sv);
      const y = (v) => ih - (v - DOM_Y[0]) / (DOM_Y[1] - DOM_Y[0]) * ih;
      const band = iw / N;
      const cx = (i) => band * (i + 0.5);
      // value axis
      [-1, 0, 1, 2, 3, 4].forEach((v) => {
        svg('line', { x1: -5, x2: -1, y1: y(v), y2: y(v), class: 'mv-snap-stem' }, g);
        svg('text', { x: -9, y: y(v), dy: '0.35em', 'text-anchor': 'end', class: 'mv-snap-mono' }, g).textContent = (v < 0 ? MINUS : '') + Math.abs(v);
      });
      svg('text', { x: -m.l, y: -14, class: 'mv-snap-axis' }, g).textContent = 'value';
      const status = svg('text', { x: iw + m.r, y: -14, 'text-anchor': 'end', class: 'mv-snap-status' }, g);
      // FP4 grid lines s * q
      const gridG = svg('g', null, g);
      const lines = QS.map((q) => svg('line', { x1: -1, x2: iw + 2, class: `mv-snap-grid${q === 0 ? ' mv-snap-is-zero' : Math.abs(q) === 6 ? ' mv-snap-is-edge' : ''}` }, gridG));
      const codes = QS.map((q) => {
        const t = svg('text', { x: iw + 9, dy: '0.35em', class: 'mv-snap-mono mv-snap-code' }, g);
        t.textContent = q === 0 ? '0' : `${q < 0 ? MINUS : ''}${Math.abs(q) === 1 ? '' : Math.abs(q)}s`;
        return t;
      });
      // values
      const hw = Math.max(4, Math.min(9, band * 0.34));
      const vals = X.map((v, i) => {
        const c = cx(i);
        const o = {
          stem: svg('line', { x1: c, x2: c, y1: y(0), y2: y(v), class: 'mv-snap-stem' }, g),
          res: svg('line', { x1: c, x2: c, y1: y(v), y2: y(v), class: 'mv-snap-res' }, g),
          enc: svg('line', { x1: c - hw, x2: c + hw, y1: y(v), y2: y(v), class: 'mv-snap-enc' }, g),
          dot: svg('circle', { cx: c, cy: y(v), r: narrow ? 2.6 : 3, class: 'mv-snap-val0' }, g),
        };
        return o;
      });
      const amaxLab = svg('text', { x: cx(imax) - hw - 5, y: y(X[imax]), dy: '0.35em', 'text-anchor': 'end', class: 'mv-snap-note' }, g);
      amaxLab.textContent = 'amax';
      const clipLab = svg('text', { x: cx(imax) + hw + 5, y: y(X[imax]), dy: '0.35em', 'text-anchor': 'start', class: 'mv-snap-note' }, g);
      clipLab.textContent = 'clipped';
      L = { W, narrow, iw, ih, y, lines, codes, vals, status, clipLab };
      return true;
    }

    // ---------------------------------------------------------------- state and rendering
    const zeroProg = () => ({ c0: 0, c1: 0, c2: 0, c3: 0, near: 0, sr: 0 });
    const fullProg = () => ({ c0: 1, c1: 1, c2: 1, c3: 1, near: 1, sr: 1 });
    const st = { mode: 'morse', s: cands[best].s, sTo: cands[best].s, gridA: 1, pos: cands[best].pos.slice(), prog: fullProg(), active: `c${best}`, bestShown: true };

    function render() {
      if (!L) return;
      const { y, iw } = L;
      const s = st.s;
      root.style.setProperty('--mv-snap-c', MODE_COLOR[st.mode]);
      // grid
      const shown = [];
      QS.forEach((q, j) => {
        const v = s * q, yy = y(v);
        const inside = v >= DOM_Y[0] - 1e-9 && v <= DOM_Y[1] + 1e-9;
        const ln = L.lines[j];
        ln.setAttribute('y1', yy); ln.setAttribute('y2', yy);
        ln.style.opacity = inside ? st.gridA : 0;
        L.codes[j].setAttribute('y', yy);
      });
      PRIORITY.forEach((q) => {
        const j = QS.indexOf(q), v = s * q, yy = y(v);
        const inside = v >= DOM_Y[0] - 1e-9 && v <= DOM_Y[1] + 1e-9;
        const ok = inside && shown.every((o) => Math.abs(o - yy) >= 12.5);
        if (ok) shown.push(yy);
        L.codes[j].style.opacity = ok ? st.gridA : 0;
      });
      L.status.textContent = `s = ${fmtS(st.sTo)}`;
      L.status.style.opacity = st.gridA;
      // values
      X.forEach((v, i) => {
        const o = L.vals[i], p = st.pos[i];
        o.res.setAttribute('y2', y(p));
        o.enc.setAttribute('y1', y(p));
        o.enc.setAttribute('y2', y(p));
      });
      // clipped label: the largest value beyond 6s
      const lvl = Math.sign(X[imax]) * 6 * s, p = st.pos[imax];
      const clipped = Math.abs(X[imax]) > 6 * s + 1e-6;
      const k = clipped ? clamp(1 - Math.abs(p - lvl) / Math.max(1e-9, Math.abs(X[imax] - lvl)), 0, 1) : 0;
      L.clipLab.style.opacity = (k * st.gridA).toFixed(3);
      // readout
      ROWS.forEach((r, i) => {
        const e = rowEls[r.key], pr = st.prog[r.key];
        const f = pr * r.err / ERR_MAX;
        e.fill.style.width = `calc((100% - var(--lab)) * ${f.toFixed(4)})`;
        e.val.style.left = `calc((100% - var(--lab)) * ${f.toFixed(4)} + 7px)`;
        e.val.style.opacity = clamp(pr * 1.6 - 0.3, 0, 1).toFixed(3);
        const isMorse = i < 4;
        const isBest = isMorse && st.bestShown && i === best;
        let op = 1;
        if (isMorse) op = st.bestShown ? (isBest ? 1 : 0.36) : (st.active === r.key ? 1 : 0.55);
        e.fill.style.opacity = op;
        e.row.classList.toggle('mv-snap-is-active', st.active === r.key);
        e.row.classList.toggle('mv-snap-is-best', isBest);
      });
      Object.keys(modeButtons).forEach((m) => modeButtons[m].setAttribute('aria-pressed', String(st.mode === m)));
    }

    // ---------------------------------------------------------------- scripted tweens
    function tween(dur, set, to, stagger) {
      return {
        dur,
        enter(S) {
          if (set) Object.assign(S, set);
          this.from = { s: S.s, gridA: S.gridA, pos: S.pos.slice(), prog: Object.assign({}, S.prog) };
          this.to = typeof to === 'function' ? to(S) : (to || {});
          if (this.to.s != null) S.sTo = this.to.s;
        },
        apply(S, u) {
          const T = this.to, F = this.from, e = ease(u);
          if (T.s != null) S.s = lerp(F.s, T.s, e);
          if (T.gridA != null) S.gridA = lerp(F.gridA, T.gridA, e);
          if (T.pos) {
            const span = stagger ? 1 - stagger * (N - 1) : 1;
            for (let i = 0; i < N; i++) {
              const ui = stagger ? clamp((u - stagger * i) / span, 0, 1) : u;
              S.pos[i] = lerp(F.pos[i], T.pos[i], ease(ui));
            }
          }
          if (T.prog) for (const key in T.prog) S.prog[key] = lerp(F.prog[key], T.prog[key], e);
        },
      };
    }
    const STAG = 0.028;
    function loopSteps() {
      const steps = [tween(650, { mode: 'morse', active: null, bestShown: false }, { gridA: 0, pos: X, prog: zeroProg() })];
      cands.forEach((c, k) => {
        steps.push(tween(720, { active: `c${k}` }, { s: c.s, gridA: 1, pos: X }));
        steps.push(tween(680, null, { pos: c.pos }, STAG));
        steps.push(tween(460, null, { prog: { [`c${k}`]: 1 } }));
        steps.push(tween(620));
      });
      steps.push(tween(760, { active: `c${best}` }, { s: cands[best].s, pos: X }));
      steps.push(tween(680, null, { pos: cands[best].pos }, STAG));
      steps.push(tween(420, { bestShown: true }));
      steps.push(tween(2600));
      steps.push(tween(560, { mode: 'nearest', active: 'near' }, { s: near.s, pos: X }));
      steps.push(tween(640, null, { pos: near.pos }, STAG));
      steps.push(tween(460, null, { prog: { near: 1 } }));
      steps.push(tween(2300));
      steps.push(tween(560, { mode: 'sr', active: 'sr' }, { s: base, pos: X }));
      for (let d = 0; d < 4; d++) {
        steps.push(tween(560, null, () => ({ pos: srDraw() }), 0.02));
        steps.push(d === 0 ? tween(460, null, { prog: { sr: 1 } }) : tween(420));
      }
      steps.push(tween(1500));
      return steps;
    }
    function modeSteps(m, k) {
      const target = m === 'morse' ? cands[best] : near;
      const toPos = m === 'sr' ? () => ({ pos: srDraw(), prog: fullProg() }) : { pos: target.pos, prog: fullProg() };
      return [tween(380 * k, { mode: m, active: MODE_KEY[m], bestShown: true }, { s: target.s, gridA: 1, pos: X }),
        tween(520 * k, null, toPos, k ? STAG : 0)];
    }

    // ---------------------------------------------------------------- engine
    const reduce = reducedMotion();
    // inLoop: the main sequence is the current script (paused or running); a rule pick replaces it
    let script = [], si = 0, sT = 0, looping = false, playing = false, inLoop = false, visible = false, raf = 0, last = null, touched = false;
    function advance(dt) {
      sT = Math.max(0, sT + dt);
      while (playing) {
        const step = script[si];
        if (!step.on) { step.on = true; step.enter(st); }
        step.apply(st, step.dur > 0 ? clamp(sT / step.dur, 0, 1) : 1);
        if (sT < step.dur) break;
        sT -= step.dur;
        si += 1;
        if (si >= script.length) {
          if (looping) { script = loopSteps(); si = 0; } else { playing = false; inLoop = false; sT = 0; script = []; }
        }
      }
    }
    function tick(now) {
      raf = 0;
      advance(last == null ? 0 : clamp(now - last, 0, 48));
      last = now;
      render();
      syncToggle();
      if (playing && visible) raf = requestAnimationFrame(tick);
      else last = null;
    }
    function kick() {
      if (!raf && playing && visible) { last = null; raf = requestAnimationFrame(tick); }
    }
    function run(steps, loop, main) {
      script = steps; si = 0; sT = 0; looping = loop; playing = true; inLoop = main;
      advance(0);
      render();
      syncToggle();
      kick();
    }
    function start(user) {
      if (user) touched = true;
      // with reduced motion Play runs the sequence once and settles back on the Morse-4d result
      run(reduce ? loopSteps().concat(modeSteps('morse', 1)) : loopSteps(), !reduce, true);
    }
    function pause() {
      playing = false;
      if (raf) { cancelAnimationFrame(raf); raf = 0; }
      last = null;
      syncToggle();
    }
    function resume() {
      playing = true;
      syncToggle();
      kick();
    }
    function pick(m) {
      touched = true;
      run(modeSteps(m, reduce ? 0 : 1), false, false);
    }

    layout();
    render();
    syncToggle();
    let fitFrame = 0;
    const ro = new ResizeObserver(() => {
      if (!fitFrame) fitFrame = requestAnimationFrame(() => { fitFrame = 0; if (layout()) render(); });
    });
    ro.observe(root);
    const io = new IntersectionObserver((entries) => {
      visible = entries.some((e) => e.isIntersecting);
      if (visible && !touched && !reduce && opts.autoplay !== false && !playing) { touched = true; start(false); }
      if (visible) kick();
      else if (raf) { cancelAnimationFrame(raf); raf = 0; last = null; }
    }, { threshold: 0.2 });
    io.observe(root);

    // test hooks: jump to a moment of the loop (ms) or to a rule's frame
    if (opts.at != null) {
      touched = true;
      script = loopSteps(); si = 0; sT = 0; looping = true; playing = true;
      for (let t = 0; t < opts.at; t += 16) advance(Math.min(16, opts.at - t));
      playing = false;
      inLoop = true;
      render();
      syncToggle();
    } else if (opts.mode) {
      touched = true;
      run(modeSteps(opts.mode, 0), false, false);
    }

    return {
      destroy() {
        playing = false;
        if (raf) cancelAnimationFrame(raf);
        if (fitFrame) cancelAnimationFrame(fitFrame);
        ro.disconnect();
        io.disconnect();
        root.remove();
      },
    };
  };

  // ================================================================ (c) timeline of low-precision training
  // Three lanes. Each entry: a date, a name and one short line; citations are anchors the page numbers after mounting.
  const LANES = ['Formats', 'Techniques', 'Pretraining recipes'];
  const mo = (y, m) => y + (m - 0.5) / 12; // the middle of month m
  const EVENTS = [
    { d: mo(2017, 5) - 0.01, date: '2017', lane: 0, name: 'FP16', text: 'NVIDIA Volta Tensor Cores', ref: 'micikevicius2018' },
    { d: mo(2017, 5) + 0.01, date: '2017', lane: 0, name: 'BF16', text: 'Google Brain, TPU v2', ref: 'bf16' },
    { d: mo(2022, 9), date: 'Sep 2022', lane: 0, name: 'FP8', text: 'E4M3 and E5M2', ref: 'fp8' },
    { d: mo(2023, 10), date: 'Oct 2023', lane: 0, name: 'MX formats', text: 'MXFP8 and MXFP4, 32 values per scale', ref: 'mx' },
    { d: mo(2025, 1), date: '2024–25', lane: 0, name: 'NVFP4', text: 'Blackwell; 16 values per UE4M3 scale', ref: 'nvfp4' },

    { d: mo(2015, 2), date: 'Feb 2015', lane: 1, name: 'Stochastic rounding', text: 'unbiased on average', ref: 'gupta2015' },
    { d: mo(2017, 10), date: 'Oct 2017', lane: 1, name: 'Loss scaling', text: 'FP16 with FP32 master weights', ref: 'micikevicius2018' },
    { d: mo(2021, 8), date: 'Aug 2021', lane: 1, name: 'EDEN', text: 'random rotation, then an unbiased rescale', ref: 'eden' },
    { d: mo(2021, 12), date: 'Dec 2021', lane: 1, name: 'LUQ', text: 'unbiased 4\u2011bit gradients', ref: 'chmiel2023' },
    { d: mo(2022, 9), date: 'Sep 2022', lane: 1, name: 'Per-tensor scaling', text: 'one FP8 scale per tensor', ref: 'fp8' },
    { d: mo(2024, 12), date: 'Dec 2024', lane: 1, name: 'Block scales', text: '1×128 and 128×128, periodic FP32 promotion', ref: 'deepseekv3' },
    { d: mo(2025, 2), date: 'Feb 2025', lane: 1, name: 'Hadamard + SR', text: 'in the backward pass', ref: 'tseng2025' },
    { d: mo(2025, 12), date: 'Dec 2025', lane: 1, name: 'Four Over Six', text: 'a max of 4 or 6 per block', ref: 'fouroversix' },
    { d: mo(2026, 1), date: 'Jan 2026', lane: 1, name: 'MS‑EDEN', text: 'Quartet II’s unbiased microscales', ref: 'quartet2' },
    { d: mo(2026, 5), date: 'May 2026', lane: 1, name: 'ScaleSearch', text: 'searching E4M3 microscales', ref: 'scalesearch' },
    { d: mo(2026, 10), date: 'Oct 2026', lane: 1, name: 'Power-of-two shift', text: 'grid-aligned scaling (OSFP4)', ref: 'bendavid2026' },

    { d: mo(2024, 12), date: 'Dec 2024', lane: 2, name: 'DeepSeek-V3', text: 'first large open model in FP8, 671B', ref: 'deepseekv3' },
    { d: mo(2025, 5), date: 'May 2025', lane: 2, name: 'Quartet', text: 'every linear layer in MXFP4', ref: 'quartet' },
    { d: mo(2025, 9), date: 'Sep 2025', lane: 2, name: 'NVIDIA NVFP4 recipe', text: '10T tokens; 2D weight scales, ~15% of layers in BF16', ref: 'nvidia2025' },
    { d: mo(2026, 1), date: 'Jan 2026', lane: 2, name: 'Quartet II', text: 'every linear layer in NVFP4', ref: 'quartet2' },
    { d: mo(2026, 3), date: 'Mar 2026', lane: 2, name: 'Nemotron 3 Super', text: 'first disclosed production NVFP4 pretraining', ref: 'nemotron3super' },
    { d: mo(2026, 6), date: 'Jun 2026', lane: 2, name: 'Nemotron 3 Ultra', text: '550B MoE, 20T tokens in NVFP4', ref: 'nemotron3ultra' },
    { d: mo(2026, 11), date: 'Nov 2026', lane: 2, name: 'Inkling 2 Small', text: 'NVFP4 forward in the expert layers', ref: 'tm4bit' },
    { d: mo(2026, 12), date: 'Dec 2026', lane: 2, name: 'Morse', text: 'every linear layer in NVFP4, near-optimal unbiased gradients', ours: true },
  ];

  const TIMELINE_CSS = `
.mv-timeline { position: relative; font-family: var(--font-ui); color: var(--ink); }
.mv-timeline-back, .mv-timeline-front { position: absolute; left: 0; top: 0; overflow: visible; pointer-events: none; }
.mv-timeline-front { z-index: 2; }
.mv-timeline-laneline { stroke: var(--rule-strong); stroke-width: 1; }
.mv-timeline-sep { stroke: var(--rule-strong); stroke-width: 1; }
.mv-timeline-pole { stroke: var(--rule-strong); stroke-width: 1; }
.mv-timeline-pole.mv-timeline-is-ours { stroke: var(--accent); stroke-width: 1.5; }
.mv-timeline-mark { fill: var(--muted); stroke: var(--bg); stroke-width: 2; }
.mv-timeline-mark.mv-timeline-is-ours { fill: var(--accent); }
.mv-timeline-lanename { margin: 0; font-size: 12.5px; font-weight: 600; line-height: 1.3; color: var(--ink); }
.mv-timeline-list { list-style: none; margin: 0; padding: 0; }
.mv-timeline-item { display: block; line-height: 15px; }
.mv-timeline-date { display: block; font-family: var(--font-mono); font-size: 11px; line-height: 14px; color: var(--faint); }
.mv-timeline-name { font-size: 12.5px; font-weight: 500; line-height: 16px; color: var(--ink); }
.mv-timeline-text { font-size: 12px; line-height: 15px; color: var(--muted); }
.mv-timeline-colon { display: none; }
.mv-timeline-item.mv-timeline-is-ours .mv-timeline-name { font-weight: 600; }
.mv-timeline-item.mv-timeline-is-ours .mv-timeline-text { color: var(--ink); }
.mv-timeline-wide .mv-timeline-lanename { position: absolute; left: 0; transform: translateY(-50%); }
.mv-timeline-wide .mv-timeline-item { position: absolute; left: 0; top: 0; width: max-content; background: var(--bg); padding: 0 4px 0 8px; }
.mv-timeline-wide .mv-timeline-name, .mv-timeline-wide .mv-timeline-text { display: block; text-wrap: balance; }
.mv-timeline-wide .mv-timeline-item.mv-timeline-is-ours { background: linear-gradient(var(--accent-soft), var(--accent-soft)), var(--bg);
  padding: 4px 8px 5px 9px; border-radius: 0 4px 4px 0; }
.mv-timeline-narrow .mv-timeline-back, .mv-timeline-narrow .mv-timeline-front { display: none; }
.mv-timeline-narrow .mv-timeline-group + .mv-timeline-group { border-top: 1px solid var(--rule-strong); margin-top: 6px; padding-top: 7px; }
.mv-timeline-narrow .mv-timeline-lanename { margin: 0 0 3px; }
.mv-timeline-narrow .mv-timeline-list { border-left: 1px solid var(--rule-strong); margin-left: 3px; }
.mv-timeline-narrow .mv-timeline-item { position: relative; display: grid; grid-template-columns: 54px minmax(0, 1fr); column-gap: 8px; padding: 2px 0 2px 11px; }
.mv-timeline-narrow .mv-timeline-item::after { content: ""; position: absolute; left: -4px; top: 7px; width: 7px; height: 7px; border-radius: 50%;
  background: var(--muted); box-shadow: 0 0 0 2px var(--bg); }
.mv-timeline-narrow .mv-timeline-date { font-size: 10.5px; line-height: 16px; }
.mv-timeline-narrow .mv-timeline-body, .mv-timeline-narrow .mv-timeline-name, .mv-timeline-narrow .mv-timeline-text { font-size: 12.5px; line-height: 16px; }
.mv-timeline-narrow .mv-timeline-colon { display: inline; color: var(--ink); }
.mv-timeline-narrow .mv-timeline-item.mv-timeline-is-ours { background: var(--accent-soft); border-radius: 0 4px 4px 0; }
.mv-timeline-narrow .mv-timeline-item.mv-timeline-is-ours::after { background: var(--accent); box-shadow: none; }
`;

  MV.timeline = function (host) {
    addStyle('mv-style-timeline', TIMELINE_CSS);
    const root = make('div', 'mv-timeline', null, host);
    root.setAttribute('role', 'region');
    root.setAttribute('aria-label', 'Timeline of low-precision training, 2015 to 2026: formats, techniques and training recipes');
    const back = svg('svg', { class: 'mv-timeline-back', 'aria-hidden': 'true' }, root);
    const uid = Math.random().toString(36).slice(2, 8);
    // Item elements are built once: the page numbers the citation anchors after mounting.
    const items = [];
    const laneNames = LANES.map((name, lane) => {
      const group = make('div', 'mv-timeline-group', null, root);
      const head = make('p', 'mv-timeline-lanename', name, group);
      head.id = `mv-timeline-${uid}-${lane}`;
      const list = make('ol', 'mv-timeline-list', null, group);
      list.setAttribute('aria-labelledby', head.id);
      EVENTS.forEach((ev, i) => {
        if (ev.lane !== lane) return;
        const li = make('li', `mv-timeline-item${ev.ours ? ' mv-timeline-is-ours' : ''}`, null, list);
        make('span', 'mv-timeline-date', ev.date, li);
        const body = make('span', 'mv-timeline-body', null, li);
        make('span', 'mv-timeline-name', ev.name, body);
        make('span', 'mv-timeline-colon', ': ', body);
        const t = make('span', 'mv-timeline-text', ev.text, body);
        [].concat(ev.ref || []).forEach((key) => {
          t.appendChild(document.createTextNode('\u00a0')); // the citation stays with the last word
          make('a', 'cite', null, t).href = `#ref-${key}`;
        });
        items[i] = { ev, li };
      });
      return head;
    });
    const front = svg('svg', { class: 'mv-timeline-front', 'aria-hidden': 'true' }, root);
    const n = items.length;
    const order = items.map((_, i) => i).sort((a, b) => EVENTS[a].d - EVENTS[b].d || a - b);

    // label widths at a wrap width: each label shrinks to its longest line
    function measure(wl) {
      // our entry ends the figure, so it may run a little wider
      items.forEach(({ ev, li }) => { li.style.width = ''; li.style.maxWidth = `${ev.ours ? wl + 28 : wl}px`; });
      const range = document.createRange();
      const w = items.map(({ li }) => {
        const box = li.getBoundingClientRect();
        let r = box.left;
        const walk = document.createTreeWalker(li, NodeFilter.SHOW_TEXT);
        for (let t = walk.nextNode(); t; t = walk.nextNode()) {
          range.selectNodeContents(t);
          Array.prototype.forEach.call(range.getClientRects(), (q) => { if (q.width) r = Math.max(r, q.right); });
        }
        const pad = parseFloat(getComputedStyle(li).paddingRight) || 0;
        return Math.min(box.width, Math.ceil(r - box.left + pad + 1));
      });
      items.forEach(({ li }, i) => { li.style.width = `${w[i]}px`; });
      return { w, h: items.map(({ li }) => li.offsetHeight) };
    }

    // x of every entry: entries keep their date order (across lanes too), labels on the same side of a lane never
    // overlap, and the spare width follows time (a power of each gap, so long empty stretches shrink). Each label
    // carries its date, so the scale need not be linear. With align, entries of the same date share one x.
    const GAP = 14, POW = 0.7;
    function place(alpha, side, w, align) {
      const xs = new Array(n), right = {};
      const keyOf = (i) => `${EVENTS[i].lane}${side[i]}`;
      let px = 0, pd = EVENTS[order[0]].d, total = 0;
      for (let a = 0; a < n;) {
        const d = EVENTS[order[a]].d, keys = new Set([keyOf(order[a])]);
        let b = a + 1;
        while (align && b < n && EVENTS[order[b]].d === d && !keys.has(keyOf(order[b]))) keys.add(keyOf(order[b++]));
        let x = px + alpha * Math.pow(Math.max(0, d - pd), POW);
        for (let k = a; k < b; k++) { const r = right[keyOf(order[k])]; if (r != null) x = Math.max(x, r + GAP); }
        for (let k = a; k < b; k++) {
          const i = order[k];
          xs[i] = x; right[keyOf(i)] = x + w[i];
          total = Math.max(total, x + w[i]);
        }
        px = x; pd = d; a = b;
      }
      return { xs, total };
    }
    function widest(side, w, pw, align) {
      if (place(0, side, w, align).total > pw) return -1;
      let lo = 0, hi = 4000;
      for (let k = 0; k < 40; k++) { const mid = (lo + hi) / 2; if (place(mid, side, w, align).total <= pw) lo = mid; else hi = mid; }
      return lo;
    }
    // per lane: all labels below the lane line, or alternating below and above
    function sidesFor(single) {
      const side = new Array(n), count = [0, 0, 0];
      order.forEach((i) => { const l = EVENTS[i].lane; side[i] = single[l] || count[l] % 2 === 0 ? 'b' : 'a'; count[l] += 1; });
      return side;
    }
    const lead = 7, lanePad = 10;
    function heights(side, h) {
      return LANES.map((_, lane) => {
        let a = 0, b = 0;
        items.forEach((_, i) => { if (EVENTS[i].lane === lane) { if (side[i] === 'a') a = Math.max(a, h[i]); else b = Math.max(b, h[i]); } });
        return { a, b, total: 2 * lanePad + (a ? a + lead : 4) + b + lead };
      });
    }

    function layout() {
      const W = Math.floor(root.getBoundingClientRect().width);
      if (!W) return;
      const leftCol = W >= 940 ? 104 : 92;
      const pw = W - leftCol - 2;
      let best = null;
      if (W >= 640) {
        root.classList.add('mv-timeline-wide');
        root.classList.remove('mv-timeline-narrow');
        for (const wl of [156, 148, 140, 132, 124, 116]) {
          const { w, h } = measure(wl);
          let cands = [];
          for (let mask = 0; mask < 16; mask++) {
            const single = [mask & 1, mask & 2, mask & 4].map(Boolean), align = !(mask & 8);
            const side = sidesFor(single);
            const alpha = widest(side, w, pw, align);
            if (alpha < 0) continue;
            const hs = heights(side, h);
            cands.push({ side, alpha, align, hs, H: hs.reduce((t, q) => t + q.total, 0), w, h });
          }
          if (!cands.length) continue;
          // the shortest layout that keeps most of the best time scale; same-date entries aligned when that costs no height
          const top = Math.max.apply(null, cands.map((c) => c.alpha));
          cands = cands.filter((c) => c.alpha >= 0.7 * top).sort((p, q) => p.H - q.H || q.align - p.align || q.alpha - p.alpha);
          best = cands[0];
          break;
        }
      }
      if (!best) {
        root.classList.add('mv-timeline-narrow');
        root.classList.remove('mv-timeline-wide');
        items.forEach(({ li }) => { li.style.left = ''; li.style.top = ''; li.style.width = ''; li.style.maxWidth = ''; });
        laneNames.forEach((el) => { el.style.top = ''; el.style.maxWidth = ''; });
        root.style.height = '';
        return;
      }
      const { side, alpha, align, hs, w, h } = best;
      const { xs } = place(alpha, side, w, align);

      // vertical metrics
      let yTop = 0;
      const laneY = [], laneTop = [];
      hs.forEach((q) => {
        laneTop.push(yTop);
        const ly = yTop + lanePad + (q.a ? q.a + lead : 4);
        laneY.push(ly);
        yTop += q.total;
      });
      const H = Math.ceil(yTop);
      const ys = items.map(({ ev }, i) => {
        const ly = laneY[ev.lane];
        return side[i] === 'a' ? [ly - lead - h[i], ly - lead] : [ly + lead, ly + lead + h[i]];
      });
      items.forEach(({ li }, i) => { li.style.left = `${leftCol + xs[i]}px`; li.style.top = `${ys[i][0]}px`; });
      laneNames.forEach((el, lane) => { el.style.top = `${laneY[lane]}px`; el.style.maxWidth = `${leftCol - 16}px`; });
      root.style.height = `${H}px`;


      [back, front].forEach((s) => { s.setAttribute('width', W); s.setAttribute('height', H); s.setAttribute('viewBox', `0 0 ${W} ${H}`); s.replaceChildren(); });
      const g = svg('g', { transform: `translate(${leftCol},0)` }, back);
      laneTop.forEach((y0) => svg('line', { x1: -leftCol, x2: pw, y1: y0 + 0.5, y2: y0 + 0.5, class: 'mv-timeline-sep' }, g));
      svg('line', { x1: -leftCol, x2: pw, y1: H - 0.5, y2: H - 0.5, class: 'mv-timeline-sep' }, g);
      laneY.forEach((ly) => svg('line', { x1: 0, x2: pw, y1: ly, y2: ly, class: 'mv-timeline-laneline' }, g));

      // flag poles from the lane line to the far edge of each label, and the date marks
      const f = svg('g', { transform: `translate(${leftCol},0)` }, front);
      items.forEach(({ ev }, i) => {
        const cls = ev.ours ? ' mv-timeline-is-ours' : '';
        const ly = laneY[ev.lane], far = side[i] === 'a' ? ys[i][0] : ys[i][1];
        svg('line', { x1: xs[i], x2: xs[i], y1: ly, y2: far, class: `mv-timeline-pole${cls}` }, f);
      });
      items.forEach(({ ev }, i) => svg('circle', { cx: xs[i], cy: laneY[ev.lane], r: ev.ours ? 5 : 3.5, class: `mv-timeline-mark${ev.ours ? ' mv-timeline-is-ours' : ''}` }, f));
    }

    let pending = 0;
    const schedule = () => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; layout(); }); };
    const ro = new ResizeObserver(schedule);
    ro.observe(root);
    items.forEach(({ li }) => ro.observe(li));
    layout();
    return {
      destroy() {
        if (pending) cancelAnimationFrame(pending);
        ro.disconnect();
        root.remove();
      },
    };
  };
})();
