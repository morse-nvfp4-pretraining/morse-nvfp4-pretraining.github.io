/* Four encoders side by side on one actual output-gradient group (MV.compare): round to nearest and stochastic
   rounding as Transformer Engine's NVFP4 does them, Quartet II (MS-EDEN) and Morse-4d. Every encoder runs on the whole
   128-value block in its actual BF16 units (Quartet II rotates 128 values at once; Morse uses two Haar(64) blocks), then
   decodes back to the original basis. The figure shows columns 16..31, divided by the block's root mean square.

   References in nvfp4_benchmark/ (the JS mirrors their FP32 arithmetic with Math.fround):
   - Round to nearest / stochastic rounding: diagnostics.nvfp4 (TE emulation checked against TE by te_agreement):
     FP32 tensor scale 448*6/amax, E4M3 group scale = nearest-even E4M3 of amax_g/6 * scale (clamped at 448), codes
     E2M1 nearest-even (quartet2_backward._codes_rne) or diagnostics.e2m1's stochastic rounding, clipped at 6. amax is
     the whole captured dY tensor's (TE's rowwise dY payload, Dgrad).
   - Quartet II: quartet2_native.quantize_gradient -> csrc/quartet2/rht128_eden.cu + had128_utils.cuh eden_rounding
     (rotation x D H with BF16 coefficients and FP32 sums, as quartet2_estimator.signed_h128; groups in the kernel's
     order quartet2_backward.NATIVE_H128_ORDER; microscale amax/6.07 truncated to 4 mantissa bits, codes nearest, group
     correction <v,v>/<v,q>, stored in BF16, as morse_bridge.ms_eden) -> eden_convert_scales.cu + utils.cuh
     stochastic_rounding (E4M3 at max/256, 16-bit noise). The tensor maximum comes from the whole captured tensor, one
     of 16 sign draws (data/actual-block128.json). Decode: codes * E4M3 * max/256, then the transpose of the exact
     orthonormal H, which is what the GEMM sees (H cancels between its two operands).
   - Morse-4d: copied from anim/encoder.js (checked there against morse.py quantize/_steps/_round_m3), one Haar(64)
     pair and one dither u per 128-value encode, decode 2^u * y_hat / c * R^T.
   Expected errors are precomputed by the Python reference and embedded (EXPECTED below). */
(function () {
  'use strict';
  const MV = (window.MorseViz = window.MorseViz || {});

  // ================================================================ data (data/actual-block128.json)
  // Row 314, columns 0..127 of /grad_output, decoder.layers.11.self_attention.linear_proj, Qwen3.5-0.8B, update 6,000.
  const BLOCK = [
    6.28642737865448e-08, -4.1676685214042664e-08, -3.818422555923462e-08, -6.426125764846802e-08, -1.0104849934577942e-07, -5.21540641784668e-08,
    1.5832483768463135e-08, 4.842877388000488e-08, 8.195638656616211e-08, 9.918585419654846e-08, -3.026798367500305e-08, -6.426125764846802e-08,
    -2.6542693376541138e-08, -1.5832483768463135e-07, 8.149072527885437e-09, 8.847564458847046e-08, 2.7241185307502747e-08, -1.548323780298233e-08,
    -1.0419171303510666e-08, 6.28642737865448e-09, -7.078051567077637e-08, 2.3283064365386963e-09, 1.1641532182693481e-09, 1.3969838619232178e-09,
    9.89530235528946e-09, 3.026798367500305e-08, -1.5599653124809265e-08, 8.847564458847046e-09, 2.0489096641540527e-07, 6.705522537231445e-08,
    -4.866160452365875e-08, -2.6542693376541138e-08, -1.5832483768463135e-08, -7.078051567077637e-08, -5.9371814131736755e-09, 8.568167686462402e-08,
    -3.3760443329811096e-08, 4.400499165058136e-08, 5.471520125865936e-09, -5.587935447692871e-08, -3.864988684654236e-08, -1.0360963642597198e-08,
    -7.031485438346863e-08, -4.563480615615845e-08, -7.729977369308472e-08, -4.0512531995773315e-08, -3.958120942115784e-08, 1.1641532182693481e-07,
    4.1443854570388794e-08, 7.59027898311615e-08, 1.0523945093154907e-07, 6.51925802230835e-08, -8.009374141693115e-08, 4.0745362639427185e-10,
    4.0512531995773315e-08, 4.7264620661735535e-08, 8.905772119760513e-09, -2.9103830456733704e-08, 8.707866072654724e-08, 6.984919309616089e-08,
    -3.4458935260772705e-08, -2.3399479687213898e-08, -2.514570951461792e-08, -1.6298145055770874e-07, 8.754432201385498e-08, 2.0489096641540527e-08,
    -5.657784640789032e-08, -3.6088749766349792e-09, -4.936009645462036e-08, -6.868503987789154e-09, 7.869675755500793e-08, -9.872019290924072e-08,
    5.611218512058258e-08, 6.891787052154541e-08, -4.493631422519684e-08, -5.820766091346741e-08, 7.636845111846924e-08, -3.958120942115784e-08,
    7.869675755500793e-08, -7.776543498039246e-08, 8.498318493366241e-09, -7.916241884231567e-08, 6.05359673500061e-08, 1.4901161193847656e-08,
    -2.9103830456733704e-09, 1.4435499906539917e-08, -7.171183824539185e-08, -6.332993507385254e-08, 6.612390279769897e-08, -6.705522537231445e-08,
    -6.007030606269836e-08, -5.075708031654358e-08, 2.7241185307502747e-08, 9.406358003616333e-08, -4.936009645462036e-08, 1.0756775736808777e-07,
    1.1175870895385742e-08, 8.102506399154663e-08, 7.171183824539185e-08, -1.210719347000122e-08, -2.3865140974521637e-09, -9.080395102500916e-08,
    8.102506399154663e-08, -1.4901161193847656e-08, -1.7578713595867157e-08, -8.032657206058502e-09, -1.0943040251731873e-08, 5.3318217396736145e-08,
    1.3504177331924438e-08, -7.974449545145035e-09, 6.705522537231445e-08, 5.960464477539063e-08, 7.171183824539185e-08, -8.556526154279709e-09,
    -1.1175870895385742e-07, -2.6426278054714203e-08, 3.841705620288849e-08, 1.0943040251731873e-08, 4.470348358154297e-08, -5.774199962615967e-08,
    -4.470348358154297e-08, 5.587935447692871e-08, -3.003515303134918e-08, 2.561137080192566e-09, -5.995389074087143e-09, 2.3050233721733093e-08,
    -1.979060471057892e-08, 2.7939677238464355e-09,
  ];
  const TE_AMAX = 7.078051567077637e-07;   // max |dY| over the whole 32768 x 1024 tensor
  const QII_MAX = [
    1.1874362826347351e-07, 1.2014061212539673e-07, 1.0477378964424133e-07, 1.0104849934577942e-07,
    1.2200325727462769e-07, 9.639188647270203e-08, 1.1222437024116516e-07, 1.019798219203949e-07,
    9.685754776000977e-08, 9.778887033462524e-08, 1.0104849934577942e-07, 1.0104849934577942e-07,
    9.825453162193298e-08, 1.0756775736808777e-07, 1.1641532182693481e-07, 9.825453162193298e-08,
  ];   // MS-EDEN's largest corrected microscale over the tensor, 16 sign draws
  const N = 128, G = 16, G0 = 16;          // the figure's group: columns 16..31

  // ================================================================ FP32 / BF16 / E4M3 / E2M1
  const f32 = Math.fround;
  const fbuf = new Float32Array(1), ubuf = new Uint32Array(fbuf.buffer);
  const bitsOf = (v) => { fbuf[0] = v; return ubuf[0]; };
  const fromBits = (b) => { ubuf[0] = b >>> 0; return fbuf[0]; };
  // FP32 -> BF16, nearest-even (static_cast<nv_bfloat16>, torch .bfloat16())
  const bf16 = (v) => { const b = bitsOf(v); return fromBits(((b + 0x7fff + ((b >>> 16) & 1)) >>> 16) << 16); };
  // non-negative value -> E4M3 (float8_e4m3fn), nearest-even, subnormal spacing 2^-9, saturating at 448
  function e4m3(v) {
    if (!(v > 0)) return 0;
    if (v >= 448) return 448;
    let e = Math.floor(Math.log2(v));
    if (2 ** e > v) e--; else if (2 ** (e + 1) <= v) e++;
    if (e < -6) e = -6;
    const q = 2 ** (e - 3), t = v / q;
    let f = Math.floor(t);
    const d = t - f;
    if (d > 0.5 || (d === 0.5 && (f & 1))) f++;
    return Math.min(f * q, 448);
  }
  const LEVELS = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5];
  // nearest FP4 (E2M1) value, ties to the even code, saturating at 6 (quartet2_backward._codes_rne)
  function roundFP4(v) {
    const a = Math.abs(v);
    let c = 0;
    while (c < 7 && a > BOUNDS[c]) c++;
    if (c < 7 && (c & 1) && a === BOUNDS[c]) c++;
    return v < 0 ? -LEVELS[c] : LEVELS[c];
  }
  const amaxOf = (a, s, n) => { let m = 0; for (let i = s; i < s + n; i++) m = Math.max(m, Math.abs(a[i])); return m; };

  // ================================================================ Transformer Engine NVFP4 (diagnostics.nvfp4)
  const TE_ENCODE = f32(2688 / TE_AMAX);                  // 448 * 6 / amax, FP32
  function teScales(x) {
    const dec = [];
    for (let g = 0; g < N / G; g++) {
      const sc = e4m3(Math.min(f32(f32(amaxOf(x, G * g, G) / 6) * TE_ENCODE), 448));
      dec.push(f32(sc / TE_ENCODE));
    }
    return dec;
  }
  function roundNearest(x) {
    const dec = teScales(x);
    return x.map((v, i) => { const d = dec[(i / G) | 0]; return d > 0 ? f32(roundFP4(f32(v / d)) * d) : 0; });
  }
  // diagnostics.e2m1(stochastic=True): |y| clipped at 6, up with probability (|y| - low) / (high - low); r in [0, 1)
  function srFP4(y, r) {
    const m = Math.min(Math.abs(y), 6);
    let up = 0;
    while (up < 8 && LEVELS[up] < m) up++;              // torch.bucketize(m, grid), right=False
    up = Math.max(1, Math.min(7, up));
    const hi = LEVELS[up], lo = LEVELS[up - 1];
    const v = f32(r * (hi - lo)) < f32(m - lo) ? hi : lo;
    return y < 0 || Object.is(y, -0) ? -v : v;
  }
  function stochastic(x, draw) {
    const dec = teScales(x);
    return x.map((v, i) => { const d = dec[(i / G) | 0]; return d > 0 ? f32(srFP4(f32(v / d), draw.sr[i]) * d) : 0; });
  }

  // ================================================================ Quartet II (MS-EDEN)
  const CH = 0.08837890625;                               // BF16(1/sqrt(128)), the kernel's Hadamard coefficient
  const GRID_MAX = f32(6 / ((17 / 16) * 0.93));           // quartet2_native.GRID_MAX
  const INV_GRID = f32(1 / GRID_MAX);
  const ORDER = Array.from({ length: N }, (_, i) => (i & 0x43) | ((i & 0x0c) << 2) | ((i & 0x30) >> 2));
  // natural-order Sylvester transform, unnormalized, in place
  function fwht(a) {
    for (let h = 1; h < N; h *= 2) {
      for (let i = 0; i < N; i += 2 * h) {
        for (let j = i; j < i + h; j++) { const p = a[j], q = a[j + h]; a[j] = p + q; a[j + h] = p - q; }
      }
    }
    return a;
  }
  // one 16-group of rotated values: BF16 corrected microscale and codes (had128_utils.cuh eden_rounding)
  function edenGroup(y) {
    const s = f32(amaxOf(y, 0, G) * INV_GRID);
    let m4 = fromBits(bitsOf(s) & 0xfff80000);            // 4 mantissa bits, toward zero
    if (m4 < 1.17549435e-38) m4 = 0;
    const fac = m4 > 0 ? f32(1 / m4) : 0;
    const q = new Array(G), xx = [0, 0], xy = [0, 0];
    for (let t = 0; t < G; t++) {
      const v = f32(y[t] * fac);
      q[t] = roundFP4(v);
      xx[t & 1] = f32(v * v + xx[t & 1]);                  // __ffma2_rn: even and odd lanes
      xy[t & 1] = f32(v * q[t] + xy[t & 1]);
    }
    const xxt = f32(xx[0] + xx[1]), xyt = f32(xy[0] + xy[1]);
    const corr = xyt === 0 ? 1 : f32(xxt * f32(1 / xyt));
    return { q, scale: bf16(f32(m4 * corr)) };
  }
  // E4M3 stochastic rounding with 16-bit noise (utils.cuh stochastic_rounding)
  function srE4M3(v, noise) {
    if (v > 448 || v < 0.015625) return e4m3(v);
    const b = bitsOf(v), low = b & 0xfffff, thr = (noise << 4) & 0xfffff;
    const base = (b & 0xfff00000) >>> 0;
    return fromBits(low > thr ? base + 0x100000 : base);
  }
  function quartet2(x, draw) {
    const t = fwht(x.map((v, i) => v * draw.signs[i]));
    const nat = t.map((v) => f32(v * CH));                // FP32 x D H
    const yhatNat = new Array(N).fill(0);
    const gmax = QII_MAX[draw.m], gscale = f32(gmax * f32(1 / 256)), inv = f32(1 / gscale);
    for (let g = 0; g < N / G; g++) {
      const y = [];
      for (let k = 0; k < G; k++) y.push(nat[ORDER[G * g + k]]);
      const { q, scale } = edenGroup(y);
      const e = srE4M3(f32(scale * inv), draw.noise[g]);
      for (let k = 0; k < G; k++) yhatNat[ORDER[G * g + k]] = q[k] * e * gscale;
    }
    const back = fwht(yhatNat), r = 1 / Math.sqrt(N);
    return back.map((v, i) => v * r * draw.signs[i]);
  }

  // ================================================================ Morse-4d (from anim/encoder.js)
  const OFFSETS = [-1, 0, 4, 5];
  const C4 = 0.991114841504787;
  const M = 64;
  function octave(v) {
    let e = Math.floor(Math.log2(v));
    if (2 ** e > v) e--;
    else if (2 ** (e + 1) <= v) e++;
    return e;
  }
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
  const step = (s, k) => (s > 0 ? fromIndex(gridIndex(s) + k) : 0);
  function roundGroup(g) {
    const amax = amaxOf(g, 0, g.length);
    const n6 = roundM3(amax / 6);
    let best = null;
    OFFSETS.forEach((k) => {
      const s = step(n6, k);
      const hat = g.map((v) => (s > 0 ? s * roundFP4(v / s) : 0));
      let err = 0;
      hat.forEach((h, i) => { const r = g[i] - h; err += r * r; });
      if (!best || err < best.err) best = { s, hat, err };
    });
    return best.hat;
  }
  function morse64(z, R, u) {
    const y = new Array(M).fill(0);
    for (let j = 0; j < M; j++) { let t = 0; for (let i = 0; i < M; i++) t += z[i] * R[i * M + j]; y[j] = t * 2 ** -u; }
    let yhat = [];
    for (let k = 0; k < M / G; k++) yhat = yhat.concat(roundGroup(y.slice(G * k, G * k + G)));
    const w = yhat.map((v) => (v * 2 ** u) / C4);
    const zhat = new Array(M).fill(0);
    for (let i = 0; i < M; i++) { let t = 0; for (let j = 0; j < M; j++) t += w[j] * R[i * M + j]; zhat[i] = t; }
    return zhat;
  }
  const morse4d = (x, draw) => morse64(x.slice(0, M), draw.R1, draw.u).concat(morse64(x.slice(M), draw.R2, draw.u));

  // ================================================================ draws
  function rng(a, b, c, d) {      // sfc32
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
  // Haar n x n (row-major): Gram-Schmidt (twice) on the columns of a Gaussian matrix = the sign-fixed Q of its QR
  function haar(rand, n) {
    const a = normals(rand, n * n);
    const Q = [];
    for (let j = 0; j < n; j++) {
      const v = new Float64Array(n);
      for (let i = 0; i < n; i++) v[i] = a[i * n + j];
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
    const rand = rng(0x2545f491, 0x9e3779b9, state >>> 0, 0x6a09e667);
    for (let i = 0; i < 12; i++) rand();
    const R1 = haar(rand, M), R2 = haar(rand, M), u = rand();
    const signs = Array.from({ length: N }, () => (rand() < 0.5 ? -1 : 1));
    const noise = Array.from({ length: N / G }, () => Math.floor(rand() * 65536));
    const m = Math.floor(rand() * QII_MAX.length);
    const sr = Array.from({ length: N }, () => Math.floor(rand() * 16777216) / 16777216);
    return { state, R1, R2, u, signs, noise, m, sr };
  }

  const METHODS = [
    { key: 'sr', name: 'Stochastic rounding', color: '--slate', run: stochastic },
    { key: 'q2', name: 'Quartet II', color: '--mseden', run: quartet2 },
    { key: 'm4', name: 'Morse-4d', color: '--morse4', run: morse4d },
  ];
  // From the Python reference (repo functions on CPU; numbers also in data/actual-block128.json): expected squared
  // error per value over the 128-value block divided by round to nearest's (exact for the TE roundings, 131,072 draws
  // for Quartet II and 32,768 for Morse-4d, standard error 0.0004), and each shown value's root expected squared
  // error in units of the block's RMS.
  const EXPECTED = {
    firstDraw: 1770,   // a typical draw: each random encoder within 6% of its expected error, errors of both signs
    multiple: { rtn: 1.0000, sr: 2.1638, q2: 1.0798, m4: 0.7913 },
    rmsError: {
      rtn: [0.1082, 0.0229, 0.1077, 0.1053, 0.0564, 0.0390, 0.0195, 0.0234, 0.1165, 0.0575, 0.0210, 0.1340, 0.0446, 0.0059, 0.0317, 0.1199],
      sr: [0.1372, 0.0771, 0.1371, 0.1365, 0.1693, 0.0974, 0.0716, 0.0778, 0.1389, 0.1137, 0.0740, 0.1409, 0.0446, 0.0405, 0.0892, 0.1395],
      q2: [0.0982, 0.0964, 0.0961, 0.0962, 0.0983, 0.0964, 0.0960, 0.0965, 0.0979, 0.0962, 0.0959, 0.0963, 0.0982, 0.0964, 0.0963, 0.0963],
      m4: [0.0889, 0.0887, 0.0894, 0.0898, 0.0892, 0.0894, 0.0894, 0.0887, 0.0893, 0.0895, 0.0888, 0.0893, 0.0898, 0.0888, 0.0893, 0.0888],
    },
    domain: [-1.8, 3.9],   // every decode of the shown values over the reference draws lies inside
    errZoom: 5,            // the error strip is the value scale magnified exactly 5 times; at both panel sizes its
                           // half-height holds 0.549 (0.570 narrow) > 0.508, the largest possible stochastic-rounding
                           // error of a shown value, so no error is ever clipped
  };

  const RMS = Math.sqrt(BLOCK.reduce((t, v) => t + v * v, 0) / N);
  MV._compareMath = { BLOCK, TE_AMAX, QII_MAX, ORDER, RMS, METHODS, EXPECTED, makeDraw, roundNearest, stochastic,
    quartet2, morse4d, e4m3, bf16, srE4M3, edenGroup, roundFP4, roundM3, step };

  if (typeof document === 'undefined') return;

  // ================================================================ view
  const SVGNS = 'http://www.w3.org/2000/svg';
  const reduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
  function css(id, text) {
    if (document.getElementById(id)) return;
    const e = document.createElement('style');
    e.id = id;
    e.textContent = text;
    document.head.appendChild(e);
  }
  function h(tag, attrs, parent) {
    const e = document.createElement(tag);
    if (attrs) Object.keys(attrs).forEach((k) => (k === 'text' ? (e.textContent = attrs[k]) : e.setAttribute(k, attrs[k])));
    if (parent) parent.appendChild(e);
    return e;
  }
  function s(tag, attrs, parent) {
    const e = document.createElementNS(SVGNS, tag);
    if (attrs) Object.keys(attrs).forEach((k) => e.setAttribute(k, attrs[k]));
    if (parent) parent.appendChild(e);
    return e;
  }
  // what each encoder draws at random, shown under its name
  const RAND = { rtn: 'nothing random', sr: 'random: up or down, per value',
    q2: 'random: Hadamard signs, microscale rounding', m4: 'random: rotation <i>R</i>, stretch <i>u</i>' };
  const f2 = (v) => v.toFixed(2);

  css('cmp-css', `
.cmp { margin: 0 auto; }
.cmp-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px 28px; }
@media (max-width: 560px) { .cmp-grid { grid-template-columns: minmax(0, 1fr); gap: 18px; } }
.cmp-panel { min-width: 0; }
.cmp-name { margin: 0; text-align: center; font-family: var(--font-ui); font-size: 13.5px; font-weight: 600; color: var(--ink); line-height: 1.3; }
.cmp-rand { margin: 1px 0 4px; text-align: center; font-family: var(--font-ui); font-size: 12px; color: var(--faint); line-height: 1.3; }
.cmp-rand i { font-family: var(--font-math, var(--font-display)); font-size: 1.1em; }
.cmp-num { margin: 0; text-align: center; font-family: var(--font-mono); font-size: 12.5px; color: var(--ink);
  font-variant-numeric: tabular-nums; line-height: 1.35; }
.cmp-num.cmp-mean { color: var(--muted); font-size: 12px; margin-bottom: 6px; }
.cmp-panel svg { display: block; width: 100%; overflow: visible; }
.cmp-zero { stroke: var(--rule-strong); stroke-width: 1; }
.cmp-grid-line { stroke: var(--rule); stroke-width: 1; }
.cmp-in { fill: none; stroke: var(--muted); stroke-width: 1.3; }
.cmp-out { fill: var(--c); }
.cmp-seg { stroke: var(--c); stroke-width: 1.5; stroke-linecap: round; }
.cmp-band { fill: var(--c); opacity: 0.2; }
.cmp-err { stroke: var(--c); stroke-width: 2.2; stroke-linecap: round; }
.cmp-ctrl { display: flex; justify-content: center; margin-top: 14px; }
.cmp-ctrl .seg button { min-width: 6.5em; }
.cmp-ctrl button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }   /* .seg clips outside */
`);

  MV.compare = function (el) {
    const x = BLOCK.slice();
    const input = x.slice(G0, G0 + G).map((v) => v / RMS);
    let draw = makeDraw(EXPECTED.firstDraw);
    let state = EXPECTED.firstDraw;
    // one draw of every encoder: the shown group's decodes (value units) and the squared error per value over the whole
    // 128-value block, x10^3 (value units, so the block's mean square is 1)
    function runAll(d) {
      const full = METHODS.map((m) => m.run(x, d));
      return {
        shown: full.map((y) => y.slice(G0, G0 + G).map((v) => v / RMS)),
        mse: full.map((y) => { let t = 0; for (let i = 0; i < N; i++) { const e = (y[i] - x[i]) / RMS; t += e * e; } return (t / N) * 1e3; }),
      };
    }
    let first = runAll(draw);
    let shown = first.shown, mseNow = first.mse, mseSum = first.mse.slice(), nDraws = 1;
    const start = first;

    // one shared value scale for every panel; the error strip is the same scale magnified EXPECTED.errZoom times
    const Y = { lo: EXPECTED.domain[0], hi: EXPECTED.domain[1] };

    const root = h('div', { class: 'cmp', role: 'group' }, el);
    const grid = h('div', { class: 'cmp-grid' }, root);
    const panels = METHODS.map((m, k) => {
      const p = h('div', { class: 'cmp-panel', style: `--c: var(${m.color})` }, grid);
      h('p', { class: 'cmp-name', text: m.name }, p);
      h('p', { class: 'cmp-rand' }, p).innerHTML = RAND[m.key];
      const now = h('p', { class: 'cmp-num' }, p), mean = h('p', { class: 'cmp-num cmp-mean' }, p);
      const svg = s('svg', { role: 'img' }, p);
      return { m, k, p, svg, now, mean, nodes: null };
    });
    const ctrl = h('div', { class: 'cmp-ctrl' }, root);
    const seg = h('span', { class: 'seg' }, ctrl);
    const btn = h('button', { type: 'button', text: 'New draw',
      'aria-label': 'New draw: re-sample stochastic rounding, Quartet II and Morse-4d' }, seg);
    const btn100 = h('button', { type: 'button', text: '100 draws',
      'aria-label': 'Add 100 draws to the mean squared error' }, seg);
    const btnReset = h('button', { type: 'button', text: 'Reset',
      'aria-label': 'Reset to the first draw and clear the means' }, seg);
    function numbers() {
      panels.forEach((P) => {
        P.now.textContent = `MSE ${f2(mseNow[P.k])} ×10⁻³`;
        P.mean.textContent = `mean of ${nDraws} draw${nDraws > 1 ? 's' : ''}: ${f2(mseSum[P.k] / nDraws)}`;
      });
    }

    function describe() {
      const parts = METHODS.map((m, k) => `${m.name}, ${f2(mseSum[k] / nDraws)}`);
      root.setAttribute('aria-label', 'Sixteen values of one actual gradient group, encoded three ways. Mean squared '
        + `error per value over the 128-value block, times 10 to the minus 3, averaged over ${nDraws} draws: ` + parts.join('; ') + '.');
      panels.forEach((P) => {
        const err = shown[P.k].map((v, i) => v - input[i]);
        const worst = err.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a), 0);
        P.svg.setAttribute('aria-label', `${P.m.name}: input values as rings, encoded values as dots, and each value's `
          + `error below. Largest error in this draw ${Math.abs(worst).toFixed(2)} times `
          + `the block's typical value size.`);
      });
    }

    function build(P) {
      const W = Math.max(120, P.p.clientWidth || 200);
      const narrow = W < 190;
      const H1 = narrow ? 84 : 108, GAP = narrow ? 10 : 14, H2 = narrow ? 84 : 104, H = H1 + GAP + H2;
      const padX = 2, slot = (W - 2 * padX) / G;
      const xs = (i) => padX + slot * (i + 0.5);
      const ys = (v) => H1 - ((Math.max(Y.lo, Math.min(Y.hi, v)) - Y.lo) / (Y.hi - Y.lo)) * H1;
      const mid = H1 + GAP + H2 / 2;
      const zoom = EXPECTED.errZoom * H1 / (Y.hi - Y.lo), E = H2 / 2 / zoom;   // px per value unit; strip half-range
      const ye = (v) => mid - Math.max(-E, Math.min(E, v)) * zoom;
      const r = narrow ? 2.4 : 3;
      const svg = P.svg;
      while (svg.firstChild) svg.removeChild(svg.firstChild);
      svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
      svg.setAttribute('height', H);
      for (let v = Math.ceil(Y.lo); v <= Math.floor(Y.hi); v++) {
        if (v) s('line', { class: 'cmp-grid-line', x1: 0, x2: W, y1: ys(v), y2: ys(v) }, svg);
      }
      s('line', { class: 'cmp-zero', x1: 0, x2: W, y1: ys(0), y2: ys(0) }, svg);
      s('line', { class: 'cmp-zero', x1: 0, x2: W, y1: mid, y2: mid }, svg);
      const band = EXPECTED.rmsError[P.m.key];
      const bw = Math.max(3, Math.min(11, slot * 0.7));
      const nodes = { seg: [], out: [], err: [] };
      for (let i = 0; i < G; i++) {
        const b = Math.min(E, band[i]);
        s('rect', { class: 'cmp-band', x: xs(i) - bw / 2, y: ye(b), width: bw, height: Math.max(0.5, ye(-b) - ye(b)) }, svg);
      }
      for (let i = 0; i < G; i++) {
        nodes.err.push(s('line', { class: 'cmp-err', x1: xs(i), x2: xs(i), y1: mid, y2: mid }, svg));
        nodes.seg.push(s('line', { class: 'cmp-seg', x1: xs(i), x2: xs(i), y1: ys(input[i]), y2: ys(input[i]) }, svg));
      }
      for (let i = 0; i < G; i++) nodes.out.push(s('circle', { class: 'cmp-out', cx: xs(i), cy: ys(input[i]), r }, svg));
      for (let i = 0; i < G; i++) s('circle', { class: 'cmp-in', cx: xs(i), cy: ys(input[i]), r: r + 0.8 }, svg);
      P.nodes = nodes; P.ys = ys; P.ye = ye;
    }
    function place(P, vals) {
      for (let i = 0; i < G; i++) {
        const yv = P.ys(vals[i]);
        P.nodes.out[i].setAttribute('cy', yv);
        P.nodes.seg[i].setAttribute('y2', yv);
        P.nodes.err[i].setAttribute('y2', P.ye(vals[i] - input[i]));
      }
    }
    function renderAll() { panels.forEach((P) => { build(P); place(P, shown[P.k]); }); }

    // shown: the decodes of the current draw; cur: what is on screen (the same, except during a transition)
    let raf = 0, cur = shown.map((a) => a.slice());
    function show(vals) { cur = vals; panels.forEach((P) => place(P, cur[P.k])); }
    function animateTo(next) {
      cancelAnimationFrame(raf);
      const from = cur.map((a) => a.slice());
      shown = next;
      describe();
      if (reduced()) { show(next); return; }
      const t0 = performance.now(), dur = 420;
      const frame = (now) => {
        const t = Math.min(1, (now - t0) / dur), e = ease(t);
        show(from.map((a, k) => a.map((v, i) => v + (next[k][i] - v) * e)));
        if (t < 1) raf = requestAnimationFrame(frame);
      };
      raf = requestAnimationFrame(frame);
    }
    function addDraws(n) {
      let r = null;
      for (let j = 0; j < n; j++) {
        state = (state + 1) >>> 0;
        draw = makeDraw(state);
        r = runAll(draw);
        r.mse.forEach((v, k) => { mseSum[k] += v; });
        nDraws += 1;
      }
      mseNow = r.mse;
      numbers();
      animateTo(r.shown);
    }
    btn.addEventListener('click', () => addDraws(1));
    btn100.addEventListener('click', () => addDraws(100));
    btnReset.addEventListener('click', () => {
      state = EXPECTED.firstDraw;
      draw = makeDraw(state);
      mseNow = start.mse; mseSum = start.mse.slice(); nDraws = 1;
      numbers();
      animateTo(start.shown);
    });

    renderAll();
    numbers();
    describe();
    let lastW = 0;
    if ('ResizeObserver' in window) {
      new ResizeObserver(() => {
        const w = grid.clientWidth;
        if (Math.abs(w - lastW) < 1) return;
        lastW = w;
        cancelAnimationFrame(raf);
        cur = shown.map((a) => a.slice());
        renderAll();
      }).observe(grid);
    }
  };
})();
