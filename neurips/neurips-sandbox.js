/* Morse NeurIPS Booth — "Try to Break Morse" Interactive Touch Sandbox
   Exact FP32-mirrored arithmetic matching morse_nvfp4/morse.py, compare.js, and morse_check.py:
   - NVIDIA SR (TE NVFP4: nearest E4M3 microscale + stochastic E2M1 rounding)
   - Quartet II (MS-EDEN: RHT-128 + amax/6.07 4-bit trunc + nearest E2M1 + <v,v>/<v,q> + SR E4M3 scales)
   - Morse-4d (two independent Haar(64) rotations via exact O(64) Haar isometry, 2^-u shift, best-of-4 E4M3
               microscales at offsets (-1, 0, +4, +5), nearest E2M1, 1/c bias correction with c = 0.99111484)
*/
(function () {
  'use strict';

  const N = 128;
  const G = 16;
  const HALF = 64;
  const LEVELS = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  const BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5];
  const OFFSETS_4D = [-1, 0, 4, 5];
  const C4D = 0.991114841504787;
  const FLOOR_MSE = 0.006641; // Theoretical unbiased blind NVFP4 one-encode MSE

  // Actual captured Qwen3.5 output-gradient block (128 BF16 values from actual-block128.json, normalized)
  const ACTUAL_RAW = [
    2.491287887096405e-08, 3.841705620288849e-08, 2.1303996443748474e-09, -6.100162863731384e-08,
    5.611218512058258e-08, -7.217749953269958e-08, -1.7811544239521027e-08, -7.450580596923828e-08,
    -6.05359673500061e-08, -5.005858838558197e-08, -5.774199962615967e-08, 7.683411240577698e-08,
    7.636845111846924e-08, 1.2689270079135895e-08, 5.122274160385132e-08, -8.847564458847046e-08,
    -4.1211023926734924e-08, 9.033828973770142e-08, -1.6298145055770874e-07, -1.2153759598731995e-07,
    -1.0803341865539551e-07, -1.0477378964424133e-07, -9.96515154838562e-08, -2.514570951461792e-08,
    6.426125764846802e-08, -3.5157427191734314e-08, -5.727633833885193e-08, -1.1641532182693481e-08,
    1.955777406692505e-08, -2.5029294192790985e-08, -2.1420419216156006e-08, 5.448237061500549e-08,
    -7.82310962677002e-08, -4.400499165058136e-08, 6.239861249923706e-08, 5.9138983488082886e-08,
    4.6566128730773926e-08, 2.759043127298355e-08, 6.379559636116028e-08, -6.51925802230835e-08,
    -4.260800778865814e-08, -3.4458935260772705e-08, 4.7963112592697144e-08, -1.7811544239521027e-08,
    -5.4016709327697754e-08, 1.3387762010097504e-08, 5.145557224750519e-08, 9.266659617424011e-08,
    3.91155481338501e-08, -1.123407855629921e-09, 2.0954757928848267e-08, -8.556526154279709e-09,
    7.264316082000732e-08, -1.4901161193847656e-08, 2.1303996443748474e-09, -2.6426278054714203e-08,
    8.754432201385498e-08, 2.8638169169425964e-08, -7.82310962677002e-08, 1.885928213596344e-08,
    -7.450580596923828e-08, -2.4796463549137115e-08, -2.1420419216156006e-08, 1.0756775736808777e-07,
    2.584420144557953e-08, -6.28642737865448e-08, 3.096647560596466e-08, 8.207280188798904e-09,
    -1.0849907994270325e-07, -7.450580596923828e-08, -7.078051567077637e-08, 3.5390257835388184e-08,
    5.8673322200775146e-08, -2.3515895009040833e-08, -1.1583324521780014e-08, -1.8742866814136505e-08,
    6.752088665962219e-08, -5.098991096019745e-08, 4.936009645462036e-08, -5.611218512058258e-08,
    4.610046744346619e-08, -4.0978193283081055e-08, 3.236345946788788e-08, 5.192123353481293e-08,
    -6.05359673500061e-08, -1.2398231774568558e-08, 2.3399479687213898e-08, 4.190951585769653e-08,
    -1.3562385004479438e-08, -2.6775524020195007e-08, -3.5157427191734314e-08, 2.0954757928848267e-08,
    -2.991873770952225e-08, -2.0139850676059723e-08, -1.257285475730896e-08, -1.3504177331924438e-08,
    -1.6996636986732483e-08, -4.6566128730773926e-08, 1.3271346688270569e-08, 1.816079020500183e-08,
    2.2118911147117615e-08, 4.190951585769653e-08, -5.192123353481293e-08, -7.869675755500793e-08,
    -2.0605511963367462e-08, 7.217749953269958e-08, -2.991873770952225e-08, -2.1420419216156006e-08,
    4.610046744346619e-08, -5.3318217396736145e-08, 6.239861249923706e-08, 2.6775524020195007e-08,
    -7.450580596923828e-08, 1.979060471057892e-08, 4.0279701352119446e-08, 7.683411240577698e-08,
    2.0954757928848267e-08, -5.285255610942841e-08, -4.190951585769653e-08, 2.7124769985675812e-08,
    -1.0849907994270325e-07, 1.9907020032405853e-08, -7.683411240577698e-08, -3.5157427191734314e-08,
    2.3050233721733093e-08, 2.0954757928848267e-08, -1.4901161193847656e-08, 5.145557224750519e-08,
  ];

  // Fast deterministic PRNG (xoshiro128**) + Box-Muller Gaussians
  let s0 = 0x243f6a88, s1 = 0x85a308d3, s2 = 0x13198a2e, s3 = 0x03707344;
  function seedRng(seed) {
    s0 = (seed ^ 0x9e3779b9) >>> 0;
    s1 = Math.imul(s0 ^ (s0 >>> 16), 0x85ebca6b) >>> 0;
    s2 = Math.imul(s1 ^ (s1 >>> 13), 0xc2b2ae35) >>> 0;
    s3 = (s2 ^ (s2 >>> 16) ^ 0x6c078965) >>> 0;
    if ((s0 | s1 | s2 | s3) === 0) s0 = 1;
  }
  function randU32() {
    const t = s1 << 9;
    let r = Math.imul(s1, 5);
    r = ((r << 7) | (r >>> 25));
    r = Math.imul(r, 9);
    s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3;
    s2 ^= t; s3 = (s3 << 11) | (s3 >>> 21);
    return r >>> 0;
  }
  const randU = () => randU32() * 2.3283064365386963e-10; // [0, 1)
  let spareG = null;
  function randN() {
    if (spareG !== null) { const v = spareG; spareG = null; return v; }
    let u = 0, v = 0;
    while (u <= 1e-12) u = randU();
    v = randU();
    const m = Math.sqrt(-2 * Math.log(u));
    const a = 2 * Math.PI * v;
    spareG = m * Math.sin(a);
    return m * Math.cos(a);
  }

  // Exact FP32 / E4M3 / E2M1 helpers
  const f32 = Math.fround;
  const fbuf = new Float32Array(1), ubuf = new Uint32Array(fbuf.buffer);
  const fbits = (v) => { fbuf[0] = v; return ubuf[0]; };
  const fromBits = (b) => { ubuf[0] = b >>> 0; return fbuf[0]; };

  function roundFP4(v) {
    const a = Math.abs(v);
    let c = 0;
    while (c < 7 && a > BOUNDS[c]) c++;
    if (c < 7 && (c & 1) && a === BOUNDS[c]) c++;
    return v < 0 ? -LEVELS[c] : LEVELS[c];
  }

  function srFP4(y, r) {
    const a = Math.min(Math.abs(y), 6);
    let up = 0;
    while (up < 8 && LEVELS[up] < a) up++;
    if (up === 0) return 0;
    const lo = LEVELS[up - 1], hi = LEVELS[up];
    const m = (a - lo) > r * (hi - lo) ? hi : lo;
    return y < 0 ? -m : m;
  }

  function roundM3(v) {
    if (!(v > 0)) return 0;
    const b = fbits(v);
    return fromBits((b + (0x7ffff + ((b >>> 20) & 1))) & (~0xfffff));
  }

  function gridStep(s, k) {
    if (!(s > 0)) return 0;
    const i = (fbits(s) >>> 20) + k;
    return i <= 0 ? 0 : fromBits(i << 20);
  }

  function e4m3Nearest(v) {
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

  function e4m3Stochastic(v, r) {
    if (!(v > 0)) return 0;
    if (v >= 448) return 448;
    let e = Math.floor(Math.log2(v));
    if (2 ** e > v) e--; else if (2 ** (e + 1) <= v) e++;
    if (e < -6) e = -6;
    const q = 2 ** (e - 3), t = v / q;
    const f = Math.floor(t);
    const up = (t - f) > r ? 1 : 0;
    return Math.min((f + up) * q, 448);
  }

  // Fast Walsh-Hadamard Transform (orthonormal, length 128)
  const INV_SQRT128 = 1 / Math.sqrt(128);
  function fwht128(a) {
    for (let h = 1; h < N; h <<= 1) {
      for (let i = 0; i < N; i += h << 1) {
        for (let j = i; j < i + h; j++) {
          const u = a[j], v = a[j + h];
          a[j] = u + v;
          a[j + h] = u - v;
        }
      }
    }
    for (let i = 0; i < N; i++) a[i] *= INV_SQRT128;
  }

  // ---- Reusable scratch buffers for zero-GC 60fps racing ----
  const bufY = new Float64Array(N);
  const bufQ = new Float64Array(N);
  const bufSigns = new Float64Array(N);
  const bufU0 = new Float64Array(HALF);
  const bufU1 = new Float64Array(HALF);
  const bufV = new Float64Array(HALF);

  function unitVector(src, offset, len, out) {
    let ss = 0;
    for (let i = 0; i < len; i++) ss += src[offset + i] * src[offset + i];
    const norm = Math.sqrt(ss);
    if (norm > 0) {
      const inv = 1 / norm;
      for (let i = 0; i < len; i++) out[i] = src[offset + i] * inv;
    } else {
      out.fill(0);
    }
    return norm;
  }

  // 1. NVIDIA SR (TE NVFP4: nearest E4M3 microscale + stochastic E2M1 rounding)
  function encodeNvidiaSR(x, out) {
    let amax = 0;
    for (let i = 0; i < N; i++) { const a = Math.abs(x[i]); if (a > amax) amax = a; }
    if (amax === 0) { out.fill(0); return; }
    const teScale = f32((448 * 6) / amax);
    for (let g = 0; g < N; g += G) {
      let gm = 0;
      for (let i = g; i < g + G; i++) { const a = Math.abs(x[i]); if (a > gm) gm = a; }
      const sc = e4m3Nearest(Math.min(f32(f32(gm / 6) * teScale), 448));
      const dec = f32(sc / teScale);
      if (dec > 0) {
        for (let i = g; i < g + G; i++) out[i] = f32(srFP4(f32(x[i] / dec), randU()) * dec);
      } else {
        for (let i = g; i < g + G; i++) out[i] = 0;
      }
    }
  }

  // 2. Quartet II (MS-EDEN: RHT-128 + amax/6.07 + nearest E2M1 + group <v,v>/<v,q> + SR E4M3 scales)
  const qScales = new Float64Array(N / G);
  function encodeQuartetII(x, out) {
    for (let i = 0; i < N; i++) {
      const s = (randU32() & 1) ? 1 : -1;
      bufSigns[i] = s;
      bufY[i] = x[i] * s;
    }
    fwht128(bufY);
    let maxSc = 0;
    for (let g = 0; g < N / G; g++) {
      const off = g * G;
      let gm = 0;
      for (let i = 0; i < G; i++) { const a = Math.abs(bufY[off + i]); if (a > gm) gm = a; }
      if (gm === 0) {
        qScales[g] = 0;
        for (let i = 0; i < G; i++) bufQ[off + i] = 0;
        continue;
      }
      // Quartet II initial microscale amax / 6.07 truncated to 4 mantissa bits
      const raw = gm / 6.07;
      const b = fbits(raw) & (~0x7ffff);
      const s0 = fromBits(b);
      let vv = 0, vq = 0;
      for (let i = 0; i < G; i++) {
        const v = bufY[off + i];
        const q = roundFP4(v / s0);
        bufQ[off + i] = q;
        vv += v * v;
        vq += v * q;
      }
      const sc = vq > 0 ? (vv / vq) : s0;
      qScales[g] = sc;
      if (sc > maxSc) maxSc = sc;
    }
    if (maxSc === 0) { out.fill(0); return; }
    const globalScale = maxSc / 256;
    for (let g = 0; g < N / G; g++) {
      const off = g * G;
      const scQ = e4m3Stochastic(qScales[g] / globalScale, randU()) * globalScale;
      for (let i = 0; i < G; i++) out[off + i] = bufQ[off + i] * scQ;
    }
    fwht128(out);
    for (let i = 0; i < N; i++) out[i] *= bufSigns[i];
  }

  // 3. Morse-4d (exact O(64) Haar isometry x 2 halves, 2^-u shift, best-of-4 E4M3, nearest E2M1, 1/c)
  const e0 = new Float64Array(HALF), e1 = new Float64Array(HALF);
  function encodeMorse4d(x, out, norm0, norm1) {
    // Sample two independent uniform unit vectors u0, u1 on S^63 => y_h = norm_h * u_h
    for (let h = 0; h < 2; h++) {
      const u = h === 0 ? bufU0 : bufU1;
      const norm = h === 0 ? norm0 : norm1;
      const off = h * HALF;
      if (norm === 0) {
        u.fill(0);
        for (let i = 0; i < HALF; i++) bufY[off + i] = 0;
        continue;
      }
      let ss = 0;
      for (let i = 0; i < HALF; i++) { const g = randN(); u[i] = g; ss += g * g; }
      const inv = 1 / Math.sqrt(ss);
      for (let i = 0; i < HALF; i++) {
        u[i] *= inv;
        bufY[off + i] = norm * u[i];
      }
    }
    // Single power-of-two dither U ~ Uniform[0, 1)
    const uDither = randU();
    const base = Math.pow(2, uDither);
    const invBase = 1 / base;
    const invC = 1 / C4D;

    // Best-of-four E4M3 microscale search per 16-element group
    for (let g = 0; g < N; g += G) {
      let gm = 0;
      for (let i = g; i < g + G; i++) { const a = Math.abs(bufY[i]); if (a > gm) gm = a; }
      if (gm === 0) {
        for (let i = g; i < g + G; i++) bufQ[i] = 0;
        continue;
      }
      const s6 = roundM3((gm * invBase) / 6);
      let bestS = s6 * base;
      let bestErr = Infinity;
      for (let k = 0; k < 4; k++) {
        const cand = gridStep(s6, OFFSETS_4D[k]) * base;
        if (!(cand > 0)) continue;
        const invS = 1 / cand;
        let err = 0;
        for (let i = g; i < g + G; i++) {
          const d = bufY[i] - roundFP4(bufY[i] * invS) * cand;
          err += d * d;
        }
        if (err < bestErr) { bestErr = err; bestS = cand; }
      }
      const invS = 1 / bestS;
      const dec = bestS * invC;
      for (let i = g; i < g + G; i++) bufQ[i] = roundFP4(bufY[i] * invS) * dec;
    }

    // Exact inverse Haar(64) action per half: R q = <q, u> e + ||q_perp|| * unif(S^62 in e^perp)
    for (let h = 0; h < 2; h++) {
      const off = h * HALF;
      const u = h === 0 ? bufU0 : bufU1;
      const e = h === 0 ? e0 : e1;
      const norm = h === 0 ? norm0 : norm1;
      if (norm === 0) {
        for (let i = 0; i < HALF; i++) out[off + i] = 0;
        continue;
      }
      let alpha = 0;
      for (let i = 0; i < HALF; i++) alpha += bufQ[off + i] * u[i];
      let perpSS = 0;
      for (let i = 0; i < HALF; i++) {
        const d = bufQ[off + i] - alpha * u[i];
        perpSS += d * d;
      }
      const perpNorm = Math.sqrt(perpSS);
      // Sample uniform unit vector in e^perp
      let dotGE = 0;
      for (let i = 0; i < HALF; i++) { const g = randN(); bufV[i] = g; dotGE += g * e[i]; }
      let vSS = 0;
      for (let i = 0; i < HALF; i++) { bufV[i] -= dotGE * e[i]; vSS += bufV[i] * bufV[i]; }
      const vScale = vSS > 0 ? (perpNorm / Math.sqrt(vSS)) : 0;
      for (let i = 0; i < HALF; i++) out[off + i] = alpha * e[i] + vScale * bufV[i];
    }
  }

  // ---- Presets (normalized to unit L2 norm) ----
  function normalizeVec(arr) {
    let ss = 0;
    for (let i = 0; i < N; i++) ss += arr[i] * arr[i];
    const norm = Math.sqrt(ss) || 1;
    const out = new Float64Array(N);
    for (let i = 0; i < N; i++) out[i] = arr[i] / norm;
    return out;
  }

  function makePreset(key) {
    seedRng(20261203);
    const v = new Float64Array(N);
    if (key === 'actual') {
      for (let i = 0; i < N; i++) v[i] = ACTUAL_RAW[i];
      return normalizeVec(v);
    }
    if (key === 'sparse4') {
      const idx = [7, 34, 79, 113];
      const vals = [1.35, -0.92, 0.78, -1.18];
      for (let k = 0; k < idx.length; k++) v[idx[k]] = vals[k];
      return normalizeVec(v);
    }
    if (key === 'spike') {
      for (let i = 0; i < N; i++) v[i] = randN();
      v[23] = 40.0;
      return normalizeVec(v);
    }
    if (key === 'student_t3') {
      for (let i = 0; i < N; i++) {
        const g1 = randN(), g2 = randN(), g3 = randN();
        v[i] = randN() / Math.sqrt((g1 * g1 + g2 * g2 + g3 * g3) / 3);
      }
      return normalizeVec(v);
    }
    if (key === 'onehot') {
      v[19] = 1.0;
      return v;
    }
    // gaussian
    for (let i = 0; i < N; i++) v[i] = randN();
    return normalizeVec(v);
  }

  const PRESETS = [
    { key: 'sparse4', label: 'Sparse MoE (4 nonzeros)', note: '124 zeros, 4 active values — Quartet II stalls at ~1.6% bias; Morse stays unbiased.' },
    { key: 'spike', label: '40σ Outlier Spike', note: 'One huge entry dominates its group — exposes rotation and microscale limits.' },
    { key: 'actual', label: 'Actual Qwen3.5 Gradient', note: 'Real BF16 dY block captured from Qwen3.5-0.8B pretraining on B200.' },
    { key: 'student_t3', label: 'Heavy-Tailed (Student-t)', note: 'Student-t (3 d.o.f.) — NVIDIA SR clips microscales and drifts >1%.' },
    { key: 'onehot', label: 'One-Hot Vector', note: 'Single nonzero value — extreme sparsity stress test.' },
    { key: 'gaussian', label: 'Gaussian', note: 'Idealized i.i.d. normal — tests raw proximity to the NVFP4 error floor.' },
  ];

  // ---- Mount sandbox ----
  window.initNeuripsSandbox = function initNeuripsSandbox(root) {
    if (!root) return;

    let x = makePreset('sparse4');
    let activePreset = 'sparse4';
    let norm0 = 0, norm1 = 0, normX = 1;
    let running = false;
    let rafId = null;
    let draws = 0;
    const TARGET_DRAWS = 8192;

    const METHODS = [
      { id: 'sr', name: 'NVIDIA SR', sub: 'TE nearest microscale + stochastic E2M1', colorVar: '--slate', encode: encodeNvidiaSR },
      { id: 'q2', name: 'Quartet II (MS-EDEN)', sub: 'RHT-128 + group correction + SR scales', colorVar: '--mseden', encode: encodeQuartetII },
      { id: 'morse', name: 'Morse-4d (Ours)', sub: 'Haar O(64) + 2⁻ᵘ shift + best-of-4 + 1/c', colorVar: '--morse4', encode: (xv, out) => encodeMorse4d(xv, out, norm0, norm1), featured: true },
    ];

    const state = {};
    for (const m of METHODS) {
      state[m.id] = {
        sum: new Float64Array(N),
        last: new Float64Array(N),
        mseSum: 0,
        biasHist: [], // [{n, biasPct}]
      };
    }

    function syncNorms() {
      norm0 = unitVector(x, 0, HALF, e0);
      norm1 = unitVector(x, HALF, HALF, e1);
      normX = Math.sqrt(norm0 * norm0 + norm1 * norm1) || 1;
    }

    function resetRace() {
      running = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      draws = 0;
      syncNorms();
      for (const m of METHODS) {
        state[m.id].sum.fill(0);
        state[m.id].last.fill(0);
        state[m.id].mseSum = 0;
        state[m.id].biasHist = [];
      }
      seedRng(1337);
      updateControls();
      renderAll();
    }

    // Build DOM
    root.innerHTML = `
      <div class="sb-top">
        <div class="sb-presets" role="group" aria-label="Adversarial gradient presets">
          ${PRESETS.map(p => `<button type="button" class="sb-pill" data-preset="${p.key}">${p.label}</button>`).join('')}
        </div>
        <p class="sb-hint" id="sb-hint"></p>
      </div>

      <div class="sb-canvas-wrap">
        <div class="sb-canvas-head">
          <div>
            <span class="sb-label">128-value gradient block (8 NVFP4 groups of 16)</span>
            <span class="sb-sub">Drag across the bars with your finger or mouse to paint spikes, zeros, or custom shapes</span>
          </div>
          <div class="sb-quick-acts">
            <button type="button" class="sb-mini-btn" id="sb-add-spike">+ Add 40σ spike</button>
            <button type="button" class="sb-mini-btn" id="sb-zero-half">Zero 90%</button>
            <button type="button" class="sb-mini-btn" id="sb-normalize">Normalize</button>
          </div>
        </div>
        <canvas id="sb-input-canvas" class="sb-canvas" aria-label="Interactive 128-bar gradient editor"></canvas>
      </div>

      <div class="sb-controls">
        <div class="sb-btn-group">
          <button type="button" class="btn btn-primary sb-run-btn" id="sb-run">Run 8,192-Draw Race</button>
          <button type="button" class="btn btn-secondary" id="sb-step1">+1 Draw</button>
          <button type="button" class="btn btn-secondary" id="sb-step256">+256 Draws</button>
          <button type="button" class="btn btn-ghost" id="sb-reset">Reset</button>
        </div>
        <div class="sb-counter">
          <span class="sb-counter-label">Independent encodings averaged</span>
          <span class="sb-counter-val" id="sb-draws">0</span>
          <span class="sb-counter-sub">/ ${TARGET_DRAWS.toLocaleString()}</span>
        </div>
      </div>

      <div class="sb-cards" id="sb-cards">
        ${METHODS.map(m => `
          <div class="sb-card ${m.featured ? 'sb-card-featured' : ''}" data-method="${m.id}">
            <div class="sb-card-head">
              <div>
                <h3 class="sb-card-title"><span class="sb-dot" style="background:var(${m.colorVar})"></span>${m.name}</h3>
                <p class="sb-card-sub">${m.sub}</p>
              </div>
              <span class="sb-badge" id="sb-badge-${m.id}">Ready</span>
            </div>
            <div class="sb-metrics">
              <div class="sb-metric">
                <span class="sb-m-label">Running-Mean Bias</span>
                <span class="sb-m-val" id="sb-bias-${m.id}">—</span>
                <div class="sb-bar-track"><div class="sb-bar-fill" id="sb-biasbar-${m.id}" style="background:var(${m.colorVar})"></div></div>
              </div>
              <div class="sb-metric">
                <span class="sb-m-label">Single-Draw MSE (&times;10<sup>&minus;3</sup>)</span>
                <span class="sb-m-val" id="sb-mse-${m.id}">—</span>
                <span class="sb-m-sub" id="sb-floor-${m.id}">Unbiased floor: 6.64</span>
              </div>
            </div>
            <div class="sb-spark-wrap">
              <span class="sb-spark-label">Mean error vs draws N (log-log)</span>
              <canvas class="sb-spark" id="sb-spark-${m.id}" width="320" height="84"></canvas>
            </div>
          </div>
        `).join('')}
      </div>
    `;

    const canvas = root.querySelector('#sb-input-canvas');
    const ctx = canvas.getContext('2d');
    const hintEl = root.querySelector('#sb-hint');
    const drawsEl = root.querySelector('#sb-draws');
    const runBtn = root.querySelector('#sb-run');

    function getCSS(varName) {
      return getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
    }

    function updatePresetUI() {
      root.querySelectorAll('.sb-pill').forEach(btn => {
        const on = btn.dataset.preset === activePreset;
        btn.setAttribute('aria-pressed', on ? 'true' : 'false');
      });
      const p = PRESETS.find(item => item.key === activePreset);
      hintEl.textContent = p ? p.note : 'Custom hand-drawn gradient vector — run the race to test unbiasedness.';
    }

    function drawInputCanvas() {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(300, Math.floor(rect.width));
      const h = 156;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
        canvas.style.height = h + 'px';
      }
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, w, h);

      const padX = 12, padY = 14;
      const iw = w - 2 * padX;
      const ih = h - 2 * padY;
      const midY = padY + ih / 2;

      // Group dividers (every 16 bars)
      const ruleCol = getCSS('--rule') || '#e6e8ec';
      const strongRule = getCSS('--rule-strong') || '#cbd0d7';
      const inkCol = getCSS('--ink') || '#15171c';
      const morseCol = getCSS('--morse4') || '#23408e';
      const spikeCol = getCSS('--spike') || '#c0392b';
      const faintCol = getCSS('--faint') || '#878d97';

      for (let g = 1; g < 8; g++) {
        const gx = padX + (g * G / N) * iw;
        ctx.strokeStyle = g === 4 ? strongRule : ruleCol;
        ctx.lineWidth = g === 4 ? 1.5 : 1;
        ctx.setLineDash(g === 4 ? [4, 3] : []);
        ctx.beginPath();
        ctx.moveTo(gx, padY);
        ctx.lineTo(gx, h - padY);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      // Zero line
      ctx.strokeStyle = strongRule;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padX, midY);
      ctx.lineTo(w - padX, midY);
      ctx.stroke();

      let maxAbs = 0;
      for (let i = 0; i < N; i++) { const a = Math.abs(x[i]); if (a > maxAbs) maxAbs = a; }
      if (maxAbs < 1e-9) maxAbs = 1;

      const barW = iw / N;
      const morseMean = state.morse.sum;
      for (let i = 0; i < N; i++) {
        const bx = padX + i * barW;
        const val = x[i] / maxAbs;
        const bh = val * (ih * 0.46);
        const isOutlier = Math.abs(x[i]) > 0.35 * normX && maxAbs > 0.25 * normX;
        ctx.fillStyle = isOutlier ? spikeCol : inkCol;
        ctx.globalAlpha = 0.85;
        if (bh >= 0) {
          ctx.fillRect(bx + 0.6, midY - bh, Math.max(1.5, barW - 1.2), Math.max(1.2, bh));
        } else {
          ctx.fillRect(bx + 0.6, midY, Math.max(1.5, barW - 1.2), Math.max(1.2, -bh));
        }

        // Overlay Morse running mean dot once draws > 0
        if (draws > 0) {
          const mv = (morseMean[i] / draws) / maxAbs;
          const my = midY - mv * (ih * 0.46);
          ctx.globalAlpha = 0.95;
          ctx.fillStyle = morseCol;
          ctx.fillRect(bx + 0.5, my - 1.2, Math.max(2, barW - 1), 2.4);
        }
      }
      ctx.globalAlpha = 1;

      // Subtle half labels at bottom so tall positive spikes never collide with them
      ctx.fillStyle = faintCol;
      ctx.font = '10.5px "IBM Plex Mono", monospace';
      ctx.fillText('Block 1 · Haar O(64)', padX + 4, h - 4);
      ctx.fillText('Block 2 · Haar O(64)', padX + iw / 2 + 6, h - 4);
      ctx.restore();
    }

    function drawSpark(method) {
      const el = root.querySelector('#sb-spark-' + method.id);
      if (!el) return;
      const sctx = el.getContext('2d');
      const dpr = window.devicePixelRatio || 1;
      const rect = el.getBoundingClientRect();
      const w = Math.max(200, Math.floor(rect.width));
      const h = 84;
      if (el.width !== w * dpr || el.height !== h * dpr) {
        el.width = w * dpr;
        el.height = h * dpr;
        el.style.height = h + 'px';
      }
      sctx.save();
      sctx.scale(dpr, dpr);
      sctx.clearRect(0, 0, w, h);

      const padL = 34, padR = 8, padT = 8, padB = 18;
      const iw = w - padL - padR, ih = h - padT - padB;
      const ruleCol = getCSS('--rule') || '#e6e8ec';
      const faintCol = getCSS('--faint') || '#878d97';
      const lineCol = getCSS(method.colorVar) || '#23408e';

      // Log-log grid: x = log10(1..8192), y = log10(0.05%..100%)
      const xMin = 0, xMax = Math.log10(TARGET_DRAWS);
      const yMin = Math.log10(0.05), yMax = Math.log10(100);
      const tx = (n) => padL + ((Math.log10(Math.max(1, n)) - xMin) / (xMax - xMin)) * iw;
      const ty = (pct) => padT + (1 - (Math.log10(Math.max(0.05, Math.min(100, pct))) - yMin) / (yMax - yMin)) * ih;

      // Grid lines at 0.1%, 1%, 10%
      sctx.font = '10px "IBM Plex Mono", monospace';
      sctx.fillStyle = faintCol;
      sctx.strokeStyle = ruleCol;
      sctx.lineWidth = 1;
      for (const yv of [0.1, 1, 10]) {
        const y = ty(yv);
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(w - padR, y); sctx.stroke();
        sctx.fillText(yv + '%', 2, y + 3);
      }
      for (const xv of [1, 10, 100, 1000, 8192]) {
        const xp = tx(xv);
        sctx.fillText(xv === 8192 ? '8k' : String(xv), xp - 6, h - 4);
      }

      // 1/sqrt(N) unbiased reference slope (for Morse floor)
      sctx.strokeStyle = faintCol;
      sctx.setLineDash([3, 3]);
      sctx.beginPath();
      const ref0 = Math.sqrt(FLOOR_MSE) * 100;
      sctx.moveTo(tx(1), ty(ref0));
      sctx.lineTo(tx(TARGET_DRAWS), ty(ref0 / Math.sqrt(TARGET_DRAWS)));
      sctx.stroke();
      sctx.setLineDash([]);

      const hist = state[method.id].biasHist;
      if (hist.length > 0) {
        sctx.strokeStyle = lineCol;
        sctx.lineWidth = method.featured ? 2.4 : 1.8;
        sctx.beginPath();
        for (let i = 0; i < hist.length; i++) {
          const px = tx(hist[i].n), py = ty(hist[i].biasPct);
          if (i === 0) sctx.moveTo(px, py); else sctx.lineTo(px, py);
        }
        sctx.stroke();
        const last = hist[hist.length - 1];
        sctx.fillStyle = lineCol;
        sctx.beginPath();
        sctx.arc(tx(last.n), ty(last.biasPct), 3, 0, Math.PI * 2);
        sctx.fill();
      }
      sctx.restore();
    }

    function renderCards() {
      drawsEl.textContent = draws.toLocaleString();
      for (const m of METHODS) {
        const st = state[m.id];
        const biasEl = root.querySelector('#sb-bias-' + m.id);
        const barEl = root.querySelector('#sb-biasbar-' + m.id);
        const mseEl = root.querySelector('#sb-mse-' + m.id);
        const floorEl = root.querySelector('#sb-floor-' + m.id);
        const badgeEl = root.querySelector('#sb-badge-' + m.id);
        if (draws === 0) {
          biasEl.textContent = '—';
          barEl.style.width = '0%';
          mseEl.textContent = '—';
          floorEl.textContent = 'Unbiased floor: 6.64';
          badgeEl.textContent = 'Ready';
          badgeEl.className = 'sb-badge';
        } else {
          let errSS = 0;
          for (let i = 0; i < N; i++) {
            const d = st.sum[i] / draws - x[i];
            errSS += d * d;
          }
          const biasPct = (Math.sqrt(errSS) / normX) * 100;
          const relMse = (st.mseSum / draws) / (normX * normX);
          const aboveFloorPct = ((relMse / FLOOR_MSE) - 1) * 100;

          biasEl.textContent = biasPct < 0.01 ? '<0.01%' : biasPct.toFixed(2) + '%';
          // Visual scale: 0..3% fills bar cleanly
          barEl.style.width = Math.min(100, (biasPct / 3.0) * 100).toFixed(1) + '%';
          mseEl.textContent = (relMse * 1000).toFixed(2);
          if (activePreset === 'gaussian') {
            floorEl.textContent = (aboveFloorPct >= 0 ? '+' : '') + aboveFloorPct.toFixed(0) + '% vs Gaussian floor (6.64)';
          } else {
            floorEl.textContent = 'Single-draw variance (lower = cleaner)';
          }

          if (draws >= 1024) {
            if (biasPct < 0.25) {
              badgeEl.textContent = 'Unbiased';
              badgeEl.className = 'sb-badge sb-badge-good';
            } else if (biasPct < 0.7) {
              badgeEl.textContent = 'Drifting';
              badgeEl.className = 'sb-badge sb-badge-warn';
            } else {
              badgeEl.textContent = 'Biased';
              badgeEl.className = 'sb-badge sb-badge-bad';
            }
          } else {
            badgeEl.textContent = 'Racing…';
            badgeEl.className = 'sb-badge';
          }
        }
        drawSpark(m);
      }
    }

    function renderAll() {
      drawInputCanvas();
      renderCards();
    }

    function updateControls() {
      runBtn.textContent = running ? 'Pause Race' : (draws >= TARGET_DRAWS ? 'Restart Race' : (draws > 0 ? 'Resume Race' : 'Run 8,192-Draw Race'));
    }

    const tmpOut = new Float64Array(N);
    function stepDraws(count) {
      const normSq = normX * normX;
      for (let d = 0; d < count; d++) {
        draws++;
        for (const m of METHODS) {
          const st = state[m.id];
          m.encode(x, tmpOut);
          let se = 0;
          for (let i = 0; i < N; i++) {
            const v = tmpOut[i];
            st.sum[i] += v;
            const diff = v - x[i];
            se += diff * diff;
          }
          st.mseSum += se;
        }
      }
      // Record history point
      for (const m of METHODS) {
        const st = state[m.id];
        let errSS = 0;
        for (let i = 0; i < N; i++) {
          const diff = st.sum[i] / draws - x[i];
          errSS += diff * diff;
        }
        st.biasHist.push({ n: draws, biasPct: (Math.sqrt(errSS) / normX) * 100 });
      }
    }

    function tick() {
      if (!running) return;
      // Exponentially accelerate draws so early fluctuations and asymptotic floor are both visible
      const batch = draws < 8 ? 1 : draws < 64 ? 4 : draws < 512 ? 24 : draws < 2048 ? 96 : 256;
      const take = Math.min(batch, TARGET_DRAWS - draws);
      if (take > 0) stepDraws(take);
      renderAll();
      if (draws >= TARGET_DRAWS) {
        running = false;
        rafId = null;
        updateControls();
        return;
      }
      rafId = requestAnimationFrame(tick);
    }

    // ---- Pointer painting on the 128-bar canvas ----
    let painting = false;
    let lastIdx = -1;
    function paintAt(ev) {
      const rect = canvas.getBoundingClientRect();
      const padX = 12, padY = 14;
      const iw = rect.width - 2 * padX;
      const ih = rect.height - 2 * padY;
      const px = ev.clientX - rect.left;
      const py = ev.clientY - rect.top;
      const idx = Math.max(0, Math.min(N - 1, Math.floor(((px - padX) / iw) * N)));
      let maxAbs = 0;
      for (let i = 0; i < N; i++) { const a = Math.abs(x[i]); if (a > maxAbs) maxAbs = a; }
      if (maxAbs < 1e-6) maxAbs = 1;
      const midY = padY + ih / 2;
      const val = Math.max(-1, Math.min(1, (midY - py) / (ih * 0.46))) * maxAbs;

      if (lastIdx >= 0 && Math.abs(idx - lastIdx) > 1) {
        const lo = Math.min(lastIdx, idx), hi = Math.max(lastIdx, idx);
        for (let k = lo; k <= hi; k++) x[k] = val;
      } else {
        x[idx] = val;
      }
      lastIdx = idx;
      activePreset = 'custom';
      updatePresetUI();
      resetRace();
    }

    canvas.addEventListener('pointerdown', (ev) => {
      canvas.setPointerCapture(ev.pointerId);
      painting = true;
      lastIdx = -1;
      paintAt(ev);
    });
    canvas.addEventListener('pointermove', (ev) => { if (painting) paintAt(ev); });
    canvas.addEventListener('pointerup', () => { painting = false; lastIdx = -1; });
    canvas.addEventListener('pointercancel', () => { painting = false; lastIdx = -1; });

    // Preset buttons
    root.querySelectorAll('.sb-pill').forEach(btn => {
      btn.addEventListener('click', () => {
        activePreset = btn.dataset.preset;
        x = makePreset(activePreset);
        updatePresetUI();
        resetRace();
        // Auto-start race on preset tap for instant booth delight!
        running = true;
        updateControls();
        rafId = requestAnimationFrame(tick);
      });
    });

    // Quick modifiers
    root.querySelector('#sb-add-spike').addEventListener('click', () => {
      let rms = 0;
      for (let i = 0; i < N; i++) rms += x[i] * x[i];
      rms = Math.sqrt(rms / N) || 0.1;
      const idx = Math.floor(Math.random() * N);
      x[idx] = (Math.random() < 0.5 ? 1 : -1) * 40 * rms;
      x = normalizeVec(x);
      activePreset = 'custom';
      updatePresetUI();
      resetRace();
    });
    root.querySelector('#sb-zero-half').addEventListener('click', () => {
      const keep = new Set();
      while (keep.size < 12) keep.add(Math.floor(Math.random() * N));
      for (let i = 0; i < N; i++) if (!keep.has(i)) x[i] = 0;
      x = normalizeVec(x);
      activePreset = 'custom';
      updatePresetUI();
      resetRace();
    });
    root.querySelector('#sb-normalize').addEventListener('click', () => {
      x = normalizeVec(x);
      resetRace();
    });

    // Race controls
    runBtn.addEventListener('click', () => {
      if (running) {
        running = false;
        if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
        updateControls();
      } else {
        if (draws >= TARGET_DRAWS) resetRace();
        running = true;
        updateControls();
        rafId = requestAnimationFrame(tick);
      }
    });
    root.querySelector('#sb-step1').addEventListener('click', () => {
      running = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      stepDraws(1);
      updateControls();
      renderAll();
    });
    root.querySelector('#sb-step256').addEventListener('click', () => {
      running = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
      stepDraws(256);
      updateControls();
      renderAll();
    });
    root.querySelector('#sb-reset').addEventListener('click', resetRace);

    window.addEventListener('resize', renderAll);
    const mo = new MutationObserver(renderAll);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    updatePresetUI();
    resetRace();
    // Run an initial snappy demo race on first load so visitors immediately see live numbers!
    running = true;
    updateControls();
    rafId = requestAnimationFrame(tick);
  };
})();
