/* Morse NeurIPS Booth — Lambda x Morse Blackwell Pretraining ROI Calculator
   Grounded directly in verified B200 measurements from data.js:
   - Single-B200 Llama-3.1 linear-layer speedups (16,384 tok/microbatch)
   - Qwen3.5-0.8B post-LR-decay equal-loss token overhead (25, 50, 100 tpp)
   - Transparent Amdahl model over user-tunable linear-layer share of BF16 step time
*/
(function () {
  'use strict';

  const MODELS = {
    '8b': {
      name: 'Llama-3.1 8B',
      paramsB: 8.03,
      shape: '4,096 × 14,336',
      defaultLinearShare: 0.65,
      defaultCluster: 64,
      bf16TokPerSecPerGpu: 46000, // realistic BF16 MFU ~42% on B200 (2.25 PFLOP/s BF16 peak, 6N FLOPs/tok)
      speedups: { bf16: 1.0, mxfp8: 1.5743, mixed: 1.8198, quartet2: 1.6264, morse: 1.8484 },
    },
    '70b': {
      name: 'Llama-3.1 70B',
      paramsB: 70.6,
      shape: '8,192 × 28,672',
      defaultLinearShare: 0.78,
      defaultCluster: 256,
      bf16TokPerSecPerGpu: 5600,
      speedups: { bf16: 1.0, mxfp8: 1.7221, mixed: 2.2807, quartet2: 2.6504, morse: 2.8272 },
    },
    '405b': {
      name: 'Llama-3.1 405B',
      paramsB: 405.0,
      shape: '16,384 × 53,248',
      defaultLinearShare: 0.85,
      defaultCluster: 1024,
      bf16TokPerSecPerGpu: 980,
      speedups: { bf16: 1.0, mxfp8: 1.7818, mixed: 2.4010, quartet2: 2.9608, morse: 3.1679 },
    },
  };

  // Verified post-LR-decay extra tokens to match BF16 held-out loss (Qwen3.5-0.8B)
  const HORIZONS = {
    '25': { label: '25 tpp (Short)', tpp: 25, morseExtra: 0.15, mixedExtra: 0.26, extrapolated: false },
    '50': { label: '50 tpp (Medium)', tpp: 50, morseExtra: 0.2501, mixedExtra: 0.4572, extrapolated: false },
    '100': { label: '100 tpp (Long)', tpp: 100, morseExtra: 0.44, mixedExtra: 0.82, extrapolated: true },
  };

  function fmtMoney(v) {
    if (v >= 1e6) return '$' + (v / 1e6).toFixed(2) + 'M';
    if (v >= 1e3) return '$' + Math.round(v / 1e3).toLocaleString() + 'K';
    return '$' + Math.round(v).toLocaleString();
  }
  function fmtDays(d) {
    if (d >= 100) return Math.round(d) + ' days';
    if (d >= 10) return d.toFixed(1) + ' days';
    return d.toFixed(2) + ' days';
  }
  function fmtTokens(tB) {
    if (tB >= 1000) return (tB / 1000).toFixed(2) + 'T tokens';
    return Math.round(tB).toLocaleString() + 'B tokens';
  }

  window.initNeuripsCalc = function initNeuripsCalc(root) {
    if (!root) return;

    let modelKey = '405b';
    let horizonKey = '50';
    let gpus = MODELS[modelKey].defaultCluster;
    let linearShare = MODELS[modelKey].defaultLinearShare;
    let hourlyRate = 3.49;

    root.innerHTML = `
      <div class="calc-grid">
        <div class="calc-controls">
          <div class="calc-field">
            <label class="calc-label">Model Architecture (B200 measured shapes)</label>
            <div class="seg calc-seg" id="calc-model">
              <button type="button" data-val="8b">8B</button>
              <button type="button" data-val="70b">70B</button>
              <button type="button" data-val="405b" aria-pressed="true">405B</button>
            </div>
            <p class="calc-meta" id="calc-model-meta"></p>
          </div>

          <div class="calc-field">
            <label class="calc-label">Training Horizon (post-LR-decay equal-loss overhead)</label>
            <div class="seg calc-seg" id="calc-horizon">
              <button type="button" data-val="25">25 tpp</button>
              <button type="button" data-val="50" aria-pressed="true">50 tpp</button>
              <button type="button" data-val="100">100 tpp‡</button>
            </div>
            <p class="calc-meta" id="calc-horizon-meta"></p>
          </div>

          <div class="calc-field">
            <div class="calc-slider-head">
              <label class="calc-label" for="calc-gpus">Blackwell B200 Cluster Size</label>
              <span class="calc-val-pill" id="calc-gpus-val"></span>
            </div>
            <input type="range" id="calc-gpus" min="3" max="11" step="1" value="10">
            <div class="calc-ticks"><span>8</span><span>32</span><span>128</span><span>512</span><span>2,048 GPUs</span></div>
          </div>

          <div class="calc-field">
            <div class="calc-slider-head">
              <label class="calc-label" for="calc-share">Linear-Layer Share of BF16 Step Time</label>
              <span class="calc-val-pill" id="calc-share-val"></span>
            </div>
            <input type="range" id="calc-share" min="50" max="100" step="1" value="85">
            <div class="calc-ticks"><span>50% (attn/comm heavy)</span><span>85%</span><span>100% (GEMM-only)</span></div>
          </div>

          <div class="calc-field">
            <div class="calc-slider-head">
              <label class="calc-label" for="calc-rate">B200 Effective Cost ($ / GPU-hr)</label>
              <span class="calc-val-pill" id="calc-rate-val"></span>
            </div>
            <input type="range" id="calc-rate" min="2.0" max="6.0" step="0.05" value="3.49">
            <div class="calc-ticks"><span>$2.00</span><span>$3.50</span><span>$5.00</span><span>$6.00</span></div>
          </div>
        </div>

        <div class="calc-results">
          <div class="calc-hero-cards">
            <div class="calc-kpi calc-kpi-primary">
              <span class="calc-kpi-label">Equal-Loss Speedup vs BF16</span>
              <span class="calc-kpi-num" id="out-eq-speedup">—</span>
              <span class="calc-kpi-sub" id="out-eq-vs-mixed">—</span>
            </div>
            <div class="calc-kpi">
              <span class="calc-kpi-label">Compute Saved vs BF16</span>
              <span class="calc-kpi-num" id="out-save-bf16">—</span>
              <span class="calc-kpi-sub" id="out-days-bf16">—</span>
            </div>
            <div class="calc-kpi">
              <span class="calc-kpi-label">Saved vs NVIDIA Mixed</span>
              <span class="calc-kpi-num" id="out-save-mixed">—</span>
              <span class="calc-kpi-sub" id="out-days-mixed">—</span>
            </div>
          </div>

          <div class="calc-bars-card">
            <div class="calc-bars-head">
              <h4>Total Wall-Clock &amp; Cost to Reach Equal Held-Out Loss</h4>
              <span class="calc-bars-badge" id="out-tokens-badge"></span>
            </div>
            <div class="calc-bar-list" id="calc-bar-list"></div>
          </div>

          <div class="calc-bars-card">
            <div class="calc-bars-head">
              <h4>Linear-Layer Measured Speedup on 1&times; B200 (Equal Tokens)</h4>
              <span class="calc-bars-badge">16,384 tok/microbatch</span>
            </div>
            <div class="calc-bar-list" id="calc-linear-bars"></div>
          </div>

          <p class="calc-note">
            <b>Scope &amp; methodology:</b> Linear-layer speedups are measured directly on 1&times; NVIDIA B200 (Llama-3.1 block shapes, stock Transformer Engine GEMMs). Step-level speedups apply Amdahl&rsquo;s law to the selected linear-layer fraction; set to 100% for pure linear-layer speedups (e.g., 2.53&times; equal-loss for Morse-4d vs 1.65&times; for NVIDIA mixed at 405B / 50 tpp). Equal-loss token multipliers come from post-LR-decay Qwen3.5-0.8B long runs (‡100 tpp extrapolated beyond measured points).
          </p>
        </div>
      </div>
    `;

    const gpusInput = root.querySelector('#calc-gpus');
    const shareInput = root.querySelector('#calc-share');
    const rateInput = root.querySelector('#calc-rate');

    function stepSpeedup(linearSpeed, share) {
      return 1 / ((1 - share) + share / linearSpeed);
    }

    function render() {
      const m = MODELS[modelKey];
      const h = HORIZONS[horizonKey];
      const baseTokensB = m.paramsB * h.tpp;

      root.querySelector('#calc-model-meta').textContent = `${m.name} (${m.shape}) · 100% NVFP4 linear layers in Morse-4d vs 83% in NVIDIA mixed`;
      root.querySelector('#calc-horizon-meta').textContent =
        `${fmtTokens(baseTokensB)} BF16 baseline · Equal-loss tokens: Morse +${Math.round(h.morseExtra * 100)}%, NVIDIA mixed +${Math.round(h.mixedExtra * 100)}%${h.extrapolated ? ' (extrapolated)' : ''}`;
      root.querySelector('#calc-gpus-val').textContent = `${gpus.toLocaleString()} B200s`;
      root.querySelector('#calc-share-val').textContent = `${Math.round(linearShare * 100)}%`;
      root.querySelector('#calc-rate-val').textContent = `$${hourlyRate.toFixed(2)}/hr`;
      root.querySelector('#out-tokens-badge').textContent = `Target: BF16 @ ${fmtTokens(baseTokensB)}`;

      const bf16Hours = (baseTokensB * 1e9) / (m.bf16TokPerSecPerGpu * gpus * 3600);
      const bf16Cost = bf16Hours * gpus * hourlyRate;

      const sMorse = stepSpeedup(m.speedups.morse, linearShare);
      const sMixed = stepSpeedup(m.speedups.mixed, linearShare);

      const morseEqSpeedup = sMorse / (1 + h.morseExtra);
      const mixedEqSpeedup = sMixed / (1 + h.mixedExtra);

      const morseHours = bf16Hours / morseEqSpeedup;
      const mixedHours = bf16Hours / mixedEqSpeedup;
      const morseCost = morseHours * gpus * hourlyRate;
      const mixedCost = mixedHours * gpus * hourlyRate;

      root.querySelector('#out-eq-speedup').textContent = morseEqSpeedup.toFixed(2) + '×';
      root.querySelector('#out-eq-vs-mixed').textContent = `${(morseEqSpeedup / mixedEqSpeedup).toFixed(2)}× faster than NVIDIA mixed (${mixedEqSpeedup.toFixed(2)}×)`;
      root.querySelector('#out-save-bf16').textContent = fmtMoney(Math.max(0, bf16Cost - morseCost));
      root.querySelector('#out-days-bf16').textContent = `${fmtDays(Math.max(0, (bf16Hours - morseHours) / 24))} faster wall-clock`;
      root.querySelector('#out-save-mixed').textContent = fmtMoney(Math.max(0, mixedCost - morseCost));
      root.querySelector('#out-days-mixed').textContent = `${fmtDays(Math.max(0, (mixedHours - morseHours) / 24))} faster than NVIDIA mixed`;

      // Equal-loss cost/time bars
      const eqRows = [
        { name: 'BF16 Baseline', cost: bf16Cost, days: bf16Hours / 24, spd: '1.00×', color: 'var(--bf16)', pct: 100 },
        { name: 'NVIDIA Mixed NVFP4', cost: mixedCost, days: mixedHours / 24, spd: mixedEqSpeedup.toFixed(2) + '×', color: 'var(--mixed)', pct: (mixedHours / bf16Hours) * 100 },
        { name: 'Morse-4d (100% NVFP4)', cost: morseCost, days: morseHours / 24, spd: morseEqSpeedup.toFixed(2) + '×', color: 'var(--morse4)', pct: (morseHours / bf16Hours) * 100, bold: true },
      ];
      root.querySelector('#calc-bar-list').innerHTML = eqRows.map(r => `
        <div class="calc-row ${r.bold ? 'calc-row-ours' : ''}">
          <div class="calc-row-head">
            <span class="calc-row-name">${r.name}</span>
            <span class="calc-row-stat">${fmtDays(r.days)} &middot; ${fmtMoney(r.cost)} &middot; <b>${r.spd}</b></span>
          </div>
          <div class="calc-row-track"><div class="calc-row-bar" style="width:${Math.min(100, r.pct).toFixed(1)}%;background:${r.color}"></div></div>
        </div>
      `).join('');

      // Raw linear-layer B200 measured speedups
      const linRows = [
        { name: 'MXFP8', val: m.speedups.mxfp8, color: 'var(--mxfp8)' },
        { name: 'NVIDIA Mixed NVFP4 (4/24 BF16)', val: m.speedups.mixed, color: 'var(--mixed)' },
        { name: 'Quartet II (100% NVFP4)', val: m.speedups.quartet2, color: 'var(--mseden)' },
        { name: 'Morse-4d (100% NVFP4)', val: m.speedups.morse, color: 'var(--morse4)', bold: true },
      ];
      const maxLin = 3.5;
      root.querySelector('#calc-linear-bars').innerHTML = linRows.map(r => `
        <div class="calc-row ${r.bold ? 'calc-row-ours' : ''}">
          <div class="calc-row-head">
            <span class="calc-row-name">${r.name}</span>
            <span class="calc-row-stat"><b>${r.val.toFixed(2)}×</b> vs BF16</span>
          </div>
          <div class="calc-row-track"><div class="calc-row-bar" style="width:${((r.val / maxLin) * 100).toFixed(1)}%;background:${r.color}"></div></div>
        </div>
      `).join('');
    }

    root.querySelectorAll('#calc-model button').forEach(btn => {
      btn.addEventListener('click', () => {
        modelKey = btn.dataset.val;
        root.querySelectorAll('#calc-model button').forEach(b => b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'));
        linearShare = MODELS[modelKey].defaultLinearShare;
        shareInput.value = Math.round(linearShare * 100);
        gpus = MODELS[modelKey].defaultCluster;
        gpusInput.value = Math.round(Math.log2(gpus));
        render();
      });
    });

    root.querySelectorAll('#calc-horizon button').forEach(btn => {
      btn.addEventListener('click', () => {
        horizonKey = btn.dataset.val;
        root.querySelectorAll('#calc-horizon button').forEach(b => b.setAttribute('aria-pressed', b === btn ? 'true' : 'false'));
        render();
      });
    });

    gpusInput.addEventListener('input', () => { gpus = 1 << parseInt(gpusInput.value, 10); render(); });
    shareInput.addEventListener('input', () => { linearShare = parseInt(shareInput.value, 10) / 100; render(); });
    rateInput.addEventListener('input', () => { hourlyRate = parseFloat(rateInput.value); render(); });

    render();
  };
})();
