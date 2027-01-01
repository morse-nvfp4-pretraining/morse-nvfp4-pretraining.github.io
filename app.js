/* Morse blog draft: every chart, drawn with D3 from window.MORSE_DATA (build_data.py, which mirrors the paper's figure
   scripts). Colors come from CSS custom properties through k-* classes, so both themes work without a redraw. */
(() => {
  'use strict';
  const D = window.MORSE_DATA;
  if (!D || !window.d3) return;

  const MINUS = '−';
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const minus = (s) => String(s).replace(/-/g, MINUS);
  const fx = (v, d) => minus(v.toFixed(d));
  const sg = (v, d) => (v > 0 ? '+' : '') + fx(v, d);
  const gfmt = (v) => minus(d3.format('~g')(v));
  const tick = (d) => (v) => fx(v, d);

  // ---------------------------------------------------------------- tooltip
  const tip = document.getElementById('tip');
  function showTip(html, ev) {
    tip.innerHTML = html;
    tip.classList.add('on');
    const pad = 14, r = tip.getBoundingClientRect();
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - pad;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }
  function hideTip() { tip.classList.remove('on'); }
  const row = (k, label, value) => `<div class="row k-${k}"><i></i><span>${label}</span><b>${value}</b></div>`;

  // ---------------------------------------------------------------- chart scaffolding
  const charts = [];
  function chart(id, draw) {
    const host = document.getElementById(id);
    if (!host) return null;
    const api = { state: {}, w: 0, host };
    api.render = (force) => {
      const w = Math.floor(host.getBoundingClientRect().width);
      if (!w || (!force && w === api.w)) return;
      api.w = w;
      host.replaceChildren();
      draw(host, w, api.state);
    };
    new ResizeObserver(() => api.render()).observe(host);
    api.render();
    charts.push(api);
    return api;
  }

  function frame(host, w, h, m) {
    const svg = d3.select(host).append('svg').attr('viewBox', `0 0 ${w} ${h}`).attr('width', w).attr('height', h);
    const g = svg.append('g').attr('transform', `translate(${m.l},${m.t})`);
    return { svg, g, iw: w - m.l - m.r, ih: h - m.t - m.b, m };
  }

  let clipN = 0;
  function plotArea(f) {
    const id = `plot-clip-${++clipN}`;
    f.svg.append('defs').append('clipPath').attr('id', id).append('rect').attr('x', -2).attr('y', -2).attr('width', f.iw + 4).attr('height', f.ih + 4);
    return f.g.append('g').attr('clip-path', `url(#${id})`);
  }

  function yAxis(f, y, ticks, fmt, label, better = 'lower') {
    const { g, iw, m } = f;
    g.append('g').attr('class', 'grid').call(d3.axisLeft(y).tickValues(ticks).tickSize(-iw).tickFormat(''));
    g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickValues(ticks).tickSize(0).tickPadding(8).tickFormat(fmt))
      .select('.domain').remove();
    if (label) {
      const t = g.append('text').attr('class', 'axis-label').attr('x', -m.l).attr('y', -14);
      t.append('tspan').text(label);
      if (better) t.append('tspan').attr('class', 'dir').text(better === 'lower' ? '  ↓ better' : '  ↑ better');
    }
  }

  function xAxis(f, x, ticks, fmt, label, better) {
    const { g, ih, iw } = f;
    g.append('g').attr('class', 'axis').attr('transform', `translate(0,${ih})`)
      .call(d3.axisBottom(x).tickValues(ticks).tickSizeOuter(0).tickSize(4).tickPadding(6).tickFormat(fmt));
    if (label) {
      const t = g.append('text').attr('class', 'axis-label').attr('x', iw / 2).attr('y', ih + 36).attr('text-anchor', 'middle');
      t.append('tspan').text(label);
      if (better) t.append('tspan').attr('class', 'dir').text(better === 'lower' ? '  ← better' : '  → better');
    }
  }

  function vArrow(g, x, y1, y2, k, label) {
    const a = g.append('g').attr('class', `k-${k}`);
    const dir = y2 > y1 ? 1 : -1;
    a.append('line').attr('class', 'arrow').attr('x1', x).attr('x2', x).attr('y1', y1).attr('y2', y2 - dir * 5);
    a.append('path').attr('class', 'arrow-head').attr('d', `M${x - 4},${y2 - dir * 7} L${x + 4},${y2 - dir * 7} L${x},${y2} Z`);
    if (label) a.append('text').attr('class', 'label-strong tc').attr('x', x + 6).attr('y', (y1 + y2) / 2).attr('dy', '0.35em').text(label);
    return a;
  }

  function hArrow(g, x1, x2, y, k) {
    const a = g.append('g').attr('class', `k-${k}`);
    a.append('line').attr('class', 'arrow').attr('x1', x1).attr('x2', x2 - 5).attr('y1', y).attr('y2', y);
    a.append('path').attr('class', 'arrow-head').attr('d', `M${x2 - 7},${y - 4} L${x2 - 7},${y + 4} L${x2},${y} Z`);
    return a;
  }

  // Crosshair hover for line charts: snaps to the nearest sample of each series whose x-range covers the pointer.
  function hover(f, x, y, series, head) {
    const { g, iw, ih } = f;
    const cross = g.append('line').attr('class', 'cross').attr('y1', 0).attr('y2', ih).style('display', 'none');
    const dots = g.append('g');
    g.append('rect').attr('class', 'hit').attr('width', iw).attr('height', ih)
      .on('pointermove', (ev) => {
        const [mx] = d3.pointer(ev);
        const x0 = x.invert(mx);
        const hits = [];
        for (const s of series) {
          const xs = s.xs;
          if (!xs.length) continue;
          const span = (xs[xs.length - 1] - xs[0]) * 0.01;
          if (x0 < xs[0] - span || x0 > xs[xs.length - 1] + span) continue;
          const i = clamp(d3.bisectCenter(xs, x0), 0, xs.length - 1);
          if (s.ys[i] == null) continue;
          hits.push({ s, i });
        }
        if (!hits.length) { cross.style('display', 'none'); dots.selectAll('*').remove(); hideTip(); return; }
        const xv = hits[0].s.xs[hits[0].i];
        cross.style('display', null).attr('x1', x(xv)).attr('x2', x(xv));
        dots.selectAll('circle').data(hits).join('circle').attr('r', 4)
          .attr('class', (d) => `mark k-${d.s.k}`).attr('cx', (d) => x(d.s.xs[d.i])).attr('cy', (d) => y(d.s.ys[d.i]));
        showTip(`<div class="t-head">${head(xv)}</div>` +
          hits.map((d) => row(d.s.k, d.s.label, d.s.fmt(d.s.ys[d.i]))).join(''), ev);
      })
      .on('pointerleave', () => { cross.style('display', 'none'); dots.selectAll('*').remove(); hideTip(); });
  }

  function legend(id, items) {
    const el = typeof id === 'string' ? document.getElementById(id) : id;
    if (!el) return;
    el.innerHTML = items.map((it) => {
      const sw = it.type === 'bar' ? '<rect x="5" y="0" width="16" height="10" rx="1.5" class="swb"/>'
        : it.type === 'dot' ? '<circle cx="13" cy="5" r="4.2" class="swd"/>'
          : `<line x1="1" y1="5" x2="25" y2="5" class="sw ${it.style || ''}"/>` +
            (it.marker ? '<circle cx="13" cy="5" r="3.4" class="swd"/>' : '');
      return `<span class="k-${it.k}"><svg viewBox="0 0 26 10" aria-hidden="true">${sw}</svg>${it.label}</span>`;
    }).join('');
  }

  function segmented(ids, onPick) {
    const buttons = ids.map((id) => document.getElementById(id)).filter(Boolean);
    const select = (b) => {
      if (b.getAttribute('aria-pressed') === 'true') return;
      buttons.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
      onPick(b.id);
    };
    buttons.forEach((b) => {
      b.addEventListener('click', () => select(b));
      b.addEventListener('pointerenter', (ev) => {
        if (ev.pointerType !== 'touch') select(b);
      });
    });
  }

  // ================================================================ hero: FP4 number line
  const E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6];
  chart('fp4strip', (host, w) => {
    const h = 66;
    const f = frame(host, w, h, { t: 22, r: 12, b: 22, l: 12 });
    const x = d3.scaleLinear().domain([0, 6]).range([0, f.iw]);
    const g = f.g;
    g.append('line').attr('class', 'hair').attr('x1', 0).attr('x2', f.iw).attr('y1', 12).attr('y2', 12);
    // the gaps double every two codes: the grid is finest near zero
    E2M1.forEach((v, i) => {
      const k = g.append('g').attr('class', 'k-morse4').attr('transform', `translate(${x(v)},12)`);
      k.append('circle').attr('class', 'mark').attr('r', 5.5);
      k.append('text').attr('class', 'num').attr('y', 26).attr('text-anchor', 'middle').style('font-size', '12px').text(gfmt(v));
      k.append('text').attr('class', 'faint').attr('y', -14).attr('text-anchor', 'middle')
        .style('font-family', 'var(--font-mono)').style('font-size', '10.5px').text(i.toString(2).padStart(3, '0'));
    });
  });

  // ================================================================ hero: gap to BF16 at the end of each run, before and after LR decay
  const LR = D.longRuns;
  legend('hero-legend', [{ k: 'mixed', label: 'NVFP4-RHT+SR, mixed (16.7% BF16)', type: 'dot' },
    { k: 'morse4', label: 'Morse-4d, full NVFP4 (0% BF16)', type: 'dot' }]);
  ['before', 'after'].forEach((phase) => chart(`hero-${phase}`, (host, w) => {
    const G = LR.gaps[phase], narrow = w < 420;
    const f = frame(host, w, 206, { t: 22, r: 58, b: 46, l: narrow ? 66 : 92 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, 0.046]).range([0, iw]);
    const rows = ['25', '50', '100'];
    const y = d3.scaleBand().domain(rows).range([0, ih]).paddingInner(0.3).paddingOuter(0.2);
    g.append('g').attr('class', 'grid').call(d3.axisBottom(x).tickValues([0.01, 0.02, 0.03, 0.04]).tickSize(ih).tickFormat(''))
      .select('.domain').remove();
    xAxis(f, x, [0, 0.01, 0.02, 0.03, 0.04], (v) => (v === 0 ? '0' : v.toFixed(2)), 'held-out loss minus BF16', 'lower');
    g.append('line').attr('class', 'ref').attr('x1', x(0)).attr('x2', x(0)).attr('y1', -4).attr('y2', ih);
    g.append('text').attr('class', 'label').attr('x', x(0)).attr('y', -8).attr('text-anchor', 'middle').text('BF16');
    rows.forEach((t) => {
      const v = G[t], cy = y(t) + y.bandwidth() / 2;
      g.append('text').attr('class', 'label').attr('x', -12).attr('y', cy - 6).attr('dy', '0.35em').attr('text-anchor', 'end').text(`${t} tpp`);
      g.append('text').attr('class', 'faint').attr('x', -12).attr('y', cy + 9).attr('dy', '0.35em').attr('text-anchor', 'end')
        .text(`${v.tokens.toFixed(1)}B tokens`);
      g.append('line').attr('x1', x(v.morse)).attr('x2', x(v.mixed)).attr('y1', cy).attr('y2', cy)
        .style('stroke', 'var(--accent-soft)').style('stroke-width', 7).style('stroke-linecap', 'round');
      [['mixed', v.mixed, 'NVFP4-RHT+SR (mixed)'], ['morse4', v.morse, 'Morse-4d']].forEach(([k, val, name]) => {
        g.append('circle').attr('class', `mark k-${k}`).attr('cx', x(val)).attr('cy', cy).attr('r', k === 'morse4' ? 7 : 6)
          .on('pointermove', (ev) => showTip(`<div class="t-head">${t} tokens per parameter, ${phase} LR decay, ${v.tokens.toFixed(1)}B tokens</div>` +
            row(k, name, sg(val, 4)), ev))
          .on('pointerleave', hideTip);
      });
      g.append('text').attr('class', 'num').attr('x', x(v.mixed) + 11).attr('y', cy).attr('dy', '0.35em')
        .style('fill', 'var(--accent)').style('font-weight', 600).text(`${MINUS}${Math.round((1 - v.morse / v.mixed) * 100)}%`);
    });
  }));

  // ================================================================ 2: Qwen3.5-35B-A3B MoE (62.9B tokens)
  const MOE = D.moe;
  if (MOE) {
    legend('moe-legend', [
      { k: 'mixed', label: 'NVFP4-RHT+SR, mixed (last 6 of 40 layers in BF16)', style: 'thin' },
      { k: 'morse4', label: 'Morse-4d, full NVFP4 (0 BF16 layers)' },
    ]);
    let moeMode = 'heldout';
    const moeCurve = chart('moe-curve', (host, w) => {
      const mode = moeMode;
      const h = clamp(w * 0.56, 260, 325);
      const f = frame(host, w, h, { t: 30, r: 54, b: 46, l: 48 });
      const { g, iw, ih } = f;
      const x = d3.scaleLinear().domain([0, MOE.stop]).range([0, iw]);
      const y = d3.scaleLinear().domain([-0.001, 0.03]).range([ih, 0]);
      g.append('rect').attr('class', 'band').attr('x', x(MOE.decay)).attr('width', iw - x(MOE.decay)).attr('height', ih);
      g.append('text').attr('class', 'faint italic').attr('x', (x(MOE.decay) + iw) / 2).attr('y', 13).attr('text-anchor', 'middle').text('LR decay');
      yAxis(f, y, [0, 0.01, 0.02, 0.03], (v) => (v === 0 ? '0' : v.toFixed(2)), `${mode === 'train' ? 'training' : 'held-out'} loss minus BF16`);
      xAxis(f, x, [0, 15, 30, 45, 60], (v) => (v ? `${v}B` : '0'), 'training tokens');
      g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(0)).attr('y2', y(0));
      g.append('text').attr('class', 'label').attr('x', 4).attr('y', y(0) - 5).text('BF16');
      const series = [], pa = plotArea(f);
      [['mixed', 'mixed', 'NVFP4-RHT+SR (mixed)'], ['morse', 'morse4', 'Morse-4d']].forEach(([arm, k, name]) => {
        const c = MOE[mode][arm];
        pa.append('path').attr('class', `line k-${k} ${arm === 'mixed' ? 'thin' : ''}`).style('stroke-width', arm === 'morse' ? 1.8 : 1.2)
          .attr('d', d3.line().x((d, i) => x(c.x[i])).y((d) => y(d))(c.y));
        series.push({ k, label: name, xs: c.x, ys: c.y, fmt: (v) => sg(v, 4) });
      });
      const ya = MOE.end.mixed[mode], yb = MOE.end.morse[mode];
      g.append('circle').attr('class', 'mark k-mixed').attr('cx', iw).attr('cy', y(ya)).attr('r', 4.2);
      g.append('circle').attr('class', 'mark k-morse4').attr('cx', iw).attr('cy', y(yb)).attr('r', 4.2);
      vArrow(g, iw + 10, y(ya), y(yb), 'morse4', `${MINUS}${Math.round((1 - yb / ya) * 100)}%`);
      hover(f, x, y, series.reverse(), (xv) => `${xv.toFixed(1)}B tokens (update ${Math.round((xv / MOE.stop) * MOE.updates).toLocaleString()})`);
    });
    segmented(['moe-mode-heldout', 'moe-mode-train'], (id) => {
      moeMode = id === 'moe-mode-train' ? 'train' : 'heldout';
      const cap = document.getElementById('moe-cap-mode');
      if (cap) {
        cap.textContent = moeMode === 'train'
          ? 'Panel (a) shows training loss (each recipe’s own NVFP4 forward pass) minus BF16 across 30,000 updates.'
          : 'Panel (a) shows in-run held-out loss on 256 unseen sequences (BF16 forward pass) minus BF16 across 60 matched evaluations.';
      }
      if (moeCurve) moeCurve.render(true);
    });

    chart('moe-endpoints', (host, w) => {
      const narrow = w < 420;
      const h = clamp(w * 0.56, 260, 325);
      const f = frame(host, w, h, { t: 30, r: 58, b: 46, l: narrow ? 82 : 106 });
      const { g, iw, ih } = f;
      const x = d3.scaleLinear().domain([0, 0.025]).range([0, iw]);
      const rows = [
        { key: 'before', label: 'Before LR decay', sub: `${MOE.gaps.before.tokens.toFixed(1)}B (256w)`, v: MOE.gaps.before },
        { key: 'after', label: 'After LR decay', sub: `${MOE.gaps.after.tokens.toFixed(1)}B (1,024w)`, v: MOE.gaps.after },
      ];
      const y = d3.scaleBand().domain(rows.map((r) => r.key)).range([0, ih]).paddingInner(0.35).paddingOuter(0.28);
      g.append('g').attr('class', 'grid').call(d3.axisBottom(x).tickValues([0.005, 0.01, 0.015, 0.02, 0.025]).tickSize(ih).tickFormat(''))
        .select('.domain').remove();
      xAxis(f, x, [0, 0.005, 0.01, 0.015, 0.02, 0.025], (v) => (v === 0 ? '0' : v.toFixed(3).replace(/0$/, '')), 'held-out loss minus BF16', 'lower');
      g.append('line').attr('class', 'ref').attr('x1', x(0)).attr('x2', x(0)).attr('y1', -4).attr('y2', ih);
      g.append('text').attr('class', 'label').attr('x', x(0)).attr('y', -8).attr('text-anchor', 'middle').text('BF16');
      rows.forEach((r) => {
        const v = r.v, cy = y(r.key) + y.bandwidth() / 2;
        g.append('text').attr('class', 'label').attr('x', -12).attr('y', cy - 6).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.label);
        g.append('text').attr('class', 'faint').attr('x', -12).attr('y', cy + 10).attr('dy', '0.35em').attr('text-anchor', 'end').text(r.sub);
        g.append('line').attr('x1', x(v.morse)).attr('x2', x(v.mixed)).attr('y1', cy).attr('y2', cy)
          .style('stroke', 'var(--accent-soft)').style('stroke-width', 7).style('stroke-linecap', 'round');
        [['mixed', v.mixed, 'NVFP4-RHT+SR (mixed)'], ['morse4', v.morse, 'Morse-4d']].forEach(([k, val, name]) => {
          g.append('circle').attr('class', `mark k-${k}`).attr('cx', x(val)).attr('cy', cy).attr('r', k === 'morse4' ? 7 : 6)
            .on('pointermove', (ev) => showTip(`<div class="t-head">Qwen3.5-35B-A3B, ${r.label.toLowerCase()} (${r.sub})</div>` +
              row(k, name, sg(val, 4)), ev))
            .on('pointerleave', hideTip);
        });
        g.append('text').attr('class', 'num').attr('x', x(v.mixed) + 11).attr('y', cy).attr('dy', '0.35em')
          .style('fill', 'var(--accent)').style('font-weight', 600).text(`${MINUS}${Math.round((1 - v.morse / v.mixed) * 100)}%`);
      });
    });
  }

  // ================================================================ 2b: Small-LR fine-tuning & Math SFT (Option A & Option B)
  const FT = D.finetune;
  if (FT) {
    legend('ft-legend', [
      { k: 'bf16', label: 'BF16', style: 'thin', marker: true },
      { k: 'morse2', label: 'Morse-4d, backward only', style: 'dash', marker: true },
      { k: 'morse4', label: 'Morse-4d, full NVFP4', marker: true },
      { k: 'slate', label: 'NVFP4-RHT+SR, full', style: 'dot', marker: true },
    ]);

    let ftSftMode = 'acc';
    const ftSftChart = chart('ft-sft', (host, w) => {
      const mode = ftSftMode;
      const h = clamp(w * 0.56, 260, 325);
      const f = frame(host, w, h, { t: 30, r: 58, b: 46, l: 50 });
      const { g, iw, ih } = f;
      const lrs = FT.lrs;
      const x = d3.scalePoint().domain(lrs).range([14, iw - 14]);
      const isAcc = mode === 'acc';
      const y = d3.scaleLinear().domain(isAcc ? [58, 70] : [-0.001, 0.032]).range([ih, 0]);

      if (isAcc) {
        yAxis(f, y, [58, 61, 64, 67, 70], (v) => `${v}%`, 'GSM8K strict accuracy', 'higher');
      } else {
        yAxis(f, y, [0, 0.01, 0.02, 0.03], (v) => (v === 0 ? '0' : v.toFixed(2)), 'SFT loss minus BF16', 'lower');
        g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(0)).attr('y2', y(0));
        g.append('text').attr('class', 'label').attr('x', 4).attr('y', y(0) - 5).text('BF16');
      }
      xAxis(f, x, lrs, (v) => minus(v), 'peak learning rate');

      const specs = [
        { key: 'nvfull', k: 'slate', name: 'NVFP4-RHT+SR (full)', cls: 'dot', r: 4.4, show: true },
        { key: 'bf16', k: 'bf16', name: 'BF16', cls: 'thin', r: 4.4, show: isAcc },
        { key: 'bwd_morse', k: 'morse2', name: 'Morse-4d (bwd only)', cls: 'dash', r: 4.8, show: true },
        { key: 'morse', k: 'morse4', name: 'Morse-4d', cls: '', r: 5.4, show: true },
      ];
      const val = (p) => (isAcc ? p.acc : p.gap);
      const pa = plotArea(f);
      specs.filter((s) => s.show).forEach((s) => {
        const pts = FT.sft[s.key];
        pa.append('path').attr('class', `line k-${s.k} ${s.cls}`)
          .attr('d', d3.line().x((p) => x(p.label)).y((p) => y(val(p)))(pts));
        pts.forEach((p) => {
          g.append('circle').attr('class', `mark k-${s.k}`).attr('cx', x(p.label)).attr('cy', y(val(p))).attr('r', s.r);
        });
      });

      if (isAcc) {
        const pM = FT.sft.morse.find((p) => p.label === '3e-6');
        const pN = FT.sft.nvfull.find((p) => p.label === '3e-6');
        if (pM && pN) {
          vArrow(g, x('3e-6'), y(pN.acc) - 6, y(pM.acc) + 7, 'morse4');
          g.append('text').attr('class', 'label-strong tc k-morse4')
            .attr('x', x('3e-6') - 4).attr('y', y(pN.acc) + 18).attr('text-anchor', 'middle')
            .text(`+${(pM.acc - pN.acc).toFixed(1)} pp`);
        }
      } else {
        const pM = FT.sft.morse[FT.sft.morse.length - 1];
        const pN = FT.sft.nvfull[FT.sft.nvfull.length - 1];
        if (pM && pN) {
          vArrow(g, x(pM.label) + 12, y(pN.gap), y(pM.gap), 'morse4', `${MINUS}${Math.round((1 - pM.gap / pN.gap) * 100)}%`);
        }
      }

      // Column hover snapping across the 4 LRs
      const cross = g.append('line').attr('class', 'cross').attr('y1', 0).attr('y2', ih).style('display', 'none');
      g.append('rect').attr('class', 'hit').attr('width', iw).attr('height', ih)
        .on('pointermove', (ev) => {
          const [mx] = d3.pointer(ev);
          let best = lrs[0], bestD = Infinity;
          lrs.forEach((lbl) => { const d = Math.abs(mx - x(lbl)); if (d < bestD) { bestD = d; best = lbl; } });
          cross.style('display', null).attr('x1', x(best)).attr('x2', x(best));
          const rowsHtml = [
            ['bf16', 'bf16', 'BF16'],
            ['bwd_morse', 'morse2', 'Morse-4d (bwd only)'],
            ['morse', 'morse4', 'Morse-4d'],
            ['nvfull', 'slate', 'NVFP4-RHT+SR (full)'],
          ].map(([key, k, name]) => {
            const p = FT.sft[key].find((q) => q.label === best);
            if (!p) return '';
            const txt = isAcc ? `${p.acc.toFixed(1)}% (CE ${p.ce.toFixed(4)})` : `${key === 'bf16' ? '0 (ref)' : sg(p.gap, 4)} (acc ${p.acc.toFixed(1)}%)`;
            return row(k, name, txt);
          }).join('');
          const pRef = FT.sft.bf16.find((q) => q.label === best);
          showTip(`<div class="t-head">Math SFT, peak LR ${minus(best)} (${pRef ? pRef.flips.toFixed(1) : ''}% FP4 flips)</div>${rowsHtml}`, ev);
        })
        .on('pointerleave', () => { cross.style('display', 'none'); hideTip(); });
    });

    segmented(['ft-sft-acc', 'ft-sft-loss'], (id) => {
      ftSftMode = id === 'ft-sft-loss' ? 'loss' : 'acc';
      if (ftSftChart) ftSftChart.render(true);
    });

    let ftFmMode = 'from_bf16';
    const ftFmChart = chart('ft-finemath', (host, w) => {
      const mode = ftFmMode;
      const h = clamp(w * 0.56, 260, 325);
      const f = frame(host, w, h, { t: 30, r: 58, b: 46, l: 50 });
      const { g, iw, ih } = f;
      const isMatched = mode === 'from_morse';
      const lrs = isMatched ? ['1e-5', '3e-6', '1e-6'] : FT.lrs;
      const x = d3.scalePoint().domain(lrs).range([14, iw - 14]);
      const y = d3.scaleLinear().domain([-0.002, isMatched ? 0.056 : 0.085]).range([ih, 0]);
      yAxis(f, y, isMatched ? [0, 0.01, 0.02, 0.03, 0.04, 0.05] : [0, 0.02, 0.04, 0.06, 0.08],
        (v) => (v === 0 ? '0' : v.toFixed(2)), 'held-out loss minus BF16', 'lower');
      xAxis(f, x, lrs, (v) => minus(v), 'peak learning rate');
      g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(0)).attr('y2', y(0));
      g.append('text').attr('class', 'label').attr('x', 4).attr('y', y(0) - 5).text('BF16');

      const pa = plotArea(f);
      if (!isMatched) {
        const src = FT.finemath.from_bf16;
        [
          { key: 'nvfull', k: 'slate', cls: 'dot', r: 4.4 },
          { key: 'bwd_morse', k: 'morse2', cls: 'dash', r: 4.8 },
          { key: 'morse', k: 'morse4', cls: '', r: 5.4 },
        ].forEach((s) => {
          const pts = src[s.key];
          pa.append('path').attr('class', `line k-${s.k} ${s.cls}`)
            .attr('d', d3.line().x((p) => x(p.label)).y((p) => y(p.gap))(pts));
          pts.forEach((p) => g.append('circle').attr('class', `mark k-${s.k}`).attr('cx', x(p.label)).attr('cy', y(p.gap)).attr('r', s.r));
        });
        const pM = src.morse[src.morse.length - 1], pN = src.nvfull[src.nvfull.length - 1];
        vArrow(g, x(pM.label) + 12, y(pN.gap), y(pM.gap), 'morse4', `${MINUS}${Math.round((1 - pM.gap / pN.gap) * 100)}%`);
      } else {
        const refBF = FT.finemath.from_bf16.morse.filter((p) => lrs.includes(p.label));
        const matM = FT.finemath.from_morse.morse;
        pa.append('path').attr('class', 'line k-morse4 thin tint dash')
          .attr('d', d3.line().x((p) => x(p.label)).y((p) => y(p.gap))(refBF));
        refBF.forEach((p) => g.append('circle').attr('class', 'mark-open k-morse4').attr('cx', x(p.label)).attr('cy', y(p.gap)).attr('r', 4.4));
        pa.append('path').attr('class', 'line k-morse4')
          .attr('d', d3.line().x((p) => x(p.label)).y((p) => y(p.gap))(matM));
        matM.forEach((p) => g.append('circle').attr('class', 'mark k-morse4').attr('cx', x(p.label)).attr('cy', y(p.gap)).attr('r', 5.4));
        g.append('text').attr('class', 'faint').attr('x', x('3e-6')).attr('y', y(refBF[1].gap) - 10).attr('text-anchor', 'middle').text('from BF16 ckpt');
        g.append('text').attr('class', 'label-strong tc k-morse4').attr('x', x('3e-6') - 10).attr('y', y(matM[1].gap) + 19).attr('text-anchor', 'end').text('from Morse-4d ckpt');
        const pA = refBF[refBF.length - 1], pB = matM[matM.length - 1];
        vArrow(g, x(pB.label) + 12, y(pA.gap), y(pB.gap), 'morse4', `${MINUS}${Math.round((1 - pB.gap / pA.gap) * 100)}%`);
      }

      const cross = g.append('line').attr('class', 'cross').attr('y1', 0).attr('y2', ih).style('display', 'none');
      g.append('rect').attr('class', 'hit').attr('width', iw).attr('height', ih)
        .on('pointermove', (ev) => {
          const [mx] = d3.pointer(ev);
          let best = lrs[0], bestD = Infinity;
          lrs.forEach((lbl) => { const d = Math.abs(mx - x(lbl)); if (d < bestD) { bestD = d; best = lbl; } });
          cross.style('display', null).attr('x1', x(best)).attr('x2', x(best));
          let rowsHtml = '';
          if (!isMatched) {
            const src = FT.finemath.from_bf16;
            rowsHtml = [
              ['bwd_morse', 'morse2', 'Morse-4d (bwd only)'],
              ['morse', 'morse4', 'Morse-4d'],
              ['nvfull', 'slate', 'NVFP4-RHT+SR (full)'],
            ].map(([key, k, name]) => {
              const p = src[key].find((q) => q.label === best);
              return p ? row(k, name, `${sg(p.gap, 4)} (${p.retained}% gain)`) : '';
            }).join('');
          } else {
            const pMat = FT.finemath.from_morse.morse.find((q) => q.label === best);
            const pCr = FT.finemath.from_bf16.morse.find((q) => q.label === best);
            if (pMat) rowsHtml += row('morse4', 'Morse-4d (from Morse ckpt)', `${sg(pMat.gap, 4)} (${pMat.retained}% gain)`);
            if (pCr) rowsHtml += row('slate', 'Morse-4d (from BF16 ckpt)', `${sg(pCr.gap, 4)} (${pCr.retained}% gain)`);
          }
          showTip(`<div class="t-head">FineMath-4plus, peak LR ${minus(best)}</div>${rowsHtml}`, ev);
        })
        .on('pointerleave', () => { cross.style('display', 'none'); hideTip(); });
    });

    segmented(['ft-fm-bf16', 'ft-fm-morse'], (id) => {
      ftFmMode = id === 'ft-fm-morse' ? 'from_morse' : 'from_bf16';
      if (ftFmChart) ftFmChart.render(true);
    });
  }

  // ================================================================ 3: long runs, one interactive Held-out / Training figure
  const LR_TICKS = { 25: [0, 5, 10, 15], 50: [0, 10, 20, 30], 100: [0, 25, 50, 75] };
  document.querySelectorAll('.lr-legend').forEach((el) => legend(el,
    [{ k: 'mixed', label: 'NVFP4-RHT+SR, mixed (16.7% BF16)', style: 'thin' }, { k: 'morse4', label: 'Morse-4d, full NVFP4 (0% BF16)' }]));
  let lrMode = 'heldout';
  const lrCharts = ['100', '25', '50'].map((t) => chart(`lr-curve-${t}`, (host, w) => {
    const mode = lrMode;
    const R = LR.runs[t], big = t === '100' && w > 700;
    const h = big ? clamp(w * 0.32, 290, 345) : clamp(w * 0.65, 280, 345);
    const f = frame(host, w, h, { t: 30, r: 54, b: 46, l: 48 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, R.stop]).range([0, iw]);
    const top = mode === 'train' ? 0.06 : 0.05;
    const y = d3.scaleLinear().domain([-0.001, top]).range([ih, 0]);
    g.append('rect').attr('class', 'band').attr('x', x(R.decay)).attr('width', iw - x(R.decay)).attr('height', ih);
    g.append('text').attr('class', 'faint italic').attr('x', (x(R.decay) + iw) / 2).attr('y', 13).attr('text-anchor', 'middle').text('LR decay');
    const yt = d3.range(0, top + 1e-9, 0.01);
    yAxis(f, y, yt, (v) => (v === 0 ? '0' : v.toFixed(2)), `${mode === 'train' ? 'training' : 'held-out'} loss minus BF16`);
    const xt = big ? d3.range(0, R.stop, 10) : LR_TICKS[t];
    xAxis(f, x, xt, (v) => (v ? `${v}B` : '0'), 'training tokens');
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(0)).attr('y2', y(0));
    g.append('text').attr('class', 'label').attr('x', 4).attr('y', y(0) - 5).text('BF16');
    const series = [], pa = plotArea(f);
    [['mixed', 'mixed', 'NVFP4-RHT+SR (mixed)'], ['morse', 'morse4', 'Morse-4d']].forEach(([arm, k, name]) => {
      const c = R[mode][arm];
      pa.append('path').attr('class', `line k-${k} ${arm === 'mixed' ? 'thin' : ''}`).style('stroke-width', arm === 'morse' ? 1.8 : 1.2)
        .attr('d', d3.line().x((d, i) => x(c.x[i])).y((d) => y(d))(c.y));
      series.push({ k, label: name, xs: c.x, ys: c.y, fmt: (v) => sg(v, 4) });
    });
    const ya = R.end.mixed[mode], yb = R.end.morse[mode];
    g.append('circle').attr('class', 'mark k-mixed').attr('cx', iw).attr('cy', y(ya)).attr('r', 4.2);
    g.append('circle').attr('class', 'mark k-morse4').attr('cx', iw).attr('cy', y(yb)).attr('r', 4.2);
    vArrow(g, iw + 10, y(ya), y(yb), 'morse4', `${MINUS}${Math.round((1 - yb / ya) * 100)}%`);
    hover(f, x, y, series.reverse(), (xv) => `${xv.toFixed(1)}B tokens, ${(xv / R.stop * Number(t)).toFixed(1)} tokens per parameter`);
  })).filter(Boolean);
  segmented(['lr-mode-heldout', 'lr-mode-train'], (id) => {
    lrMode = id === 'lr-mode-train' ? 'train' : 'heldout';
    const cap = document.getElementById('lr-curves-cap-mode');
    if (cap) {
      cap.textContent = lrMode === 'train'
        ? 'Showing training loss (computed with each recipe’s own NVFP4 forward pass, so it includes forward quantization noise) minus BF16.'
        : 'Showing held-out loss on 1,024 unseen sequences (evaluated with a BF16 forward pass for all recipes, isolating weight quality without forward quantization noise) minus BF16.';
    }
    lrCharts.forEach((c) => c.render(true));
  });

  // ---------------------------------------------------------------- tables parsed from the paper's LaTeX (build_data.py)
  const RENAME = {
    'MS-EDEN': 'Quartet II (MS-EDEN)',
    'NVIDIA forward': 'NVFP4-RHT+SR (full)',
    'NVIDIA full NVFP4': 'NVFP4-RHT+SR (full)',
    'NVIDIA mixed NVFP4†': 'NVFP4-RHT+SR (mixed)†',
    'NVIDIA mixed NVFP4': 'NVFP4-RHT+SR (mixed)',
  };
  const cellLabel = (t) => RENAME[t] || t;
  function bodyRows(rows, cols, pick) {
    return rows.map((r) => {
      if (r.type !== 'row') return `<tr class="${r.type}"><td colspan="${cols}">${r.text}</td></tr>`;
      const cells = pick ? pick(r.cells) : r.cells;
      return `<tr class="${r.ours ? 'ours' : ''}">` + cells.map((c, i) => (i === 0
        ? `<td class="indent">${cellLabel(c.text)}</td>`
        : `<td class="n${c.bold ? ' b' : ''}${c.pending ? ' pending' : ''}">${c.text}</td>`)).join('') + '</tr>';
    }).join('');
  }
  (() => {
    const tb = document.querySelector('#table-long tbody');
    if (tb) tb.innerHTML = bodyRows(D.tables.long, 9, (cells) => cells.map((c) => ({ ...c, text: c.text.replace(/‡/g, '') })));
    const td = document.querySelector('#table-downstream tbody');
    if (td) td.innerHTML = bodyRows(D.tables.downstream, 12);
  })();

  // ---------------------------------------------------------------- 3: loss spikes (fig_stability.py + fig_spikes_all.py)
  const STB = D.stability;
  legend('stab-legend', [{ k: 'bf16', label: 'BF16', type: 'bar' }, { k: 'morse4', label: 'Morse-4d, full NVFP4 (0% BF16)', type: 'bar' },
    { k: 'spike', label: 'spike' }]);
  (() => {
    const el = document.querySelector('#stab-legend .k-spike svg');
    if (el) el.innerHTML = '<path d="M8,1 L18,1 L13,9 Z" style="fill:var(--spike)"/>';
  })();
  chart('stab-a', (host, w) => {
    const h = w < 480 ? clamp(w * 0.62, 260, 322) : 322;
    const f = frame(host, w, h, { t: 24, r: 12, b: 44, l: 42 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, STB.stop]).range([0, iw]);
    const gap = 14, sh = (ih - gap) / 2;
    const spikes = STB.spikes.bf16;
    [['bf16', 'bf16', 'BF16'], ['morse', 'morse4', 'Morse-4d']].forEach(([arm, k, name], j) => {
      const y0 = j * (sh + gap);
      const y = d3.scaleLinear().domain([2.45, 3.75]).range([y0 + sh, y0]);
      g.append('rect').attr('class', 'band').attr('x', x(STB.decay)).attr('width', iw - x(STB.decay)).attr('y', y0).attr('height', sh);
      g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickValues([2.5, 3, 3.5]).tickSize(3).tickPadding(5).tickFormat((v) => v.toFixed(1)));
      spikes.forEach((sp) => g.append('line').attr('class', 'cross').attr('x1', x(sp[1])).attr('x2', x(sp[1])).attr('y1', y0).attr('y2', y0 + sh));
      const L = STB.loss[arm];
      g.append('path').attr('class', `area k-${k}`).style('opacity', 0.55)
        .attr('d', d3.area().x((d) => x(d[0])).y0((d) => y(clamp(d[1], 2.45, 3.75))).y1((d) => y(clamp(d[2], 2.45, 3.75)))(L));
      g.append('path').attr('class', `line k-${k}`).style('stroke-width', 0.8).attr('d', d3.line().x((d) => x(d[0])).y((d) => y(clamp(d[3], 2.45, 3.75)))(L));
      STB.spikes[arm].forEach((sp) => g.append('path').attr('d', d3.symbol(d3.symbolTriangle, 34)).style('fill', 'var(--spike)')
        .attr('transform', `translate(${x(sp[1])},${y(Math.min(sp[3] + 0.06, 3.72))}) rotate(180)`)
        .on('pointermove', (ev) => showTip(`<div class="t-head">Qwen3.5-0.8B, 100 tpp: spike at ${sp[1].toFixed(1)}B tokens (update ${sp[0].toLocaleString()})</div>${row(k, name, `+${sp[2].toFixed(3)}`)}`, ev))
        .on('pointerleave', hideTip));
      g.append('text').attr('class', `label-strong k-${k} tc`).attr('x', 6).attr('y', y0 + sh - 6).style('paint-order', 'stroke')
        .style('stroke', 'var(--bg)').style('stroke-width', 4).text(name);
    });
    g.append('text').attr('class', 'faint italic').attr('x', (x(STB.decay) + iw) / 2).attr('y', -6).attr('text-anchor', 'middle').text('LR decay');
    g.append('text').attr('class', 'axis-label').attr('x', -f.m.l).attr('y', -12).text('training loss');
    xAxis(f, x, [0, 25, 50, 75], (v) => (v ? `${v}B` : '0'), 'training tokens');
  });

  // Compact 2x2 mini dual-strip panels for the other 4 full-recipe runs
  const MINI_XTICKS = { 'qwen-50': [0, 18, 36], 'qwen-25': [0, 9, 18], 'qwen-20': [0, 7, 14], 'llama-20': [0, 12, 24] };
  (STB.all || []).filter((run) => run.name !== 'qwen-100').forEach((run) => {
    chart(`stab-mini-${run.name}`, (host, w) => {
      const h = 152;
      const f = frame(host, w, h, { t: 16, r: 6, b: 22, l: 28 });
      const { g, iw, ih } = f;
      const x = d3.scaleLinear().domain([0, run.stop]).range([0, iw]);
      const gap = 8, sh = (ih - gap) / 2;
      const [yLo, yHi] = run.ylim;
      const yTicks = [Math.ceil(yLo * 5) / 5, Math.floor(yHi * 5) / 5];
      [['bf16', 'bf16', 'BF16', 3, 2], ['morse', 'morse4', 'Morse-4d', 5, 4]].forEach(([arm, k, name, valIdx, jumpIdx], j) => {
        const y0 = j * (sh + gap);
        const y = d3.scaleLinear().domain([yLo, yHi]).range([y0 + sh, y0]);
        if (run.decay != null) {
          g.append('rect').attr('class', 'band').attr('x', x(run.decay)).attr('width', iw - x(run.decay)).attr('y', y0).attr('height', sh);
        }
        g.append('g').attr('class', 'axis').call(d3.axisLeft(y).tickValues(yTicks).tickSize(2.5).tickPadding(3).tickFormat((v) => v.toFixed(1)));
        run.events.forEach((ev) => g.append('line').attr('class', 'cross').attr('x1', x(ev[1])).attr('x2', x(ev[1])).attr('y1', y0).attr('y2', y0 + sh));
        const L = run.loss[arm];
        g.append('path').attr('class', `area k-${k}`).style('opacity', 0.55)
          .attr('d', d3.area().x((d) => x(d[0])).y0((d) => y(clamp(d[1], yLo, yHi))).y1((d) => y(clamp(d[2], yLo, yHi)))(L));
        g.append('path').attr('class', `line k-${k}`).style('stroke-width', 0.75)
          .attr('d', d3.line().x((d) => x(d[0])).y((d) => y(clamp(d[3], yLo, yHi)))(L));
        run.events.forEach((ev) => g.append('path').attr('d', d3.symbol(d3.symbolTriangle, 20)).style('fill', 'var(--spike)')
          .attr('transform', `translate(${x(ev[1])},${y(Math.min(ev[valIdx] + 0.08, yHi - 0.03))}) rotate(180)`)
          .on('pointermove', (pe) => showTip(`<div class="t-head">${run.model}, ${run.run}: spike at ${ev[1].toFixed(1)}B tokens (update ${ev[0].toLocaleString()})</div>` +
            row('bf16', 'BF16', `+${ev[2].toFixed(3)}`) + row('morse4', 'Morse-4d', `+${ev[4].toFixed(3)}`), pe))
          .on('pointerleave', hideTip));
        g.append('text').attr('class', `label-strong k-${k} tc`).style('font-size', '9.5px').attr('x', 4).attr('y', y0 + sh - 4)
          .style('paint-order', 'stroke').style('stroke', 'var(--bg)').style('stroke-width', 3.5).text(name);
        if (!run.events.length && j === 0) {
          g.append('text').attr('class', 'faint').style('font-size', '9.5px').attr('x', iw - 2).attr('y', y0 + 10)
            .attr('text-anchor', 'end').text('no spikes');
        }
      });
      if (run.decay != null) {
        const bandW = iw - x(run.decay);
        const lbl = run.schedule === 'cosine' ? 'cosine LR decay' : 'LR decay';
        const rightAlign = bandW < 48;
        g.append('text').attr('class', 'faint italic').style('font-size', '9.5px')
          .attr('x', rightAlign ? iw : x(run.decay) + bandW / 2).attr('y', -4)
          .attr('text-anchor', rightAlign ? 'end' : 'middle').text(lbl);
      }
      g.append('g').attr('class', 'axis').attr('transform', `translate(0,${ih})`)
        .call(d3.axisBottom(x).tickValues(MINI_XTICKS[run.name] || [0, Math.round(run.stop)]).tickSize(2.5).tickPadding(4)
          .tickFormat((v) => (v ? `${v}B` : '0')));
    });
  });

  // Grouped spike-size bar chart across all 5 matched full-recipe runs
  chart('stab-b', (host, w) => {
    const runs = STB.all || [];
    const narrow = w < 620;
    const h = narrow ? 190 : 178;
    const f = frame(host, w, h, { t: 22, r: 10, b: 44, l: 44 });
    const { g, iw, ih } = f;
    const minSlots = 2.0, grpGap = 0.85;
    let cursor = 0;
    const groups = runs.map((run) => {
      const n = run.events.length;
      const slots = Math.max(n, minSlots);
      const lead = (slots - n) / 2;
      const start = cursor;
      const center = start + (slots - 1) / 2;
      cursor += slots + grpGap;
      return { run, start, slots, lead, center };
    });
    const x = d3.scaleLinear().domain([-0.6, cursor - grpGap - 0.4]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 0.62]).range([ih, 0]);
    yAxis(f, y, [0, 0.2, 0.4, 0.6], (v) => (v === 0 ? '0' : v.toFixed(1)), 'spike size (loss above the median)', null);
    const slotW = x(1) - x(0);
    const barW = Math.min(slotW * 0.36, 16);
    const pairGap = Math.max(1, barW * 0.12);
    groups.forEach((grp, gi) => {
      if (gi > 0) {
        const sepX = x(grp.start - grpGap / 2 - 0.5);
        g.append('line').attr('class', 'hair').attr('x1', sepX).attr('x2', sepX).attr('y1', 0).attr('y2', ih);
      }
      if (!grp.run.events.length) {
        g.append('text').attr('class', 'faint').style('font-size', '10.5px').attr('x', x(grp.center)).attr('y', ih - 12)
          .attr('text-anchor', 'middle').text('no spikes');
      } else {
        grp.run.events.forEach((ev, k) => {
          const cx = x(grp.start + grp.lead + k);
          g.append('rect').attr('class', 'bar k-bf16').attr('x', cx - barW - pairGap / 2).attr('width', barW)
            .attr('y', y(ev[2])).attr('height', ih - y(ev[2])).attr('rx', 1.5);
          g.append('rect').attr('class', 'bar k-morse4').attr('x', cx + pairGap / 2).attr('width', barW)
            .attr('y', y(ev[4])).attr('height', ih - y(ev[4])).attr('rx', 1.5);
          g.append('rect').attr('class', 'hit').attr('x', cx - slotW / 2).attr('width', slotW).attr('y', 0).attr('height', ih)
            .on('pointermove', (pe) => {
              const mx = grp.run.name === 'qwen-100' && STB.spikes.mixed[k];
              showTip(`<div class="t-head">${grp.run.model}, ${grp.run.run}: ${ev[1].toFixed(1)}B tokens (update ${ev[0].toLocaleString()})</div>` +
                row('bf16', 'BF16', `+${ev[2].toFixed(3)}`) + row('morse4', 'Morse-4d', `+${ev[4].toFixed(3)}`) +
                (mx ? row('mixed', 'NVFP4-RHT+SR (mixed)', `+${mx[2].toFixed(3)}`) : ''), pe);
            })
            .on('pointerleave', hideTip);
        });
      }
      const line1 = narrow ? (grp.run.model.startsWith('Llama') ? 'Llama' : 'Qwen') : grp.run.model;
      const line2 = grp.run.run;
      const lbl = g.append('text').attr('class', 'label').style('font-size', '11px').attr('x', x(grp.center)).attr('y', ih + 16).attr('text-anchor', 'middle');
      lbl.append('tspan').attr('x', x(grp.center)).attr('dy', 0).text(line1);
      lbl.append('tspan').attr('x', x(grp.center)).attr('dy', 13).attr('class', 'muted').text(line2);
    });
    g.append('line').attr('class', 'domain').attr('x1', 0).attr('x2', iw).attr('y1', ih).attr('y2', ih);
  });

  // Panel (g): Welch DFT power spectral density of settled 100-tpp training-loss fluctuations
  if (STB.spectrum) {
    const SPK = STB.spectrum;
    chart('stab-spec', (host, w) => {
      const narrow = w < 420;
      const h = narrow ? 190 : 178;
      const f = frame(host, w, h, { t: 22, r: 10, b: 44, l: 48 });
      const { g, iw, ih } = f;
      const x = d3.scaleLinear().domain([0.02, 0.5]).range([0, iw]);
      const y = d3.scaleLog().domain([3e-7, 1e-2]).range([ih, 0]);
      const sup = (e) => String(e).replace('-', '−').replace(/[0-9]/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]);
      yAxis(f, y, [1e-6, 1e-5, 1e-4, 1e-3, 1e-2], (v) => `10${sup(Math.round(Math.log10(v)))}`, 'spectral power (DFT PSD)', null);
      xAxis(f, x, [0.1, 0.2, 0.3, 0.4, 0.5], (v) => v.toFixed(1), 'frequency (cycles / update)');
      const lineOf = (vals) => d3.line().x((d, i) => x(SPK.f[i])).y((d) => y(clamp(d, 3e-7, 1e-2)))(vals);
      g.append('path').attr('class', 'line k-bf16').style('stroke-width', 2.4).style('opacity', 0.65).attr('d', lineOf(SPK.bf16));
      g.append('path').attr('class', 'line k-morse4').style('stroke-width', 1.4).style('stroke-dasharray', '4 2.5').attr('d', lineOf(SPK.morse));
      g.append('path').attr('class', 'line k-slate thin').style('opacity', 0.85).attr('d', lineOf(SPK.diff));
      g.append('text').attr('class', 'label-strong k-morse4 tc').style('font-size', '10.5px').attr('x', iw - 2).attr('y', y(3.8e-3))
        .attr('text-anchor', 'end').text('BF16 & Morse-4d overlap');
      g.append('text').attr('class', 'faint').style('font-size', '10px').attr('x', iw - 2).attr('y', y(3.8e-3) + 13)
        .attr('text-anchor', 'end').text(`coherence ${SPK.coherence.toFixed(3)}`);
      g.append('text').attr('class', 'muted').style('font-size', '10px').attr('x', iw - 2).attr('y', y(2.6e-6) - 6)
        .attr('text-anchor', 'end').text(`Morse-4d − BF16 (${SPK.excess_pct.toFixed(2)}% of BF16)`);
      hover(f, x, y, [
        { k: 'bf16', label: 'BF16 PSD', xs: SPK.f, ys: SPK.bf16, fmt: (v) => v.toExponential(2) },
        { k: 'morse4', label: 'Morse-4d PSD', xs: SPK.f, ys: SPK.morse, fmt: (v) => v.toExponential(2) },
        { k: 'slate', label: 'Morse-4d − BF16', xs: SPK.f, ys: SPK.diff, fmt: (v) => v.toExponential(2) },
      ], (xv) => `f = ${xv.toFixed(3)} cycles/update (period ${(1 / xv).toFixed(1)} updates)`);
    });
  }

  // ---------------------------------------------------------------- 3: gradient health
  const HL = D.health;
  legend('health-legend', [{ k: 'mixed', label: 'NVFP4-RHT+SR, mixed (16.7% BF16)', marker: true },
    { k: 'morse4', label: 'Morse-4d, full NVFP4 (0% BF16)', marker: true }]);
  chart('health-a', (host, w) => {
    const h = clamp(w * 0.68, 260, 330);
    const f = frame(host, w, h, { t: 30, r: 46, b: 48, l: 36 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, 100]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 16]).range([ih, 0]);
    g.append('rect').attr('class', 'band').attr('x', x(80)).attr('width', x(100) - x(80)).attr('height', ih);
    g.append('text').attr('class', 'faint italic').attr('x', x(90)).attr('y', 14).attr('text-anchor', 'middle').text('LR decay');
    yAxis(f, y, [0, 5, 10, 15], (v) => `${v}%`, 'avg. gradient bias ‖E[ĝ] − g‖ / ‖g‖');
    xAxis(f, x, [0, 25, 50, 75, 100], (v) => `${v}`, 'tokens per parameter');
    const series = [];
    [['mixed', 'NVFP4-RHT+SR (mixed)'], ['morse4', 'Morse-4d']].forEach(([k, name]) => {
      const s = HL.over[k === 'morse4' ? 'morse' : 'mixed'];
      g.append('path').attr('class', `line k-${k}`).attr('d', d3.line().x((d) => x(d[0])).y((d) => y(d[1]))(s.x.map((v, i) => [v, s.y[i]])));
      s.x.forEach((v, i) => g.append('circle').attr('class', `mark k-${k}`).attr('cx', x(v)).attr('cy', y(s.y[i])).attr('r', 4));
      g.append('text').attr('class', `num k-${k} tc`).attr('x', x(100) + 7).attr('y', y(s.y[s.y.length - 1])).attr('dy', '0.35em')
        .text(`${s.y[s.y.length - 1].toFixed(1)}%`);
      series.push({ k, label: name, xs: s.x, ys: s.y, fmt: (v) => `${v.toFixed(2)}%` });
    });
    hover(f, x, y, series, (xv) => `${xv.toFixed(0)} tokens per parameter`);
  });
  chart('health-b', (host, w) => {
    const h = clamp(w * 0.57, 260, 330);
    const f = frame(host, w, h, { t: 30, r: 8, b: 48, l: 36 });
    const { g, iw, ih } = f;
    const layers = d3.range(24);
    const x = d3.scaleBand().domain(layers).range([0, iw]).paddingInner(0.18);
    const y = d3.scaleLinear().domain([0, 16]).range([ih, 0]);
    const x0 = x(20) - x.step() * 0.09, x1 = x(23) + x.bandwidth() + x.step() * 0.09;
    g.append('rect').attr('class', 'band').attr('x', x0).attr('width', x1 - x0).attr('height', ih);
    g.append('text').attr('class', 'faint').attr('x', (x0 + x1) / 2).attr('y', 14).attr('text-anchor', 'middle').text('BF16 in');
    g.append('text').attr('class', 'faint').attr('x', (x0 + x1) / 2).attr('y', 28).attr('text-anchor', 'middle').text('NVFP4-RHT+SR');
    yAxis(f, y, [0, 5, 10, 15], (v) => `${v}%`, 'avg. gradient bias ‖E[ĝ] − g‖ / ‖g‖');
    xAxis(f, d3.scaleLinear().domain([0, 23]).range([x.bandwidth() / 2, x(23) + x.bandwidth() / 2]), [0, 5, 10, 15, 20, 23], (v) => `${v}`, 'layer');
    const bw = x.bandwidth() / 2;
    [['mixed', 'NVFP4-RHT+SR (mixed)', 0], ['morse4', 'Morse-4d', 1]].forEach(([k, name, j]) => {
      const vals = HL.layers[k === 'morse4' ? 'morse' : 'mixed'];
      g.selectAll(null).data(layers).join('rect').attr('class', `bar k-${k}`)
        .attr('x', (l) => x(l) + j * bw).attr('width', bw - 0.5).attr('y', (l) => y(vals[l])).attr('height', (l) => ih - y(vals[l]))
        .attr('rx', 1);
    });
    g.selectAll(null).data(layers).join('rect').attr('class', 'hit').attr('x', (l) => x(l)).attr('width', x.bandwidth()).attr('y', 0).attr('height', ih)
      .on('pointermove', (ev, l) => showTip(`<div class="t-head">layer ${l}${l >= 20 ? ', BF16 in NVFP4-RHT+SR (mixed)' : ''}</div>` +
        row('mixed', 'NVFP4-RHT+SR (mixed)', `${HL.layers.mixed[l].toFixed(2)}%`) + row('morse4', 'Morse-4d', `${HL.layers.morse[l].toFixed(2)}%`), ev))
      .on('pointerleave', hideTip);
  });

  // ================================================================ 4: method pipeline (same toy group as the paper)
  (() => {
    const M = D.method, el = document.getElementById('pipeline');
    if (!el) return;
    const TOP = 3.15, BOT = -1.45, W = 170, Hh = 150, P = 8;
    const xs = (i) => P + (i + 0.5) * ((W - 2 * P) / 16);
    const bw = ((W - 2 * P) / 16) * 0.64;
    const ys = (v) => ((TOP - v) / (TOP - BOT)) * Hh;
    const bars = (vals, cls) => vals.map((v, i) => {
      const y0 = ys(Math.max(v, 0)), y1 = ys(Math.min(v, 0));
      return `<rect x="${xs(i) - bw / 2}" y="${y0}" width="${bw}" height="${Math.max(0.6, y1 - y0)}" class="${cls}"/>`;
    }).join('');
    const outline = (vals) => vals.map((v, i) => {
      if (Math.abs(v) <= 0.04) return '';
      const y0 = ys(Math.max(v, 0)), y1 = ys(Math.min(v, 0));
      return `<rect x="${xs(i) - bw / 2}" y="${y0}" width="${bw}" height="${y1 - y0}" fill="none" style="stroke:var(--ink);stroke-width:0.9"/>`;
    }).join('');
    const axis = `<line x1="${P - 2}" x2="${W - P + 2}" y1="${ys(0)}" y2="${ys(0)}" style="stroke:var(--faint);stroke-width:0.8"/>`;
    const levels = (scale, x1, x2, cls) => {
      let out = '';
      E2M1.forEach((lv) => [-1, 1].forEach((sgn) => {
        const v = sgn * lv * scale;
        if (v > BOT && v < TOP) out += `<line x1="${x1}" x2="${x2}" y1="${ys(v)}" y2="${ys(v)}" style="${cls}"/>`;
      }));
      return out;
    };
    const gray = 'fill:var(--faint)', blue = 'fill:var(--morse4)';
    const cards = [
      axis + bars(M.x, '').replace(/class=""/g, `style="${gray}"`),
      axis + bars(M.rotated, '').replace(/class=""/g, `style="${gray}"`),
      levels(M.scale / 2 ** M.u, 26, 64, 'stroke:var(--faint);stroke-width:0.9') +
        levels(M.scale, 106, 152, 'stroke:var(--morse4);stroke-width:1.8') +
        `<line x1="70" x2="96" y1="${ys(0)}" y2="${ys(0)}" style="stroke:var(--ink);stroke-width:1.2"/>` +
        `<path d="M94,${ys(0) - 3.5} L101,${ys(0)} L94,${ys(0) + 3.5} Z" style="fill:var(--ink)"/>` +
        `<text x="84" y="${ys(0) - 8}" text-anchor="middle" style="font-family:var(--font-display);font-style:italic;font-size:12px;fill:var(--ink)">×2<tspan dy="-5" font-size="9">U</tspan></text>`,
      levels(M.scale, P - 2, W - P + 2, 'stroke:var(--rule-strong);stroke-width:0.7') + axis +
        bars(M.rounded, '').replace(/class=""/g, `style="${blue}"`) + outline(M.rotated),
      axis + bars(M.back, '').replace(/class=""/g, `style="${blue}"`) + outline(M.x),
    ];
    const titles = ['Gradient group', 'Rotated', 'Grid stretched', 'Rounded to nearest', 'Rotated back'];
    const notes = ['One outlier', 'Outliers spread out', 'No size-dependent bias', 'Best of 4 microscales', 'Unbiased after 1/c'];
    const maps = [['Rotate', 'R'], ['Stretch', 'U'], ['Round', 'FP4'], ['Rotate', 'R⁻¹']];
    el.innerHTML = cards.map((c, i) => `<div class="step">
        <h4 data-map="${i ? `${maps[i - 1][0]} ${maps[i - 1][1]}` : 'Input'}">${titles[i]}</h4>
        <div class="card"><svg viewBox="0 0 ${W} ${Hh}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${c}</svg></div>
        <p>${notes[i]}</p>
        ${i < 4 ? `<div class="map">${maps[i][0]}<svg viewBox="0 0 26 8"><line x1="0" y1="4" x2="20" y2="4" style="stroke:var(--ink);stroke-width:1.4"/><path d="M19,0.5 L26,4 L19,7.5 Z" style="fill:var(--ink)"/></svg><em>${maps[i][1]}</em></div>` : ''}
      </div>`).join('');
  })();

  // ================================================================ 5: error of one encoding
  chart('free', (host, w) => {
    const F = D.free, h = 190;
    const f = frame(host, w, h, { t: 34, r: 48, b: 48, l: 136 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, 21.5]).range([0, iw]);
    const y = d3.scaleBand().domain(F.bars.map((b) => b[0])).range([0, ih]).paddingInner(0.32).paddingOuter(0.1);
    g.append('g').attr('class', 'grid').call(d3.axisBottom(x).tickValues([5, 10, 15, 20, 25]).tickSize(ih).tickFormat('')).select('.domain').remove();
    xAxis(f, x, [0, 5, 10, 15, 20], (v) => `${v}`, 'error ×10³');
    const k = { morse4: 'morse4', mseden: 'mseden', sr: 'slate' };
    F.bars.forEach(([name, mse, key]) => {
      g.append('rect').attr('class', `bar k-${k[key]}`).attr('x', 0).attr('y', y(name)).attr('width', x(mse)).attr('height', y.bandwidth()).attr('rx', 2);
      g.select('rect:last-of-type').on('pointermove', (ev) => showTip(`<div class="t-head">${name}</div>${row(k[key], 'E[(Q(x) − x)²] ×10³', mse.toFixed(3))}`, ev)).on('pointerleave', hideTip);
      g.append('text').attr('class', 'label').attr('x', -10).attr('y', y(name) + y.bandwidth() / 2).attr('dy', '0.35em').attr('text-anchor', 'end').text(name);
      g.append('text').attr('class', 'num').attr('x', x(mse) + 6).attr('y', y(name) + y.bandwidth() / 2).attr('dy', '0.35em')
        .text(`+${Math.round((mse / F.floor - 1) * 100)}%`);
    });
    g.append('line').attr('class', 'bound').attr('x1', x(F.floor)).attr('x2', x(F.floor)).attr('y1', -8).attr('y2', ih);
    const lowLab = g.append('text').attr('class', 'label').attr('x', x(F.floor) + 6).attr('y', -12).text('lowest error for NVFP4 rounding');
    if (x(F.floor) + 6 + lowLab.node().getComputedTextLength() > iw) lowLab.attr('x', iw).attr('text-anchor', 'end');
  });

  chart('real', (host, w) => {
    const R = D.real, h = 190;
    const f = frame(host, w, h, { t: 34, r: 74, b: 48, l: 136 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0.9, 2.6]).range([0, iw]);
    const rows = [['Quartet II (MS-EDEN)', 'ms_eden', 'mseden'], ['stochastic rounding', 'nvidia', 'slate']];
    const y = d3.scaleBand().domain(rows.map((r) => r[0])).range([0, ih]).paddingOuter(0.15);
    g.append('g').attr('class', 'grid').call(d3.axisBottom(x).tickValues([1.5, 2, 2.5]).tickSize(ih).tickFormat('')).select('.domain').remove();
    xAxis(f, x, [1, 1.5, 2, 2.5], (v) => `${v}×`, 'error of one encoding, Morse-4d = 1');
    g.append('line').attr('class', 'line k-morse4').attr('x1', x(1)).attr('x2', x(1)).attr('y1', -8).attr('y2', ih);
    g.append('text').attr('class', 'label-strong k-morse4 tc').attr('x', x(1)).attr('y', -12).attr('text-anchor', 'middle').text('Morse-4d');
    rows.forEach(([name, arm, k]) => {
      const pts = R[arm];
      const cy = y(name) + y.bandwidth() / 2;
      g.append('text').attr('class', 'label').attr('x', -10).attr('y', cy).attr('dy', '0.35em').attr('text-anchor', 'end').text(name);
      g.selectAll(null).data(pts).join('path').attr('class', `mark k-${k}`)
        .attr('d', d3.symbol(k === 'mseden' ? d3.symbolTriangle : d3.symbolDiamond, 46))
        .attr('transform', (d, i) => `translate(${x(d[0])},${cy + ((i % 6) - 2.5) * 5})`)
        .on('pointermove', (ev, d) => showTip(`<div class="t-head">${d[1]}</div>${row(k, name, `${d[0].toFixed(2)}× Morse-4d`)}`, ev))
        .on('pointerleave', hideTip);
      const lo = pts[0][0], hi = pts[pts.length - 1][0];
      g.append('text').attr('class', 'num').attr('x', x(hi) + 10).attr('y', cy).attr('dy', '0.35em')
        .text(lo.toFixed(1) === hi.toFixed(1) ? `${hi.toFixed(1)}×` : `${lo.toFixed(1)}–${hi.toFixed(1)}×`);
    });
  });

  // headroom panels
  const HR = D.headroom;
  ['qwen', 'llama'].forEach((model) => chart(`headroom-${model}`, (host, w) => {
    const h = clamp(w * 0.63, 270, 335);
    const f = frame(host, w, h, { t: 30, r: 16, b: 48, l: 52 });
    const { g, iw, ih, svg } = f;
    const x = d3.scaleLinear().domain([5.35, 9.75]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 0.0118]).range([ih, 0]);
    const hid = `hatch-${model}`;
    svg.append('defs').append('pattern').attr('id', hid).attr('patternUnits', 'userSpaceOnUse').attr('width', 7).attr('height', 7)
      .attr('patternTransform', 'rotate(45)').append('line').attr('class', 'hatch-line').attr('x1', 0).attr('y1', 0).attr('x2', 0).attr('y2', 7);
    const M = HR.models[model];
    g.append('rect').attr('x', 0).attr('width', iw).attr('y', y(M.floor)).attr('height', ih - y(M.floor)).style('fill', `url(#${hid})`);
    yAxis(f, y, [0, 0.005, 0.01], (v) => (v === 0 ? '0' : v.toFixed(3)), 'backward-only gap to BF16');
    xAxis(f, x, [6, 7, 8, 9], (v) => `${v}`, 'encoder error, MSE ×10⁻³');
    g.append('text').attr('class', 'muted').attr('x', iw - 6).attr('y', y(M.floor * 0.2)).attr('text-anchor', 'end')
      .style('paint-order', 'stroke').style('stroke', 'var(--bg)').style('stroke-width', 4).text('out of reach for any unbiased encoder');
    g.append('line').attr('class', 'bound').attr('x1', 0).attr('x2', iw).attr('y1', y(M.floor)).attr('y2', y(M.floor));
    g.append('line').attr('class', 'bound').style('stroke-dasharray', '1.5 3').attr('x1', x(HR.opt)).attr('x2', x(HR.mse.morse_2d))
      .attr('y1', y(M.floor)).attr('y2', y(M.gap.morse_2d));
    g.append('circle').attr('class', 'mark-open k-bf16').attr('cx', x(HR.opt)).attr('cy', y(M.floor)).attr('r', 4.5);
    const lx = x(5.45), ly = y(0.0098);
    g.append('line').attr('class', 'hair').attr('x1', x(HR.opt)).attr('y1', y(M.floor) - 5).attr('x2', lx + 40).attr('y2', ly + 18);
    g.append('text').attr('class', 'label').attr('x', lx).attr('y', ly)
      .selectAll('tspan').data(['best possible unbiased', 'encoder (extrapolated)']).join('tspan').attr('x', lx).attr('dy', (d, i) => (i ? 13 : 0)).text((d) => d);
    [['ms_eden', 'mseden', 'Quartet II', 'end', -9, 0, d3.symbolTriangle], ['morse_2d', 'morse2', 'Morse-2d', 'start', 9, 0, d3.symbolSquare],
      ['morse_4d', 'morse4', 'Morse-4d', 'start', 4, -12, d3.symbolCircle]].forEach(([arm, k, name, anchor, dx, dy, sym]) => {
      g.append('path').attr('class', `mark k-${k}`).attr('d', d3.symbol(sym, arm === 'morse_4d' ? 110 : 80))
        .attr('transform', `translate(${x(HR.mse[arm])},${y(M.gap[arm])})`)
        .on('pointermove', (ev) => showTip(`<div class="t-head">${name}</div>${row(k, 'gap to BF16', sg(M.gap[arm], 4))}${row(k, 'MSE ×10⁻³', HR.mse[arm].toFixed(3))}`, ev))
        .on('pointerleave', hideTip);
      g.append('text').attr('class', 'label').attr('x', x(HR.mse[arm]) + dx).attr('y', y(M.gap[arm]) + dy).attr('dy', '0.35em').attr('text-anchor', anchor).text(name);
    });
    const mx = (x(HR.opt) + x(HR.mse.morse_4d)) / 2, my = (y(M.floor) + y(M.gap.morse_4d)) / 2;
    g.append('line').attr('class', 'hair').style('stroke', 'var(--morse4)').attr('x1', mx).attr('y1', my + 2).attr('x2', x(7.05)).attr('y2', y(0.0031));
    g.append('text').attr('class', 'label-strong k-morse4 tc').attr('x', x(7.08)).attr('y', y(0.0031)).attr('dy', '0.35em').style('paint-order', 'stroke')
      .style('stroke', 'var(--bg)').style('stroke-width', 4).text(`only ${M.left.toFixed(4)} left`);
  }));

  // ================================================================ 6: controlled runs
  const TR = D.train;
  const ARM = {
    bf16: { label: 'BF16', k: 'bf16', style: 'thin' }, nv25: { label: 'NVFP4-RHT+SR (full)', k: 'slate' },
    nv25_bf16last: { label: 'NVFP4-RHT+SR (mixed)', k: 'mixed' }, quartet2: { label: 'Quartet II', k: 'mseden' },
    morse_full: { label: 'Morse-4d', k: 'morse4' }, fwd_stock: { label: 'NVFP4-RHT+SR (full)', k: 'slate' },
    fwd_morse_2d: { label: 'Morse-2d', k: 'morse2' }, fwd_quasar: { label: 'QUASAR', k: 'slate', style: 'dot' },
    ms_eden: { label: 'Quartet II (MS-EDEN)', k: 'mseden' }, morse_2d: { label: 'Morse-2d', k: 'morse2' }, morse_4d: { label: 'Morse-4d', k: 'morse4' },
    mosaic_bf16last: { label: 'Mosaic NVFP4', k: 'mseden' }, morse_full_bf16last: { label: 'Morse-4d mixed NVFP4', k: 'morse4' },
  };
  // the same-BF16-layers figure also shows Morse-4d with every layer in NVFP4, dashed
  const ARM_IN = { mixed: { morse_full: { label: 'Morse-4d, no BF16 layers', k: 'morse4', style: 'dash' } } };
  const armOf = (name, arm) => (ARM_IN[name] && ARM_IN[name][arm]) || ARM[arm];
  const YLIM = { recipe: [-0.003, 0.075, [0, 0.02, 0.04, 0.06]], forward: [-0.003, 0.075, [0, 0.02, 0.04, 0.06]],
    backward: [-0.0012, 0.0155, [0, 0.005, 0.01, 0.015]], mixed: [-0.003, 0.075, [0, 0.02, 0.04, 0.06]] };

  function drawTrainPanel(host, w, name, model, arms, ours, base) {
    const M = TR.models[model];
    const compact = w < 420;
    const h = compact ? clamp(w * 0.72, 260, 320) : clamp(w * 0.65, 280, 345);
    const f = frame(host, w, h, compact ? { t: 28, r: 46, b: 44, l: 44 } : { t: 30, r: 54, b: 48, l: 52 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, 20]).range([0, iw]);
    const [y0, y1, yt] = YLIM[name];
    const y = d3.scaleLinear().domain([y0, y1]).range([ih, 0]);
    yAxis(f, y, yt, (v) => (v === 0 ? '0' : gfmt(v)), 'training cross-entropy minus BF16');
    xAxis(f, x, [0, 5, 10, 15, 20], (v) => `${v}`, 'tokens per parameter');
    const series = [], pa = plotArea(f);
    arms.forEach((arm) => {
      const c = M.curves[arm], a = armOf(name, arm);
      if (!c) return;
      const style = a.style === 'dot' || a.style === 'dash' ? a.style : '';
      pa.append('path').attr('class', `line k-${a.k} ${style} ${arm === ours ? '' : 'thin'}`)
        .attr('d', d3.line().x((d, i) => x(c.x[i])).y((d) => y(d))(c.y));
      if (arm !== 'bf16') series.push({ k: a.k, label: a.label, xs: c.x, ys: c.y, fmt: (v) => sg(v, 4) });
    });
    const ya = M.tail[base], yb = M.tail[ours];
    if (ya != null && yb != null) vArrow(g, x(20) + 8, y(ya), y(yb), 'morse4', `${MINUS}${Math.round((1 - yb / ya) * 100)}%`);
    hover(f, x, y, series.reverse(), (xv) => `${xv.toFixed(2)} tokens per parameter`);
  }

  // Interactive controlled ablations: switch model (Qwen3.5-0.8B / Llama-3.2-1B / Gemma-3-1B) across one compact 2x2 grid
  const MODEL_META = {
    qwen: { label: 'Qwen3.5-0.8B', tokens: '15.0B tokens', mixed: true, mixedNote: 'last 4 of 24 layers in BF16' },
    llama: { label: 'Llama-3.2-1B', tokens: '24.7B tokens', mixed: false, mixedNote: '' },
    gemma: { label: 'Gemma-3-1B', tokens: '20.0B tokens', mixed: true, mixedNote: 'last 4 of 26 layers in BF16' },
  };
  let activeModel = 'qwen';
  const ablationCharts = {};
  ['recipe', 'backward', 'forward', 'mixed'].forEach((name) => {
    const spec = TR.specs[name];
    legend(`ablation-legend-${name}`, spec.arms.map((arm) => { const a = armOf(name, arm); return { k: a.k, label: a.label, style: a.style || '' }; }));
    ablationCharts[name] = chart(`ablation-${name}`, (host, w) => {
      if (name === 'mixed' && !MODEL_META[activeModel].mixed) return;
      drawTrainPanel(host, w, name, activeModel, spec.arms, spec.ours, spec.base);
    });
  });
  function syncAblationModel(model) {
    activeModel = model;
    const meta = MODEL_META[model];
    const grid = document.getElementById('ablation-grid');
    const mixedPanel = document.getElementById('panel-ablation-mixed');
    const mixedSub = document.getElementById('ablation-mixed-sub');
    const note = document.getElementById('ablation-model-note');
    if (mixedPanel) mixedPanel.hidden = !meta.mixed;
    if (grid) grid.classList.toggle('three', !meta.mixed);
    if (mixedSub && meta.mixed) mixedSub.textContent = `All solid curves keep the ${meta.mixedNote}; dashed = full NVFP4 Morse-4d.`;
    if (note) note.textContent = `Showing ${meta.label} (${meta.tokens}, 20 tokens per parameter, trained with Muon).`;
    requestAnimationFrame(() => Object.values(ablationCharts).forEach((c) => c && c.render(true)));
  }
  segmented(['model-qwen', 'model-llama', 'model-gemma'], (id) => syncAblationModel(id.replace('model-', '')));
  syncAblationModel('qwen');

  // Appendix zero-hole final results tables
  const MUON_HEAD = [['Qwen3.5-0.8B', '15.0B tokens', 0], ['Llama-3.2-1B', '24.7B tokens', 1], ['Gemma-3-1B', '20.0B tokens', 2]];
  const MIXED_HEAD = [['Qwen3.5-0.8B', '15.0B tokens', 0], ['Gemma-3-1B', '20.0B tokens', 2]];
  const ftState = { muon: 'heldout', mixed: 'heldout' };

  function renderControlledTable(tableId, mode, heads, rows, gemmOverride) {
    const t = document.getElementById(tableId);
    if (!t) return;
    const held = mode === 'heldout', span = held ? 3 : 2;
    const sub = held ? ['Loss', 'Gap', 'vs. base'] : ['Gap', 'vs. base'];
    t.querySelector('thead').innerHTML = `<tr><th rowspan="2"></th><th class="n" rowspan="2">NVFP4 GEMMs</th>` +
      heads.map(([m, tok]) => `<th class="c" colspan="${span}">${m} <span class="faint">${tok}</span></th>`).join('') + '</tr>' +
      `<tr>${heads.map(() => sub.map((c) => `<th class="n">${c}</th>`).join('')).join('')}</tr>`;
    const pick = (c) => {
      const gemm = gemmOverride && c[1].text !== '0%' ? { ...c[1], text: gemmOverride } : c[1];
      return [c[0], gemm, ...heads.flatMap(([, , idx]) => (held ? c.slice(2 + 5 * idx, 5 + 5 * idx) : c.slice(5 + 5 * idx, 7 + 5 * idx)))];
    };
    t.querySelector('tbody').innerHTML = bodyRows(rows, 2 + heads.length * span, pick);
  }

  function renderFinalTables() {
    renderControlledTable('table-final-muon', ftState.muon, MUON_HEAD, D.tables.final.slice(0, 15));
    const mixedRows = [D.tables.final[0], ...D.tables.final.slice(16, 19)];
    renderControlledTable('table-final-mixed', ftState.mixed, MIXED_HEAD, mixedRows, '83–85%');
    // AdamW table: BF16 + Backward (no Morse-2d) + Forward (no Morse-2d), both held-out and training visible at once
    const ta = document.getElementById('table-final-adamw');
    if (ta) {
      const idxList = [0, 1, 2, 4, 5, 6, 8, 9];
      const adamRows = idxList.map((i) => D.tables.final[i]);
      const pickAdam = (c) => {
        const sub = c.slice(17, 22).map((cell) => ({ ...cell }));
        // After removing Morse-2d from AdamW Forward, highlight QUASAR (lowest loss/gap among remaining arms)
        if (c[0].text === 'QUASAR') sub.forEach((cell) => { cell.bold = true; });
        return [c[0], c[1], ...sub];
      };
      ta.querySelector('tbody').innerHTML = bodyRows(adamRows, 7, pickAdam);
    }
  }
  renderFinalTables();
  segmented(['ft-heldout', 'ft-train'], (id) => { ftState.muon = id === 'ft-train' ? 'train' : 'heldout'; renderFinalTables(); });
  segmented(['fm-heldout', 'fm-train'], (id) => { ftState.mixed = id === 'fm-train' ? 'train' : 'heldout'; renderFinalTables(); });

  // warm-up
  const WU = D.warmup;
  legend('warmup-legend', [{ k: 'morse4', label: 'NVFP4 from the start' }, { k: 'morse4', label: 'BF16 warm-up first', style: 'tint' },
    { k: 'morse4', label: 'MXFP8 warm-up first', style: 'dash' }]);
  chart('warmup', (host, w) => {
    const h = clamp(w * 0.5, 280, 340);
    const f = frame(host, w, h, { t: 30, r: 14, b: 48, l: 50 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, WU.xmax]).range([0, iw]);
    const y = d3.scaleLinear().domain([-0.005, 0.12]).range([ih, 0]);
    g.append('rect').attr('class', 'band').attr('x', 0).attr('width', x(WU.switch)).attr('height', ih);
    g.append('text').attr('class', 'faint italic').attr('x', x(WU.switch) - 6).attr('y', 14).attr('text-anchor', 'end').text('warm-up');
    yAxis(f, y, [0, 0.04, 0.08, 0.12], (v) => (v === 0 ? '0' : v.toFixed(2)), 'training cross-entropy minus BF16');
    xAxis(f, x, [0, 0.2, 0.4, 0.6, 0.8], (v) => gfmt(v), 'tokens per parameter');
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(0)).attr('y2', y(0));
    const series = [];
    [['morse_branch', 'tint', 'BF16 warm-up first'], ['morse_mxfp8', 'dash', 'MXFP8 warm-up first'], ['morse_scratch', '', 'NVFP4 from the start']].forEach(([arm, style, label]) => {
      const s = WU[arm];
      g.append('path').attr('class', `line k-morse4 thin ${style}`).style('stroke-width', 2)
        .attr('d', d3.line().x((d, i) => x(s.x[i])).y((d) => y(d))(s.y));
      series.push({ k: 'morse4', label, xs: s.x, ys: s.y, fmt: (v) => sg(v, 4) });
    });
    hover(f, x, y, series.reverse(), (xv) => `${xv.toFixed(2)} tokens per parameter, update ${Math.round((xv / 20) * 7176)}`);
  });

  // ================================================================ 7: speed
  const SP = D.speed;
  const SPK = { mxfp8: 'mxfp8', nvfp4: 'slate', nvfp4_bf16last: 'mixed', quartet2: 'mseden', morse_4d: 'morse4' };
  const SP_NAME = {
    mxfp8: 'MXFP8',
    nvfp4: 'NVFP4-RHT+SR (full)',
    nvfp4_bf16last: 'NVFP4-RHT+SR, mixed (4 of 24 layers in BF16)',
    quartet2: 'Quartet II',
    morse_4d: 'Morse-4d',
  };
  const spName = (a) => SP_NAME[a.key] || a.name;
  legend('speed-legend', SP.arms.map((a) => ({ k: SPK[a.key], label: spName(a), type: 'bar' })));
  chart('speed', (host, w) => {
    const narrow = w < 600;
    const h = clamp(w * 0.33, 280, 350);
    const f = frame(host, w, h, { t: 30, r: 10, b: 58, l: 44 });
    const { g, iw, ih } = f;
    const x0 = d3.scaleBand().domain(SP.models.map((m) => m.key)).range([0, iw]).paddingInner(0.22).paddingOuter(0.06);
    const x1 = d3.scaleBand().domain(SP.arms.map((a) => a.key)).range([0, x0.bandwidth()]).paddingInner(0.12);
    const y = d3.scaleLinear().domain([0, 4]).range([ih, 0]);
    yAxis(f, y, [0, 1, 2, 3, 4], (v) => `${v}×`, 'speedup over BF16', 'higher');
    g.append('g').attr('class', 'axis').attr('transform', `translate(0,${ih})`).call(d3.axisBottom(x0).tickSize(0).tickPadding(10)
      .tickFormat((k) => SP.models.find((m) => m.key === k).name)).select('.domain').attr('class', 'domain');
    if (!narrow) g.selectAll(null).data(SP.models).join('text').attr('class', 'faint').attr('x', (m) => x0(m.key) + x0.bandwidth() / 2)
      .attr('y', ih + 40).attr('text-anchor', 'middle').text((m) => `hidden × MLP: ${m.shape}`);
    SP.models.forEach((m, mi) => {
      SP.arms.forEach((a) => {
        const v = a.mean[mi], s = a.spread[mi], bx = x0(m.key) + x1(a.key), bw = x1.bandwidth();
        const k = SPK[a.key];
        g.append('rect').attr('class', `bar k-${k}`).attr('x', bx).attr('width', bw).attr('y', y(v)).attr('height', ih - y(v)).attr('rx', 2)
          .on('pointermove', (ev) => showTip(`<div class="t-head">${m.name}, ${m.shape}</div>${row(k, spName(a), `${v.toFixed(2)}× ± ${s.toFixed(2)}`)}`, ev))
          .on('pointerleave', hideTip);
        if (s > 0.004) g.append('line').attr('class', 'hair').style('stroke', 'var(--ink)').attr('x1', bx + bw / 2).attr('x2', bx + bw / 2).attr('y1', y(v + s)).attr('y2', y(Math.max(0, v - s)));
        const compact = w < 720;
        g.append('text').attr('class', 'num').attr('x', bx + bw / 2).attr('y', y(v + s) - 6).attr('text-anchor', 'middle')
          .style('font-size', compact ? '9.5px' : '11px')
          .style('font-weight', a.key === 'morse_4d' ? 600 : 400)
          .style('fill', a.key === 'morse_4d' ? 'var(--morse4)' : 'var(--ink)')
          .text(`${v.toFixed(compact ? 1 : 2)}×`);
      });
    });
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(1)).attr('y2', y(1));
  });

  // compute (fig_compute.py)
  const CP = D.compute;
  legend('compute-legend', [{ k: 'bf16', label: 'BF16', style: 'thin', marker: true }, { k: 'mixed', label: 'NVFP4-RHT+SR, mixed (16.7% BF16)', marker: true },
    { k: 'morse4', label: 'Morse-4d, full NVFP4 (0% BF16)', marker: true }]);
  chart('compute-a', (host, w) => {
    const h = clamp(w * 0.66, 260, 340);
    const f = frame(host, w, h, { t: 30, r: 12, b: 48, l: 50 });
    const { g, iw, ih } = f;
    const x = d3.scaleLog().domain([16.5, 84]).range([0, iw]);
    const y = d3.scaleLinear().domain([2.674, 2.92]).range([ih, 0]);
    yAxis(f, y, [2.7, 2.75, 2.8, 2.85, 2.9], (v) => v.toFixed(2), 'held-out cross-entropy');
    xAxis(f, x, CP.arms.bf16.points_x, (v) => `${Math.round(v)}B`, 'training tokens');
    const target = CP.target_loss, start = CP.target_tokens_b;
    g.append('line').attr('class', 'bound').attr('x1', 0).attr('x2', iw).attr('y1', y(target)).attr('y2', y(target));
    g.append('text').attr('class', 'muted').attr('x', 4).attr('y', y(target) + 14).text(`BF16's loss after ${Math.round(start)}B tokens`);
    const series = [];
    [['bf16', 'bf16', 'BF16'], ['mixed', 'mixed', 'NVFP4-RHT+SR (mixed)'], ['morse', 'morse4', 'Morse-4d']].forEach(([arm, k, name]) => {
      const A = CP.arms[arm];
      g.append('path').attr('class', `line k-${k}`).attr('d', d3.line().x((d, i) => x(A.curve_x[i])).y((d) => y(d))(A.curve_y));
      A.points_x.forEach((px, i) => g.append('circle').attr('class', `mark k-${k}`).attr('cx', x(px)).attr('cy', y(A.points_y[i])).attr('r', 4.2)
        .on('pointermove', (ev) => showTip(`<div class="t-head">${[25, 50, 100][i]} tokens per parameter, ${px.toFixed(1)}B tokens</div>${row(k, name, A.points_y[i].toFixed(4))}`, ev))
        .on('pointerleave', hideTip));
    });
    const LEVEL = { mixed: 2.703, morse: 2.686 };
    g.append('line').attr('class', 'cross').attr('x1', x(start)).attr('x2', x(start)).attr('y1', y(target)).attr('y2', y(LEVEL.morse - 0.004));
    [['mixed', 'mixed'], ['morse', 'morse4']].forEach(([arm, k]) => {
      const A = CP.arms[arm], end = A.reach_tokens_b;
      g.append('line').attr('class', 'cross').style('stroke', 'var(--c)').attr('class', `cross k-${k}`).style('stroke', 'var(--c)')
        .attr('x1', x(end)).attr('x2', x(end)).attr('y1', y(target)).attr('y2', y(LEVEL[arm] - 0.004));
      g.append('circle').attr('class', `mark-open k-${k}`).attr('cx', x(end)).attr('cy', y(target)).attr('r', 4.5);
      hArrow(g, x(start), x(end), y(LEVEL[arm]), k);
      const lab = g.append('text').attr('class', `label-strong k-${k} tc`).attr('x', x(end) + 6).attr('y', y(LEVEL[arm])).attr('dy', '0.35em')
        .text(`+${A.extra_tokens_b.toFixed(1)}B tokens (+${Math.round(A.extra_pct)}%)`);
      // On narrow screens the label would run past the plot: put it above the arrow's end instead.
      if (x(end) + 6 + lab.node().getComputedTextLength() > iw + 8) lab.attr('x', x(end)).attr('text-anchor', 'end').attr('dy', '-0.7em');
    });
  });
  chart('compute-b', (host, w) => {
    const h = clamp(w * 0.72, 260, 340);
    const f = frame(host, w, h, { t: 30, r: 8, b: 48, l: 44 });
    const { g, iw, ih } = f;
    const x0 = d3.scaleBand().domain(SP.models.map((m) => m.key)).range([0, iw]).paddingInner(0.28).paddingOuter(0.45);
    const x1 = d3.scaleBand().domain(['mixed', 'morse']).range([0, x0.bandwidth()]).paddingInner(0.1);
    const y = d3.scaleLinear().domain([0, 2.9]).range([ih, 0]);
    yAxis(f, y, [0, 1, 2], (v) => `${v}×`, 'speedup over BF16 at equal loss', 'higher');
    g.append('g').attr('class', 'axis').attr('transform', `translate(0,${ih})`).call(d3.axisBottom(x0).tickSize(0).tickPadding(10)
      .tickFormat((k) => SP.models.find((m) => m.key === k).name.replace('Llama-3.1 ', '')));
    g.append('text').attr('class', 'axis-label').attr('x', iw / 2).attr('y', ih + 38).attr('text-anchor', 'middle').text('Llama-3.1 block shape');
    SP.models.forEach((m, mi) => [['mixed', 'mixed', 'NVFP4-RHT+SR (mixed)'], ['morse', 'morse4', 'Morse-4d']].forEach(([arm, k, name]) => {
      const v = CP.equal_loss[arm][mi], bx = x0(m.key) + x1(arm), bw = x1.bandwidth();
      g.append('rect').attr('class', `bar k-${k}`).attr('x', bx).attr('width', bw).attr('y', y(v)).attr('height', ih - y(v)).attr('rx', 2)
        .on('pointermove', (ev) => showTip(`<div class="t-head">${m.name}</div>${row(k, name, `${v.toFixed(2)}×`)}${row(k, 'layer speedup', `${CP.raw_speed[arm][mi].toFixed(2)}×`)}${row(k, 'extra tokens', `+${Math.round(CP.arms[arm].extra_pct)}%`)}`, ev))
        .on('pointerleave', hideTip);
      g.append('text').attr('class', 'num').attr('x', bx + bw / 2).attr('y', y(v) - 6).attr('text-anchor', 'middle')
        .style('font-weight', arm === 'morse' ? 600 : 400).text(`${v.toFixed(w < 420 ? 1 : 2)}×`);
    }));
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(1)).attr('y2', y(1));
    g.append('text').attr('class', 'label').attr('x', 2).attr('y', y(1) - 5).text('BF16');
  });

  // ================================================================ 8: design choices
  const BR = D.bridge;
  const BRK = [['mseden', ''], ['mseden', 'tint'], ['morse4', 'tint'], ['morse4', '']];
  const BRL = [['Quartet II'], ['+ one', 'constant c'], ['+ dense', 'rotation'], ['+ best of 4', '(Morse-4d)']];
  [['bridge-a', 'error', (v) => `×${v.toFixed(2)}`, 'error relative to Quartet II', 1.18], ['bridge-b', 'bias', (v) => `${v.toFixed(2)}%`, 'worst bias', 4]]
    .forEach(([id, key, fmt, label, top]) => chart(id, (host, w) => {
      const h = clamp(w * 0.56, 230, 290);
      const f = frame(host, w, h, { t: 30, r: 8, b: 52, l: 44 });
      const { g, iw, ih } = f;
      const x = d3.scaleBand().domain(d3.range(4)).range([0, iw]).paddingInner(0.3).paddingOuter(0.1);
      const y = d3.scaleLinear().domain([0, top]).range([ih, 0]);
      yAxis(f, y, key === 'error' ? [0, 0.5, 1] : [0, 1, 2, 3, 4], key === 'error' ? (v) => `${v}` : (v) => `${v}%`, label);
      BR.forEach((b, i) => {
        const v = b[key], [k, style] = BRK[i];
        g.append('rect').attr('class', `bar k-${k} ${style}`).attr('x', x(i)).attr('width', x.bandwidth()).attr('y', y(v)).attr('height', ih - y(v)).attr('rx', 2)
          .on('pointermove', (ev) => showTip(`<div class="t-head">${b.label}</div>${row(k, label, fmt(v))}`, ev)).on('pointerleave', hideTip);
        g.append('text').attr('class', 'num').attr('x', x(i) + x.bandwidth() / 2).attr('y', y(v) - 6).attr('text-anchor', 'middle').text(fmt(v));
        g.append('text').attr('class', 'label').attr('x', x(i) + x.bandwidth() / 2).attr('y', ih + 16).attr('text-anchor', 'middle')
          .selectAll('tspan').data(BRL[i]).join('tspan').attr('x', x(i) + x.bandwidth() / 2).attr('dy', (d, j) => (j ? 13 : 0)).text((d) => d);
      });
      g.append('line').attr('class', 'domain').attr('x1', 0).attr('x2', iw).attr('y1', ih).attr('y2', ih).style('stroke', 'var(--rule-strong)');
    }));

  const SC = D.scales;
  chart('scales-a', (host, w) => {
    const h = clamp(w * 0.63, 270, 335);
    const f = frame(host, w, h, { t: 30, r: 16, b: 48, l: 44 });
    const { g, iw, ih } = f;
    const tmax = d3.max(SC.points, (p) => p[1]) * 1.25;
    const x = d3.scaleLinear().domain([0, tmax]).range([0, iw]);
    const y = d3.scaleLinear().domain([-2, 40]).range([ih, 0]);
    yAxis(f, y, [0, 10, 20, 30, 40], (v) => `${v}%`, 'error above the best microscale');
    xAxis(f, x, x.ticks(5), (v) => gfmt(v), 'encode time (ms)', 'lower');
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(0)).attr('y2', y(0));
    g.append('path').attr('class', 'line k-slate').attr('d', d3.line().x((p) => x(p[1])).y((p) => y(p[2]))(SC.points));
    SC.points.forEach(([n, t, e]) => {
      const k = n === 4 ? 'morse4' : 'slate';
      g.append('circle').attr('class', `mark k-${k}`).attr('cx', x(t)).attr('cy', y(e)).attr('r', n === 4 ? 6 : 4)
        .on('pointermove', (ev) => showTip(`<div class="t-head">${n === 9 ? '9 microscales (ScaleSearch)' : `${n} microscale${n > 1 ? 's' : ''}`}</div>${row(k, 'error above best', `${e.toFixed(2)}%`)}${row(k, 'encode time', `${t.toFixed(3)} ms`)}`, ev))
        .on('pointerleave', hideTip);
      g.append('text').attr('class', n === 4 ? 'label-strong k-morse4 tc' : 'faint').attr('x', x(t) + (n === 4 ? 9 : 6)).attr('y', y(e) - (n === 4 ? 9 : 7))
        .text(n === 4 ? '4, Morse-4d' : n === 9 ? '9, ScaleSearch' : `${n}`);
    });
  });
  chart('scales-b', (host, w) => {
    const L = SC.layouts;
    const LK = { thread_per_group: ['morse4', '', '1 thread per group'], lanes2: ['morse2', 'dash', '2 threads per group'], lanes4: ['slate', 'dot', '4 threads per group'],
      lanes16: ['mseden', 'dashdot', '16 threads per group'], lane_per_candidate: ['bound', 'dash', '1 thread per candidate'] };
    const lg = document.createElement('div');
    lg.className = 'legend';
    host.appendChild(lg);
    legend(lg, Object.values(LK).map(([k, style, label]) => ({ k, style, label })));
    const h = clamp(w * 0.56, 250, 305);
    const f = frame(host, w, h, { t: 26, r: 12, b: 48, l: 44 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0.7, 9.3]).range([0, iw]);
    const y = d3.scaleLog().domain([0.08, 12]).range([ih, 0]);
    yAxis(f, y, [0.1, 1, 10], (v) => gfmt(v), 'encode time (ms)');
    xAxis(f, x, [1, 2, 3, 4, 6, 8, 9], (v) => `${v}`, 'microscales searched per group');
    const series = [];
    Object.entries(LK).reverse().forEach(([layout, [k, style, label]]) => {
      const pts = L[layout];
      if (!pts || !pts.length) return;
      g.append('path').attr('class', `line k-${k} ${style}`).attr('d', d3.line().x((p) => x(p[0])).y((p) => y(p[1]))(pts));
      pts.forEach((p) => g.append('circle').attr('class', `mark k-${k}`).attr('cx', x(p[0])).attr('cy', y(p[1])).attr('r', 2.8));
      series.push({ k, label, xs: pts.map((p) => p[0]), ys: pts.map((p) => p[1]), fmt: (v) => `${v.toFixed(3)} ms` });
    });
    hover(f, x, y, series.reverse(), (n) => `${n} microscale${n > 1 ? 's' : ''} per group`);
  });

  const LS = D.ls;
  chart('ls', (host, w) => {
    const h = clamp(w * 0.72, 260, 340);
    const f = frame(host, w, h, { t: 30, r: 12, b: 48, l: 44 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0, 2.05]).range([0, iw]);
    const y = d3.scaleLinear().domain([-4.5, 40]).range([ih, 0]);
    yAxis(f, y, [0, 10, 20, 30, 40], (v) => `${v}%`, 'error above the best E4M3 microscale');
    xAxis(f, x, [0, 0.5, 1, 1.5, 2], (v) => gfmt(v), 'encode time (ms)', 'lower');
    g.append('line').attr('class', 'ref').attr('x1', 0).attr('x2', iw).attr('y1', y(0)).attr('y2', y(0));
    g.append('path').attr('class', 'line k-bound').style('stroke', 'var(--faint)').attr('d', d3.line().x((p) => x(p[1])).y((p) => y(p[2]))(LS.search));
    LS.search.forEach(([n, t, e]) => {
      const k = n === 4 ? 'morse4' : n === 10 ? 'morse2' : 'bound';
      g.append('circle').attr('class', `mark k-${k}`).attr('cx', x(t)).attr('cy', y(e)).attr('r', n === 4 ? 6 : n === 10 ? 5.2 : 3.6)
        .on('pointermove', (ev) => showTip(`<div class="t-head">${n === 10 ? 'exact E4M3 (10-cand PTX)' : `search ${n} microscale${n > 1 ? 's' : ''}`}</div>${row(k, 'error above best', `${e.toFixed(2)}%`)}${row(k, 'encode time', `${t.toFixed(3)} ms`)}`, ev))
        .on('pointerleave', hideTip);
      if (n === 4) g.append('text').attr('class', 'label-strong k-morse4 tc').attr('x', x(t) - 10).attr('y', y(e)).attr('dy', '0.35em').attr('text-anchor', 'end').text('Morse-4d');
      else if (n === 10) {
        g.append('line').attr('class', 'hair').attr('x1', x(t)).attr('y1', y(e) - 5).attr('x2', x(0.74)).attr('y2', y(15.2) + 3);
        const tx10 = g.append('text').attr('class', 'label-strong k-morse2 tc').attr('text-anchor', 'middle').attr('x', x(0.74)).attr('y', y(15.2) - 13);
        tx10.selectAll('tspan').data(['exact E4M3', '(10-cand PTX)']).join('tspan').attr('x', x(0.74)).attr('dy', (d, j) => (j ? 13 : 0)).text((d) => d);
      }
      else if (n <= 3) g.append('text').attr('class', 'faint').attr('x', x(t) - 7).attr('y', y(e)).attr('dy', '0.35em').attr('text-anchor', 'end').text(n);
      else g.append('text').attr('class', 'faint').attr('x', x(t)).attr('y', y(e) + 15).attr('text-anchor', 'middle').text(n);
    });
    g.append('text').attr('class', 'muted').attr('x', x(LS.search[0][1]) + 10).attr('y', y(LS.search[0][2])).attr('dy', '0.35em').text('microscales searched');
    // least-squares and LUT variants: label positions in data units
    const POS = [
      [0.30, 21.5, 'start'],
      [0.38, 6.4, 'start'],
      [1.24, 13.5, 'middle'],
      [1.48, 5.2, 'middle'],
      [1.78, 13.5, 'middle'],
      [0.95, 25.5, 'middle'],
    ];
    const LINES = [
      ['round and refit'],
      ['least squares as', 'a 5th candidate'],
      ['exact least squares,', 'nearest E4M3'],
      ['exact least squares,', 'better neighbor'],
      ['breakpoint sweep', '(continuous LS)'],
      ['exact E4M3', '(10-cand LUT, BF16)'],
    ];
    LS.solve.forEach(([label, t, e], i) => {
      const [lx, ly, anchor] = POS[i];
      g.append('line').attr('class', 'hair').attr('x1', x(t)).attr('y1', y(e)).attr('x2', x(lx) + (anchor === 'start' ? -3 : 0)).attr('y2', y(ly) + 4);
      const isLut = i === 5;
      const mk = isLut ? 'morse2' : 'slate';
      g.append('path').attr('class', `mark k-${mk}`).attr('d', d3.symbol(d3.symbolDiamond, 60)).attr('transform', `translate(${x(t)},${y(e)})`)
        .on('pointermove', (ev) => showTip(`<div class="t-head">${label}</div>${row(mk, 'error above best', `${e.toFixed(2)}%`)}${row(mk, 'encode time', `${t.toFixed(3)} ms`)}` +
          (isLut && LS.lut_b200 ? row('slate', 'FP32 int64 LUT', `${LS.lut_b200.exact_10cand_lut_i64.toFixed(3)} ms`) : ''), ev))
        .on('pointerleave', hideTip);
      const tx = g.append('text').attr('class', isLut ? 'label k-morse2 tc' : 'label').attr('text-anchor', anchor).attr('x', x(lx)).attr('y', y(ly) - (LINES[i].length - 1) * 13);
      tx.selectAll('tspan').data(LINES[i]).join('tspan').attr('x', x(lx)).attr('dy', (d, j) => (j ? 13 : 0)).text((d) => d);
    });
  });

  const NC = D.nonconvex;
  chart('nonconvex', (host, w) => {
    const h = clamp(w * 0.72, 260, 340);
    const f = frame(host, w, h, { t: 30, r: 12, b: 48, l: 44 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0.29, 0.66]).range([0, iw]);
    const y = d3.scaleLinear().domain([0, 0.6]).range([ih, 0]);
    yAxis(f, y, [0, 0.2, 0.4, 0.6], (v) => gfmt(v), 'squared error of the group');
    xAxis(f, x, [0.3, 0.4, 0.5, 0.6], (v) => gfmt(v), 'microscale');
    const clip = `clip-nc-${Math.random().toString(36).slice(2, 7)}`;
    f.svg.append('defs').append('clipPath').attr('id', clip).append('rect').attr('width', iw).attr('height', ih);
    const pg = g.append('g').attr('clip-path', `url(#${clip})`);
    NC.parabolas.forEach((p) => pg.append('path').attr('class', 'hair').style('stroke-width', 0.7)
      .attr('d', d3.line().x((d, i) => x(NC.px[i])).y((d) => y(d))(p)));
    pg.append('path').attr('class', 'line k-bf16').style('stroke-width', 2).attr('d', d3.line().x((d, i) => x(NC.x[i])).y((d) => y(d))(NC.y));
    NC.grid.forEach(([s, e]) => g.append('circle').attr('class', 'mark k-bound').attr('cx', x(s)).attr('cy', y(e)).attr('r', 3.4)
      .on('pointermove', (ev) => showTip(`<div class="t-head">E4M3 microscale ${s.toFixed(4)}</div>${row('bound', 'squared error', e.toFixed(4))}`, ev)).on('pointerleave', hideTip));
    NC.neighbors.forEach(([s, e]) => g.append('circle').attr('class', 'mark k-mseden').attr('cx', x(s)).attr('cy', y(e)).attr('r', 5));
    g.append('circle').attr('class', 'mark k-morse4').attr('cx', x(NC.winner[0])).attr('cy', y(NC.winner[1])).attr('r', 6);
    g.append('path').attr('class', 'mark k-bf16').attr('d', d3.symbol(d3.symbolDiamond, 64)).attr('transform', `translate(${x(NC.optimum[0])},${y(NC.optimum[1])})`);
    const note = (sx, sy, tx, ty, lines, k) => {
      g.append('line').attr('class', 'hair').attr('x1', x(sx)).attr('y1', y(sy)).attr('x2', x(tx)).attr('y2', y(ty));
      const t = g.append('text').attr('class', `label ${k ? `k-${k} tc` : ''}`).attr('x', x(tx) + 3).attr('y', y(ty) - (lines.length - 1) * 6.5);
      t.selectAll('tspan').data(lines).join('tspan').attr('x', x(tx) + 3).attr('dy', (d, j) => (j ? 13 : 0)).attr('dominant-baseline', 'middle').text((d) => d);
    };
    note(NC.optimum[0], NC.optimum[1], 0.565, 0.035, ['continuous', 'optimum']);
    note(NC.neighbors[1][0], NC.neighbors[1][1], 0.585, 0.17, ['its two E4M3', 'neighbors'], 'mseden');
    note(NC.winner[0], NC.winner[1], 0.405, 0.035, ['best E4M3', 'value'], 'morse4');
    const box = g.append('text').attr('class', 'muted').attr('x', x(0.3)).attr('y', 6).style('paint-order', 'stroke').style('stroke', 'var(--bg)').style('stroke-width', 5);
    box.selectAll('tspan').data(['gray: fixed codes, one parabola each', 'black: their minimum, not convex'])
      .join('tspan').attr('x', x(0.3)).attr('dy', (d, j) => (j ? 14 : 0)).text((d) => d);
  });

  const RT = D.rotation;
  chart('rotation', (host, w) => {
    const h = clamp(w * 0.46, 240, 300);
    const f = frame(host, w, h, { t: 30, r: 20, b: 48, l: 50 });
    const { g, iw, ih } = f;
    const x = d3.scaleLog().base(2).domain([0.7, 6500]).range([0, iw]);
    const y = d3.scaleLinear().domain([0.83, 1.03]).range([ih, 0]);
    yAxis(f, y, [0.85, 0.9, 0.95, 1], (v) => `${v}×`, 'error relative to Morse-4d');
    xAxis(f, x, RT.rows, (v) => `${v}`, 'rows that share one rotation choice');
    g.append('line').attr('class', 'line k-morse4').attr('x1', 0).attr('x2', iw).attr('y1', y(1)).attr('y2', y(1));
    g.append('text').attr('class', 'label-strong k-morse4 tc').attr('x', 4).attr('y', y(1) - 7).text('Morse-4d: one random rotation, no search');
    g.append('path').attr('class', 'line k-slate').attr('d', d3.line().x((d, i) => x(RT.rows[i])).y((d) => y(d))(RT.ratio));
    RT.ratio.forEach((v, i) => {
      g.append('circle').attr('class', 'mark k-slate').attr('cx', x(RT.rows[i])).attr('cy', y(v)).attr('r', 4.2);
      g.append('text').attr('class', 'num').attr('x', x(RT.rows[i])).attr('y', y(v) + 18).attr('text-anchor', 'middle').text(`×${v.toFixed(2)}`);
    });
    g.append('text').attr('class', 'muted').attr('x', x(RT.rows[0]) + 10).attr('y', y(RT.ratio[0])).attr('dy', '0.35em').text('each row picks its best of 8: not possible in one GEMM');
    g.append('text').attr('class', 'muted').attr('x', x(4096)).attr('y', y(0.955)).attr('text-anchor', 'end').text('a GEMM shares one choice across all rows');
  });

  // ================================================================ speed against quality (poster fig_pareto.py)
  const PA = D.pareto;
  const PA_NAME = {
    nv25_bf16last: 'NVFP4-RHT+SR (mixed)',
    nv25: 'NVFP4-RHT+SR (full)',
  };
  chart('pareto', (host, w) => {
    const h = clamp(w * 0.68, 280, 350);
    const f = frame(host, w, h, { t: 30, r: 18, b: 50, l: 54 });
    const { g, iw, ih } = f;
    const x = d3.scaleLinear().domain([0.75, 3.55]).range([0, iw]);
    const y = d3.scaleLinear().domain([-0.003, 0.05]).range([ih, 0]);
    const byKey = new Map(PA.points.map((p) => [p.key, p]));
    const ours = byKey.get('morse_full');
    g.append('rect').attr('class', 'region-ours').attr('x', 0).attr('y', 0).attr('width', x(ours.x)).attr('height', y(ours.y));
    g.append('text').attr('class', 'muted').attr('x', 8).attr('y', 14).text('lower efficiency (slower & higher loss)');
    yAxis(f, y, [0, 0.01, 0.02, 0.03, 0.04, 0.05], (v) => (v === 0 ? '0' : v.toFixed(2)), 'held-out loss minus BF16');
    xAxis(f, x, [1, 1.5, 2, 2.5, 3, 3.5], (v) => `${v}×`, 'linear-layer speedup over BF16 (405B)', 'higher');
    const fr = PA.frontier.map((k) => byKey.get(k));
    g.append('path').attr('class', 'frontier').attr('d', d3.line().x((p) => x(p.x)).y((p) => y(p.y))(fr));
    g.append('text').attr('class', 'faint italic').attr('x', x(2.28)).attr('y', y(0.0055)).attr('text-anchor', 'middle').text('Pareto frontier');
    const LAB = {
      bf16: ['start', 10, -10],
      nv25_bf16last: ['end', -10, 0],
      quartet2: ['end', -10, 0],
      nv25: ['end', -10, 0],
      morse_full: ['middle', 0, 17],
    };
    PA.points.forEach((p) => {
      const label = PA_NAME[p.key] || p.label;
      const big = p.key === 'morse_full';
      const sym = p.key === 'bf16' ? d3.symbolSquare : p.key === 'quartet2' ? d3.symbolTriangle : p.key === 'nv25' ? d3.symbolDiamond : d3.symbolCircle;
      g.append('path').attr('class', `mark k-${p.k}`).attr('d', d3.symbol(sym, big ? 150 : 85)).attr('transform', `translate(${x(p.x)},${y(p.y)})`)
        .on('pointermove', (ev) => showTip(`<div class="t-head">${label}</div>${row(p.k, '405B speedup', `${p.x.toFixed(2)}×`)}${row(p.k, 'gap to BF16', p.y === 0 ? '0' : sg(p.y, 4))}`, ev))
        .on('pointerleave', hideTip);
      const [anchor, dx, dy] = LAB[p.key];
      g.append('text').attr('class', big ? 'label-strong k-morse4 tc' : 'label').attr('x', x(p.x) + dx).attr('y', y(p.y) + dy).attr('dy', '0.35em')
        .attr('text-anchor', anchor).text(label);
    });
  });

  // ================================================================ interactive Algorithm 1 clickable steps
  (() => {
    const fig = document.getElementById('alg-morse');
    if (!fig) return;
    const steps = [...fig.querySelectorAll('.algo-line.is-step[data-step]')];
    const drawer = document.getElementById('algo-drawer');
    const panels = drawer ? [...drawer.querySelectorAll('[data-step-detail]')] : [];
    const allBtn = document.getElementById('algo-show-all');
    let active = 'rotate', showAll = false;
    function sync() {
      steps.forEach((el) => el.setAttribute('aria-expanded', String(showAll || el.dataset.step === active)));
      if (!drawer) return;
      drawer.hidden = !showAll && !active;
      panels.forEach((p) => { p.hidden = !(showAll || p.dataset.stepDetail === active); });
      if (allBtn) allBtn.textContent = showAll ? 'Show one step at a time' : 'Show all 4 steps';
    }
    steps.forEach((el) => {
      const pick = () => {
        showAll = false;
        active = el.dataset.step;
        sync();
      };
      const toggle = () => {
        showAll = false;
        active = active === el.dataset.step ? null : el.dataset.step;
        sync();
      };
      el.addEventListener('pointerenter', (ev) => {
        if (ev.pointerType !== 'touch') pick();
      });
      el.addEventListener('click', toggle);
      el.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); toggle(); }
      });
    });
    if (allBtn) {
      allBtn.addEventListener('pointerenter', (ev) => {
        if (ev.pointerType !== 'touch' && !showAll) { showAll = true; sync(); }
      });
      allBtn.addEventListener('click', () => {
        showAll = !showAll;
        if (!showAll && !active) active = 'rotate';
        sync();
      });
    }
    sync();
  })();

  // ================================================================ interactive glossary (mouseover + touch tap + keyboard focus)
  (() => {
    let openGloss = null;
    document.querySelectorAll('abbr.gloss[data-def]').forEach((el) => {
      if (!el.hasAttribute('tabindex')) el.tabIndex = 0;
      const show = (ev) => {
        openGloss = el;
        const term = el.dataset.term || el.textContent.trim();
        const html = `<div class="g-term">${term}</div><div class="g-def">${el.dataset.def}</div>`;
        if (ev && ev.clientX != null && ev.pointerType !== 'touch') {
          showTip(html, ev);
        } else {
          const r = el.getBoundingClientRect();
          showTip(html, { clientX: Math.max(12, Math.min(r.left, window.innerWidth - 260)), clientY: r.bottom + 8 });
        }
      };
      el.addEventListener('pointerenter', (ev) => { if (ev.pointerType !== 'touch') show(ev); });
      el.addEventListener('pointermove', (ev) => { if (ev.pointerType !== 'touch') show(ev); });
      el.addEventListener('pointerleave', (ev) => { if (ev.pointerType !== 'touch') { openGloss = null; hideTip(); } });
      el.addEventListener('click', (ev) => {
        ev.stopPropagation();
        if (openGloss === el) { openGloss = null; hideTip(); } else { show(null); }
      });
      el.addEventListener('focus', () => show(null));
      el.addEventListener('blur', () => { openGloss = null; hideTip(); });
    });
    document.addEventListener('click', () => { if (openGloss) { openGloss = null; hideTip(); } });
  })();

  // ================================================================ animation and illustration modules (anim/*.js)
  document.querySelectorAll('[data-viz]').forEach((el) => {
    const mount = window.MorseViz && window.MorseViz[el.dataset.viz];
    if (!mount) return;
    try { mount(el); } catch (err) { console.error(`MorseViz.${el.dataset.viz}`, err); }
  });

  // ================================================================ figure and table numbers + automatic in-text refs
  (() => {
    let nf = 0, nt = 0;
    const labels = new Map();
    const mark = (el, word, n) => {
      if (!el || el.querySelector('.fig-no')) return;
      el.insertAdjacentHTML('afterbegin', `<span class="fig-no">${word} ${n}</span>`);
    };
    document.querySelectorAll('.page > figure, .page > .table-wrap').forEach((el) => {
      if (el.classList.contains('algo-fig')) {
        if (el.id) labels.set(el.id, 'Algorithm 1');
        return;
      }
      const isTable = el.dataset.kind === 'table' || el.matches('.table-wrap')
        || (el.querySelector('table') && !el.querySelector('.chart, .viz, .diagram'));
      const title = el.querySelector('.fig-head .fig-title, .table-head .table-title, table > caption');
      if (!title) return;
      const word = isTable ? 'Table' : 'Figure';
      const n = isTable ? ++nt : ++nf;
      mark(title, word, n);
      if (el.id) labels.set(el.id, `${word} ${n}`);
    });
    document.querySelectorAll('a.figref[href^="#"]').forEach((a) => {
      const id = a.getAttribute('href').slice(1);
      const lab = labels.get(id);
      if (lab) a.textContent = lab;
    });
  })();

  // ================================================================ citations: number by first use, order the list to match
  (() => {
    const cites = [...document.querySelectorAll('a.cite')];
    const order = [];
    cites.forEach((a) => { const id = a.getAttribute('href').slice(1); if (!order.includes(id)) order.push(id); });
    const list = document.getElementById('refs');
    if (list) order.forEach((id) => { const li = document.getElementById(id); if (li && li.parentNode === list) list.appendChild(li); });
    const items = list ? [...list.children] : [];
    if (list) items.filter((li) => !order.includes(li.id)).forEach((li) => list.appendChild(li));
    const num = new Map((list ? [...list.children] : []).map((li, k) => [li.id, k + 1]));
    cites.forEach((a) => { const n = num.get(a.getAttribute('href').slice(1)); a.textContent = n ? `[${n}]` : '[?]'; });
  })();

  // ================================================================ contents rail: highlight the section in view
  (() => {
    const links = [...document.querySelectorAll('.toc a')];
    const map = new Map(links.map((a) => [a.getAttribute('href').slice(1), a]));
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) { links.forEach((a) => a.classList.remove('on')); const a = map.get(e.target.id); if (a) a.classList.add('on'); }
      });
    }, { rootMargin: '-30% 0px -60% 0px' });
    map.forEach((a, id) => { const el = document.getElementById(id); if (el) io.observe(el); });
  })();

  // ================================================================ copy BibTeX button
  (() => {
    const btn = document.getElementById('copy-bibtex'), code = document.getElementById('bibtex-code');
    if (!btn || !code || !navigator.clipboard) return;
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent.trim());
        btn.textContent = 'Copied'; btn.classList.add('ok');
        setTimeout(() => { btn.textContent = 'Copy BibTeX'; btn.classList.remove('ok'); }, 1800);
      } catch (e) {}
    });
  })();
})();
