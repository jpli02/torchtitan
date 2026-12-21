window.cp = window.cp || {};

// ---------- formatting and lookup ----------
// half up with a small tolerance, so that the same mean computed along two routes prints the same digits
cp.fixed = (x, d) => (Math.round(Math.abs(x) * Math.pow(10, d) + 1e-6) / Math.pow(10, d)).toFixed(d);
cp.fmt = function (v, f) {
  if (v === null || v === undefined || v === '') return '—';
  const x = +v;
  if (f && isNaN(x)) return String(v);
  switch (f) {
    case 'pct2': return (x < 0 ? '-' : '') + cp.fixed(x, 2) + '%';
    case 'pct0': return x.toFixed(0) + '%';
    case 'g1': return String(+x.toFixed(1));
    case 'sig': return String(+x.toPrecision(3));
    case 'pts': return (x > 0 ? '+' : x < 0 ? '-' : '') + cp.fixed(x, 2);
    case 'num1': return x.toFixed(1);
    case 'num2': return x.toFixed(2);
    case 'int': return String(Math.round(x));
    case 'usd': return '$' + x.toFixed(4);
    case 'usd2': return '$' + x.toFixed(2);
    case 'usd3': return '$' + x.toFixed(3);
    case 'tok': return d3.format(',')(Math.round(x));
    case 'p': return x < 0.001 ? '< 0.001' : x.toFixed(3);
    default: return String(v);
  }
};
cp.find = function (rows, where) {
  if (!where) return rows[0];
  const conds = where.split('&').map(function (c) {
    const i = c.indexOf('=');
    return [decodeURIComponent(c.slice(0, i)), decodeURIComponent(c.slice(i + 1))];
  });
  return rows.find((r) => conds.every(([k, v]) => String(r[k]) === v));
};
cp.failText = function (d) { return d.status === 'error' ? 'This part could not load.' : '—'; };
cp.mean = function (a) { return a.length ? a.reduce((s, x) => s + x, 0) / a.length : null; };
// legend whose entries flow left to right and wrap before xMax; returns the y below it
cp.legend = function (svg, items, x0, y0, xMax) {
  let x = x0, y = y0;
  items.forEach(function (it) {
    const t = svg.append('text').attr('class', 'cp-svgtext').text(it.name);
    const w = t.node().getComputedTextLength() || 12 * it.name.length;
    if (x > x0 && x + 18 + w > xMax) { x = x0; y += 20; }
    if (it.kind === 'line') {
      svg.append('line').attr('x1', x).attr('x2', x + 14).attr('y1', y).attr('y2', y).style('stroke', it.color).attr('stroke-width', 2)
        .attr('stroke-dasharray', it.dash || null);
      if (it.shape) svg.append('path').attr('transform', 'translate(' + (x + 7) + ',' + y + ')').attr('d', d3.symbol(it.shape, 46)())
        .style('fill', it.color).style('stroke', 'var(--color-panel)').attr('stroke-width', 1);
    } else {
      svg.append('rect').attr('x', x).attr('y', y - 5).attr('width', 12).attr('height', 10).attr('rx', 2).style('fill', it.color);
    }
    t.attr('x', x + 18).attr('y', y + 4);
    x += 18 + w + 20;
  });
  return y + 12;
};

// ---------- values worked out from the data ----------
// The report's one GP-hedge baseline (user, 2026-12-06: "Merge GP-hedge baselines，一个就够"): the GP that starts from the
// ResNet-18 recipe, the strongest of the three run on the locked seeds. The earlier settings ran only gp10 (n_initial 10).
cp.GP_BASE = 'gp_warm';
// LLM optimizers of the locked run in display order, and each series' fixed colour slot (colour follows the entity)
cp.LLM_ARMS = ['llm_informed', 'llm_deepseek', 'llm_glm', 'llm_minimax', 'llm_kimi', 'llm_qwen9b'];
// each optimizer's colour (CSS variables in the page's style: a light and a dark step of one hue, GP-hedge neutral) and
// marker shape, so that lines lying on top of each other can still be told apart (user, 2026-12-14)
cp.SERIES = { llm_informed: 'luna', llm_blackbox: 'luna', llm_deepseek: 'deepseek', llm_glm: 'glm', llm_minimax: 'minimax', llm_kimi: 'kimi',
  llm_qwen9b: 'qwen', gp_warm: 'gp', gp10: 'gp', gp5: 'gp' };
cp.color = (id) => 'var(--cp-' + (cp.SERIES[id] || 'gp') + ')';
cp.SHAPE = { llm_informed: d3.symbolCircle, llm_deepseek: d3.symbolSquare, llm_glm: d3.symbolDiamond, llm_minimax: d3.symbolTriangle,
  llm_kimi: d3.symbolStar, llm_qwen9b: d3.symbolWye, gp_warm: d3.symbolCross };
dash.calc('settings_summary', {
  inputs: ['runs'],
  title: 'Mean best accuracy and paired lead per setting',
  description: 'For each setting: the mean over seeds of the best accuracy of GP-hedge, the black-box LLM and the informed LLM (gpt-6-luna); the highest GP-hedge seed; and the mean difference LLM minus GP-hedge on the same seeds, with the number of seeds the LLM wins. GP-hedge is the one that starts from the ResNet-18 recipe where it was run (the locked setting) and n_initial 10 elsewhere.',
  fn: (runs) => {
    const order = [], by = {};
    runs.forEach(function (r) {
      if (!by[r.setting_id]) { by[r.setting_id] = { setting: r.setting, arms: {} }; order.push(r.setting_id); }
      (by[r.setting_id].arms[r.arm_id] = by[r.setting_id].arms[r.arm_id] || {})[r.seed] = +r.best_pct;
    });
    const paired = function (a, b) {
      if (!a || !b) return null;
      const d = Object.keys(a).filter((s) => s in b).map((s) => a[s] - b[s]);
      return d.length ? { n: d.length, mean: cp.mean(d), wins: d.filter((x) => x > 0).length } : null;
    };
    return order.map(function (id) {
      const A = by[id].arms, gpId = A[cp.GP_BASE] ? cp.GP_BASE : 'gp10', gp = A[gpId] || {}, gpv = Object.values(gp);
      const inf = paired(A.llm_informed, gp), bb = paired(A.llm_blackbox, gp);
      return {
        setting_id: id, setting: by[id].setting, gp_id: gpId, n_seeds: gpv.length, gp_mean: cp.mean(gpv),
        gp_max: gpv.length ? Math.max(...gpv) : null,
        blackbox_mean: A.llm_blackbox ? cp.mean(Object.values(A.llm_blackbox)) : null,
        informed_mean: A.llm_informed ? cp.mean(Object.values(A.llm_informed)) : null,
        lead_informed: inf ? inf.mean : null, wins_informed: inf ? inf.wins : null, pairs_informed: inf ? inf.n : null,
        lead_blackbox: bb ? bb.mean : null, wins_blackbox: bb ? bb.wins : null
      };
    });
  }
});

dash.calc('locked_by_seed', {
  inputs: ['runs'],
  title: 'Locked CIFAR-100: best accuracy per seed',
  description: 'Best accuracy of GP-hedge and of each LLM optimizer on each seed of the locked setting (new seeds 46–53), and each LLM optimizer minus GP-hedge on that seed.',
  fn: (runs) => {
    const rows = {};
    runs.filter((r) => r.setting_id === 'c100L').forEach(function (r) {
      (rows[r.seed] = rows[r.seed] || { seed: r.seed })[r.arm_id] = +r.best_pct;
    });
    return Object.values(rows).sort((a, b) => +a.seed - +b.seed).map(function (r) {
      const gp = r[cp.GP_BASE] != null ? r[cp.GP_BASE] : null, out = Object.assign({}, r, { gp: gp });
      cp.LLM_ARMS.forEach(function (a) { out['lead_' + a] = (r[a] != null && gp != null) ? r[a] - gp : null; });
      return out;
    });
  }
});

dash.calc('locked_paired', {
  inputs: ['runs'],
  title: 'Locked CIFAR-100: each LLM optimizer minus GP-hedge',
  description: 'For each LLM optimizer of the locked setting, its mean best accuracy and its best-accuracy difference to GP-hedge (which starts from the ResNet-18 recipe) on the same seeds: mean, smallest, seeds won, seeds with a lead of at least 3 percentage points, the two-sided exact sign-test p value and the paired t statistic; and its mean difference to gpt-6-luna with the seeds won against it.',
  fn: (runs) => {
    const TARGET = 3; // the 3-point lead the person asked for
    const L = runs.filter((r) => r.setting_id === 'c100L'), by = {}, label = {};
    L.forEach(function (r) { (by[r.arm_id] = by[r.arm_id] || {})[r.seed] = +r.best_pct; label[r.arm_id] = r.arm; });
    const base = by[cp.GP_BASE];
    if (!base) return [];
    const choose = function (n, k) { let c = 1; for (let i = 1; i <= k; i++) c = c * (n - k + i) / i; return c; };
    const luna = by.llm_informed || {};
    return cp.LLM_ARMS.filter((a) => by[a]).map(function (a) {
      const dl = a === 'llm_informed' ? [] : Object.keys(by[a]).filter((s) => s in luna).map((s) => by[a][s] - luna[s]);
      const seeds = Object.keys(by[a]).filter((s) => s in base);
      const d = seeds.map((s) => by[a][s] - base[s]), n = d.length, m = cp.mean(d);
      const sd = n > 1 ? Math.sqrt(d.reduce((s, x) => s + (x - m) * (x - m), 0) / (n - 1)) : null;
      const wins = d.filter((x) => x > 0).length, losses = d.filter((x) => x < 0).length, k = Math.min(wins, losses);
      let tail = 0; for (let i = 0; i <= k; i++) tail += choose(wins + losses, i);
      return {
        arm_id: a, arm: label[a], n: n, mean: cp.mean(seeds.map((s) => by[a][s])), baseline_mean: cp.mean(seeds.map((s) => base[s])),
        mean_diff: m, min_diff: Math.min(...d), max_diff: Math.max(...d), wins: wins, ge3: d.filter((x) => x >= TARGET).length,
        sign_p: Math.min(1, 2 * tail / Math.pow(2, wins + losses)), paired_t: sd ? m / (sd / Math.sqrt(n)) : null,
        lead_luna: dl.length ? cp.mean(dl) : null, wins_luna: dl.length ? dl.filter((x) => x > 0).length : null
      };
    });
  }
});

dash.calc('gp_variants', {
  inputs: ['runs'],
  title: 'Locked CIFAR-100: the three GP-hedge set-ups that were run',
  description: 'For the GP-hedge baseline (starts from the ResNet-18 recipe) and the two plainer set-ups run on the same seeds (n_initial 10: all 10 points from the grid; n_initial 5: 5 grid points, then 5 GP picks): mean best accuracy, on how many seeds the informed gpt-6-luna beat it, and on how many seeds its best evaluation was the ResNet-18 recipe, a grid point or a point the GP chose itself.',
  fn: (runs) => {
    const N_INIT = { gp_warm: 5, gp10: 10, gp5: 5 }; // design points before the GP picks; the warm start's include the recipe
    const L = runs.filter((r) => r.setting_id === 'c100L');
    const llm = {}; L.filter((r) => r.arm_id === 'llm_informed').forEach((r) => { llm[r.seed] = +r.best_pct; });
    return Object.keys(N_INIT).map(function (id) {
      const rows = L.filter((r) => r.arm_id === id);
      if (!rows.length) return null;
      const k = rows.map((r) => +r.best_k);
      const fromDefault = id === 'gp_warm' ? k.filter((x) => x === 1).length : 0;
      const fromGP = k.filter((x) => x > N_INIT[id]).length;
      return {
        baseline_id: id, label: rows[0].arm, n: rows.length, mean_best: cp.mean(rows.map((r) => +r.best_pct)),
        llm_wins: rows.filter((r) => r.seed in llm && llm[r.seed] > +r.best_pct).length,
        from_default: fromDefault, from_grid: rows.length - fromDefault - fromGP, from_gp: fromGP
      };
    }).filter(Boolean);
  }
});

// the LLMs run through OpenRouter logged the usage of every call; their model names in the price list
cp.MEASURED_MODEL = { llm_qwen9b: 'qwen3.5-9b', llm_deepseek: 'deepseek-v4.1-flash', llm_glm: 'glm-5.4', llm_minimax: 'minimax-m3.1-flash', llm_kimi: 'kimi-k3.1-pro' };

dash.calc('usage_summary', {
  inputs: ['usage'],
  title: 'Measured LLM usage per trajectory (OpenRouter arms)',
  description: 'For each LLM run through OpenRouter on the locked setting: finished trajectories, mean calls, input, output and reasoning tokens and minutes spent waiting for the API per trajectory, and how often an unparsable reply was repaired (invalid JSON escapes escaped) or asked again, summed over its trajectories.',
  fn: (usage) => {
    const by = {};
    usage.forEach((u) => { (by[u.arm_id] = by[u.arm_id] || []).push(u); });
    return Object.keys(by).map(function (a) {
      const rows = by[a], avg = (f) => cp.mean(rows.map((u) => +u[f]));
      return {
        arm_id: a, arm: rows[0].arm, n: rows.length, calls: avg('calls'), tok_in: avg('prompt_tokens'), tok_out: avg('completion_tokens'),
        reasoning: avg('reasoning_tokens'), llm_minutes: avg('llm_seconds') / 60,
        repairs: rows.reduce((s, u) => s + +u.repairs, 0), reasks: rows.reduce((s, u) => s + +u.reasks, 0)
      };
    });
  }
});

dash.calc('usage_table', {
  inputs: ['usage', 'prices'],
  title: 'Measured usage and cost per run (LLMs through OpenRouter)',
  description: 'For each LLM run through OpenRouter on the locked CIFAR-100 seeds, per 10-evaluation run on average: API calls, input, output and reasoning tokens, minutes waiting for the API, and cost at the list price.',
  fn: (usage, prices) => {
    const price = {}, by = {};
    prices.forEach((p) => { price[p.model] = p; });
    usage.forEach((u) => { (by[u.arm_id] = by[u.arm_id] || []).push(u); });
    return cp.LLM_ARMS.filter((a) => by[a]).map(function (a) {
      const rows = by[a], avg = (f) => cp.mean(rows.map((u) => +u[f])), p = price[cp.MEASURED_MODEL[a]];
      const tin = avg('prompt_tokens'), tout = avg('completion_tokens');
      return { arm_id: a, arm: rows[0].arm, calls: avg('calls'), tok_in: tin, tok_out: tout, reasoning: avg('reasoning_tokens'),
        llm_minutes: avg('llm_seconds') / 60, price_in: p ? +p.usd_per_m_input : null, price_out: p ? +p.usd_per_m_output : null,
        usd: p ? tin * +p.usd_per_m_input / 1e6 + tout * +p.usd_per_m_output / 1e6 : null };
    });
  }
});

dash.calc('usage_totals', {
  inputs: ['usage'],
  title: 'Replies that could not be read at first',
  description: 'Over all finished runs through OpenRouter: how many replies had broken characters escaped or were asked again, for Qwen3.5-9B and for the other models together.',
  fn: (usage) => ['llm_qwen9b', 'others'].map(function (key) {
    const rows = usage.filter((u) => (key === 'others') !== (u.arm_id === 'llm_qwen9b'));
    return { key: key, runs: rows.length, repairs: rows.reduce((s, u) => s + +u.repairs, 0), reasks: rows.reduce((s, u) => s + +u.reasks, 0) };
  })
});

dash.calc('budget', {
  inputs: ['wallclock', 'tokens', 'prices', 'usage'],
  title: 'Budget of one trajectory per optimizer',
  description: 'GPU-minutes = median wall-clock per trajectory / jobs sharing the GPU (2.5 where it was 2-3). An LLM makes 10 calls per trajectory: for gpt-6-luna and gpt-6.2-sol, input tokens = 10 x the mean of the measured first and tenth call inputs and output tokens = 10 x the measured mean output, from replayed prompts; for the LLMs run through OpenRouter, the mean usage logged over their own trajectories. Cost at OpenRouter list prices. CIFAR-10 with 11 knobs uses the CIFAR-100 token measurements; gpt-6.2-sol uses gpt-6-luna 3-knob token measurements.',
  fn: (wallclock, tokens, prices, usage) => {
    const EVALS = 10; // evaluations per trajectory in every run
    const price = {}; prices.forEach((p) => { price[p.model] = p; });
    const groups = {};
    tokens.forEach(function (t) {
      const g = groups[t.sample] = groups[t.sample] || { first: [], last: [], out: [] };
      if (+t.iteration === 1) g.first.push(+t.prompt_tokens);
      if (+t.iteration === EVALS) g.last.push(+t.prompt_tokens);
      g.out.push(+t.completion_tokens);
    });
    const perTrajectory = function (sample) {
      const g = groups[sample];
      return g ? { tok_in: EVALS * (cp.mean(g.first) + cp.mean(g.last)) / 2, tok_out: EVALS * cp.mean(g.out) } : null;
    };
    // which measured prompts and which model stand for each LLM optimizer
    const PLAN = {
      'c100|llm_informed': ['CIFAR-100 11 knobs, informed', 'gpt-6-luna'],
      'c100|llm_blackbox': ['CIFAR-100 11 knobs, shipped prompt', 'gpt-6-luna'],
      's11|llm_informed': ['CIFAR-100 11 knobs, informed', 'gpt-6-luna'],
      's11|llm_blackbox': ['CIFAR-100 11 knobs, shipped prompt', 'gpt-6-luna'],
      's3|llm_blackbox': ['CIFAR-10 3 knobs, shipped prompt', 'gpt-6-luna'],
      's3|llm_sol62': ['CIFAR-10 3 knobs, shipped prompt', 'gpt-6.2-sol']
    };
    const SETTING_ORDER = { c100: 0, s11: 1, s3: 2 };
    // CIFAR-100 keeps only the report's GP-hedge baseline; the CIFAR-10 settings ran only n_initial 10
    const measured = function (armId) {
      const rows = (usage || []).filter((u) => u.arm_id === armId);
      return rows.length ? { tok_in: cp.mean(rows.map((u) => +u.prompt_tokens)), tok_out: cp.mean(rows.map((u) => +u.completion_tokens)),
        calls: cp.mean(rows.map((u) => +u.calls)) } : null;
    };
    return wallclock.filter((w) => w.setting_id !== 'c100' || w.arm_id.indexOf('gp') !== 0 || w.arm_id === cp.GP_BASE).map(function (w) {
      const isLLM = w.arm_id.indexOf('llm') === 0, plan = PLAN[w.key];
      const ms = cp.MEASURED_MODEL[w.arm_id] ? measured(w.arm_id) : null;
      const tk = ms || (plan ? perTrajectory(plan[0]) : null);
      const pr = ms ? price[cp.MEASURED_MODEL[w.arm_id]] : (plan ? price[plan[1]] : null);
      return {
        key: w.key, setting_id: w.setting_id, setting: w.setting, arm: w.arm, n_trajectories: +w.n_trajectories,
        wall_min_median: +w.wall_min_median, jobs_per_gpu: w.jobs_per_gpu, gpu_min: +w.wall_min_median / +w.jobs_num,
        llm_calls: isLLM ? (ms ? ms.calls : EVALS) : 0, tok_in: tk ? tk.tok_in : (isLLM ? null : 0), tok_out: tk ? tk.tok_out : (isLLM ? null : 0),
        usd: (tk && pr) ? tk.tok_in * pr.usd_per_m_input / 1e6 + tk.tok_out * pr.usd_per_m_output / 1e6 : (isLLM ? null : 0)
      };
    }).sort((a, b) => SETTING_ORDER[a.setting_id] - SETTING_ORDER[b.setting_id]);
  }
});

// How fast each optimizer gets there (user, 2026-12-09: "this can help us decide how many iters we want")
dash.calc('by_k', {
  inputs: ['curve', 'runs'],
  title: 'Locked CIFAR-100: best accuracy and lead over GP-hedge after k evaluations',
  description: 'For GP-hedge and each LLM optimizer of the locked run: the mean over the 8 seeds of the best accuracy after the first k evaluations (b1-b10), the LLM minus GP-hedge after k (l1-l10), the first k at which the LLM reaches GP-hedge\'s 10-evaluation result, what evaluations 6-10 add, the share of the gain from evaluation 1 to 10 reached after 5 (in %), and the median evaluation at which a seed found its best point.',
  fn: (curve, runs) => {
    const val = {}, name = {};
    curve.forEach((r) => { (val[r.arm_id] = val[r.arm_id] || {})[+r.k] = +r.mean_best_pct; name[r.arm_id] = r.arm; });
    const gp = val[cp.GP_BASE];
    if (!gp) return [];
    const bestK = {};
    runs.filter((r) => r.setting_id === 'c100L').forEach((r) => { (bestK[r.arm_id] = bestK[r.arm_id] || []).push(+r.best_k); });
    const median = function (a) {
      const s = a.slice().sort((x, y) => x - y), n = s.length;
      return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : null;
    };
    return [cp.GP_BASE].concat(cp.LLM_ARMS).filter((a) => val[a]).map(function (a) {
      const v = val[a], llm = a !== cp.GP_BASE;
      const row = { arm_id: a, arm: name[a], is_llm: llm ? 'yes' : 'no' };
      for (let k = 1; k <= 10; k++) { row['b' + k] = v[k]; row['l' + k] = llm ? v[k] - gp[k] : null; }
      let pass = null;
      if (llm) for (let k = 10; k >= 1; k--) if (v[k] >= gp[10]) pass = k;
      row.pass_gp10 = pass;
      row.gain_6_10 = v[10] - v[5];
      row.share5_pct = v[10] > v[1] ? 100 * (v[5] - v[1]) / (v[10] - v[1]) : null;
      row.best_k_median = median(bestK[a] || []);
      return row;
    });
  }
});

// ranges over the strong LLMs, the ones that beat GP-hedge on every seed of the locked run
dash.calc('strong', {
  inputs: ['runs', 'curve', 'search_stats'],
  title: 'Locked CIFAR-100: the LLMs that beat GP-hedge on every seed',
  description: 'How many LLM optimizers beat GP-hedge on all 8 seeds, and over them the smallest and largest: mean best accuracy, lead over GP-hedge after 1, 3, 5 and 10 evaluations, what evaluations 6-10 add, the first evaluation at which they reach GP-hedge\'s 10-evaluation result, settings changed per step, and width of the best network.',
  fn: (runs, curve, stats) => {
    const L = runs.filter((r) => r.setting_id === 'c100L'), by = {}, cur = {}, st = {};
    L.forEach((r) => { (by[r.arm_id] = by[r.arm_id] || {})[r.seed] = +r.best_pct; });
    curve.forEach((r) => { (cur[r.arm_id] = cur[r.arm_id] || {})[+r.k] = +r.mean_best_pct; });
    stats.forEach((r) => { st[r.arm_id] = r; });
    const gp = by[cp.GP_BASE], g = cur[cp.GP_BASE];
    if (!gp || !g) return [];
    const arms = cp.LLM_ARMS.filter((a) => by[a] && cur[a] && Object.keys(by[a]).every((s) => by[a][s] > gp[s]));
    if (!arms.length) return [];
    const out = { key: 'strong', n: arms.length, n_llms: cp.LLM_ARMS.filter((a) => by[a]).length };
    const range = function (name, f) { const v = arms.map(f).filter((x) => x != null); out[name + '_min'] = Math.min(...v); out[name + '_max'] = Math.max(...v); };
    range('mean', (a) => cp.mean(Object.values(by[a])));
    [1, 3, 5, 10].forEach((k) => range('lead' + k, (a) => cur[a][k] - g[k]));
    range('late', (a) => cur[a][10] - cur[a][5]);
    range('pass', (a) => { for (let k = 1; k <= 10; k++) if (cur[a][k] >= g[10]) return k; return null; });
    range('changed', (a) => st[a] ? +st[a].knobs_changed_mean : null);
    range('width', (a) => st[a] ? +st[a].best_width_mean : null);
    return [out];
  }
});

// the runs generated as training data on seeds 54-70 (user, 2026-12-17 and 2026-12-19)
dash.calc('datagen_summary', {
  inputs: ['datagen', 'runs'],
  title: 'Generated runs: accuracy, time and money per model',
  description: 'For each LLM over its generated runs (seeds 54-70): number of runs, mean best accuracy with the lowest and highest run, the mean over the 8 comparison seeds and over all 25 seeds, median minutes per run, mean GPU minutes per run (its time on the card divided between our runs sharing it), and the API cost per run and in total at the list price; best model first, then the totals of all runs.',
  fn: (datagen, runs) => {
    const old = {}, by = {};
    runs.filter((r) => r.setting_id === 'c100L').forEach((r) => { (old[r.arm_id] = old[r.arm_id] || []).push(+r.best_pct); });
    datagen.forEach((r) => { (by[r.arm_id] = by[r.arm_id] || []).push(r); });
    const sum = (a) => a.reduce((s, x) => s + x, 0);
    const median = function (a) { const s = a.slice().sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
    const rows = cp.LLM_ARMS.filter((a) => by[a]).map(function (a) {
      const v = by[a], b = v.map((r) => +r.best_pct), o = old[a] || [];
      return { arm_id: a, arm: String(v[0].arm).replace(/, informed$/, ''), n: v.length, mean_new: cp.mean(b),
        range: Math.min(...b).toFixed(2) + '–' + Math.max(...b).toFixed(2) + '%', mean_old: o.length ? cp.mean(o) : null,
        mean_all: cp.mean(b.concat(o)), wall_median: median(v.map((r) => +r.wall_min)), gpu_min: cp.mean(v.map((r) => +r.gpu_min)),
        usd_run: cp.mean(v.map((r) => +r.usd)), usd_total: sum(v.map((r) => +r.usd)) };
    }).sort((a, b) => b.mean_new - a.mean_new);
    if (!rows.length) return [];
    const all = datagen, n = all.length;
    return rows.concat([{ arm_id: 'all', arm: 'All runs', n: n, mean_new: null, range: '', mean_old: null, mean_all: null,
      wall_median: median(all.map((r) => +r.wall_min)), gpu_min: cp.mean(all.map((r) => +r.gpu_min)),
      usd_run: sum(all.map((r) => +r.usd)) / n, usd_total: sum(all.map((r) => +r.usd)) }]);
  }
});

dash.calc('datagen_paired', {
  inputs: ['datagen'],
  title: 'Generated runs: each LLM against gpt-6-luna, seed by seed',
  description: 'For each LLM other than gpt-6-luna: its mean best-accuracy difference to gpt-6-luna on the same generated seeds (54-70), the seeds where it is ahead and the number of seeds.',
  fn: (datagen) => {
    const by = {};
    datagen.forEach((r) => { (by[r.arm_id] = by[r.arm_id] || {})[r.seed] = +r.best_pct; });
    const luna = by.llm_informed || {};
    return cp.LLM_ARMS.filter((a) => by[a] && a !== 'llm_informed').map(function (a) {
      const d = Object.keys(by[a]).filter((s) => s in luna).map((s) => by[a][s] - luna[s]);
      return { arm_id: a, mean_diff: cp.mean(d), wins: d.filter((x) => x > 0).length, n: d.length };
    });
  }
});

dash.calc('datagen_total', {
  inputs: ['datagen', 'datagen_meta'],
  title: 'Generated runs: total time and money',
  description: 'All generated runs together: number of runs, GPU hours (each run counted for its share of the card), API cost at list prices, what OpenRouter actually billed (its usage counter before and after), the total with gpt-6-luna\'s estimated OpenAI cost, how much the bill exceeds the list-price sum (%), and the elapsed hours, GPUs used and minutes of the one rerun.',
  fn: (datagen, meta) => {
    const m = meta[0];
    if (!datagen.length || !m) return [];
    const usd = (f) => datagen.filter(f).reduce((s, r) => s + +r.usd, 0);
    const listed = usd((r) => r.measured === 'yes'), luna = usd((r) => r.measured === 'no'), billed = +m.openrouter_billed_usd;
    return [{ key: 'all', n: datagen.length, gpu_h: datagen.reduce((s, r) => s + +r.gpu_min, 0) / 60, list_usd: listed + luna,
      billed_usd: billed, total_usd: billed + luna, over_list_pct: 100 * (billed / listed - 1),
      elapsed_hours: +m.elapsed_hours, cards: +m.cards, rerun_minutes: +m.rerun_minutes }];
  }
});

dash.calc('pilot_summary', {
  inputs: ['pilot'],
  title: 'Minutes per 10-epoch evaluation alone on a GPU',
  description: 'Smallest and largest minutes per evaluation among the pilot configurations trained for 10 epochs (all of width 64 or less).',
  fn: (pilot) => {
    const ten = pilot.filter((r) => +r.epochs === 10).map((r) => +r.minutes);
    return ten.length ? [{ key: '10', n: ten.length, min_minutes: Math.min(...ten), max_minutes: Math.max(...ten) }] : [];
  }
});

// ---------- numbers and tables ----------
dash.draw('val', function (el) {
  const d = dash.data(el.getAttribute('data-source'));
  if (d.status !== 'ok') { el.textContent = '—'; return; }
  const row = cp.find(d.data || [], el.getAttribute('data-where'));
  el.textContent = row ? cp.fmt(row[el.getAttribute('data-field')], el.getAttribute('data-fmt')) : '—';
});

dash.draw('rows', function (tbody) {
  const table = tbody.closest('table');
  const d = dash.data(table.getAttribute('data-source'));
  const ths = Array.from(table.querySelectorAll('thead th'));
  if (d.status !== 'ok') {
    const tr = document.createElement('tr'), td = document.createElement('td');
    td.colSpan = ths.length;
    td.textContent = d.status === 'error' ? 'This table could not load.' : 'Loading…';
    tr.appendChild(td);
    tbody.replaceChildren(tr);
    return;
  }
  const key = table.getAttribute('data-row-key'), filt = tbody.getAttribute('data-filter');
  let rows = d.data || [];
  if (filt) { const i = filt.indexOf('='); const k = filt.slice(0, i), v = filt.slice(i + 1); rows = rows.filter((r) => String(r[k]) === v); }
  tbody.replaceChildren(...rows.map(function (r) {
    const tr = document.createElement('tr');
    tr.setAttribute('data-key', encodeURIComponent(String(r[key])));
    ths.forEach(function (th) {
      const td = document.createElement('td');
      if (th.classList.contains('n')) td.className = 'n';
      td.textContent = cp.fmt(r[th.getAttribute('data-field')], th.getAttribute('data-fmt'));
      tr.appendChild(td);
    });
    return tr;
  }));
});

// ---------- best accuracy after k evaluations, locked CIFAR-100 run ----------
dash.draw('curveChart', function (el) {
  const d = dash.data('curve');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const ORDER = cp.LLM_ARMS.concat([cp.GP_BASE]);
  const series = ORDER.map(function (id) {
    const rows = d.data.filter((r) => r.arm_id === id).sort((a, b) => +a.k - +b.k);
    const name = rows.length ? rows[0].arm : id;
    return { id: id, color: cp.color(id), shape: cp.SHAPE[id] || d3.symbolCircle, name: name, short: String(name).replace(/, informed$/, ''),
      pts: rows.map((r) => ({ k: +r.k, y: +r.mean_best_pct, r: r })) };
  }).filter((s) => s.pts.length);
  if (!series.length) { el.textContent = '—'; return; }
  const W = Math.max(280, el.clientWidth || 520), H = W < 520 ? 420 : 440, ends = W >= 640;
  const svg = d3.select(el).append('svg').attr('viewBox', '0 0 ' + W + ' ' + H).attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Best accuracy after k evaluations for GP-hedge and the LLM optimizers of the locked CIFAR-100 run, mean of 8 seeds');
  const legBottom = cp.legend(svg, series.map((s) => ({ name: s.name, color: s.color, kind: 'line', shape: s.shape })), 8, 12, W - 8);
  // on a wide chart each line is named at its end; the widest name sets the right margin
  let lw = 0;
  if (ends) {
    const probe = svg.append('text').attr('class', 'cp-svgtext');
    series.forEach(function (s) { probe.text(s.short); lw = Math.max(lw, probe.node().getComputedTextLength() || 7 * s.short.length); });
    probe.remove();
  }
  const m = { t: legBottom + 16, r: ends ? lw + 44 : 16, b: 36, l: 48 };
  const ys = series.flatMap((s) => s.pts.map((p) => p.y));
  const x = d3.scaleLinear().domain([1, 10]).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([Math.floor(d3.min(ys)), Math.ceil(d3.max(ys))]).range([H - m.b, m.t]);
  svg.append('g').selectAll('line').data(y.ticks(7)).join('line').attr('class', 'cp-gridline')
    .attr('x1', m.l).attr('x2', W - m.r).attr('y1', (t) => y(t)).attr('y2', (t) => y(t));
  svg.append('g').attr('class', 'cp-axis').attr('transform', 'translate(0,' + (H - m.b) + ')')
    .call(d3.axisBottom(x).tickValues(W < 420 ? [1, 4, 7, 10] : d3.range(1, 11)).tickFormat(d3.format('d')).tickSizeOuter(0));
  svg.append('g').attr('class', 'cp-axis').attr('transform', 'translate(' + m.l + ',0)')
    .call(d3.axisLeft(y).ticks(5).tickFormat((t) => t + '%').tickSizeOuter(0));
  svg.append('text').attr('class', 'cp-svgmuted').attr('x', (m.l + W - m.r) / 2).attr('y', H - 4).attr('text-anchor', 'middle').text('evaluations k');
  const tip = d3.select(el).append('div').attr('class', 'cp-tip').attr('hidden', '');
  series.forEach(function (s) {
    svg.append('path').datum(s.pts).attr('fill', 'none').style('stroke', s.color).attr('stroke-width', 2)
      .attr('d', d3.line().x((p) => x(p.k)).y((p) => y(p.y)));
    svg.append('g').selectAll('path').data(s.pts).join('path')
      .attr('transform', (p) => 'translate(' + x(p.k) + ',' + y(p.y) + ')').attr('d', d3.symbol(s.shape, 64)())
      .style('fill', s.color).style('stroke', 'var(--color-panel)').attr('stroke-width', 1.5)
      .attr('data-source', 'curve').attr('data-field', 'mean_best_pct').attr('data-where', (p) => 'key=' + p.r.key)
      .on('pointerenter', function (ev, p) {
        tip.attr('hidden', null).text(s.name + ': best of the first ' + p.k + ', ' + cp.fmt(p.y, 'pct2'));
        const bx = el.getBoundingClientRect();
        tip.style('left', Math.min(ev.clientX - bx.left + 12, bx.width - 200) + 'px').style('top', Math.max(0, ev.clientY - bx.top - 40) + 'px');
      })
      .on('pointerleave', function () { tip.attr('hidden', ''); });
  });
  if (!ends) return;
  // names at the line ends, in value order, pushed apart until they no longer overlap and joined to their line by a leader
  const xe = x(10), GAP = 15, top = m.t + 4, bottom = H - m.b - 4;
  const lab = series.map((s) => ({ s: s, y0: y(s.pts[s.pts.length - 1].y) })).sort((a, b) => a.y0 - b.y0);
  lab.forEach((o) => { o.y = o.y0; });
  for (let pass = 0; pass < 200; pass++) {
    let moved = false;
    for (let i = 1; i < lab.length; i++) {
      const over = GAP - (lab[i].y - lab[i - 1].y);
      if (over > 0.01) { lab[i - 1].y -= over / 2; lab[i].y += over / 2; moved = true; }
    }
    lab.forEach((o) => { o.y = Math.min(bottom, Math.max(top, o.y)); });
    if (!moved) break;
  }
  lab.forEach(function (o) {
    svg.append('path').attr('fill', 'none').style('stroke', o.s.color).attr('stroke-width', 1)
      .attr('d', 'M' + (xe + 7) + ',' + o.y0 + 'L' + (xe + 16) + ',' + o.y + 'L' + (xe + 21) + ',' + o.y);
    svg.append('path').attr('transform', 'translate(' + (xe + 28) + ',' + o.y + ')').attr('d', d3.symbol(o.s.shape, 46)()).style('fill', o.s.color);
    svg.append('text').attr('class', 'cp-svgtext').attr('x', xe + 37).attr('y', o.y + 4).text(o.s.short);
  });
});

// ---------- lead of each LLM over GP-hedge, every setting tried ----------
dash.draw('leadChart', function (el) {
  const d = dash.data('settings_summary');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const rows = d.data || [];
  if (!rows.length) { el.textContent = '—'; return; }
  const W = Math.max(280, el.clientWidth || 600), rowH = 62;
  const svg = d3.select(el).append('svg').attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Mean lead of the informed and the black-box LLM over GP-hedge in every setting, in percentage points');
  const C = [cp.color('llm_informed'), 'color-mix(in oklab, ' + cp.color('llm_blackbox') + ' 55%, var(--color-panel))'];
  const legBottom = cp.legend(svg, [{ name: 'LLM informed − GP-hedge', color: C[0] }, { name: 'LLM black-box − GP-hedge', color: C[1] }], 8, 12, W - 8);
  const m = { t: legBottom + 10, r: 60, b: 28, l: 8 };
  const H = m.t + rows.length * rowH + m.b;
  svg.attr('viewBox', '0 0 ' + W + ' ' + H);
  const vals = rows.flatMap((r) => [r.lead_informed, r.lead_blackbox]).filter((v) => v != null);
  const x = d3.scaleLinear().domain([Math.min(0, d3.min(vals)) - 0.5, Math.max(0, d3.max(vals)) + 0.5]).range([m.l + 44, W - m.r]);
  svg.append('g').selectAll('line').data(x.ticks(5)).join('line').attr('class', 'cp-gridline')
    .attr('x1', (t) => x(t)).attr('x2', (t) => x(t)).attr('y1', m.t).attr('y2', H - m.b);
  svg.append('g').attr('class', 'cp-axis').attr('transform', 'translate(0,' + (H - m.b) + ')')
    .call(d3.axisBottom(x).ticks(5).tickFormat((t) => (t > 0 ? '+' : '') + t).tickSizeOuter(0));
  svg.append('line').attr('x1', x(0)).attr('x2', x(0)).attr('y1', m.t).attr('y2', H - m.b).style('stroke', 'var(--cds-chart-reference)');
  rows.forEach(function (r, i) {
    const y0 = m.t + i * rowH;
    const lab = svg.append('text').attr('class', 'cp-svgtext').attr('x', m.l).attr('y', y0 + 14).text(r.setting)
      .attr('data-source', 'settings_summary').attr('data-field', 'setting').attr('data-where', 'setting_id=' + r.setting_id);
    // a narrow chart gets the compact spelling of the same setting name, so the edge never cuts it
    if ((lab.node().getComputedTextLength() || 0) > W - m.l - 8) lab.text(String(r.setting).replace('CIFAR-', 'C').replace(/ · /g, '·'));
    [['lead_informed', 0], ['lead_blackbox', 1]].forEach(function ([field, j]) {
      const v = r[field];
      const yy = y0 + 22 + j * 16;
      if (v == null) {
        svg.append('text').attr('class', 'cp-svgmuted').attr('x', x(0) + 6).attr('y', yy + 10).text('not run');
        return;
      }
      const a = x(Math.min(0, v)), b = x(Math.max(0, v));
      svg.append('rect').attr('x', a).attr('y', yy).attr('width', Math.max(1, b - a)).attr('height', 12).attr('rx', 2).style('fill', C[j])
        .attr('data-source', 'settings_summary').attr('data-field', field).attr('data-where', 'setting_id=' + r.setting_id);
      svg.append('text').attr('class', 'cp-svgtext').attr('x', v >= 0 ? b + 6 : a - 6).attr('y', yy + 10)
        .attr('text-anchor', v >= 0 ? 'start' : 'end').text(cp.fmt(v, 'pts'))
        .attr('data-source', 'settings_summary').attr('data-field', field).attr('data-where', 'setting_id=' + r.setting_id);
    });
  });
});

// ---------- CIFAR-10: best accuracy after k evaluations, one panel per setting ----------
dash.draw('c10Curves', function (el) {
  const d = dash.data('curves_c10');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const rows = d.data || [];
  // colour = model, dash = prompt: gpt-6-luna informed solid, black-box dashed; GP-hedge in its own colour
  const ARMS = [{ id: 'llm_informed', color: cp.color('llm_informed'), dash: null }, { id: 'llm_blackbox', color: cp.color('llm_blackbox'), dash: '5 4' },
    { id: 'gp10', color: cp.color('gp10'), dash: null }];
  const panels = ['s3', 's8', 's11', 's11e8'].map((sid) => rows.filter((r) => r.setting_id === sid)).filter((p) => p.length);
  if (!panels.length) { el.textContent = '—'; return; }
  const W = Math.max(280, el.clientWidth || 600), cols = W >= 640 ? 2 : 1, gap = 28;
  const pw = (W - gap * (cols - 1)) / cols, ph = 230;
  const name = {}; rows.forEach((r) => { name[r.arm_id] = r.arm; });
  const svg = d3.select(el).append('svg').attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Best accuracy after k evaluations in the four CIFAR-10 settings, for GP-hedge and gpt-6-luna with the informed and the black-box prompt');
  const legBottom = cp.legend(svg, ARMS.filter((a) => name[a.id]).map((a) => ({ name: name[a.id], color: a.color, kind: 'line', dash: a.dash })), 8, 12, W - 8);
  const top = legBottom + 14, H = top + Math.ceil(panels.length / cols) * (ph + gap);
  svg.attr('viewBox', '0 0 ' + W + ' ' + H);
  const tip = d3.select(el).append('div').attr('class', 'cp-tip').attr('hidden', '');
  panels.forEach(function (p, i) {
    const g = svg.append('g').attr('transform', 'translate(' + (i % cols) * (pw + gap) + ',' + (top + Math.floor(i / cols) * (ph + gap)) + ')');
    const m = { t: 28, r: 10, b: 32, l: 46 };
    g.append('text').attr('class', 'cp-svgtext').attr('x', 0).attr('y', 14).text(p[0].setting)
      .attr('data-source', 'curves_c10').attr('data-field', 'setting').attr('data-where', 'key=' + p[0].key);
    const ys = p.map((r) => +r.mean_best_pct);
    const x = d3.scaleLinear().domain([1, 10]).range([m.l, pw - m.r]);
    const y = d3.scaleLinear().domain([d3.min(ys) - 0.2, d3.max(ys) + 0.2]).nice().range([ph - m.b, m.t]);
    g.append('g').selectAll('line').data(y.ticks(4)).join('line').attr('class', 'cp-gridline')
      .attr('x1', m.l).attr('x2', pw - m.r).attr('y1', (t) => y(t)).attr('y2', (t) => y(t));
    g.append('g').attr('class', 'cp-axis').attr('transform', 'translate(0,' + (ph - m.b) + ')')
      .call(d3.axisBottom(x).tickValues(pw < 360 ? [1, 4, 7, 10] : d3.range(1, 11)).tickFormat(d3.format('d')).tickSizeOuter(0));
    g.append('g').attr('class', 'cp-axis').attr('transform', 'translate(' + m.l + ',0)')
      .call(d3.axisLeft(y).ticks(4).tickFormat((t) => t + '%').tickSizeOuter(0));
    g.append('text').attr('class', 'cp-svgmuted').attr('x', (m.l + pw - m.r) / 2).attr('y', ph - 2).attr('text-anchor', 'middle').text('evaluations k');
    ARMS.forEach(function (a) {
      const pts = p.filter((r) => r.arm_id === a.id).sort((u, v) => +u.k - +v.k).map((r) => ({ k: +r.k, y: +r.mean_best_pct, r: r }));
      if (!pts.length) return;
      g.append('path').datum(pts).attr('fill', 'none').style('stroke', a.color).attr('stroke-width', 2).attr('stroke-dasharray', a.dash)
        .attr('d', d3.line().x((q) => x(q.k)).y((q) => y(q.y)));
      g.append('g').selectAll('circle').data(pts).join('circle')
        .attr('cx', (q) => x(q.k)).attr('cy', (q) => y(q.y)).attr('r', 3.5).style('fill', a.color).style('stroke', 'var(--color-panel)').attr('stroke-width', 1.5)
        .attr('data-source', 'curves_c10').attr('data-field', 'mean_best_pct').attr('data-where', (q) => 'key=' + q.r.key)
        .on('pointerenter', function (ev, q) {
          tip.attr('hidden', null).text(q.r.setting + ' · ' + q.r.arm + ': best of the first ' + q.k + ', ' + cp.fmt(q.y, 'pct2') + ' (mean of ' + q.r.n + ' seeds)');
          const bx = el.getBoundingClientRect();
          tip.style('left', Math.min(ev.clientX - bx.left + 12, bx.width - 220) + 'px').style('top', Math.max(0, ev.clientY - bx.top - 46) + 'px');
        })
        .on('pointerleave', function () { tip.attr('hidden', ''); });
    });
  });
});

// ---------- example trajectories of the three LLMs, one seed at a time ----------
dash.draw('trajExamples', function (el) {
  const d = dash.data('examples');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const rows = d.data || [];
  const seeds = Array.from(new Set(rows.map((r) => String(r.seed)))).sort();
  if (!seeds.length) { el.textContent = '—'; return; }
  if (!cp.trajSeed || seeds.indexOf(cp.trajSeed) < 0) cp.trajSeed = seeds[0];
  const bar = document.createElement('div'), lab = document.createElement('label'), sel = document.createElement('select');
  bar.className = 'cp-trajbar';
  lab.textContent = 'Seed ';
  seeds.forEach(function (s) { const o = document.createElement('option'); o.value = s; o.textContent = s; o.selected = s === cp.trajSeed; sel.appendChild(o); });
  lab.appendChild(sel);
  bar.appendChild(lab);
  // which models to show: the three of the first report, the three open-weight models added later, or all
  const have = cp.LLM_ARMS.filter((a) => rows.some((r) => r.arm_id === a));
  const SETS = [['gpt-6-luna, DeepSeek, Qwen3.5-9B', ['llm_informed', 'llm_deepseek', 'llm_qwen9b']], ['GLM-5.4, MiniMax M3.1-Flash, Kimi K3.1-Pro', ['llm_glm', 'llm_minimax', 'llm_kimi']]]
    .map(([n, ids]) => [n, ids.filter((a) => have.indexOf(a) >= 0)]).filter(([, ids]) => ids.length).concat([['all ' + have.length, have]]);
  cp.trajSet = SETS[Math.min(cp.trajSetIndex || 0, SETS.length - 1)][1];
  const lab2 = document.createElement('label'), sel2 = document.createElement('select');
  lab2.textContent = 'Models ';
  SETS.forEach(function ([n], i) { const o = document.createElement('option'); o.value = i; o.textContent = n; o.selected = i === (cp.trajSetIndex || 0); sel2.appendChild(o); });
  lab2.appendChild(sel2);
  bar.appendChild(lab2);
  const hint = document.createElement('span');
  hint.className = 'cp-cap';
  hint.textContent = 'The same seed means the same data order and initialisation for every optimizer. Bold rows found a new best.';
  bar.appendChild(hint);
  const holder = document.createElement('div');
  holder.className = 'cp-trajcards';
  el.append(bar, holder);
  const COLS = [['k', 'Eval', 'int', 'n'], ['network', 'Network', null, ''], ['training', 'Training', null, 'wrap'],
    ['acc_pct', 'Accuracy', 'pct2', 'n'], ['best_pct', 'Best so far', 'pct2', 'n'], ['plan', 'What the model said it would test', null, 'reason']];
  const render = function () {
    holder.replaceChildren();
    cp.trajSet.forEach(function (a) {
      const rs = rows.filter((r) => r.traj === a + '|' + cp.trajSeed).sort((u, v) => +u.k - +v.k);
      if (!rs.length) return;
      const last = rs[rs.length - 1];
      const card = document.createElement('div'), h = document.createElement('h3'), b = document.createElement('span');
      card.className = 'cp-card';
      h.textContent = rs[0].arm + ', seed ' + cp.trajSeed + ': best ';
      b.setAttribute('data-source', 'examples'); b.setAttribute('data-field', 'best_pct'); b.setAttribute('data-where', 'key=' + last.key);
      b.textContent = cp.fmt(last.best_pct, 'pct2');
      h.appendChild(b);
      const wrap = document.createElement('div'), t = document.createElement('table'), thead = document.createElement('thead'), tb = document.createElement('tbody');
      wrap.className = 'cp-tablewrap';
      t.setAttribute('data-source', 'examples'); t.setAttribute('data-row-key', 'key');
      const htr = document.createElement('tr');
      COLS.forEach(function ([f, label, , cls]) {
        const th = document.createElement('th'); th.textContent = label; th.setAttribute('data-field', f);
        if (cls === 'n') th.className = 'n';
        htr.appendChild(th);
      });
      thead.appendChild(htr);
      rs.forEach(function (r) {
        const tr = document.createElement('tr');
        tr.setAttribute('data-key', encodeURIComponent(String(r.key)));
        if (+r.acc_pct >= +r.best_pct) tr.className = 'cp-newbest';
        COLS.forEach(function ([f, , fmt, cls]) {
          const td = document.createElement('td');
          if (cls) td.className = cls;
          td.textContent = cp.fmt(r[f], fmt);
          if (f === 'plan' && r.analysis) {
            const det = document.createElement('details'), sum = document.createElement('summary'), p = document.createElement('p');
            sum.textContent = 'its reading of the results so far';
            p.textContent = r.analysis;
            det.append(sum, p);
            td.appendChild(det);
          }
          tr.appendChild(td);
        });
        tb.appendChild(tr);
      });
      t.append(thead, tb);
      wrap.appendChild(t);
      card.append(h, wrap);
      holder.appendChild(card);
    });
  };
  sel.addEventListener('change', function () { cp.trajSeed = sel.value; render(); });
  sel2.addEventListener('change', function () { cp.trajSetIndex = +sel2.value; cp.trajSet = SETS[cp.trajSetIndex][1]; render(); });
  render();
});

// ---------- one iteration in full: prompt, reasoning, reply and result of one evaluation, for each LLM ----------
dash.draw('iterExamples', function (el) {
  const d = dash.data('iterations');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const rows = d.data || [];
  const ks = Array.from(new Set(rows.map((r) => +r.k))).sort((a, b) => a - b);
  if (!ks.length) { el.textContent = '—'; return; }
  if (!cp.iterK || ks.indexOf(cp.iterK) < 0) cp.iterK = ks.indexOf(2) >= 0 ? 2 : ks[0]; // 2: DeepSeek's jump to the largest network
  const bar = document.createElement('div'), lab = document.createElement('label'), sel = document.createElement('select');
  bar.className = 'cp-trajbar';
  lab.textContent = 'Evaluation ';
  ks.forEach(function (k) { const o = document.createElement('option'); o.value = k; o.textContent = k; o.selected = k === cp.iterK; sel.appendChild(o); });
  lab.appendChild(sel);
  bar.appendChild(lab);
  const hint = document.createElement('span');
  hint.className = 'cp-cap';
  hint.textContent = 'Seed ' + rows[0].seed + '. Each step sends the model the same prompt with one more result in its history.';
  bar.appendChild(hint);
  const holder = document.createElement('div');
  holder.className = 'cp-trajcards cp-iter';
  el.append(bar, holder);
  const num = function (r, field, fmt) {
    const s = document.createElement('span');
    s.setAttribute('data-source', 'iterations'); s.setAttribute('data-field', field); s.setAttribute('data-where', 'key=' + r.key);
    s.textContent = cp.fmt(r[field], fmt);
    return s;
  };
  const block = function (title, text, extra) {
    const det = document.createElement('details'), sum = document.createElement('summary'), pre = document.createElement('pre');
    sum.append(title);
    if (extra) sum.append(...extra);
    pre.textContent = text;
    det.append(sum, pre);
    return det;
  };
  const render = function () {
    holder.replaceChildren();
    cp.LLM_ARMS.forEach(function (a) {
      const r = rows.find((x) => x.arm_id === a && +x.k === cp.iterK);
      if (!r) return;
      const card = document.createElement('div'), h = document.createElement('h3'), res = document.createElement('p');
      card.className = 'cp-card';
      h.textContent = r.arm + ', evaluation ' + r.k;
      res.append('Chose ', Object.assign(document.createElement('b'), { textContent: r.network }), ' · ' + r.training + '. It scored ', num(r, 'acc_pct', 'pct2'));
      if (r.best_before_pct !== null && r.best_before_pct !== '') {
        res.append(' (best before: ', num(r, 'best_before_pct', 'pct2'), r.new_best === 'yes' ? ', a new best).' : ', no improvement).');
      } else res.append(' (its first evaluation).');
      const ana = document.createElement('p'), plan = document.createElement('p');
      ana.append(Object.assign(document.createElement('b'), { textContent: 'Its reading of the results: ' }), r.analysis || '—');
      plan.append(Object.assign(document.createElement('b'), { textContent: 'Its plan: ' }), r.plan || '—');
      card.append(h, res, ana, plan);
      card.appendChild(block('The prompt it received (', 'System: ' + r.system + '\n\nUser:\n' + r.prompt, [num(r, 'prompt_chars', 'tok'), ' characters)']));
      if (r.reasoning) {
        card.appendChild(block('Its reasoning before answering (', r.reasoning,
          [num(r, 'reasoning_tokens', 'tok'), ' tokens' + (r.reasoning_trimmed === 'yes' ? ', beginning and end shown)' : ')')]));
      } else {
        const none = document.createElement('p');
        none.className = 'cp-cap';
        none.textContent = 'OpenAI does not return gpt-6-luna\'s reasoning, so only its reply is shown.';
        card.appendChild(none);
      }
      card.appendChild(block('Its reply as sent (JSON)', r.reply));
      holder.appendChild(card);
    });
  };
  sel.addEventListener('change', function () { cp.iterK = +sel.value; render(); });
  render();
});

// ---------- case study: which of the 11 settings matter, and who found them ----------
cp.tip = function (el) {
  const tip = d3.select(el).append('div').attr('class', 'cp-tip').attr('hidden', '');
  return {
    show: function (ev, text) {
      tip.attr('hidden', null).text(text);
      const bx = el.getBoundingClientRect();
      tip.style('left', Math.max(0, Math.min(ev.clientX - bx.left + 12, bx.width - 240)) + 'px').style('top', Math.max(0, ev.clientY - bx.top - 46) + 'px');
    },
    hide: function () { tip.attr('hidden', ''); }
  };
};
cp.knobsByImportance = (rows) => rows.slice().sort((a, b) => +b.box_pct - +a.box_pct);
// short column heads for the wide tendency tables
cp.KNOB_SHORT = { lr: 'LR', label_smoothing: 'Smoothing', warmup_epochs: 'Warm-up', blocks_per_stage: 'Blocks', kernel_size: 'Kernel', batch_size: 'Batch' };

dash.draw('knobBars', function (el) {
  const d = dash.data('knobs');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const rows = cp.knobsByImportance(d.data || []);
  if (!rows.length) { el.textContent = '—'; return; }
  const S = [{ f: 'box_pct', name: 'Over the whole search box', color: 'var(--color-fg)' },
    { f: 'local_pct', name: 'Where the strong LLMs search', color: 'var(--cds-chart-muted)' }];
  const W = Math.max(280, el.clientWidth || 600), rowH = 34, lw = W < 520 ? 112 : 140;
  const svg = d3.select(el).append('svg').attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Share of the variation in accuracy carried by each of the 11 settings, over the whole search box and where the strong LLMs search');
  const top = cp.legend(svg, S.map((s) => ({ name: s.name, color: s.color, kind: 'rect' })), 8, 12, W - 8) + 8;
  svg.attr('viewBox', '0 0 ' + W + ' ' + (top + rows.length * rowH + 4));
  const x = d3.scaleLinear().domain([0, d3.max(rows, (r) => Math.max(+r.box_pct, +r.local_pct))]).range([0, W - lw - 64]);
  rows.forEach(function (r, i) {
    const g = svg.append('g').attr('transform', 'translate(0,' + (top + i * rowH) + ')');
    g.append('text').attr('class', 'cp-svgtext').attr('x', lw).attr('y', 18).attr('text-anchor', 'end').text(r.knob);
    S.forEach(function (s, j) {
      const v = +r[s.f], y = 5 + j * 12;
      g.append('rect').attr('x', lw + 8).attr('y', y).attr('width', Math.max(1, x(v))).attr('height', 10).attr('rx', 2).style('fill', s.color)
        .attr('data-source', 'knobs').attr('data-field', s.f).attr('data-where', 'knob_id=' + r.knob_id);
      g.append('text').attr('class', j ? 'cp-svgmuted' : 'cp-svgtext').attr('x', lw + 14 + Math.max(1, x(v))).attr('y', y + 9)
        .text(cp.fmt(v, 'num1') + '%').attr('data-source', 'knobs').attr('data-field', s.f).attr('data-where', 'knob_id=' + r.knob_id);
    });
  });
});

dash.draw('knobPanels', function (el) {
  const K = dash.data('knobs'), C = dash.data('knob_curves'), F = dash.data('knob_found');
  el.replaceChildren();
  const bad = [K, C, F].find((d) => d.status !== 'ok');
  if (bad) { el.textContent = cp.failText(bad); return; }
  const knobs = cp.knobsByImportance((K.data || []).filter((r) => r.matters === 'yes'));
  const arms = Array.from(new Set((F.data || []).map((r) => r.arm_id))), short = {};
  (F.data || []).forEach((r) => { short[r.arm_id] = r.short; });
  if (!knobs.length || !arms.length) { el.textContent = '—'; return; }
  const color = cp.color;
  const W = Math.max(280, el.clientWidth || 600), cols = W >= 900 ? 3 : W >= 560 ? 2 : 1, gap = 26;
  const pw = (W - gap * (cols - 1)) / cols, curveH = 128, laneH = 19, ph = 30 + curveH + 28 + arms.length * laneH + 12;
  const svg = d3.select(el).append('svg').attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Response curve of each setting that matters, its good range, and the median first guess and best point of each optimizer');
  const top = cp.legend(svg, arms.map((a) => ({ name: short[a], color: color(a), kind: 'line' })), 8, 12, W - 8) + 14;
  svg.attr('viewBox', '0 0 ' + W + ' ' + (top + Math.ceil(knobs.length / cols) * (ph + gap)));
  const tip = cp.tip(el);
  knobs.forEach(function (r, i) {
    const g = svg.append('g').attr('transform', 'translate(' + (i % cols) * (pw + gap) + ',' + (top + Math.floor(i / cols) * (ph + gap)) + ')');
    const lm = 78, pts = (C.data || []).filter((c) => c.knob_id === r.knob_id).map((c) => ({ x: +c.x, y: +c.acc }));
    const x = d3.scaleLinear().domain([+r.axis_lo, +r.axis_hi]).range([lm, pw - 8]);
    const y = d3.scaleLinear().domain(d3.extent(pts, (p) => p.y)).nice().range([30 + curveH, 30]);
    g.append('text').attr('class', 'cp-svgtext').attr('x', 0).attr('y', 14).style('font-weight', 600).text(r.knob);
    g.append('text').attr('class', 'cp-svgmuted').attr('x', pw - 8).attr('y', 14).attr('text-anchor', 'end').text(cp.fmt(r.box_pct, 'num1') + '% of the variation')
      .attr('data-source', 'knobs').attr('data-field', 'box_pct').attr('data-where', 'knob_id=' + r.knob_id);
    const x0 = x(Math.max(+r.axis_lo, +r.good_lo)), x1 = x(Math.min(+r.axis_hi, +r.good_hi));
    g.append('rect').attr('x', x0).attr('y', 26).attr('width', Math.max(3, x1 - x0)).attr('height', curveH + 28 + arms.length * laneH)
      .style('fill', 'var(--color-ok)').style('opacity', 0.12);
    g.append('g').selectAll('line').data(y.ticks(3)).join('line').attr('class', 'cp-gridline').attr('x1', lm).attr('x2', pw - 8).attr('y1', (t) => y(t)).attr('y2', (t) => y(t));
    g.append('g').attr('class', 'cp-axis').attr('transform', 'translate(' + lm + ',0)').call(d3.axisLeft(y).ticks(3).tickFormat((t) => t + '%').tickSizeOuter(0));
    g.append('g').attr('class', 'cp-axis').attr('transform', 'translate(0,' + (30 + curveH) + ')')
      .call(d3.axisBottom(x).ticks(4).tickFormat((t) => String(+t.toPrecision(2))).tickSizeOuter(0));
    g.append('path').datum(pts).attr('fill', 'none').style('stroke', 'var(--color-fg)').attr('stroke-width', 2)
      .attr('d', d3.line().x((p) => x(p.x)).y((p) => y(p.y)));
    arms.forEach(function (a, j) {
      const f = (F.data || []).find((q) => q.knob_id === r.knob_id && q.arm_id === a);
      if (!f) return;
      const yy = 30 + curveH + 30 + j * laneH, xf = x(+f.first_med), xb = x(+f.best_med);
      g.append('text').attr('class', 'cp-svgmuted').attr('x', 0).attr('y', yy + 4).text(short[a]);
      g.append('line').attr('x1', xf).attr('x2', xb).attr('y1', yy).attr('y2', yy).style('stroke', color(a)).attr('stroke-width', 2);
      g.append('circle').attr('cx', xf).attr('cy', yy).attr('r', 4.5).style('fill', 'var(--color-panel)').style('stroke', color(a)).attr('stroke-width', 2)
        .attr('data-source', 'knob_found').attr('data-field', 'first_med').attr('data-where', 'key=' + f.key);
      g.append('circle').attr('cx', xb).attr('cy', yy).attr('r', 4.5).style('fill', color(a)).style('stroke', color(a)).attr('stroke-width', 2)
        .attr('data-source', 'knob_found').attr('data-field', 'best_med').attr('data-where', 'key=' + f.key);
      g.append('rect').attr('x', lm).attr('y', yy - laneH / 2).attr('width', pw - 8 - lm).attr('height', laneH).style('fill', 'transparent')
        .on('pointerenter', (ev) => tip.show(ev, f.short + ', ' + r.knob.toLowerCase() + ': first guess ' + cp.fmt(f.first_med, 'sig') + ', best point ' + cp.fmt(f.best_med, 'sig')
          + ' (medians); best point in the good range on ' + f.best_in + ' of ' + f.n + ' seeds'))
        .on('pointerleave', tip.hide);
    });
  });
});

dash.draw('knobVerdicts', function (el) {
  const K = dash.data('knobs'), F = dash.data('knob_found');
  el.replaceChildren();
  const bad = [K, F].find((d) => d.status !== 'ok');
  if (bad) { el.textContent = cp.failText(bad); return; }
  const GLYPH = { 'right from the start': ['✓', 'ok'], 'found by the search': ['↗', 'ok'], 'found on some seeds': ['◐', 'some'], 'missed': ['✗', 'bad'] };
  const knobs = cp.knobsByImportance((K.data || []).filter((r) => r.matters === 'yes'));
  const arms = Array.from(new Set((F.data || []).map((r) => r.arm_id)));
  const t = document.createElement('table'), htr = document.createElement('tr');
  t.className = 'cp-verdicts';
  t.setAttribute('data-source', 'knob_found');
  ['Setting'].concat(arms.map((a) => (F.data.find((r) => r.arm_id === a) || {}).short)).forEach(function (h) {
    const th = document.createElement('th'); th.textContent = h; htr.appendChild(th);
  });
  t.appendChild(document.createElement('thead')).appendChild(htr);
  const tb = t.appendChild(document.createElement('tbody'));
  knobs.forEach(function (r) {
    const tr = tb.appendChild(document.createElement('tr')), td0 = tr.appendChild(document.createElement('td'));
    td0.textContent = r.knob;
    arms.forEach(function (a) {
      const f = F.data.find((q) => q.knob_id === r.knob_id && q.arm_id === a), td = tr.appendChild(document.createElement('td'));
      if (!f) { td.textContent = '—'; return; }
      const g = GLYPH[f.verdict] || ['·', ''], m = document.createElement('span'), v = document.createElement('span'), sub = document.createElement('div'), sub2 = document.createElement('div');
      m.className = 'cp-glyph cp-' + g[1]; m.textContent = g[0] + ' ';
      v.textContent = f.verdict; v.setAttribute('data-source', 'knob_found'); v.setAttribute('data-field', 'verdict'); v.setAttribute('data-where', 'key=' + f.key);
      sub.className = sub2.className = 'cp-cap';
      sub.textContent = cp.fmt(f.first_med, 'sig') + ' → ' + cp.fmt(f.best_med, 'sig');
      sub2.textContent = f.best_in + ' of ' + f.n + ' seeds';
      td.append(m, v, sub, sub2);
    });
  });
  const wrap = document.createElement('div');
  wrap.className = 'cp-tablewrap';
  wrap.appendChild(t);
  el.appendChild(wrap);
});

dash.draw('knobTendency', function (el) {
  const K = dash.data('knobs'), F = dash.data('knob_found');
  el.replaceChildren();
  const bad = [K, F].find((d) => d.status !== 'ok');
  if (bad) { el.textContent = cp.failText(bad); return; }
  const knobs = cp.knobsByImportance(K.data || []), rows = F.data || [];
  const arms = Array.from(new Set(rows.map((r) => r.arm_id)));
  const table = function (title, cell) {
    const h = document.createElement('h3'); h.textContent = title;
    const t = document.createElement('table'), htr = document.createElement('tr'), tb = document.createElement('tbody');
    t.className = 'cp-tend';
    t.setAttribute('data-source', 'knob_found');
    ['Optimizer'].concat(knobs.map((k) => cp.KNOB_SHORT[k.knob_id] || k.knob)).forEach(function (x, i) { const th = document.createElement('th'); th.textContent = x; if (i) th.className = 'n'; htr.appendChild(th); });
    t.appendChild(document.createElement('thead')).appendChild(htr);
    arms.forEach(function (a) {
      const tr = tb.appendChild(document.createElement('tr')), td0 = tr.appendChild(document.createElement('td'));
      td0.textContent = (rows.find((r) => r.arm_id === a) || {}).short;
      knobs.forEach(function (k) {
        const f = rows.find((r) => r.arm_id === a && r.knob_id === k.knob_id), td = tr.appendChild(document.createElement('td'));
        td.className = 'n';
        if (f) cell(td, f);
      });
    });
    t.appendChild(tb);
    const wrap = document.createElement('div'); wrap.className = 'cp-tablewrap'; wrap.appendChild(t);
    el.append(h, wrap);
  };
  table('First guess → best point (medians over the 8 seeds)', function (td, f) {
    td.textContent = cp.fmt(f.first_med, 'sig') + ' → ' + cp.fmt(f.best_med, 'sig');
    td.setAttribute('data-source', 'knob_found'); td.setAttribute('data-field', 'best_med'); td.setAttribute('data-where', 'key=' + f.key);
  });
});

dash.draw('knobTree', function (el) {
  const P = dash.data('knob_profile'), T = dash.data('knob_tree'), K = dash.data('knobs');
  el.replaceChildren();
  const bad = [P, T, K].find((d) => d.status !== 'ok');
  if (bad) { el.textContent = cp.failText(bad); return; }
  const rows = P.data || [], knobs = cp.knobsByImportance(K.data || []);
  const arms = Array.from(new Set(rows.slice().sort((a, b) => +a.row - +b.row).map((r) => r.arm_id)));
  if (!arms.length || !knobs.length) { el.textContent = '—'; return; }
  const at = {}; rows.forEach((r) => { at[r.arm_id + '|' + r.knob_id] = r; });
  const W = Math.max(960, el.clientWidth || 1000), treeW = 120, nameW = 96, rowH = 30, gapRow = 12, headH = 80, gap = 30;
  const cw = (W - treeW - nameW - gap - 24) / (2 * knobs.length), n = knobs.length;
  const x0 = treeW + nameW, x1 = x0 + n * cw + gap, isLLM = (a) => a !== cp.GP_BASE;
  const yOf = (i) => headH + i * rowH + (isLLM(arms[i]) ? 0 : gapRow);
  const H = yOf(arms.length - 1) + rowH + 6;
  const wrap = document.createElement('div'); wrap.className = 'cp-tablewrap'; el.appendChild(wrap);
  const svg = d3.select(wrap).append('svg').attr('viewBox', '0 0 ' + W + ' ' + H).attr('width', W).style('min-width', '760px').attr('role', 'img')
    .attr('aria-label', 'Cluster tree of the LLMs by their tendencies on the 11 settings, and for every optimizer where its best point sits on each setting and how often it changes it');
  const tip = cp.tip(el);
  [['Best point: low to high on the setting', x0], ['How often it is changed', x1]].forEach(function ([t, x]) {
    svg.append('text').attr('class', 'cp-svgtext').attr('x', x).attr('y', 12).style('font-weight', 600).text(t);
  });
  knobs.forEach(function (k, j) {
    [x0, x1].forEach(function (x) {
      svg.append('text').attr('class', 'cp-svgmuted').attr('transform', 'translate(' + (x + (j + 0.5) * cw + 4) + ',' + (headH - 6) + ') rotate(-38)')
        .attr('text-anchor', 'start').text(cp.KNOB_SHORT[k.knob_id] || k.knob);
    });
  });
  // the tree, over the LLM rows only: leaves at the names, merges further left the more different they are
  const merges = (T.data || []).map((m) => ({ y1: +m.y1, y2: +m.y2, h1: +m.h1, h2: +m.h2, h: +m.h }));
  const hx = d3.scaleLinear().domain([0, d3.max(merges, (m) => m.h) || 1]).range([treeW - 8, 8]);
  const cy = (p) => headH + p * rowH + rowH / 2;
  merges.forEach(function (m) {
    svg.append('path').attr('fill', 'none').style('stroke', 'var(--color-fg-muted)').attr('stroke-width', 1.5)
      .attr('d', 'M' + hx(m.h1) + ',' + cy(m.y1) + 'H' + hx(m.h) + 'V' + cy(m.y2) + 'H' + hx(m.h2));
  });
  arms.forEach(function (a, i) {
    const y = yOf(i);
    svg.append('text').attr('class', 'cp-svgtext').attr('x', treeW).attr('y', y + rowH / 2 + 4).text(at[a + '|' + knobs[0].knob_id].short);
    knobs.forEach(function (k, j) {
      const r = at[a + '|' + k.knob_id];
      if (!r) return;
      [[x0, +r.best_pos, cp.fmt(r.best_med, 'sig'), 'best_med'], [x1, +r.changed_pct / 100, cp.fmt(r.changed_pct, 'pct0'), 'changed_pct']].forEach(function ([x, v, label, field]) {
        svg.append('rect').attr('x', x + j * cw + 1).attr('y', y + 2).attr('width', cw - 2).attr('height', rowH - 4).attr('rx', 2)
          .style('fill', 'color-mix(in srgb, var(--color-fg) ' + Math.round(4 + 46 * Math.max(0, Math.min(1, v))) + '%, var(--color-panel))')
          .attr('data-source', 'knob_profile').attr('data-field', field).attr('data-where', 'key=' + r.key)
          .on('pointerenter', (ev) => tip.show(ev, r.short + ', ' + r.knob.toLowerCase() + ': first ' + cp.fmt(r.first_med, 'sig') + ', best ' + cp.fmt(r.best_med, 'sig')
            + ' (medians); changed in ' + cp.fmt(r.changed_pct, 'pct0') + ' of the evaluations after the first'))
          .on('pointerleave', tip.hide);
        if (cw >= 30) svg.append('text').attr('class', 'cp-svgtext').attr('x', x + (j + 0.5) * cw).attr('y', y + rowH / 2 + 4).attr('text-anchor', 'middle')
          .style('font-size', '10px').style('pointer-events', 'none').text(label);
      });
    });
  });
});

// ---------- the diverse runs: 33 cells (one task with one network) x 6 LLMs + GP-hedge, one run each ----------
// (user, 2026-12-20: "Distilled data: Diversity优先，每个轨迹只有一条，通过BO x backbone x task实现diversity", "每条同时跑gpHedge";
// 2026-12-21: "更新到网页上说明 图片")
cp.DIV_ARMS = cp.LLM_ARMS.concat([cp.GP_BASE]);
cp.DIV_SHORT = { llm_informed: 'gpt-6-luna', llm_deepseek: 'DeepSeek', llm_glm: 'GLM', llm_minimax: 'MiniMax', llm_kimi: 'Kimi', llm_qwen9b: 'Qwen', gp_warm: 'GP-hedge' };
cp.DIV_TINY = { llm_informed: 'luna', llm_deepseek: 'DS', llm_glm: 'GLM', llm_minimax: 'MM', llm_kimi: 'Kimi', llm_qwen9b: 'Qwen', gp_warm: 'GP' };
cp.DIV_FAMILIES = [['vision', 'Image classification'], ['lm', 'Language modelling'], ['glue', 'GLUE'], ['superglue', 'SuperGLUE']];
// ranks of values within one cell: 1 = best, tied values share their mean rank
cp.ranks = function (vals, higherIsBetter) {
  const ids = Object.keys(vals), s = (a) => (higherIsBetter ? -vals[a] : vals[a]), out = {};
  ids.forEach(function (a) {
    const better = ids.filter((b) => s(b) < s(a) - 1e-12).length, same = ids.filter((b) => Math.abs(s(b) - s(a)) <= 1e-12).length;
    out[a] = better + (same + 1) / 2;
  });
  return out;
};
// two-sided sign test of wins against losses, ties left out
cp.signP = function (w, l) {
  const n = w + l;
  if (!n) return 1;
  let c = 1, tail = 0;
  for (let i = 0; i <= Math.min(w, l); i++) { if (i) c = c * (n - i + 1) / i; tail += c; }
  return Math.min(1, 2 * tail / Math.pow(2, n));
};
// a cell's value in its own unit
cp.divValue = function (v, unit) {
  if (v === null || v === undefined || v === '') return '—';
  const x = +v;
  return unit === 'pct' ? cp.fixed(100 * x, 2) + '%' : unit === 'nats' ? x.toFixed(3) + ' nats' : unit === 'bpc' ? x.toFixed(3) + ' bpc' : x.toFixed(3);
};

dash.calc('diverse_rank', {
  inputs: ['diverse_runs', 'diverse_cells'],
  title: 'Diverse runs: each optimizer\'s rank in each cell',
  description: 'For each of the 33 cells and 7 optimizers: the best value of its run, its rank among the 7 (1 = best; tied values share the mean rank), whether it is the best value of the cell (alone or shared), whether it is better than GP-hedge\'s (1), equal (0) or worse (-1), and whether its first evaluation is already better than the textbook configuration that GP-hedge evaluates first.',
  fn: (runs, cells) => {
    const hib = {}, by = {}, out = [];
    cells.forEach((c) => { hib[c.cell] = +c.higher_is_better === 1; });
    runs.forEach((r) => { (by[r.cell] = by[r.cell] || {})[r.arm_id] = r; });
    const sign = (x) => (Math.abs(x) <= 1e-12 ? 0 : x > 0 ? 1 : -1);
    Object.keys(by).forEach(function (cell) {
      const rs = by[cell], h = hib[cell], dir = h ? 1 : -1, vals = {};
      Object.keys(rs).forEach((a) => { vals[a] = +rs[a].best; });
      const rk = cp.ranks(vals, h), gp = vals[cp.GP_BASE], top = h ? Math.max(...Object.values(vals)) : Math.min(...Object.values(vals));
      Object.keys(rs).forEach(function (a) {
        const r = rs[a];
        out.push({ key: cell + '|' + a, cell: cell, arm_id: a, arm: r.arm, best: vals[a], rank: rk[a], top: Math.abs(vals[a] - top) <= 1e-12 ? 1 : 0,
          vs_gp: a === cp.GP_BASE || gp === undefined ? null : sign(dir * (vals[a] - gp)),
          first_beats_default: a === cp.GP_BASE ? null : (sign(dir * (+r.first - +r.gp_first)) > 0 ? 1 : 0), best_k: +r.best_k });
      });
    });
    return out;
  }
});

dash.calc('diverse_summary', {
  inputs: ['diverse_rank', 'diverse_cells'],
  title: 'Diverse runs: each optimizer over the 33 cells',
  description: 'For each optimizer: the cells where the best of its 10 evaluations beats GP-hedge\'s best, equals it or falls behind; the two-sided sign test p of wins against losses; its mean rank among the 7 (1 = best); the cells where it has the best value (alone or shared); the cells where its first evaluation already beats the textbook configuration GP-hedge starts from; the median evaluation at which it found its best; and its wins per task family. Best mean rank first.',
  fn: (rank, cells) => {
    const fam = {}, nFam = {};
    cells.forEach((c) => { fam[c.cell] = c.family_id; nFam[c.family_id] = (nFam[c.family_id] || 0) + 1; });
    const median = function (a) { const s = a.slice().sort((x, y) => x - y), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
    return cp.DIV_ARMS.map(function (a) {
      const rs = rank.filter((r) => r.arm_id === a);
      if (!rs.length) return null;
      const gp = a === cp.GP_BASE;
      const w = rs.filter((r) => r.vs_gp === 1).length, t = rs.filter((r) => r.vs_gp === 0).length, l = rs.filter((r) => r.vs_gp === -1).length;
      const out = { arm_id: a, arm: rs[0].arm, cells: rs.length, wins: gp ? null : w, ties: gp ? null : t, losses: gp ? null : l,
        sign_p: gp ? null : cp.signP(w, l), mean_rank: cp.mean(rs.map((r) => r.rank)), tops: rs.filter((r) => r.top === 1).length,
        first_good: gp ? null : rs.filter((r) => r.first_beats_default === 1).length, best_k_median: median(rs.map((r) => r.best_k)) };
      cp.DIV_FAMILIES.forEach(function ([f]) {
        out['fam_' + f] = gp ? '—' : rs.filter((r) => fam[r.cell] === f && r.vs_gp === 1).length + ' of ' + (nFam[f] || 0);
      });
      return out;
    }).filter(Boolean).sort((x, y) => x.mean_rank - y.mean_rank);
  }
});

dash.calc('diverse_rank_k', {
  inputs: ['diverse_steps', 'diverse_cells'],
  title: 'Diverse runs: mean rank after k evaluations',
  description: 'For each optimizer and k = 1 to 10: the rank of its best value so far among the 7 optimizers of a cell after k evaluations (1 = best; tied values share the mean rank), averaged over the 33 cells.',
  fn: (steps, cells) => {
    const hib = {}, by = {}, acc = {};
    cells.forEach((c) => { hib[c.cell] = +c.higher_is_better === 1; });
    steps.forEach((s) => { const key = s.cell + '|' + s.k; (by[key] = by[key] || {})[s.arm_id] = +s.best_so_far; });
    Object.keys(by).forEach(function (key) {
      const [cell, k] = key.split('|'), rk = cp.ranks(by[key], hib[cell]);
      Object.keys(rk).forEach((a) => { (acc[a + '|' + k] = acc[a + '|' + k] || []).push(rk[a]); });
    });
    return Object.keys(acc).map(function (ak) {
      const [a, k] = ak.split('|');
      return { key: ak, arm_id: a, k: +k, mean_rank: cp.mean(acc[ak]), cells: acc[ak].length };
    }).sort((x, y) => cp.DIV_ARMS.indexOf(x.arm_id) - cp.DIV_ARMS.indexOf(y.arm_id) || x.k - y.k);
  }
});

dash.calc('diverse_cells_table', {
  inputs: ['diverse_cells', 'diverse_rank', 'diverse_runs'],
  title: 'Diverse runs: the 33 cells',
  description: 'For each cell: task family, task, network, the metric the optimizers see and whether higher is better, the value of the textbook configuration (GP-hedge\'s first evaluation), GP-hedge\'s best, the best LLM with its value (the first in the page\'s order if tied), and how many of the six LLMs beat GP-hedge.',
  fn: (cells, rank, runs) => {
    const gpFirst = {};
    runs.forEach((r) => { gpFirst[r.cell] = +r.gp_first; });
    return cells.map(function (c) {
      const rs = rank.filter((r) => r.cell === c.cell), h = +c.higher_is_better === 1, gp = rs.find((r) => r.arm_id === cp.GP_BASE);
      const llm = rs.filter((r) => r.arm_id !== cp.GP_BASE)
        .sort((x, y) => (h ? y.best - x.best : x.best - y.best) || cp.LLM_ARMS.indexOf(x.arm_id) - cp.LLM_ARMS.indexOf(y.arm_id))[0];
      return { cell: c.cell, family: c.family, task: c.task, network: c.network, metric: c.metric, better: h ? 'higher' : 'lower',
        default_txt: cp.divValue(gpFirst[c.cell], c.unit), gp_txt: gp ? cp.divValue(gp.best, c.unit) : '—',
        best_llm: llm ? llm.arm : '—', best_llm_txt: llm ? cp.divValue(llm.best, c.unit) : '—',
        ahead: rs.filter((r) => r.vs_gp === 1).length + ' of ' + rs.filter((r) => r.arm_id !== cp.GP_BASE).length };
    });
  }
});

dash.calc('diverse_totals', {
  inputs: ['diverse_meta', 'diverse_rank'],
  title: 'Diverse runs: totals',
  description: 'Runs, cells, evaluations, trainings that diverged, LLM steps, OpenRouter calls and re-asks of unparsable replies, GPU hours of training, hours from the first run to the last, GPUs used, OpenRouter bill; the cells where all six LLMs beat GP-hedge and where none does; and the fewest and most cells won by the four open-weight models DeepSeek, GLM, MiniMax and Kimi.',
  fn: (meta, rank) => {
    const m = meta[0];
    if (!m) return [];
    const byCell = {}, wins = {};
    rank.filter((r) => r.arm_id !== cp.GP_BASE).forEach(function (r) {
      (byCell[r.cell] = byCell[r.cell] || []).push(r.vs_gp);
      wins[r.arm_id] = (wins[r.arm_id] || 0) + (r.vs_gp === 1 ? 1 : 0);
    });
    const v = Object.values(byCell), open = ['llm_deepseek', 'llm_glm', 'llm_minimax', 'llm_kimi'].map((a) => wins[a] || 0);
    return [{ key: 'all', runs: +m.runs, cells: +m.cells, evaluations: +m.evaluations, diverged: +m.diverged, llm_steps: +m.llm_steps,
      openrouter_calls: +m.openrouter_calls, reasks: +m.reasks, gpu_hours: +m.gpu_hours, span_hours: +m.span_hours, cards: +m.cards,
      openrouter_usd: +m.openrouter_usd, all_six: v.filter((x) => x.every((y) => y === 1)).length, none: v.filter((x) => x.every((y) => y !== 1)).length,
      open_min: Math.min(...open), open_max: Math.max(...open) }];
  }
});

// cells won against GP-hedge, one bar per LLM
dash.draw('divWins', function (el) {
  const d = dash.data('diverse_summary');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const rows = (d.data || []).filter((r) => r.arm_id !== cp.GP_BASE).slice().sort((a, b) => b.wins - a.wins || a.mean_rank - b.mean_rank);
  if (!rows.length) { el.textContent = '—'; return; }
  const n = rows[0].cells, W = Math.max(280, el.clientWidth || 520), rowH = 34;
  const svg = d3.select(el).append('svg').attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Number of the ' + n + ' cells on which each LLM optimizer beats GP-hedge');
  const probe = svg.append('text').attr('class', 'cp-svgtext');
  let lw = 0;
  rows.forEach((r) => { probe.text(r.arm); lw = Math.max(lw, probe.node().getComputedTextLength() || 7 * r.arm.length); });
  probe.remove();
  const m = { t: 22, r: 66, b: 30, l: lw + 16 }, H = m.t + rows.length * rowH + m.b;
  svg.attr('viewBox', '0 0 ' + W + ' ' + H);
  const x = d3.scaleLinear().domain([0, n]).range([m.l, W - m.r]);
  svg.append('g').selectAll('line').data(x.ticks(6)).join('line').attr('class', 'cp-gridline')
    .attr('x1', (t) => x(t)).attr('x2', (t) => x(t)).attr('y1', m.t).attr('y2', H - m.b);
  svg.append('g').attr('class', 'cp-axis').attr('transform', 'translate(0,' + (H - m.b) + ')')
    .call(d3.axisBottom(x).ticks(6).tickFormat(d3.format('d')).tickSizeOuter(0));
  // half of the cells, what a coin toss per cell would give; drawn first so that the bars and labels lie over it
  svg.append('line').attr('x1', x(n / 2)).attr('x2', x(n / 2)).attr('y1', m.t - 4).attr('y2', H - m.b)
    .style('stroke', 'var(--cds-chart-reference)').attr('stroke-dasharray', '4 3');
  svg.append('text').attr('class', 'cp-svgmuted').attr('x', x(n / 2)).attr('y', m.t - 8).attr('text-anchor', 'middle').text('half of the cells');
  const tip = cp.tip(el);
  rows.forEach(function (r, i) {
    const y0 = m.t + i * rowH;
    svg.append('text').attr('class', 'cp-svgtext').attr('x', m.l - 10).attr('y', y0 + rowH / 2 + 4).attr('text-anchor', 'end').text(r.arm);
    svg.append('rect').attr('x', x(0)).attr('y', y0 + 8).attr('width', Math.max(1, x(r.wins) - x(0))).attr('height', rowH - 16).attr('rx', 3)
      .style('fill', cp.color(r.arm_id)).attr('data-source', 'diverse_summary').attr('data-field', 'wins').attr('data-where', 'arm_id=' + r.arm_id)
      .on('pointerenter', (ev) => tip.show(ev, r.arm + ': better than GP-hedge on ' + r.wins + ' of ' + r.cells + ' cells, level on ' + r.ties
        + ', behind on ' + r.losses + '; sign test p ' + cp.fmt(r.sign_p, 'p')))
      .on('pointerleave', tip.hide);
    svg.append('text').attr('class', 'cp-svgtext').attr('x', x(r.wins) + 6).attr('y', y0 + rowH / 2 + 4).text(r.wins + ' of ' + r.cells)
      .attr('data-source', 'diverse_summary').attr('data-field', 'wins').attr('data-where', 'arm_id=' + r.arm_id);
  });
});

// mean rank after k evaluations, one line per optimizer
dash.draw('divRankK', function (el) {
  const d = dash.data('diverse_rank_k'), S = dash.data('diverse_summary');
  el.replaceChildren();
  if (d.status !== 'ok') { el.textContent = cp.failText(d); return; }
  const name = {};
  (S.data || []).forEach((r) => { name[r.arm_id] = r.arm; });
  const series = cp.DIV_ARMS.map(function (id) {
    const pts = (d.data || []).filter((r) => r.arm_id === id).sort((a, b) => a.k - b.k).map((r) => ({ k: +r.k, y: +r.mean_rank, r: r }));
    return { id: id, color: cp.color(id), shape: cp.SHAPE[id] || d3.symbolCircle, name: name[id] || cp.DIV_SHORT[id], short: cp.DIV_SHORT[id], pts: pts };
  }).filter((s) => s.pts.length);
  if (!series.length) { el.textContent = '—'; return; }
  const W = Math.max(280, el.clientWidth || 520), H = W < 520 ? 420 : 440, ends = W >= 640;
  const svg = d3.select(el).append('svg').attr('viewBox', '0 0 ' + W + ' ' + H).attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Mean rank among the 7 optimizers after k evaluations, over the 33 cells of the diverse runs; 1 is best');
  const legBottom = cp.legend(svg, series.map((s) => ({ name: s.name, color: s.color, kind: 'line', shape: s.shape })), 8, 12, W - 8);
  let lw = 0;
  if (ends) {
    const probe = svg.append('text').attr('class', 'cp-svgtext');
    series.forEach(function (s) { probe.text(s.short); lw = Math.max(lw, probe.node().getComputedTextLength() || 7 * s.short.length); });
    probe.remove();
  }
  const m = { t: legBottom + 16, r: ends ? lw + 44 : 16, b: 36, l: 48 };
  const ys = series.flatMap((s) => s.pts.map((p) => p.y));
  const x = d3.scaleLinear().domain([1, 10]).range([m.l, W - m.r]);
  // rank 1 is best, so better is up
  const y = d3.scaleLinear().domain([Math.floor(d3.min(ys) * 2) / 2, Math.ceil(d3.max(ys) * 2) / 2]).range([m.t, H - m.b]);
  svg.append('g').selectAll('line').data(y.ticks(6)).join('line').attr('class', 'cp-gridline')
    .attr('x1', m.l).attr('x2', W - m.r).attr('y1', (t) => y(t)).attr('y2', (t) => y(t));
  svg.append('g').attr('class', 'cp-axis').attr('transform', 'translate(0,' + (H - m.b) + ')')
    .call(d3.axisBottom(x).tickValues(W < 420 ? [1, 4, 7, 10] : d3.range(1, 11)).tickFormat(d3.format('d')).tickSizeOuter(0));
  svg.append('g').attr('class', 'cp-axis').attr('transform', 'translate(' + m.l + ',0)').call(d3.axisLeft(y).ticks(6).tickSizeOuter(0));
  svg.append('text').attr('class', 'cp-svgmuted').attr('x', (m.l + W - m.r) / 2).attr('y', H - 4).attr('text-anchor', 'middle').text('evaluations k');
  svg.append('text').attr('class', 'cp-svgmuted').attr('x', m.l + 4).attr('y', m.t - 4).text('mean rank, 1 = best of 7');
  const tip = cp.tip(el);
  series.forEach(function (s) {
    svg.append('path').datum(s.pts).attr('fill', 'none').style('stroke', s.color).attr('stroke-width', 2)
      .attr('d', d3.line().x((p) => x(p.k)).y((p) => y(p.y)));
    svg.append('g').selectAll('path').data(s.pts).join('path')
      .attr('transform', (p) => 'translate(' + x(p.k) + ',' + y(p.y) + ')').attr('d', d3.symbol(s.shape, 64)())
      .style('fill', s.color).style('stroke', 'var(--color-panel)').attr('stroke-width', 1.5)
      .attr('data-source', 'diverse_rank_k').attr('data-field', 'mean_rank').attr('data-where', (p) => 'key=' + p.r.key)
      .on('pointerenter', (ev, p) => tip.show(ev, s.name + ' after ' + p.k + ' evaluation' + (p.k > 1 ? 's' : '') + ': mean rank ' + cp.fmt(p.y, 'num2') + ' of 7'))
      .on('pointerleave', tip.hide);
  });
  if (!ends) return;
  const xe = x(10), GAP = 15, top = m.t + 4, bottom = H - m.b - 4;
  const lab = series.map((s) => ({ s: s, y0: y(s.pts[s.pts.length - 1].y) })).sort((a, b) => a.y0 - b.y0);
  lab.forEach((o) => { o.y = o.y0; });
  for (let pass = 0; pass < 200; pass++) {
    let moved = false;
    for (let i = 1; i < lab.length; i++) {
      const over = GAP - (lab[i].y - lab[i - 1].y);
      if (over > 0.01) { lab[i - 1].y -= over / 2; lab[i].y += over / 2; moved = true; }
    }
    lab.forEach((o) => { o.y = Math.min(bottom, Math.max(top, o.y)); });
    if (!moved) break;
  }
  lab.forEach(function (o) {
    svg.append('path').attr('fill', 'none').style('stroke', o.s.color).attr('stroke-width', 1)
      .attr('d', 'M' + (xe + 7) + ',' + o.y0 + 'L' + (xe + 16) + ',' + o.y + 'L' + (xe + 21) + ',' + o.y);
    svg.append('path').attr('transform', 'translate(' + (xe + 28) + ',' + o.y + ')').attr('d', d3.symbol(o.s.shape, 46)()).style('fill', o.s.color);
    svg.append('text').attr('class', 'cp-svgtext').attr('x', xe + 37).attr('y', o.y + 4).text(o.s.short);
  });
});

// rank of every optimizer in every cell: darker is better
dash.draw('divHeat', function (el) {
  const R = dash.data('diverse_rank'), C = dash.data('diverse_cells');
  el.replaceChildren();
  if (R.status !== 'ok' || C.status !== 'ok') { el.textContent = cp.failText(R.status !== 'ok' ? R : C); return; }
  const at = {};
  (R.data || []).forEach((r) => { at[r.key] = r; });
  const cells = C.data || [];
  if (!cells.length) { el.textContent = '—'; return; }
  const W = Math.max(300, el.clientWidth || 600), cols = cp.DIV_ARMS;
  const svg = d3.select(el).append('svg').attr('width', '100%').attr('role', 'img')
    .attr('aria-label', 'Rank of each of the 7 optimizers in each of the 33 cells of the diverse runs; darker is better');
  const COMPACT = [['Penn Treebank, words', 'PTB words'], ['Penn Treebank, characters', 'PTB chars'], ['WikiText-', 'WT-'], ['Transformer', 'Transf.'],
    ['EfficientNet-B0', 'EffNet-B0'], ['RegNetX-400MF', 'RegNetX'], ['DenseNet-121', 'DenseNet'], ['ShuffleNetV2', 'ShuffleNet'], ['MobileNetV2', 'MobileNet']];
  const probe = svg.append('text').attr('class', 'cp-svgtext');
  const widest = (f) => d3.max(cells, (c) => { probe.text(f(c)); return probe.node().getComputedTextLength() || 7 * f(c).length; });
  let label = (c) => c.task + ' · ' + c.network, lw = widest(label);
  if (lw > W * 0.42) {
    label = (c) => COMPACT.reduce((t, [a, b]) => t.split(a).join(b), c.task + ' · ' + c.network);
    lw = widest(label);
  }
  probe.remove();
  const narrow = W - lw - 20 < 7 * 52, colName = narrow ? cp.DIV_TINY : cp.DIV_SHORT, gap = 8;
  const cw = Math.min(70, (W - lw - 16 - gap) / cols.length), x0 = lw + 12;
  const cx = (j) => x0 + j * cw + (cols[j] === cp.GP_BASE ? gap : 0);
  // narrow columns get their names on a slant
  const slant = cw < 44, rowH = 20, famH = 26, legH = 44, headH = legH + (slant ? 40 : 22);
  const shade = (rank) => Math.round(6 + 64 * (7 - rank) / 6);  // percent of ink: 70 for rank 1, 6 for rank 7
  const tip = cp.tip(el);
  // legend: the seven ranks, under its title
  svg.append('text').attr('class', 'cp-svgmuted').attr('x', 0).attr('y', 12).text('Rank in the cell, 1 = best of 7');
  [1, 2, 3, 4, 5, 6, 7].forEach(function (rk, i) {
    svg.append('rect').attr('x', i * 26).attr('y', 20).attr('width', 24).attr('height', 16).attr('rx', 2)
      .style('fill', 'color-mix(in srgb, var(--color-fg) ' + shade(rk) + '%, var(--color-panel))');
    svg.append('text').attr('x', i * 26 + 12).attr('y', 32).attr('text-anchor', 'middle').style('font-size', '10px')
      .style('fill', shade(rk) > 40 ? 'var(--color-panel)' : 'var(--color-fg)').text(rk);
  });
  cols.forEach(function (a, j) {
    const t = svg.append('text').attr('class', 'cp-svgtext').text(colName[a]);
    if (slant) t.attr('transform', 'translate(' + (cx(j) + cw / 2 - 2) + ',' + (headH - 6) + ') rotate(-55)');
    else t.attr('x', cx(j) + cw / 2).attr('y', headH - 6).attr('text-anchor', 'middle');
  });
  let y = headH;
  cp.DIV_FAMILIES.forEach(function ([f, fname]) {
    const rows = cells.filter((c) => c.family_id === f);
    if (!rows.length) return;
    svg.append('text').attr('class', 'cp-svgtext').style('font-weight', 600).attr('x', 0).attr('y', y + famH - 8).text(fname);
    y += famH;
    rows.forEach(function (c) {
      svg.append('text').attr('class', 'cp-svgtext').attr('x', 0).attr('y', y + rowH / 2 + 4).text(label(c));
      cols.forEach(function (a, j) {
        const r = at[c.cell + '|' + a];
        if (!r) return;
        const pct = shade(r.rank);
        const words = label(c) + ' · ' + r.arm + ': ' + cp.divValue(r.best, c.unit) + ', rank ' + cp.fmt(r.rank, 'g1') + ' of 7'
          + (r.vs_gp === 1 ? ', ahead of GP-hedge' : r.vs_gp === -1 ? ', behind GP-hedge' : r.vs_gp === 0 ? ', level with GP-hedge' : '');
        svg.append('rect').attr('x', cx(j) + 1).attr('y', y + 1).attr('width', cw - 2).attr('height', rowH - 2).attr('rx', 2)
          .style('fill', 'color-mix(in srgb, var(--color-fg) ' + pct + '%, var(--color-panel))')
          .attr('data-source', 'diverse_rank').attr('data-field', 'rank').attr('data-where', 'key=' + r.key)
          .on('pointerenter', (ev) => tip.show(ev, words)).on('pointerleave', tip.hide);
        if (cw >= 24) svg.append('text').attr('x', cx(j) + cw / 2).attr('y', y + rowH / 2 + 4).attr('text-anchor', 'middle')
          .style('font-size', '10px').style('pointer-events', 'none').style('fill', pct > 40 ? 'var(--color-panel)' : 'var(--color-fg)')
          .text(cp.fmt(r.rank, 'g1'));
      });
      y += rowH;
    });
  });
  svg.attr('viewBox', '0 0 ' + W + ' ' + (y + 6));
});
