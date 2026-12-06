'use strict';
/* PredictIQ frontend – no build step, no external libraries. */

// ───────────────────────────── state ─────────────────────────────
const S = {
  step: 'upload', sid: null, filename: null, profile: null, samples: null,
  opts: null, prep: null, eda: null, sel: null, testSize: 0.2, cv: 5, train: null,
  schema: null, form: {}, predModel: null, pred: null, imp: null, impModel: null, predicted: false,
};
const STEPS = [
  { id: 'upload', label: 'Upload' }, { id: 'prep', label: 'Preprocess' }, { id: 'eda', label: 'Explore' },
  { id: 'models', label: 'Models' }, { id: 'predict', label: 'Predict' }, { id: 'importance', label: 'Importance' },
];

// ───────────────────────────── helpers ─────────────────────────────
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = v => String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const trunc = (s, n) => { s = String(s); return s.length > n ? s.slice(0, n - 1) + '…' : s; };
function num(v, d = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return '—';
  if (typeof v !== 'number') return esc(v);
  if (Number.isInteger(v)) return v.toLocaleString();
  return (+v.toFixed(d)).toLocaleString(undefined, { maximumFractionDigits: d });
}
function compact(v) {
  if (v === null || v === undefined) return '';
  const a = Math.abs(v);
  if (a >= 1e9) return (v / 1e9).toFixed(1) + 'B';
  if (a >= 1e6) return (v / 1e6).toFixed(1) + 'M';
  if (a >= 1e4) return (v / 1e3).toFixed(0) + 'k';
  if (a >= 100) return v.toFixed(0);
  return (+v.toPrecision(3)).toString();
}
const pct = (v, d = 1) => v === null || v === undefined ? '—' : (v * 100).toFixed(d) + '%';

async function api(path, opts) {
  let r;
  try { r = await fetch('/api' + path, opts); }
  catch { throw new Error('Cannot reach the PredictIQ server. Is it still running?'); }
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch { /* keep statusText */ }
    throw new Error(msg);
  }
  return r;
}
const getJSON = async p => (await api(p)).json();
const postJSON = async (p, body) => (await api(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })).json();

let toastTimer;
function toast(msg, kind = 'error') {
  const t = $('#toast'); t.textContent = msg; t.className = 'toast ' + (kind === 'info' ? 'info' : ''); t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), kind === 'info' ? 3500 : 9000);
}
async function run(msg, fn) {
  $('#busyMsg').textContent = msg; $('#busy').hidden = false;
  try { return await fn(); }
  catch (e) { toast(e.message || String(e)); return undefined; }
  finally { $('#busy').hidden = true; }
}

// ───────────────────────────── charts (inline SVG) ─────────────────────────────
function hbar(items, { fmt = v => num(v), diverge = false, labelW = 150, w = 640, rowH = 26, color } = {}) {
  if (!items.length) return '<p class="muted">Nothing to show.</p>';
  const vals = items.map(i => i.value);
  const mn = Math.min(0, ...vals), mx = Math.max(0, ...vals), span = (mx - mn) || 1;
  const valW = 64, plotW = w - labelW - valW, x0 = labelW + (-mn / span) * plotW, h = items.length * rowH + 4;
  const rows = items.map((it, i) => {
    const y = i * rowH + 3, bw = Math.abs(it.value) / span * plotW, x = it.value >= 0 ? x0 : x0 - bw;
    const fill = color || (diverge ? (it.value >= 0 ? 'var(--pos)' : 'var(--neg)') : 'var(--bar)');
    return `<text class="lbl" x="${labelW - 8}" y="${y + rowH / 2 + 3}" text-anchor="end"><title>${esc(it.label)}</title>${esc(trunc(it.label, 24))}</text>
      <rect x="${x}" y="${y + 3}" width="${Math.max(bw, 1)}" height="${rowH - 9}" rx="3" style="fill:${fill}"/>
      <text x="${w}" y="${y + rowH / 2 + 3}" text-anchor="end">${esc(fmt(it.value))}</text>`;
  }).join('');
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img">${rows}<line class="axis" x1="${x0}" x2="${x0}" y1="0" y2="${h}"/></svg>`;
}
function histogram(hs, { w = 360, h = 150 } = {}) {
  const { edges, counts } = hs;
  if (!counts || !counts.length) return '<p class="muted small">No data.</p>';
  const padL = 6, padB = 22, padT = 8, plotW = w - padL - 6, plotH = h - padB - padT, mx = Math.max(...counts) || 1;
  const bw = plotW / counts.length;
  const bars = counts.map((c, i) => {
    const bh = c / mx * plotH;
    return `<rect class="bar" x="${padL + i * bw + 1}" y="${padT + plotH - bh}" width="${Math.max(bw - 2, 1)}" height="${bh}" rx="2"><title>${compact(edges[i])} – ${compact(edges[i + 1])}: ${c}</title></rect>`;
  }).join('');
  const mid = edges[Math.floor(edges.length / 2)];
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img"><line class="axis" x1="${padL}" x2="${w - 6}" y1="${padT + plotH}" y2="${padT + plotH}"/>${bars}
    <text x="${padL}" y="${h - 6}">${compact(edges[0])}</text><text x="${w / 2}" y="${h - 6}" text-anchor="middle">${compact(mid)}</text>
    <text x="${w - 6}" y="${h - 6}" text-anchor="end">${compact(edges[edges.length - 1])}</text></svg>`;
}
function boxplot(b, { w = 360, h = 70 } = {}) {
  const lo = b.min, hi = b.max, span = (hi - lo) || 1, px = v => 10 + (v - lo) / span * (w - 20), y = 24;
  const out = (b.outliers || []).map(v => `<circle cx="${px(v)}" cy="${y}" r="3" style="fill:none;stroke:var(--neg);stroke-width:1.4"/>`).join('');
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img">
    <line x1="${px(b.whisker_lo)}" x2="${px(b.whisker_hi)}" y1="${y}" y2="${y}" style="stroke:var(--muted)"/>
    <line x1="${px(b.whisker_lo)}" x2="${px(b.whisker_lo)}" y1="${y - 6}" y2="${y + 6}" style="stroke:var(--muted)"/>
    <line x1="${px(b.whisker_hi)}" x2="${px(b.whisker_hi)}" y1="${y - 6}" y2="${y + 6}" style="stroke:var(--muted)"/>
    <rect x="${px(b.q1)}" y="${y - 11}" width="${Math.max(px(b.q3) - px(b.q1), 2)}" height="22" rx="3" style="fill:var(--bar2);stroke:var(--bar)"/>
    <line x1="${px(b.median)}" x2="${px(b.median)}" y1="${y - 11}" y2="${y + 11}" style="stroke:var(--ink);stroke-width:2"/>${out}
    <text x="10" y="${h - 22}">${compact(lo)}</text><text x="${w / 2}" y="${h - 22}" text-anchor="middle">median ${compact(b.median)}</text><text x="${w - 10}" y="${h - 22}" text-anchor="end">${compact(hi)}</text>
    ${b.n_outliers ? `<text x="10" y="${h - 6}" style="fill:var(--neg)">${b.n_outliers} outlier${b.n_outliers > 1 ? 's' : ''}</text>` : ''}</svg>`;
}
function heatmap({ columns, matrix }) {
  const n = columns.length; if (n < 2) return '<p class="muted">At least two numeric columns are needed.</p>';
  const cell = Math.max(30, Math.min(58, Math.floor(540 / n))), left = 110, top = 96, w = left + n * cell + 6, h = top + n * cell + 4;
  const col = v => v === null ? 'var(--soft)' : v >= 0 ? `rgba(79,70,229,${Math.min(Math.abs(v), 1).toFixed(2)})` : `rgba(234,88,12,${Math.min(Math.abs(v), 1).toFixed(2)})`;
  let g = '';
  columns.forEach((c, i) => {
    g += `<text class="lbl" x="${left - 6}" y="${top + i * cell + cell / 2 + 4}" text-anchor="end">${esc(trunc(c, 14))}</text>`;
    g += `<text class="lbl" transform="translate(${left + i * cell + cell / 2 + 3},${top - 6}) rotate(-45)">${esc(trunc(c, 14))}</text>`;
    matrix[i].forEach((v, j) => {
      g += `<rect x="${left + j * cell}" y="${top + i * cell}" width="${cell - 2}" height="${cell - 2}" rx="4" style="fill:${col(v)}"><title>${esc(columns[i])} × ${esc(columns[j])}: ${v}</title></rect>
        <text x="${left + j * cell + cell / 2 - 1}" y="${top + i * cell + cell / 2 + 3}" text-anchor="middle" style="fill:${Math.abs(v) > 0.55 ? '#fff' : 'var(--ink)'}">${v === null ? '' : v.toFixed(2)}</text>`;
    });
  });
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" style="max-width:${w}px">${g}</svg>`;
}
function scatter(points, { w = 440, h = 330 } = {}) {
  if (!points.length) return '';
  const all = points.flat(), lo = Math.min(...all), hi = Math.max(...all), span = (hi - lo) || 1, p = 46;
  const sx = v => p + (v - lo) / span * (w - p - 12), sy = v => h - p - (v - lo) / span * (h - p - 12);
  const dots = points.map(([a, b]) => `<circle cx="${sx(a)}" cy="${sy(b)}" r="3.2" style="fill:var(--bar);opacity:.55"/>`).join('');
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img" style="max-width:${w}px">
    <line class="axis" x1="${p}" x2="${w - 12}" y1="${h - p}" y2="${h - p}"/><line class="axis" x1="${p}" x2="${p}" y1="12" y2="${h - p}"/>
    <line x1="${sx(lo)}" y1="${sy(lo)}" x2="${sx(hi)}" y2="${sy(hi)}" style="stroke:var(--neg);stroke-dasharray:5 4"/>${dots}
    <text x="${w / 2}" y="${h - 8}" text-anchor="middle">Actual</text><text transform="translate(12,${h / 2}) rotate(-90)" text-anchor="middle">Predicted</text>
    <text x="${p}" y="${h - p + 14}">${compact(lo)}</text><text x="${w - 12}" y="${h - p + 14}" text-anchor="end">${compact(hi)}</text>
    <text x="${p - 5}" y="${h - p}" text-anchor="end">${compact(lo)}</text><text x="${p - 5}" y="20" text-anchor="end">${compact(hi)}</text></svg>`;
}
function confusion({ labels, matrix }) {
  const mx = Math.max(...matrix.flat()) || 1;
  const head = `<tr><th></th>${labels.map(l => `<th>Pred ${esc(trunc(l, 12))}</th>`).join('')}</tr>`;
  const rows = matrix.map((r, i) => `<tr><th>Actual ${esc(trunc(labels[i], 12))}</th>${r.map((v, j) => {
    const a = (v / mx * 0.85 + 0.05).toFixed(2), good = i === j;
    return `<td style="background:${good ? `rgba(15,157,88,${a})` : `rgba(224,86,27,${(v / mx * 0.8).toFixed(2)})`};font-weight:700">${v}</td>`;
  }).join('')}</tr>`).join('');
  return `<table class="cm">${head}${rows}</table>`;
}
function table(cols, rows, { numeric = [] } = {}) {
  return `<div class="scroll"><table><thead><tr>${cols.map((c, i) => `<th class="${numeric.includes(i) ? 'num' : ''}">${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r => `<tr>${r.map((v, i) => `<td class="${numeric.includes(i) ? 'num' : ''}">${v === null ? '<span class="muted">—</span>' : esc(typeof v === 'number' ? num(v) : v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
const previewTable = p => table(p.columns, p.rows, { numeric: p.rows[0] ? p.rows[0].map((v, i) => typeof v === 'number' ? i : -1).filter(i => i >= 0) : [] });

// ───────────────────────────── shell: stepper & navigation ─────────────────────────────
function stepState(id) {
  const done = { upload: !!S.profile, prep: !!S.prep, eda: !!S.eda, models: !!S.train, predict: S.predicted, importance: !!S.imp }[id];
  const enabled = { upload: true, prep: !!S.profile, eda: !!S.prep, models: !!S.prep, predict: !!S.train, importance: !!S.train }[id];
  return { done, enabled };
}
function renderStepper() {
  $('#stepper').innerHTML = STEPS.map((s, i) => {
    const { done, enabled } = stepState(s.id);
    return `<button class="step ${S.step === s.id ? 'active' : ''} ${done ? 'done' : ''}" data-go="${s.id}" ${enabled ? '' : 'disabled'}><span class="n">${done && S.step !== s.id ? '✓' : i + 1}</span><b>${s.label}</b></button>`;
  }).join('');
  $$('#stepper [data-go]').forEach(b => b.onclick = () => go(b.dataset.go));
  const tag = $('#dsTag');
  tag.hidden = !S.filename;
  if (S.filename) tag.textContent = S.filename + (S.prep ? ` · ${S.prep.target} (${S.prep.task})` : '');
}
function go(step) {
  S.step = step; renderStepper(); window.scrollTo({ top: 0 });
  ({ upload: viewUpload, prep: viewPrep, eda: viewEda, models: viewModels, predict: viewPredict, importance: viewImportance })[step]();
}
const view = html => { $('#view').innerHTML = html; };
const nextBtn = (to, label) => `<button class="btn primary" data-next="${to}">${label} →</button>`;
const bindNext = () => $$('[data-next]').forEach(b => b.onclick = () => go(b.dataset.next));

// ───────────────────────────── 1 · upload ─────────────────────────────
async function ingest(promise) {
  const j = await run('Reading dataset…', () => promise());
  if (!j) return;
  Object.assign(S, {
    sid: j.session_id, filename: j.filename, profile: j.profile, prep: null, eda: null, train: null, schema: null,
    imp: null, pred: null, predicted: false, form: {}, predModel: null, impModel: null, sel: null,
    opts: { target: j.profile.suggested_target, task: 'auto', drop_duplicates: true, numeric_missing: 'median',
            categorical_missing: 'most_frequent', outliers: 'keep', scale: true, drop_columns: [] },
  });
  toast(`Loaded ${j.filename}: ${j.profile.rows.toLocaleString()} rows × ${j.profile.columns} columns`, 'info');
  go('upload');
}
const uploadFile = f => ingest(async () => {
  const fd = new FormData(); fd.append('file', f);
  return (await api('/upload', { method: 'POST', body: fd })).json();
});
const loadSample = name => ingest(async () => (await api('/samples/' + encodeURIComponent(name), { method: 'POST' })).json());

async function viewUpload() {
  if (!S.samples) { try { S.samples = await getJSON('/samples'); } catch { S.samples = []; } }
  const p = S.profile;
  view(`
  <div class="card"><h2>1 · Upload your dataset</h2>
    <p class="lead">PredictIQ reads your CSV, detects column types and checks data quality. Your data stays on this machine.</p>
    <div class="drop" id="drop" role="button" tabindex="0"><big>Drop a CSV file here, or click to browse</big>
      <span class="muted">First row = column names · up to 50 MB · include the column you want to predict</span>
      <input type="file" id="file" accept=".csv,.tsv,.txt" hidden></div>
    ${S.samples.length ? `<h3 style="margin-top:18px">…or try a sample dataset</h3><div class="samples">${S.samples.map(s =>
      `<button class="sample" data-sample="${esc(s.file)}"><b>${esc(s.title)}</b><span>${esc(s.description)}</span></button>`).join('')}</div>` : ''}
  </div>
  ${p ? `
  <div class="kpis">
    <div class="kpi"><b>${p.rows.toLocaleString()}</b><span>rows</span></div><div class="kpi"><b>${p.columns}</b><span>columns</span></div>
    <div class="kpi"><b>${p.numeric}</b><span>numeric</span></div><div class="kpi"><b>${p.categorical}</b><span>categorical</span></div>
    <div class="kpi"><b>${p.missing_cells.toLocaleString()}</b><span>missing cells (${p.missing_pct}%)</span></div>
    <div class="kpi"><b>${p.duplicate_rows}</b><span>duplicate rows</span></div></div>
  <div class="card"><h3>Columns detected</h3>
    ${table(['Column', 'Type', 'Dtype', 'Missing', 'Unique', 'Examples'], p.column_info.map(c =>
      [c.name, c.kind, c.dtype, `${c.missing} (${c.missing_pct}%)`, c.unique, c.sample.join(', ')]))}
  </div>
  <div class="card"><h3>Preview (first rows)</h3>${previewTable(p.preview)}
    <div class="actions">${nextBtn('prep', 'Continue to preprocessing')}</div></div>` : ''}`);
  const drop = $('#drop'), file = $('#file');
  drop.onclick = () => file.click();
  drop.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); file.click(); } };
  file.onchange = () => file.files[0] && uploadFile(file.files[0]);
  ['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', e => e.dataTransfer.files[0] && uploadFile(e.dataTransfer.files[0]));
  $$('[data-sample]').forEach(b => b.onclick = () => loadSample(b.dataset.sample));
  bindNext();
}

// ───────────────────────────── 2 · preprocess ─────────────────────────────
function viewPrep() {
  if (!S.profile) return go('upload');
  const o = S.opts, cols = S.profile.column_info.map(c => c.name);
  const sel = (name, options) => `<select data-opt="${name}">${options.map(([v, l]) => `<option value="${v}" ${String(o[name]) === v ? 'selected' : ''}>${esc(l)}</option>`).join('')}</select>`;
  view(`
  <div class="card"><h2>2 · Data preprocessing</h2>
    <p class="lead">Choose what to predict and how to prepare the data. Missing-value filling and scaling are learned from the training split only, so no information leaks from the test data.</p>
    <div class="formgrid">
      <div><label class="f">Target column (what to predict)</label>
        <select data-opt="target">${cols.map(c => `<option ${c === o.target ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></div>
      <div><label class="f">Prediction task</label>${sel('task', [['auto', 'Detect automatically'], ['classification', 'Classification (categories)'], ['regression', 'Regression (a number)']])}</div>
      <div><label class="f">Missing numeric values</label>${sel('numeric_missing', [['median', 'Fill with median'], ['mean', 'Fill with mean'], ['drop', 'Drop those rows']])}</div>
      <div><label class="f">Missing categorical values</label>${sel('categorical_missing', [['most_frequent', 'Fill with most frequent'], ['drop', 'Drop those rows']])}</div>
      <div><label class="f">Outliers</label>${sel('outliers', [['keep', 'Keep as they are'], ['clip', 'Clip to 1.5 × IQR fences']])}</div>
    </div>
    <div class="checks" style="margin-top:14px">
      <label class="check"><input type="checkbox" data-opt="drop_duplicates" ${o.drop_duplicates ? 'checked' : ''}><div><b>Remove duplicate rows</b><span>${S.profile.duplicate_rows} found</span></div></label>
      <label class="check"><input type="checkbox" data-opt="scale" ${o.scale ? 'checked' : ''}><div><b>Scale numeric features</b><span>Standardise to mean 0, std 1 (helps linear &amp; distance models)</span></div></label>
    </div>
    <h3 style="margin-top:18px">Columns to ignore <span class="muted small">(IDs, names and constant columns are removed automatically)</span></h3>
    <div class="checks" id="dropCols" style="margin-top:8px">${cols.filter(c => c !== o.target).map(c =>
      `<label class="check"><input type="checkbox" data-drop="${esc(c)}" ${o.drop_columns.includes(c) ? 'checked' : ''}><div><b>${esc(c)}</b></div></label>`).join('')}</div>
    <div class="actions"><button class="btn primary" id="applyPrep">Apply preprocessing</button></div>
  </div>
  ${S.prep ? prepReport() : ''}`);
  $$('[data-opt]').forEach(el => el.onchange = () => {
    const k = el.dataset.opt; o[k] = el.type === 'checkbox' ? el.checked : el.value;
    if (k === 'target') { o.drop_columns = o.drop_columns.filter(c => c !== o.target); viewPrep(); }
  });
  $$('[data-drop]').forEach(el => el.onchange = () => {
    o.drop_columns = el.checked ? [...new Set([...o.drop_columns, el.dataset.drop])] : o.drop_columns.filter(c => c !== el.dataset.drop);
  });
  $('#applyPrep').onclick = async () => {
    const r = await run('Cleaning data…', () => postJSON(`/sessions/${S.sid}/preprocess`, o));
    if (!r) return;
    Object.assign(S, { prep: r, eda: null, train: null, schema: null, imp: null, pred: null, predicted: false, form: {}, sel: null });
    go('prep');
  };
  bindNext();
}
function prepReport() {
  const r = S.prep;
  return `
  <div class="kpis">
    <div class="kpi"><b>${r.rows_before.toLocaleString()} → ${r.rows_after.toLocaleString()}</b><span>rows</span></div>
    <div class="kpi"><b>${r.features.length}</b><span>features</span></div>
    <div class="kpi"><b>${r.encoded_features}</b><span>model input columns</span></div>
    <div class="kpi"><b style="text-transform:capitalize">${esc(r.task)}</b><span>task for “${esc(r.target)}”</span></div></div>
  <div class="card"><h3>What was done</h3><ul class="steps">${r.steps.map(s =>
    `<li><span class="dot">✓</span><div><b>${esc(s.title)}</b><div class="muted small">${esc(s.detail)}</div></div></li>`).join('')}</ul>
    ${r.dropped_columns.length ? `<h3 style="margin-top:14px">Columns removed</h3>${table(['Column', 'Reason'], r.dropped_columns.map(d => [d.column, d.reason]))}` : ''}</div>
  <div class="card"><h3>Cleaned data preview</h3>${previewTable(r.preview)}
    <div class="actions">${nextBtn('eda', 'Explore the data')}<a class="btn" href="/api/sessions/${S.sid}/clean.csv" download>Download cleaned CSV</a></div></div>`;
}

// ───────────────────────────── 3 · EDA ─────────────────────────────
async function viewEda() {
  if (!S.prep) return go('prep');
  if (!S.eda) {
    view('<div class="card"><h2>3 · Exploratory data analysis</h2><p class="muted">Analysing…</p></div>');
    S.eda = await run('Analysing dataset…', () => getJSON(`/sessions/${S.sid}/eda`));
    if (!S.eda) return go('prep');
    renderStepper();
  }
  const e = S.eda, td = e.target_distribution;
  view(`
  <div class="card"><h2>3 · Exploratory data analysis</h2>
    <p class="lead">${e.rows.toLocaleString()} cleaned rows · predicting <b>${esc(e.target)}</b> (${e.task}).</p>
    ${e.insights.length ? `<div class="callout"><b>Key observations</b><ul class="insights">${e.insights.map(i => `<li>${esc(i)}</li>`).join('')}</ul></div>` : ''}
  </div>
  <div class="grid g2">
    <div class="card"><h3>Target distribution: ${esc(e.target)}</h3>
      ${td.type === 'classes' ? hbar(td.values.map(v => ({ label: v.label, value: v.count })), { fmt: v => v.toLocaleString() }) : histogram(td)}</div>
    <div class="card"><h3>${e.target_correlation.length ? `Correlation with ${esc(e.target)}` : 'Correlation with target'}</h3>
      ${e.target_correlation.length ? hbar(e.target_correlation.map(t => ({ label: t.name, value: t.corr })), { diverge: true, fmt: v => v.toFixed(2) })
        + (e.task === 'classification' ? '<p class="hint">Classes are encoded as numbers in alphabetical order for this view.</p>' : '')
        : '<p class="muted">No numeric features to correlate.</p>'}</div>
  </div>
  ${e.stats.length ? `<div class="card"><h3>Statistical summary</h3>${table(['Feature', 'Count', 'Missing', 'Mean', 'Std', 'Min', '25%', 'Median', '75%', 'Max', 'Skew', 'Outliers'],
      e.stats.map(s => [s.name + (s.is_target ? ' (target)' : ''), s.count, s.missing, s.mean, s.std, s.min, s.q1, s.median, s.q3, s.max, s.skew, s.outliers]), { numeric: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] })}</div>` : ''}
  ${e.histograms.length ? `<div class="card"><h3>Distributions (histograms)</h3><div class="grid g3">${e.histograms.map(h => `<div class="minicard"><h3>${esc(h.name)}</h3>${histogram(h)}</div>`).join('')}</div></div>
  <div class="card"><h3>Spread &amp; outliers (box plots)</h3><p class="muted small">Box = middle 50% of values, line = median, whiskers = typical range, red circles = potential outliers.</p>
    <div class="grid g3">${e.boxes.map(b => `<div class="minicard"><h3>${esc(b.name)}</h3>${boxplot(b)}</div>`).join('')}</div></div>` : ''}
  ${e.correlation.columns.length > 1 ? `<div class="card"><h3>Correlation heatmap</h3><p class="muted small">Purple = move together, orange = move in opposite directions.</p>${heatmap(e.correlation)}</div>` : ''}
  ${e.categoricals.length ? `<div class="card"><h3>Categorical features</h3><div class="grid g3">${e.categoricals.map(c =>
      `<div class="minicard"><h3>${esc(c.name)} <span class="muted small">· ${c.unique} values</span></h3>${hbar(c.values.map(v => ({ label: v.label, value: v.count })), { w: 380, labelW: 110, fmt: v => v.toLocaleString() })}</div>`).join('')}</div></div>` : ''}
  ${e.group_means.length ? `<div class="card"><h3>Average of each numeric feature by ${esc(e.target)}</h3><p class="muted small">Large gaps between classes suggest the feature helps tell them apart.</p>
    <div class="grid g3">${e.group_means.map(g => `<div class="minicard"><h3>${esc(g.name)}</h3>${hbar(g.values.map(v => ({ label: v.label, value: v.mean })), { w: 380, labelW: 90, fmt: compact })}</div>`).join('')}</div></div>` : ''}
  <div class="actions">${nextBtn('models', 'Train &amp; compare models')}</div>`);
  bindNext();
}

// ───────────────────────────── 4 · models ─────────────────────────────
function viewModels() {
  if (!S.prep) return go('prep');
  const p = S.prep, clf = p.task === 'classification';
  S.sel = S.sel || new Set(p.available_models.map(m => m.key));
  view(`
  <div class="card"><h2>4 · Train &amp; compare machine-learning models</h2>
    <p class="lead">Each model learns from the training split and is scored on rows it has never seen. The best performer is selected automatically.</p>
    <div class="checks">${p.available_models.map(m => `<label class="check"><input type="checkbox" data-model="${m.key}" ${S.sel.has(m.key) ? 'checked' : ''}><div><b>${esc(m.name)}</b><span>${esc(m.description)}</span></div></label>`).join('')}</div>
    <div class="formgrid" style="margin-top:14px">
      <div><label class="f">Test set size: <span id="tsv">${Math.round(S.testSize * 100)}%</span></label><input type="range" id="ts" min="10" max="40" step="5" value="${S.testSize * 100}"><div class="hint">Share of rows held back for evaluation</div></div>
      <div><label class="f">Cross-validation folds</label><select id="cv">${[3, 5, 10].map(n => `<option ${n === S.cv ? 'selected' : ''}>${n}</option>`).join('')}</select><div class="hint">Extra stability check on the training data</div></div>
    </div>
    <div class="actions"><button class="btn primary" id="trainBtn">Train ${S.sel.size} model${S.sel.size === 1 ? '' : 's'}</button></div>
  </div>
  <div id="results">${S.train ? trainReport() : ''}</div>`);
  $$('[data-model]').forEach(el => el.onchange = () => {
    el.checked ? S.sel.add(el.dataset.model) : S.sel.delete(el.dataset.model);
    $('#trainBtn').textContent = `Train ${S.sel.size} model${S.sel.size === 1 ? '' : 's'}`; $('#trainBtn').disabled = !S.sel.size;
  });
  $('#ts').oninput = e => { S.testSize = e.target.value / 100; $('#tsv').textContent = e.target.value + '%'; };
  $('#cv').onchange = e => (S.cv = +e.target.value);
  $('#trainBtn').disabled = !S.sel.size;
  $('#trainBtn').onclick = async () => {
    const r = await run('Training models… this can take a little while', () =>
      postJSON(`/sessions/${S.sid}/train`, { models: [...S.sel], test_size: S.testSize, cv_folds: S.cv }));
    if (!r) return;
    Object.assign(S, { train: r, schema: null, imp: null, pred: null, predicted: false, predModel: null, impModel: null, form: {} });
    go('models');
  };
  bindNext();
}
function trainReport() {
  const t = S.train, clf = t.task === 'classification', ok = t.results.filter(r => !r.error), bad = t.results.filter(r => r.error);
  const metricCols = clf ? [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1']].concat(ok.some(r => r.metrics.roc_auc != null) ? [['roc_auc', 'ROC AUC']] : [])
    : [['r2', 'R²'], ['mae', 'MAE'], ['rmse', 'RMSE'], ['mse', 'MSE']];
  const best = ok[0], d = t.detail;
  return `
  <div class="card"><div class="card-h"><h3>Model comparison</h3><span class="muted small">${t.train_rows.toLocaleString()} train rows · ${t.test_rows.toLocaleString()} test rows${t.cv_folds ? ` · ${t.cv_folds}-fold CV` : ''}${t.average ? ` · ${esc(t.average)} averaging` : ''}</span></div>
    <div class="callout"><span class="tag best">Best</span> <b>${esc(t.best_name)}</b> — ${esc(t.summary)}</div>
    <div class="scroll"><table><thead><tr><th>#</th><th>Model</th>${metricCols.map(([, l]) => `<th class="num">${l}</th>`).join('')}<th class="num">CV ${esc(t.primary_metric)}</th><th class="num">Time</th></tr></thead><tbody>
    ${ok.map(r => `<tr class="${r.is_best ? 'best' : ''}"><td>${r.rank}</td><td>${esc(r.name)} ${r.is_best ? '<span class="tag best">best</span>' : ''}</td>
      ${metricCols.map(([k]) => `<td class="num">${clf && k !== 'roc_auc' ? pct(r.metrics[k]) : num(r.metrics[k])}</td>`).join('')}
      <td class="num">${r.cv_mean == null ? '—' : num(r.cv_mean) + ' ± ' + num(r.cv_std, 2)}</td><td class="num">${r.seconds}s</td></tr>`).join('')}
    ${bad.map(r => `<tr><td>—</td><td>${esc(r.name)}</td><td colspan="${metricCols.length + 2}" class="muted">failed: ${esc(r.error)}</td></tr>`).join('')}</tbody></table></div>
    <p class="hint">${clf ? 'Precision: of predicted positives, how many were right. Recall: of real positives, how many were found. F1: balance of the two.' : 'R² = share of variance explained (1 is perfect). MAE/RMSE are average errors in the target’s own units.'}</p>
  </div>
  <div class="grid g2">
    <div class="card"><h3>${esc(t.primary_metric)} by model</h3>${hbar(ok.map(r => ({ label: r.name, value: r.primary })), { fmt: v => v.toFixed(3), w: 520, labelW: 150 })}</div>
    <div class="card">${clf
      ? `<h3>Confusion matrix · ${esc(t.best_name)}</h3><p class="muted small">Rows = actual, columns = predicted. Green diagonal = correct.</p>${confusion(d.confusion_matrix)}`
      : `<h3>Predicted vs actual · ${esc(t.best_name)}</h3><p class="muted small">Points close to the dashed line are accurate predictions.</p>${scatter(d.pred_vs_actual)}`}</div>
  </div>
  <div class="actions">${nextBtn('predict', 'Make predictions')}<a class="btn" href="/api/sessions/${S.sid}/model" download>Download best model (.joblib)</a></div>`;
}

// ───────────────────────────── 5 · predict ─────────────────────────────
async function viewPredict() {
  if (!S.train) return go('models');
  if (!S.schema) {
    S.schema = await run('Preparing form…', () => getJSON(`/sessions/${S.sid}/schema`));
    if (!S.schema) return go('models');
    S.predModel = S.schema.best; S.form = {};
    S.schema.fields.forEach(f => (S.form[f.name] = f.default ?? ''));
  }
  const sc = S.schema;
  view(`
  <div class="card"><h2>5 · Predict new records</h2>
    <p class="lead">Enter values for a new record to predict <b>${esc(sc.target)}</b>. Leave a field blank if unknown — it will be filled using the training data.</p>
    <div class="formgrid">${sc.fields.map(f => `<div><label class="f">${esc(f.name)}${f.type === 'numeric' ? ` <span class="muted small">(${num(f.min)} – ${num(f.max)})</span>` : ''}</label>
      ${f.type === 'numeric'
        ? `<input type="number" step="any" data-f="${esc(f.name)}" value="${esc(S.form[f.name] ?? '')}">`
        : `<select data-f="${esc(f.name)}"><option value="">(unknown)</option>${f.choices.map(c => `<option ${String(c) === String(S.form[f.name]) ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>`}</div>`).join('')}
      <div><label class="f">Model</label><select id="pm">${sc.models.map(m => `<option value="${m.key}" ${m.key === S.predModel ? 'selected' : ''}>${esc(m.name)}${m.is_best ? ' (best)' : ''}</option>`).join('')}</select></div></div>
    <div class="actions"><button class="btn primary" id="predBtn">Predict</button></div>
  </div>
  <div id="predOut">${S.pred ? predReport() : ''}</div>
  <div class="card"><h3>Batch prediction</h3><p class="muted small">Upload a CSV containing the feature columns (${sc.fields.map(f => esc(f.name)).join(', ')}) and download it back with predictions added.</p>
    <div class="actions"><input type="file" id="batch" accept=".csv,.tsv,.txt"></div></div>
  <div class="actions">${nextBtn('importance', 'See what drives the predictions')}</div>`);
  $$('[data-f]').forEach(el => el.oninput = el.onchange = () => (S.form[el.dataset.f] = el.value));
  $('#pm').onchange = e => (S.predModel = e.target.value);
  $('#predBtn').onclick = async () => {
    const r = await run('Predicting…', () => postJSON(`/sessions/${S.sid}/predict`, { values: S.form, model: S.predModel }));
    if (!r) return;
    S.pred = r; S.predicted = true; renderStepper(); $('#predOut').innerHTML = predReport();
    $('#predOut').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };
  $('#batch').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    await run('Predicting file…', async () => {
      const fd = new FormData(); fd.append('file', f);
      const r = await api(`/sessions/${S.sid}/predict-csv?model=${encodeURIComponent(S.predModel)}`, { method: 'POST', body: fd });
      const a = document.createElement('a'); a.href = URL.createObjectURL(await r.blob()); a.download = 'predictions.csv'; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
      toast('Predictions downloaded as predictions.csv', 'info');
    });
    e.target.value = '';
  };
  bindNext();
}
function predReport() {
  const r = S.pred, clf = r.task === 'classification', ex = r.explanation;
  const head = clf
    ? `<div class="bigpred">${esc(r.prediction)}</div><div><div class="muted small">Predicted ${esc(r.target)}</div>${r.confidence != null ? `<b>${pct(r.confidence)}</b> <span class="muted">confidence</span>` : ''}</div>`
    : `<div class="bigpred">${num(r.prediction, 2)}</div><div><div class="muted small">Predicted ${esc(r.target)}</div>${r.typical_error ? `<span class="muted">typical error ± ${num(r.typical_error, 2)}</span>` : ''}</div>`;
  return `
  <div class="card"><div class="card-h"><h3>Prediction · ${esc(r.model_name)}</h3></div>
    <div class="result">${head}</div>
    ${r.imputed_fields.length ? `<div class="callout warn small">Left blank and filled automatically: ${r.imputed_fields.map(esc).join(', ')}</div>` : ''}
    ${r.probabilities ? `<h3 style="margin-top:14px">Class probabilities</h3>${r.probabilities.map(p =>
      `<div class="prob"><span>${esc(trunc(p.label, 16))}</span><div class="track"><div class="fill" style="width:${(p.probability * 100).toFixed(1)}%"></div></div><span class="right mono">${pct(p.probability)}</span></div>`).join('')}` : ''}
  </div>
  <div class="grid g2">
    <div class="card"><h3>Why this prediction?</h3><p class="muted small">Each bar shows the ${esc(ex.basis)} when that feature is replaced by a typical value. Green pushed the result towards this outcome; orange pushed it away.</p>
      ${hbar(ex.items.slice(0, 10).map(i => ({ label: `${i.feature} = ${typeof i.value === 'number' ? num(i.value) : i.value ?? '?'}`, value: i.effect })),
        { diverge: true, w: 520, labelW: 190, fmt: v => (v > 0 ? '+' : '') + (clf ? (v * 100).toFixed(1) + ' pp' : compact(v)) })}</div>
    <div class="card"><h3>What other models say</h3>${table(['Model', 'Prediction'], r.all_models.map(m => [m.name, typeof m.prediction === 'number' ? num(m.prediction, 2) : m.prediction]))}
      <p class="hint">Agreement between models is a rough sign of a reliable prediction.</p></div>
  </div>`;
}

// ───────────────────────────── 6 · importance ─────────────────────────────
async function viewImportance(modelKey) {
  if (!S.train) return go('models');
  const key = modelKey || S.impModel || S.train.best;
  if (!S.imp || S.imp.model !== key) {
    S.imp = await run('Measuring feature importance…', () => getJSON(`/sessions/${S.sid}/importance?model=${encodeURIComponent(key)}`));
    if (!S.imp) return go('models');
    S.impModel = key; renderStepper();
  }
  const m = S.imp, ok = S.train.results.filter(r => !r.error);
  view(`
  <div class="card"><h2>6 · Feature importance &amp; explainability</h2>
    <p class="lead">Which input variables matter most for the model’s predictions?</p>
    <div class="formgrid"><div><label class="f">Model</label><select id="im">${ok.map(r => `<option value="${r.key}" ${r.key === key ? 'selected' : ''}>${esc(r.name)}${r.is_best ? ' (best)' : ''}</option>`).join('')}</select></div></div>
    <div class="callout">${esc(m.summary)}</div>
    ${hbar(m.items.map(i => ({ label: i.feature, value: i.percent })), { fmt: v => v.toFixed(1) + '%', w: 680, labelW: 170, rowH: 30 })}
    <p class="hint">Method: ${esc(m.method)} — each feature is shuffled and the drop in ${esc(m.metric)} is measured, so it works for every model type.</p>
  </div>
  <div class="card"><h3>Details</h3>${table(['Feature', 'Share of importance', `Drop in ${m.metric}`, '± std'], m.items.map(i => [i.feature, i.percent.toFixed(1) + '%', i.importance, i.std]), { numeric: [1, 2, 3] })}
    <div class="callout warn small" style="margin-top:12px"><b>Read with care:</b> importance describes what the <i>model</i> relies on. It does not prove that changing a feature <i>causes</i> a different outcome, and correlated features can share or hide each other’s importance.</div>
    <div class="actions"><button class="btn" data-next="prep">Start over with other settings</button><button class="btn" data-next="upload">Use another dataset</button></div></div>`);
  $('#im').onchange = e => viewImportance(e.target.value);
  bindNext();
}

// ───────────────────────────── boot ─────────────────────────────
renderStepper();
viewUpload();
