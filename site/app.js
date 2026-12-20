/* WorldIDE Project Homepage — interactive readout board, results explorer, lightbox & clipboard */

const demoCases = {
  cooccurrence: {
    badge: 'OST-Bench · Turn 5',
    qLabel: 'Query at Turn 5 (only Turns 1–5 observed)',
    qText: 'In which turn did the green plant with oval leaves and the rounded white ceramic sink appear simultaneously?',
    oursLabel: 'WorldIDE (ours)',
    oursVal: 'Turn 2 ✓',
    oursNote: 'Matches exact ground-truth co-occurrence',
    refLabel: 'Comparison baselines',
    refVal: 'Turns 10 / 11 / 6 ✗',
    refNote: 'VideoChat3 / JoyAI / Mage-VL exceed observed horizon'
  },
  reuse: {
    badge: 'SIS-Bench · Table 7',
    qLabel: 'Complete 4,856-question evaluation (1,601 videos)',
    qText: 'Can one cached visual-prefix state per video serve every question without re-encoding, and does it remain bound to the observed video?',
    oursLabel: 'Shared visual prefix (same video)',
    oursVal: '77.90% (−67.03% encodes)',
    oursNote: 'Exact match with direct decoding (4,856 → 1,601 encodes)',
    refLabel: 'Substituted wrong-video state',
    refVal: '52.16% (−25.74 pp)',
    refNote: 'Answer-blind cyclic derangement drops accuracy by a third'
  },
  probe: {
    badge: 'State Plane & PairAcc · Tables 6 & 8',
    qLabel: 'Representation diagnostics beyond aggregate accuracy',
    qText: 'When two models achieve nearly identical benchmark means (Joint 66.86 vs. WorldIDE 66.95), do their internal spatial representations agree?',
    oursLabel: 'WorldIDE (ours)',
    oursVal: 'e_d = 0.546 m · 37.96% PairAcc',
    oursNote: '−0.060 m residual vs. Joint (95% CI [0.031, 0.088]); +24.09 pp first-seen vs. Base',
    refLabel: 'Joint Control / Official Base',
    refVal: 'e_d = 0.605 / 0.621 m',
    refNote: 'First-seen PairAcc: 34.31% (Joint) / 13.87% (Base)'
  }
};

function renderDemo(key) {
  const item = demoCases[key];
  if (!item) return;
  document.getElementById('demo-badge').textContent = item.badge;
  document.getElementById('demo-q-label').textContent = item.qLabel;
  document.getElementById('demo-q-text').textContent = item.qText;
  document.getElementById('demo-ours-label').textContent = item.oursLabel;
  document.getElementById('demo-ours-val').textContent = item.oursVal;
  document.getElementById('demo-ours-note').textContent = item.oursNote;
  document.getElementById('demo-ref-label').textContent = item.refLabel;
  document.getElementById('demo-ref-val').textContent = item.refVal;
  document.getElementById('demo-ref-note').textContent = item.refNote;

  document.querySelectorAll('[data-demo]').forEach(btn => {
    btn.setAttribute('aria-pressed', String(btn.dataset.demo === key));
  });
}

document.querySelectorAll('[data-demo]').forEach(btn => {
  btn.addEventListener('click', () => renderDemo(btn.dataset.demo));
});

const comparisons = {
  main: {
    title: 'Matched 3-benchmark evaluation (Tables 1–4)',
    note: 'Complete official test populations evaluated under identical greedy-decoding protocols: OST-Bench (9,528 items), UCS-Bench (8,114 Qs), and SIS-Bench (4,856 Qs). Strongest published references (own protocols): Gemini-2.0-Flash Thinking (54.2 OST), DirectMe (50.5 UCS), Gemini-3-Flash (71.6 SIS).',
    caption: 'Complete greedy-decoding accuracy (%) across three spatial benchmarks.',
    columns: ['Model', 'OST-Bench ↑', 'UCS-Bench ↑', 'SIS-Bench ↑', '3-Bench Mean ↑'],
    rows: [
      ['Official Qwen3-VL-8B', 50.78, 45.24, 65.09, 53.70],
      ['Joint Control (chrono_source35)', 64.10, 58.71, 77.76, 66.86],
      ['WorldIDE (ours)', 64.55, 58.39, 77.90, 66.95]
    ],
    highlightRow: 2,
    charts: [
      { label: 'OST-Bench (%)', col: 1, max: 100, suffix: '%' },
      { label: 'UCS-Bench (%)', col: 2, max: 100, suffix: '%' },
      { label: 'SIS-Bench (%)', col: 3, max: 100, suffix: '%' },
      { label: '3-Bench Mean (%)', col: 4, max: 100, suffix: '%' }
    ]
  },
  ablations: {
    title: 'Leave-one-family-out ablations (Table 5 · fixed 1,421 updates)',
    note: 'Each ablation removes one relation family while holding backbone, initialization, seed (509), and update budget (1,421 steps) fixed. Every removal lowers the 3-benchmark mean.',
    caption: 'Contribution of each relational supervision family (%).',
    columns: ['Training Condition', 'OST ↑', 'UCS ↑', 'SIS ↑', 'Mean ↑'],
    rows: [
      ['w/o observer motion', 65.12, 52.67, 66.66, 61.49],
      ['w/o trajectory', 51.78, 58.37, 76.57, 62.24],
      ['w/o categorical', 66.60, 53.91, 77.35, 65.95],
      ['w/o metric', 63.80, 57.70, 77.40, 66.30],
      ['WorldIDE (full)', 64.55, 58.39, 77.90, 66.95]
    ],
    highlightRow: 4,
    charts: [
      { label: 'OST-Bench (%)', col: 1, max: 100, suffix: '%' },
      { label: 'UCS-Bench (%)', col: 2, max: 100, suffix: '%' },
      { label: 'SIS-Bench (%)', col: 3, max: 100, suffix: '%' },
      { label: '3-Bench Mean (%)', col: 4, max: 100, suffix: '%' }
    ]
  },
  reuse: {
    title: 'Native state reuse & source substitution (Table 7 · SIS-Bench)',
    note: 'Encoding each of the 1,601 SIS videos once and reusing its visual-prefix state across all 4,856 questions preserves exact accuracy (77.90%) while reducing encodings by 67.03%. Answer-blind wrong-video state substitution drops accuracy by 25.74 pp.',
    caption: 'Complete SIS-Bench (4,856 questions / 1,601 videos) functional state tests.',
    columns: ['Execution Mode', 'SIS Accuracy (%) ↑', 'Visual-Prefix Encodes ↓', 'Δ vs. Direct'],
    rows: [
      ['Wrong-video substitution (deranged)', 52.16, 1601, '−25.74 pp'],
      ['Direct (per-question encode)', 77.90, 4856, 'baseline'],
      ['Shared-prefix reuse (1 encode / video)', 77.90, 1601, '0.00 pp · −67.03% encodes']
    ],
    highlightRow: 2,
    charts: [
      { label: 'SIS Accuracy (%)', col: 1, max: 100, suffix: '%' },
      { label: 'Visual-Prefix Encodes (lower = cheaper)', col: 2, max: 5000, suffix: '', integer: true }
    ]
  },
  probes: {
    title: 'Cross-operation PairAcc & State Plane geometry (Tables 6 & 8)',
    note: 'Controlled history pairs (626 pairs) localize cross-operation gains to first-seen temporal readout (+24.09 pp vs. Base; +14.71 pp trajectory interaction). On 14,435 task-blind State Plane queries (514 endpoints), WorldIDE lowers internal distance–displacement residual e_d from 0.605 m (Joint) to 0.546 m.',
    caption: 'Native PairAcc (%) and matched task-blind State Plane recovery.',
    columns: ['Model', 'First-seen PairAcc (%) ↑', 'Query Acc (%) ↑', 'Residual e_d (m) ↓', 'Bearing e_θ (°) ↓'],
    rows: [
      ['Official Qwen3-VL-8B', 13.87, 52.64, 0.621, 15.06],
      ['Joint Control (chrono_source35)', 34.31, 53.15, 0.605, 16.46],
      ['WorldIDE (ours)', 37.96, 53.70, 0.546, 14.97]
    ],
    highlightRow: 2,
    charts: [
      { label: 'First-seen PairAcc (%) ↑', col: 1, max: 50, suffix: '%' },
      { label: 'State Plane Query Acc (%) ↑', col: 2, max: 100, suffix: '%' },
      { label: 'Distance–Displacement Residual e_d (m) ↓', col: 3, max: 0.75, suffix: ' m', decimals: 3 }
    ]
  }
};

function formatCell(val, colIndex, key) {
  if (typeof val !== 'number') return val;
  if (key === 'reuse' && colIndex === 2) return val.toLocaleString('en-US');
  if (key === 'probes' && colIndex === 3) return val.toFixed(3);
  return val.toFixed(2);
}

function renderResults(key) {
  const data = comparisons[key];
  if (!data) return;
  document.getElementById('results-title').textContent = data.title;
  document.getElementById('results-note').textContent = data.note;

  const table = document.getElementById('results-table');
  table.replaceChildren();
  const caption = table.createCaption();
  caption.textContent = data.caption;

  const headRow = table.createTHead().insertRow();
  data.columns.forEach(label => {
    const th = document.createElement('th');
    th.scope = 'col';
    th.textContent = label;
    headRow.append(th);
  });

  const tbody = table.createTBody();
  data.rows.forEach((values, rowIdx) => {
    const tr = tbody.insertRow();
    if (rowIdx === data.highlightRow) tr.classList.add('highlight');
    values.forEach((value, colIdx) => {
      const cell = document.createElement(colIdx === 0 ? 'th' : 'td');
      if (colIdx === 0) cell.scope = 'row';
      cell.textContent = formatCell(value, colIdx, key);
      tr.append(cell);
    });
  });

  const chart = document.getElementById('result-chart');
  chart.replaceChildren();
  data.charts.forEach(spec => {
    const group = document.createElement('div');
    group.className = 'chart-column';
    const title = document.createElement('div');
    title.className = 'chart-title';
    title.textContent = spec.label;
    group.append(title);

    data.rows.forEach((row, rowIdx) => {
      const raw = row[spec.col];
      const barRow = document.createElement('div');
      barRow.className = 'bar-row';
      const barLabel = document.createElement('div');
      barLabel.className = 'bar-label';
      const name = document.createElement('span');
      name.textContent = row[0];
      const valEl = document.createElement('strong');
      if (spec.integer) {
        valEl.textContent = raw.toLocaleString('en-US') + spec.suffix;
      } else {
        valEl.textContent = raw.toFixed(spec.decimals || 2) + spec.suffix;
      }
      barLabel.append(name, valEl);

      const track = document.createElement('div');
      track.className = 'bar-track';
      const fill = document.createElement('div');
      fill.className = 'bar-fill' + (rowIdx === data.highlightRow ? ' ours' : '');
      fill.style.width = Math.min(100, (raw / spec.max) * 100).toFixed(1) + '%';
      track.append(fill);

      barRow.append(barLabel, track);
      group.append(barRow);
    });
    chart.append(group);
  });

  document.querySelectorAll('[data-result]').forEach(btn => {
    const active = btn.dataset.result === key;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  });
}

document.querySelectorAll('[data-result]').forEach(btn => {
  btn.addEventListener('click', () => renderResults(btn.dataset.result));
});
renderResults('main');

/* Reading progress & active nav spy */
const progressBar = document.querySelector('.reading-progress');
const navLinks = Array.from(document.querySelectorAll('.nav-links a'));
const sections = navLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);

function onScroll() {
  const doc = document.documentElement;
  const max = doc.scrollHeight - doc.clientHeight;
  const pct = max > 0 ? Math.min(100, (doc.scrollTop / max) * 100) : 0;
  if (progressBar) progressBar.style.width = pct + '%';

  let current = sections[0]?.id;
  for (const sec of sections) {
    if (sec.getBoundingClientRect().top <= 140) current = sec.id;
  }
  navLinks.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + current));
}
window.addEventListener('scroll', onScroll, { passive: true });
onScroll();

/* Accessible figure lightbox */
const dialog = document.getElementById('lightbox');
const lightboxImg = document.getElementById('lightbox-img');
const lightboxCap = document.getElementById('lightbox-caption');
const lightboxClose = document.getElementById('lightbox-close');

document.querySelectorAll('[data-zoom]').forEach(link => {
  link.addEventListener('click', event => {
    if (!dialog || typeof dialog.showModal !== 'function') return;
    event.preventDefault();
    lightboxImg.src = link.getAttribute('href');
    const img = link.querySelector('img');
    lightboxImg.alt = img ? img.alt : '';
    lightboxCap.textContent = link.dataset.caption || lightboxImg.alt;
    dialog.showModal();
  });
});

if (lightboxClose && dialog) {
  lightboxClose.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
}

/* Clipboard copy buttons */
document.querySelectorAll('[data-copy]').forEach(button => {
  button.addEventListener('click', async () => {
    const target = document.getElementById(button.dataset.copy);
    if (!target) return;
    const original = button.textContent;
    const status = document.getElementById('copy-status');
    try {
      await navigator.clipboard.writeText(target.textContent.trim());
      button.textContent = 'Copied!';
      if (status) status.textContent = 'Copied to clipboard.';
    } catch {
      const range = document.createRange();
      range.selectNodeContents(target);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      button.textContent = 'Selected';
    }
    setTimeout(() => { button.textContent = original; }, 1800);
  });
});
