import { BENCHMARKS } from './view-data.js';

const fmt = new Intl.NumberFormat('en-US');
const pct = value => (Number(value) || 0).toFixed(1) + '%';
const rate = point => point.games ? 100 * point.wins / point.games : 0;
const interval = point => point.interval
  ? pct(point.interval[0]) + ' to ' + pct(point.interval[1])
  : 'Not reported';
const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[char]);
const count = point => fmt.format(point.wins) + ' / ' + fmt.format(point.games);
const historyKey = 'release-history';
const originalRuleKeys = new Set(['strong-planning-counteroffer-20','strong-planning-snake-cards-12',
  'strong-planning-snake-11','strong-planning-outcome-01','mixed','planning-promotion','planning-screens',
  'planning','road','neural','weighted','panel']);
const rulesText = rules => rules === 'classic-knight-preroll-v1' ? 'Only Knight before rolling' :
  rules === 'legacy-preroll-dev' ? 'Historical rules · other development cards could be played before rolling' :
  typeof rules === 'string' && rules ? rules : 'Rules not recorded';
const benchmarkRules = group => rulesText(group.ruleset ?? (originalRuleKeys.has(group.key) ? 'legacy-preroll-dev' : null));

function releaseRows() {
  const first = BENCHMARKS.find(g => g.key === 'mixed');
  const initial = first?.points.find(p => p.label === 'Outcome Planning 01');
  return [
    ...(initial ? [{point:initial,group:first,index:first.points.indexOf(initial)}] : []),
    ...BENCHMARKS.filter(g => g.key.startsWith('strong-')).flatMap(group =>
      group.points.map((point,index) => ({point,group,index})))
  ].sort((a,b) => (a.point.boardStart ?? Infinity) - (b.point.boardStart ?? Infinity) ||
    BENCHMARKS.indexOf(b.group) - BENCHMARKS.indexOf(a.group) || a.index - b.index);
}
const releases = releaseRows();
const graphReference = 'Graph imitation';

function overview(panel, roster) {
  const points = [...new Set([graphReference,...releases.map(d => d.point.label)])].flatMap(label => {
    const match = roster?.find(b => b.name === label);
    const row = panel?.models?.[match?.id];
    const original = releases.find(d => d.point.label === label);
    if (!row || !Number.isInteger(row.wins) || !(row.games > 0) ||
        row.games !== panel.panel?.boards * panel.panel?.seatRotations) return [];
    return [{label,short:original?.point.short ?? 'Graph reference',
      wins:row.wins,games:row.games,interval:row.ci95?.map(v => 100 * v),
      boards:panel.panel.boards,boardStart:panel.panel.seed,
      note:label === graphReference ? 'Earlier trained reference, evaluated on this same comparison panel.' :
        'Same comparison panel as the other points. See the release history below for its original promotion test.',
      history:original}];
  });
  const comparable = points.length === releases.length + 1;
  const names = new Map((roster ?? []).map(b => [b.id,b.name]));
  const enemies = (panel?.panel?.opponents ?? []).map(id => names.get(id) ?? id);
  const lineup = enemies.length > 1 && enemies.every(s => s === enemies[0])
    ? enemies.length + ' copies of ' + enemies[0] : enemies.join(', ');
  const latestRules = panel?.panel?.ruleset ??
    (panel?.panel?.revision === '2714cba63f68600314a887d1e81529c246666c7f' ? 'legacy-preroll-dev' : null);
  return comparable ? {
    key:historyKey,tab:'Release history · all models',title:'Win rate by release',
    format:'COMMON BENCHMARK · 1 VS. 3',trend:true,reference:panel.panel.reference * 100,
    description:'Every point faced ' + lineup + ' on the same ' + fmt.format(panel.panel.boards) +
      ' boards with ' + panel.panel.seatRotations + ' seat rotations (' + fmt.format(points[0].games) +
      ' games per model). ' + rulesText(latestRules) + '.',
    points
  } : {
    key:historyKey,tab:'Release history · all models',title:'Win rate by release',
    format:'INDIVIDUAL PROMOTION TESTS',trend:false,
    description:'These are the recorded held-out win rates for each release. The lineup, boards, or rules can change between releases, so only compare a model with the matched control shown for that test.',
    points:releases.map(history => ({...history.point,history}))
  };
}
let mounts = 0;

export function mountView(root) {
  if (!root || root.dataset.viewMounted) return;
  root.dataset.viewMounted = 'true';
  root.classList.add('cb-view');
  const prefix = 'cbv-' + (++mounts);
  const groupId = prefix + '-benchmark';
  const headingId = prefix + '-chart';
  const detailId = prefix + '-detail';
  const svgId = prefix + '-svg';
  root.innerHTML = [
    '<div class="cbv-intro"><div>',
    '<p class="cbv-eyebrow">MODEL LAB / BENCHMARKS</p>',
    '<h1>Training progress</h1>',
    '<p class="cbv-deck">See which catanBot iterations win more games, and which ideas didn’t hold up.</p>',
    '</div><label class="cbv-filter" for="' + groupId + '"><span>Benchmark</span>',
    '<select id="' + groupId + '"></select></label></div>',
    '<div class="cbv-layout"><section class="cbv-card cbv-chart-card" aria-labelledby="' + headingId + '">',
    '<div class="cbv-chart-header"><div><p class="cbv-eyebrow cbv-format"></p><h2 id="' + headingId + '"></h2></div>',
    '<span class="cbv-measure">Win rate</span></div>',
    '<p class="cbv-description"></p><div class="cbv-chart-scroll"><div class="cbv-chart"></div></div>',
    '<div class="cbv-legend" aria-hidden="true"></div>',
    '<p class="cbv-axis-note">Iterations are shown in experiment order. Select a point or a model below for the exact results.</p>',
    '</section><section class="cbv-card cbv-spotlight" id="' + detailId + '" aria-live="polite"></section></div>',
    '<section class="cbv-card cbv-release" aria-labelledby="' + prefix + '-history"><header><p class="cbv-eyebrow">OLDEST → NEWEST</p>',
    '<h2 id="' + prefix + '-history">Release history</h2>',
    '<p>Each release and its matched control played the same opponents on the same boards. Only compare the two rates within a card; the benchmark can change between releases.</p></header>',
    '<ol class="cbv-release-list"></ol></section>',
    '<details class="cbv-card cbv-table-card"><summary>Benchmark results table <span class="cbv-number"></span></summary>',
    '<div class="cbv-table-scroll"><table><caption class="cbv-sr"></caption>',
    '<thead><tr><th scope="col">Model / iteration</th><th scope="col">Wins / games</th>',
    '<th scope="col">Win rate</th><th scope="col">95% interval</th><th scope="col">Matched control</th></tr></thead>',
    '<tbody></tbody></table></div></details>'
  ].join('');

  const $ = selector => root.querySelector(selector);
  const chooser = $('#' + groupId);
  const chart = $('.cbv-chart');
  const chartScroll = $('.cbv-chart-scroll');
  const tbody = $('tbody');
  const spotlight = $('.cbv-spotlight');
  let allReleases = overview();
  let group = allReleases;
  let active = 0;
  let lastWidth;
  let observer;

  chooser.innerHTML = [allReleases,...BENCHMARKS].map(g => '<option value="' + escape(g.key) + '">' + escape(g.tab) + '</option>').join('');

  const historySection = $('.cbv-release');
  historySection.querySelector('ol').innerHTML = releases.map(({point:p,group:g,index}, i) => {
    const gain=p.control ? rate(p)-rate(p.control) : null;
    const pp=gain == null ? '' : (gain >= 0 ? '+' : '−') + Math.abs(gain).toFixed(2) + ' pp';
    const raw=g.description ?? '';
    const matchup=raw.match(/each faced (.*?) on the same boards/i)?.[1] ??
      (g.key === 'mixed' ? 'Scripted baseline, Expansion-focused, Dev-card-focused' : '');
    const source=String(p.source ?? '');
    const sourceLink=source.startsWith('https://github.com/ltwalsdorf/catanBot/') ?
      '<a href="' + escape(source) + '">Full report</a>' : '';
    return '<li class="cbv-release-item"><p class="cbv-release-tag">RELEASE ' + String(i+1).padStart(2,'0') +
      (i===releases.length-1 ? ' · LATEST' : '') + '</p><h3>' + escape(p.label) + '</h3>' +
      '<div class="cbv-release-scores"><div><strong>' + pct(rate(p)) + '</strong><span>' + count(p) + ' wins / games</span></div>' +
      (p.control ? '<div><strong>' + pct(rate(p.control)) + '</strong><span>' + escape(p.control.label) +
      ' · ' + count(p.control) + '</span></div>' : '') + '</div>' +
      (pp ? '<p class="cbv-release-gain">' + pp + ' vs. matched control</p>' : '') +
      '<p class="cbv-release-meta"><b>Opponents:</b> ' + escape(matchup || raw) + '</p>' +
      '<p class="cbv-release-meta">' + escape(benchmarkRules(g)) + '</p>' +
      '<div class="cbv-release-links"><button type="button" data-benchmark-key="' + escape(g.key) +
      '" data-benchmark-index="' + index + '">Open benchmark</button>' + sourceLink + '</div></li>';
  }).join('');
  const renderChart = () => {
    const visibleWidth = chartScroll.clientWidth || 500;
    const desired = 50 + group.points.length * 42;
    const width = Math.max(280, visibleWidth, desired);
    const height = 259;
    const left = 39, right = width - 16, top = 15, bottom = height - 60;
    const step = (right - left) / group.points.length;
    const x = i => left + step * (i + 0.5);
    const high = Math.max(...group.points.flatMap(p => [p.interval?.[1] ?? rate(p), p.control?.interval?.[1] ?? (p.control ? rate(p.control) : 0)]),
      group.reference ?? 0);
    const maximum = Math.min(100, Math.max(30, group.visualMax ?? group.max ?? 0, Math.ceil(high / 10) * 10));
    const y = v => bottom - Math.min(maximum, Math.max(0, v)) / maximum * (bottom - top);
    const ticks = Array.from({length: 6}, (_, i) => i * maximum / 5);
    const drawLine = (x1, y1, x2, y2, name) =>
      '<line class="' + name + '" x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" />';
    const whisker = (point,i) => point.interval ? [
      drawLine(x(i),y(point.interval[0]),x(i),y(point.interval[1]),'cbv-whisker'),
      drawLine(x(i)-4,y(point.interval[0]),x(i)+4,y(point.interval[0]),'cbv-whisker'),
      drawLine(x(i)-4,y(point.interval[1]),x(i)+4,y(point.interval[1]),'cbv-whisker')
    ].join('') : '';
    const line = group.trend ? '<polyline class="cbv-trend" points="' + group.points
      .map((p, i) => x(i) + ',' + y(rate(p))).join(' ') + '" />' : '';
    const range = ticks.map(v => drawLine(left,y(v),right,y(v),'cbv-grid') +
      '<text class="cbv-axis" x="' + (left-7) + '" y="' + (y(v)+4) + '" text-anchor="end">' + Math.round(v) + '%</text>').join('');
    const reference = group.reference == null ? '' : drawLine(left,y(group.reference),right,y(group.reference),'cbv-reference');
    const picked = drawLine(x(active),top,x(active),bottom,'cbv-guide');
    const controls = group.points.map((point, i) => point.control
      ? '<rect class="cbv-control" x="' + (x(i)-4) + '" y="' + (y(rate(point.control))-4) + '" width="8" height="8" rx="1.3"><title>' +
        escape(point.control.label) + ': ' + pct(rate(point.control)) + '</title></rect>'
      : '').join('');
    const labels = group.points.map((point, i) => '<text class="cbv-axis cbv-number-axis' + (i === active ? ' cbv-picked-axis' : '') +
      '" x="' + x(i) + '" y="' + (bottom + 23) + '" text-anchor="middle">' +
      ((step > 87 ? escape(point.short) : '0' + (i + 1)).slice(step > 87 ? 0 : -2)) + '</text>').join('');
    const points = group.points.map((point, i) => {
      const c = x(i), r = y(rate(point)), selected = active === i;
      const highlight = selected ? '<circle class="cbv-marker-ring" cx="' + c + '" cy="' + r + '" r="11" />' : '';
      const w = Math.min(21, step/2);
      const bar = group.trend ? '' : '<rect class="cbv-bar' + (selected ? ' is-selected' : '') + '" x="' + (c-w) +
        '" y="' + Math.min(r, bottom-1) + '" width="' + (2*w) + '" height="' + Math.max(1, bottom-r) + '" rx="4" />';
      return '<g class="cbv-point"><title>' + escape(point.label) + ': ' + pct(rate(point)) + ' (' + count(point) +
        ')</title>' + bar + whisker(point,i) + highlight +
        '<circle class="cbv-marker" cx="' + c + '" cy="' + r + '" r="' + (selected ? 5.7 : 4.3) + '"/>' +
        '<circle class="cbv-hit" cx="' + c + '" cy="' + r + '" r="20" data-point="' + i + '"/></g>';
    }).join('');
    chart.style.width = width + 'px';
    chart.innerHTML = [
      '<svg width="' + width + '" height="' + height + '" viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-labelledby="' + svgId + '">',
      '<title id="' + svgId + '">' + escape(group.title) + ' win rates for ' + group.points.length + ' model iterations. Exact values are available in the results table.</title>',
      range, reference, picked, line, points, controls, labels,
      '<text class="cbv-axis cbv-iteration-axis" x="' + ((left+right)/2) + '" y="' + (height-11) + '" text-anchor="middle">MODEL ITERATION</text>',
      '</svg>'
    ].join('');
    // Preserve scroll position on redraw; the compact selector and table also provide keyboard-accessible equivalents.
    lastWidth = visibleWidth;
  };

  const renderSpotlight = () => {
    const point = group.points[active];
    const control = point.control;
    const total = group.points.length;
    const context = control
      ? '<span class="cbv-context-label">Matched control</span><strong>' + pct(rate(control)) + '</strong><span>' +
        escape(control.label) + ' · ' + count(control) + '</span>'
      : group.reference == null ? '' : '<span class="cbv-context-label">Equal-strength reference</span><strong>' + pct(group.reference) +
        '</strong><span>' + escape(group.format.split(' · ')[0]) + ' format</span>';
    spotlight.innerHTML = [
      '<div class="cbv-spotlight-heading"><p class="cbv-eyebrow">MODEL ' + String(active+1).padStart(2,'0') + ' / ' + String(total).padStart(2,'0') + '</p>',
      '<div class="cbv-steps"><button type="button" class="cbv-prev" aria-label="Previous model"' + (active === 0 ? ' disabled' : '') + '>‹</button>',
      '<button type="button" class="cbv-next" aria-label="Next model"' + (active + 1 === total ? ' disabled' : '') + '>›</button></div></div>',
      '<label class="cbv-model-picker"><span class="cbv-sr">Model iteration</span><select aria-controls="' + detailId + '">',
      group.points.map((p, i) => '<option value="' + i + '"' + (i === active ? ' selected' : '') + '>' + escape(p.label) + '</option>').join(''), '</select></label>',
      '<p class="cbv-rate"><strong>' + pct(rate(point)) + '</strong><span>win rate</span></p>',
      '<dl class="cbv-stats"><div><dt>Wins / games</dt><dd>' + count(point) + '</dd></div>',
      '<div><dt>95% interval</dt><dd>' + interval(point) + '</dd></div></dl>',
      context ? '<div class="cbv-context">' + context + '</div>' : '',
      '<p class="cbv-model-note">' + escape(point.note) + '</p>',
      point.boards ? '<p class="cbv-source">' + fmt.format(point.boards) + ' boards' +
        (point.boardStart ? ' · first seed ' + fmt.format(point.boardStart) : '') + '</p>' : ''
    ].join('');
  };

  const setActive = (index, source, scroll = false) => {
    if (!Number.isInteger(index) || index < 0 || index >= group.points.length) return;
    active = index;
    renderChart();
    renderSpotlight();
    tbody.querySelectorAll('tr').forEach((row, i) => row.classList.toggle('cbv-table-active', i === active));
    if (scroll) {
      const item = chart.querySelector('[data-point="' + active + '"]');
      if (item) {
        const x = Number(item.getAttribute('cx'));
        if (x < chartScroll.scrollLeft + 30 || x > chartScroll.scrollLeft + chartScroll.clientWidth - 30)
          chartScroll.scrollLeft = Math.max(0, x - chartScroll.clientWidth / 2);
      }
    }
    if (source) {
      const target = spotlight.querySelector(source);
      if (target && !target.disabled) target.focus({preventScroll:true});
      else spotlight.querySelector('select')?.focus({preventScroll:true});
    }
  };

  const setGroup = key => {
    group = key === historyKey ? allReleases : BENCHMARKS.find(g => g.key === key) ?? allReleases;
    historySection.hidden = group.key !== historyKey;
    chooser.value = group.key;
    $('#' + headingId).textContent = group.title;
    $('.cbv-format').textContent = group.format;
    $('.cbv-description').textContent = group.description +
      (group.key === historyKey ? '' : ' Rules: ' + benchmarkRules(group) + '.');
    const hasControl = group.points.some(p => p.control);
    $('.cbv-legend').innerHTML = '<span><i class="cbv-key cbv-key-model"></i> Model win rate</span>' +
      (group.points.some(p => p.interval) ? '<span><i class="cbv-key cbv-key-interval"></i> 95% interval</span>' : '') +
      (hasControl ? '<span><i class="cbv-key cbv-key-control"></i> Matched control</span>' : '') +
      (group.reference == null ? '' : '<span><i class="cbv-key cbv-key-reference"></i> ' + pct(group.reference) + ' equal strength</span>');
    $('caption').textContent = group.title + ' · ' + group.format;
    $('.cbv-number').textContent = group.points.length + ' models';
    tbody.innerHTML = group.points.map((p,i) => '<tr><th scope="row"><button type="button" data-row="' + i + '">' + escape(p.label) +
      '</button></th><td>' + count(p) + '</td><td>' + pct(rate(p)) + '</td><td>' + interval(p) + '</td><td>' +
      (p.control ? escape(p.control.label) + ' · ' + pct(rate(p.control)) : '—') + '</td></tr>').join('');
    chartScroll.scrollLeft = 0;
    setActive(Math.min(group.selected ?? group.points.length-1, group.points.length-1),null,true);
  };
  chooser.addEventListener('change', () => setGroup(chooser.value));
  historySection.addEventListener('click', event => {
    const link = event.target.closest('[data-benchmark-key]');
    if (!link) return;
    setGroup(link.dataset.benchmarkKey);
    setActive(Number(link.dataset.benchmarkIndex),null,true);
    chooser.focus();
  });
  chart.addEventListener('click', event => {
    const point = event.target.closest('[data-point]');
    if (point) setActive(Number(point.dataset.point));
  });
  spotlight.addEventListener('click', event => {
    if (event.target.closest('.cbv-prev')) setActive(active-1,'.cbv-prev',true);
    if (event.target.closest('.cbv-next')) setActive(active+1,'.cbv-next',true);
  });
  spotlight.addEventListener('change', event => {
    if (event.target.matches('select')) setActive(Number(event.target.value),'select',true);
  });
  tbody.addEventListener('click', event => {
    const row = event.target.closest('[data-row]');
    if (row) setActive(Number(row.dataset.row),null,true);
  });
  if ('ResizeObserver' in window) {
    observer = new ResizeObserver(() => {
      if (chartScroll.clientWidth && chartScroll.clientWidth !== lastWidth) renderChart();
    });
    observer.observe(chartScroll);
  }
  setGroup(group.key);
  let live = true;
  Promise.all(['bots.json','opponent-ranks.json'].map(path => fetch(path).then(r => {
    if (!r.ok) throw new Error('Could not load common benchmark data');
    return r.json();
  }))).then(([roster,panel]) => {
    if (!live) return;
    allReleases = overview(panel,roster);
    if (group.key === historyKey) setGroup(historyKey);
  }).catch(() => { /* Archived promotion tests still render if the common panel cannot load. */ });
  return () => {
    live = false;
    observer?.disconnect();
    delete root.dataset.viewMounted;
    root.classList.remove('cb-view');
    root.replaceChildren();
  };
}
