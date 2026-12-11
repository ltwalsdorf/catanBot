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
  let group = BENCHMARKS[0];
  let active = 0;
  let lastWidth;
  let observer;

  chooser.innerHTML = BENCHMARKS.map(g => '<option value="' + escape(g.key) + '">' + escape(g.tab) + '</option>').join('');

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
    group = BENCHMARKS.find(g => g.key === key) ?? BENCHMARKS[0];
    chooser.value = group.key;
    $('#' + headingId).textContent = group.title;
    $('.cbv-format').textContent = group.format;
    $('.cbv-description').textContent = group.description;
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
  return () => {
    observer?.disconnect();
    delete root.dataset.viewMounted;
    root.classList.remove('cb-view');
    root.replaceChildren();
  };
}
