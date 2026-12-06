"use strict";

const get = id => document.getElementById(id);
const chart = get("chart");
const ctx = chart.getContext("2d");
const percent = point => 100 * point.wins / point.games;
const counts = new Intl.NumberFormat("en-US");
const colors = {
  light: "#eef5ef", muted: "#acbeb3", grid: "#30433a",
  green: "#8deaaf", red: "#ffac99", amber: "#a08764", interval: "#84a996",
};
let view;
let selected = 0;
let xPositions = [];

function changeFor(index) {
  if (view.control !== undefined) {
    return index === view.control ? null : percent(view.points[index]) - percent(view.points[view.control]);
  }
  return view.trend && index > 0
    ? percent(view.points[index]) - percent(view.points[index - 1])
    : null;
}

function deltaText(value) {
  if (value === null) return "\u2014";
  const sign = value < 0 ? "\u2212" : value > 0 ? "+" : "";
  return sign + Math.abs(value).toFixed(1) + " pp";
}

function tone(value) {
  return value > 0 ? "up" : value < 0 ? "down" : "";
}

function selectPoint(index) {
  selected = index;
  const point = view.points[index];
  const change = changeFor(index);
  get("selected-label").textContent = point.label;
  get("rate").textContent = percent(point).toFixed(1) + "%";
  get("change").textContent = change === null
    ? counts.format(point.wins) + " / " + counts.format(point.games) + " wins"
    : deltaText(change) + (view.control === undefined ? " from prior iteration" : " vs. parent");
  get("change").className = tone(change);
  const interval = point.interval
    ? " 95% interval " + point.interval.map(n => n.toFixed(1) + "%").join("\u2013") + "."
    : "";
  get("detail").textContent = point.note + interval;
  get("rows").querySelectorAll("tr").forEach((row, i) => {
    row.classList.toggle("selected", i === selected);
    row.querySelector("button").setAttribute("aria-pressed", String(i === selected));
  });
  draw();
}

function renderRows() {
  const body = get("rows");
  body.replaceChildren();
  view.points.forEach((point, index) => {
    const row = body.insertRow();
    const title = row.insertCell();
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = point.label;
    button.onclick = () => selectPoint(index);
    title.append(button);
    row.insertCell().textContent = percent(point).toFixed(1) + "%";
    row.insertCell().textContent = counts.format(point.wins) + " / " + counts.format(point.games);
    const delta = row.insertCell();
    delta.textContent = deltaText(changeFor(index));
    delta.className = tone(changeFor(index));
    delta.hidden = !view.trend && view.control === undefined;
  });
}

function selectView(key) {
  view = RESULTS.find(item => item.key === key) || RESULTS[0];
  get("views").querySelectorAll("button").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.key === view.key));
  });
  get("chart-title").textContent = view.title;
  get("format").textContent = view.format;
  get("description").textContent = view.description;
  get("ref-legend").hidden = view.reference === null;
  get("ref-label").textContent = view.reference + "% equal-strength reference";
  get("ci-legend").hidden = !view.points.some(point => point.interval);
  const hasControl = view.control !== undefined;
  get("delta-heading").hidden = !view.trend && !hasControl;
  get("delta-heading").textContent = hasControl ? "Vs. parent" : "Change";
  get("footnote").textContent = hasControl
    ? "Change is measured in percentage points against the unmutated parent. The graph shows 95% intervals for each win rate."
    : view.trend
      ? "Change is measured in percentage points from the prior dot in the same trend. Intervals are shown where the benchmark recorded them."
      : "Intervals are shown where the benchmark recorded them.";
  renderRows();
  selectPoint(view.selected);
}

function line(x1, y1, x2, y2, color, width = 1) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function dot(x, y, radius, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, 2 * Math.PI);
  ctx.fill();
}

function draw() {
  if (!view) return;
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  chart.width = Math.round(width * ratio);
  chart.height = Math.round(height * ratio);
  ctx.scale(ratio, ratio);

  const narrow = width < 550;
  const left = narrow ? 33 : 46;
  const right = width - (narrow ? 14 : 24);
  const top = 18;
  const bottom = height - (narrow ? 40 : 34);
  const count = view.points.length;
  const slot = (right - left) / count;
  const y = value => bottom - value / view.max * (bottom - top);
  xPositions = view.points.map((_, i) => left + (i + 0.5) * slot);

  ctx.font = (narrow ? "10px" : "12px") + " Segoe UI, system-ui, sans-serif";
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  const step = view.max > 70 ? 20 : 10;
  for (let value = 0; value <= view.max; value += step) {
    line(left, y(value), right, y(value), colors.grid);
    ctx.fillStyle = colors.muted;
    ctx.fillText(value + "%", left - 6, y(value));
  }

  if (view.reference !== null) {
    ctx.setLineDash([5, 5]);
    line(left, y(view.reference), right, y(view.reference), colors.amber);
    ctx.setLineDash([]);
  }

  view.points.forEach((point, index) => {
    const x = xPositions[index];
    const currentY = y(percent(point));
    const valueChange = changeFor(index);
    const color = valueChange < 0 ? colors.red : colors.green;
    if (view.trend && index > 0) {
      line(xPositions[index - 1], y(percent(view.points[index - 1])), x, currentY, color, 2.5);
    } else if (!view.trend) {
      if (index === view.control) {
        ctx.fillStyle = colors.amber;
      } else if (view.control !== undefined && valueChange < 0) {
        ctx.fillStyle = index === selected ? colors.red : "#a6685d";
      } else {
        ctx.fillStyle = index === selected ? colors.green : "#4a8764";
      }
      const barWidth = Math.min(62, slot * 0.56);
      ctx.fillRect(x - barWidth / 2, currentY, barWidth, bottom - currentY);
    }
    if (point.interval) {
      const [low, high] = point.interval;
      line(x, y(low), x, y(high), colors.interval);
      line(x - 4, y(low), x + 4, y(low), colors.interval);
      line(x - 4, y(high), x + 4, y(high), colors.interval);
    }
    if (view.trend) {
      if (index === selected) dot(x, currentY, 8, colors.light);
      dot(x, currentY, index === selected ? 5 : 4, color);
    }

    ctx.fillStyle = index === selected ? colors.light : colors.muted;
    ctx.textAlign = "center";
    const words = narrow && point.short.includes(" ") ? point.short.split(" ") : [point.short];
    words.forEach((word, row) => ctx.fillText(word, x, bottom + 15 + row * 11, slot - 3));
  });

  const value = percent(view.points[selected]);
  ctx.textAlign = "center";
  ctx.font = "600 " + (narrow ? "11px" : "13px") + " Segoe UI, system-ui, sans-serif";
  ctx.fillStyle = colors.light;
  ctx.fillText(value.toFixed(1) + "%", xPositions[selected], Math.max(9, y(value) - 15));
}

for (const item of RESULTS) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.key = item.key;
  button.textContent = item.tab;
  button.onclick = () => {
    history.replaceState(null, "", "#" + item.key);
    selectView(item.key);
  };
  get("views").append(button);
}
chart.addEventListener("click", event => {
  const x = event.clientX - chart.getBoundingClientRect().left;
  if (!xPositions.length) return;
  const closest = xPositions.reduce((best, position, index) =>
    Math.abs(position - x) < Math.abs(xPositions[best] - x) ? index : best, 0);
  selectPoint(closest);
});
new ResizeObserver(draw).observe(chart);
window.addEventListener("hashchange", () => selectView(location.hash.slice(1)));
selectView(location.hash.slice(1));
