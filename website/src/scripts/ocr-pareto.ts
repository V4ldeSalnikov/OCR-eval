import { formatParameters, type ParameterAxis, type ParetoPoint } from '../lib/ocr-pareto';
import { errorScale, labelName, placeLabel, type Bounds, type Mark } from '../lib/ocr-pareto-layout';
import type { Metric } from '../lib/ocr-results';

const chart = document.getElementById('size-chart')!;
const detail = document.getElementById('size-detail')!;
const picker = document.getElementById('size-model') as HTMLSelectElement;
const modelLink = document.getElementById('size-model-link') as HTMLAnchorElement;
const source = document.getElementById('size-source') as HTMLAnchorElement;
const measure = document.createElement('canvas').getContext('2d')!;
let points: ParetoPoint[] = [], allPoints: ParetoPoint[] = [], selected: ParetoPoint | undefined;
let metric: Metric = 'wer', overall = true, axis: ParameterAxis = 'total';
const metricLabel = () => `${overall ? 'Mean ' : ''}${metric.toUpperCase()}`;
const percent = (value: number) => `${(value * 100).toFixed(2)}%`;

function svg<K extends keyof SVGElementTagNameMap>(tag: K, attributes: Record<string, string | number>, text = '') {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, String(value));
  if (text) element.textContent = text;
  return element;
}

function drawLabels(layer: SVGGElement, marks: Mark[], bounds: Bounds, focus: Mark) {
  const width = bounds.right - bounds.left;
  const compact = width < 500, dense = marks.length > 13;
  const font = compact ? 11.5 : width < 850 ? 13 : 14;
  const family = getComputedStyle(chart).fontFamily;
  const occupied = marks.map(p => ({ x: p.x - 9, y: p.y - 9, w: 18, h: 18 }));
  // Name the selection and frontier first. Prefer isolated points in dense plots.
  const space = (p: Mark) => Math.min(...marks.filter(q => q !== p).map(q => Math.hypot(p.x - q.x, p.y - q.y)));
  const priority = (p: Mark) => p === focus ? 2 : Number(p.models[0].frontier);
  const ordered = [...marks].sort((a, b) => priority(b) - priority(a) || (dense ? space(b) - space(a) : 0));
  const links = svg('g', {}), labels = svg('g', {});
  const placed = new Map<Mark, SVGTextElement>();
  for (const mark of ordered) {
    const point = mark.models[0];
    const important = mark === focus || point.frontier;
    if (!important && placed.size >= Math.max(6, Math.floor(width / 63))) continue;
    if (!important && dense && space(mark) < (compact ? 20 : 6)) continue;
    measure.font = `${point.frontier ? 600 : 400} ${font}px ${family}`;
    const short = labelName(mark, false);
    const full = `${labelName(mark, true)} (${formatParameters(point.size)})`;
    for (const text of compact || dense ? [short] : [full, short]) {
      const placement = placeLabel(mark, Math.ceil(measure.measureText(text).width) + 10, font + 8, bounds, occupied);
      if (!placement || (placement.cost > 58 && (!important || text === full))) continue;
      const { box, distance, endX, endY } = placement;
      occupied.push(box);
      const cls = point.frontier ? 'frontier' : '';
      if (distance > 16 || Math.abs(box.x + box.w / 2 - mark.x) > 30 && Math.abs(endY - mark.y) > 5) {
        links.append(svg('line', { x1: mark.x, y1: mark.y, x2: endX, y2: endY, class: cls }));
      }
      const label = svg('text', { x: box.x + 5, y: box.y + box.h / 2 + font * .34, class: cls, 'font-size': font }, text);
      labels.append(label);
      placed.set(mark, label);
      break;
    }
  }
  layer.replaceChildren(links, labels);
  return placed;
}

function draw() {
  if (chart.closest('[hidden]') || !chart.clientWidth) return;
  detail.hidden = !points.length;
  if (!points.length) {
    const message = document.createElement('p');
    message.className = 'message';
    message.textContent = 'No models with a verified parameter estimate and a complete score match this selection.';
    chart.replaceChildren(message);
    return;
  }

  const width = chart.clientWidth, mobile = width < 540;
  const height = Math.round(Math.max(360, Math.min(460, width * .39)));
  const left = mobile ? 35 : 60, right = width - 21, top = mobile ? 34 : 18, bottom = height - 58;
  const bounds = { left, right, top, bottom };
  // Search hides markers without changing the axes or the best attainable error at each size.
  const logs = allPoints.map(p => Math.log10(p.size));
  const min = Math.min(...logs), max = Math.max(...logs), pad = Math.max(.08, (max - min) * .067);
  const low = min - pad, high = max + pad;
  const x = (n: number) => left + (Math.log10(n) - low) / (high - low) * (right - left);
  const scale = errorScale(allPoints, bounds);
  const y = (p: ParetoPoint) => scale.y(p.error * 100);
  const plot = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'group',
    'aria-label': `${metricLabel()} versus ${axis} parameters. Smaller models are left, lower errors are higher up.` });
  const axes = svg('g', { class: 'size-axes', 'aria-hidden': 'true' });
  for (const tick of scale.ticks) {
    const pos = scale.y(tick);
    axes.append(svg('line', { x1: left, y1: pos, x2: right, y2: pos }),
      svg('text', { x: left - 8, y: pos + 4, 'text-anchor': 'end' }, String(+tick.toPrecision(4))));
  }
  const ticks: number[] = [];
  for (const factor of [1, 5, 2, 3]) for (let power = Math.floor(low); power <= high; power++) {
    const value = factor * 10 ** power, pos = x(value);
    if (pos >= left && pos <= right && ticks.every(t => Math.abs(pos - x(t)) >= 55)) ticks.push(value);
  }
  if (!ticks.length) ticks.push(allPoints[0].size);
  for (const tick of ticks) {
    const pos = x(tick);
    axes.append(svg('line', { x1: pos, y1: top, x2: pos, y2: bottom }),
      svg('text', { x: pos, y: bottom + 19, 'text-anchor': 'middle' }, formatParameters(tick)));
  }
  const title = { class: 'size-axis-title', 'text-anchor': 'middle' };
  const errorTitle = `${metricLabel()} (%)${scale.log ? ' · log scale' : ''} · lower is better`;
  axes.append(svg('text', mobile ? { x: 0, y: 15, class: title.class } :
    { ...title, transform: `translate(13 ${(top + bottom) / 2}) rotate(-90)` }, errorTitle),
    svg('text', { ...title, x: (left + right) / 2, y: height - 8 }, `${axis === 'total' ? 'Total' : 'Active'} parameters (log scale)`));

  const frontier = allPoints.filter(p => p.frontier);
  if (frontier.length) {
    const first = frontier[0];
    const step = frontier.slice(1).map(p => `H${x(p.size)} V${y(p)}`).join(' ');
    const d = `M${x(first.size)},${y(first)} ${step} H${right}`;
    plot.append(svg('path', { d: `${d} V${top} H${x(first.size)} Z`, class: 'size-shade' }));
    axes.append(svg('path', { d, class: 'size-frontier' }));
  }
  const labels = svg('g', { class: 'size-labels', 'aria-hidden': 'true' });
  plot.append(axes, labels);

  // Exact ties share one marker. The picker always lists every configuration.
  const marks: Mark[] = [];
  for (const p of points) {
    const last = marks.at(-1);
    if (last && last.models[0].size === p.size && last.models[0].error === p.error) last.models.push(p);
    else marks.push({ x: x(p.size), y: y(p), models: [p] });
  }
  const markers = new Map<Mark, SVGGElement>();
  let visibleLabels = new Map<Mark, SVGTextElement>();
  function select(point: ParetoPoint) {
    selected = point;
    picker.value = point.model.id;
    modelLink.href = point.model.reference;
    modelLink.title = point.model.name;
    const repo = point.parameters.source ? point.model.reference : `https://huggingface.co/${point.model.id}`;
    source.href = point.parameters.source?.startsWith('https://') ? point.parameters.source
      : `${repo}/blob/${point.parameters.revision}/${point.parameters.source ?? 'config.json'}`;
    source.textContent = `${formatParameters(point.size)} ${axis} parameters ↗`;
    document.getElementById('size-score')!.textContent = `${percent(point.error)} ${metricLabel()}`;
    for (const [mark, group] of markers) {
      const active = mark.models.includes(point);
      group.classList.toggle('selected', active);
      group.setAttribute('aria-pressed', String(active));
      if (active && !visibleLabels.has(mark)) {
        // Keep labels still during inspection unless the new selection needs space.
        visibleLabels = drawLabels(labels, marks, bounds, mark);
        for (const [target, text] of visibleLabels) {
          text.addEventListener('mouseenter', () => preview(target));
          text.addEventListener('click', () => activate(target));
        }
      }
    }
  }
  function preview({ models }: Mark) {
    if (!selected || !models.includes(selected)) select(models[0]);
  }
  function activate({ models }: Mark) {
    const index = selected ? models.indexOf(selected) : -1;
    select(models[(index + 1) % models.length]);
  }
  // A nearly identical hollow point must not cover the red frontier marker.
  for (const mark of [...marks].sort((a, b) => Number(a.models[0].frontier) - Number(b.models[0].frontier))) {
    const { models } = mark, point = models[0];
    const names = models.map(p => p.model.name).join(' / ');
    const label = `${names}, ${percent(point.error)} ${metricLabel()}, ${formatParameters(point.size)} ${axis} parameters${point.frontier ? ', Pareto frontier' : ''}`;
    const group = svg('g', { class: `size-point${point.frontier ? ' frontier' : ''}`, tabindex: 0, role: 'button',
      transform: `translate(${mark.x} ${mark.y})`, 'aria-label': label, 'data-model': point.model.id });
    group.append(svg('title', {}, label), svg('circle', { r: 10, class: 'size-hit' }),
      svg('circle', { r: mobile ? 4.5 : 5.5, class: 'size-dot' }));
    group.addEventListener('mouseenter', () => preview(mark));
    group.addEventListener('focus', () => preview(mark));
    group.addEventListener('click', () => activate(mark));
    group.addEventListener('keydown', e => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(mark); }
    });
    plot.append(group);
    markers.set(mark, group);
  }
  chart.replaceChildren(plot);
  picker.onchange = () => select(points.find(p => p.model.id === picker.value)!);
  select(selected ?? points[0]);
}

export function renderPareto(visible: ParetoPoint[], all: ParetoPoint[], nextMetric: Metric, isOverall: boolean, nextAxis: ParameterAxis) {
  points = visible; allPoints = all; metric = nextMetric; overall = isOverall; axis = nextAxis;
  const title = `${overall ? 'Mean ' : ''}${metric === 'wer' ? 'word' : 'character'} error rate vs. model size`;
  document.getElementById('size-title')!.textContent = title[0].toUpperCase() + title.slice(1);
  selected = points.find(p => p.model.id === selected?.model.id) ?? points.find(p => p.frontier) ?? points[0];
  picker.replaceChildren(...[...points].sort((a, b) => a.error - b.error).map(p =>
    new Option(p.model.name.split('/').at(-1)!, p.model.id)));
  draw();
}
new ResizeObserver(draw).observe(chart);
