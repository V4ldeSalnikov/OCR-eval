import type { ParetoPoint } from './ocr-pareto';

export type Mark = { x: number; y: number; models: ParetoPoint[] };
export type Bounds = { left: number; right: number; top: number; bottom: number };

// Keep small differences visible even when a few models produce very high error rates.
export function errorScale(points: ParetoPoint[], { top, bottom }: Bounds) {
  const values = points.map(p => p.error * 100);
  const min = Math.min(...values), max = Math.max(...values);
  const log = min > 0 && max / min > 6.5;
  const transform = (v: number) => log ? Math.log10(v) : v;
  const span = Math.max(0.5, transform(max) - transform(min));
  const low = log ? transform(min) - span * .16 : Math.max(0, min - span * .16);
  const high = transform(max) + span * .15;
  const y = (v: number) => top + (transform(v) - low) / (high - low) * (bottom - top);
  const ticks: number[] = [];
  if (log) {
    for (let power = Math.floor(low); power <= high; power++) {
      for (const factor of [1, 2, 5]) ticks.push(factor * 10 ** power);
    }
  } else {
    const power = 10 ** Math.floor(Math.log10(span / 5));
    const step = [1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10].find(f => f * power >= span / 5)! * power;
    for (let n = Math.ceil(low / step) * step; n <= high; n += step) ticks.push(+n.toPrecision(6));
  }
  return { y, log, ticks: ticks.filter(n => y(n) >= top && y(n) <= bottom) };
}

const shortNames: Record<string, string> = {
  'DeepSeek-V4.1-Flash-1214': 'DeepSeek V4.1 Flash',
  'Inkling-2-Mini': 'Inkling 2 Mini',
  'Inkling-2-Small': 'Inkling 2 Small',
  'Qwen3.5-397B-A17B': 'Qwen3.5 397B A17B',
  'Qwen3.8-Flash': 'Qwen3.8 Flash',
  'Qwen4-35B-A3B': 'Qwen4 35B A3B',
  'gemma-4-26B-A4B-it': 'Gemma 4 26B A4B',
  'Pleias-OCR-Handwriting-LM': 'Pleias HW + LM',
  'Pleias-OCR-Handwriting': 'Pleias HW',
  'trocr-base-handwritten-hist-swe-2': 'TrOCR Riksarkivet',
  'TrOCR-norhand-v3': 'TrOCR NorHand',
  'GOT-OCR-2.0-hf': 'GOT-OCR 2',
  'SmolVLM2-2.2B-Instruct': 'SmolVLM2',
  'chandra-ocr-2': 'Chandra 2',
};

export function labelName(mark: Mark, withSize: boolean) {
  const name = mark.models[0].model.name.split('/').at(-1)!;
  if (mark.models.length > 1) {
    const pleiasPair = mark.models.length === 2 && name === 'Pleias-OCR' && mark.models[1].model.id === 'PleIAs/Pleias-OCR-Extended';
    return pleiasPair ? 'Pleias OCR / Extended' : `${name} + ${mark.models.length - 1}`;
  }
  const short = shortNames[name] ?? name.replace('Pleias-OCR', 'Pleias OCR').replace('-Extended', ' Extended')
    .replace(/^gemma-(\d)-(.+)-it$/, 'Gemma $1 $2').replace(/-Instruct$/, '')
    .replace(/^(Qwen.+?)-([\d.]+B)$/, '$1 $2').replace(/^LightOnOCR-(\d)-(.+)$/, 'LightOnOCR $1 · $2');
  return withSize ? short.replace(/^(Qwen\S+|LightOnOCR \d)( ·)? [\d.]+B$/, '$1') : short;
}

type Box = { x: number; y: number; w: number; h: number };

// Try nearby positions around the true point. Never jitter the coordinates to fit a label.
export function placeLabel(mark: Mark, width: number, height: number, bounds: Bounds, occupied: Box[]) {
  const { x, y } = mark;
  let best: { box: Box; endX: number; endY: number; distance: number; cost: number } | undefined;
  for (const offset of [0, -1, 1, -2, 2, -3, 3, -4, 4]) {
    const row = Math.max(bounds.top, Math.min(bounds.bottom - height, y + offset * height - height / 2));
    const positions = [x + 10, x - 10 - width, x - width / 2, x - width * .25, x - width * .75];
    // On small screens a neighbouring point can block every nearby position.
    if (bounds.right - bounds.left < 500) {
      for (const b of occupied) {
        if (row < b.y + b.h && row + height > b.y) positions.push(b.x + b.w, b.x - width);
      }
    }
    for (const pos of positions) {
      const col = Math.max(bounds.left, Math.min(pos, bounds.right - width));
      if (col + width > bounds.right || occupied.some(b =>
        col < b.x + b.w && col + width > b.x && row < b.y + b.h && row + height > b.y)) continue;
      const endX = Math.max(col + 3, Math.min(x, col + width - 3));
      const endY = Math.max(row + 3, Math.min(y, row + height - 3));
      const distance = Math.hypot(endX - x, endY - y);
      // Avoid connecting a label through an existing label or another marker.
      const crosses = distance > 16 && occupied.some(b => [.4, .65, .9].some(t => {
        const px = x + (endX - x) * t, py = y + (endY - y) * t;
        return px > b.x && px < b.x + b.w && py > b.y && py < b.y + b.h && Math.hypot(px - x, py - y) > 13;
      }));
      const cost = distance + (crosses ? 80 : 0) + (offset > 0 ? 2 : 0) + (offset === 0 && mark.models[0].frontier ? 10 : 0);
      if (!best || cost < best.cost) best = { box: { x: col, y: row, w: width, h: height }, endX, endY, distance, cost };
    }
  }
  return best;
}
