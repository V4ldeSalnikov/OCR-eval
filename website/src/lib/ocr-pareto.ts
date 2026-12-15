import { rankModels, type Metric, type Model, type SampleSet, type Snapshot } from './ocr-results.ts';

export type ParameterAxis = 'total' | 'active';
type Activity = number | Record<string, { samples: number; activeSum: number }>;
export type ParameterCount = { total: number; active: Activity; revision: string; source?: string };
export type ParetoPoint = { model: Model; error: number; parameters: ParameterCount; active: number | null; size: number; frontier: boolean };

// Average within each task first so the parameter and error axes weight tasks equally.
function meanActive(activity: Activity, samples: SampleSet[]): number | null {
  if (typeof activity === 'number') return activity;
  let sum = 0;
  for (const sample of samples) {
    const profile = activity?.[sample.id];
    if (!profile || profile.samples !== sample.selected_samples || !profile.samples) return null;
    sum += profile.activeSum / profile.samples;
  }
  return sum / samples.length;
}

export function paretoPoints(data: Snapshot, samples: SampleSet[], metric: Metric, counts: Record<string, ParameterCount>, axis: ParameterAxis = 'total'): ParetoPoint[] {
  const points = rankModels(data, samples, null, metric).flatMap(row => {
    const parameters = counts[row.model.id];
    if (!parameters) return [];
    const active = meanActive(parameters.active, samples);
    const size = axis === 'active' ? active : parameters.total;
    return size != null && Number.isFinite(size) && size > 0 && row.metrics[metric] >= 0
      ? [{ model: row.model, error: row.metrics[metric], parameters, active, size, frontier: false }] : [];
  });
  // A point is dominated only if another is no worse on either axis and better
  // on at least one. Exact ties remain on the frontier together.
  for (const point of points) point.frontier = !points.some(other =>
    other.size <= point.size && other.error <= point.error
    && (other.size < point.size || other.error < point.error));
  return points.sort((a, b) => a.size - b.size || a.error - b.error || a.model.id.localeCompare(b.model.id));
}

export function formatParameters(value: number): string {
  if (value >= 1e12) return `${+(value / 1e12).toPrecision(3)}T`;
  return value >= 1e9 ? `${+(value / 1e9).toPrecision(3)}B` : `${+(value / 1e6).toPrecision(3)}M`;
}
