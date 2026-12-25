import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { paretoPoints } from '../src/lib/ocr-pareto.ts';
import { modelParameters } from '../src/data/ocr-parameters.ts';
import { rankModels } from '../src/lib/ocr-results.ts';
import { allBenchmarks as benchmarks } from '../src/data/ocr-benchmarks.ts';

const samples = ['one', 'two'].map(id => ({ id, task: 'line-recognition', dataset_id: id, selected_samples: 10 }));
const model = id => ({ id, name: id, family: '', reference: '', supported_tasks: ['line-recognition'] });
const result = (id, sample, error) => ({ model_id: id, sample_set_id: sample, status: 'completed', corpus_metrics: { cer: error, wer: error } });
const counts = sizes => Object.fromEntries(Object.entries(sizes).map(([id, active]) => [id, { active, total: active * 2, revision: 'test' }]));

test('frontier keeps trade-offs and exact ties but removes equal-size or equal-error dominated points', () => {
  const errors = { A: .3, B: .2, C: .3, D: .4, E: .2, F: .1 };
  const data = { models: Object.keys(errors).map(model), results: Object.entries(errors).map(([id, e]) => result(id, 'one', e)) };
  const points = paretoPoints(data, [samples[0]], 'cer', counts({ A: 1, B: 2, C: 3, D: 2, E: 2, F: 4 }));
  assert.deepEqual(points.filter(p => p.frontier).map(p => p.model.id), ['A', 'B', 'E', 'F']);
});

test('unknown sizes and incomplete runs never become zero-sized or partially averaged points', () => {
  const data = { models: ['complete', 'partial', 'unknown', 'zero', 'nan'].map(model), results: [
    result('complete', 'one', 0), result('complete', 'two', .2), result('partial', 'one', 0),
    ...['unknown', 'zero', 'nan'].flatMap(id => samples.map(s => result(id, s.id, 0))),
  ] };
  const sizes = counts({ complete: 10, partial: 1, zero: 0, nan: NaN });
  const overall = paretoPoints(data, samples, 'wer', sizes);
  assert.deepEqual(overall.map(p => [p.model.id, p.error, p.frontier]), [['complete', .1, true]]);
  const single = paretoPoints(data, [samples[0]], 'wer', sizes);
  assert.equal(single.find(p => p.model.id === 'partial').frontier, true);
  assert.equal(single.find(p => p.model.id === 'complete').frontier, false);
  assert.deepEqual(paretoPoints(data, [], 'wer', sizes), []);
});

test('switching size axes changes positions, eligibility and frontier membership', () => {
  const data = { models: ['A', 'B', 'C'].map(model), results: [
    result('A', 'one', .1), result('B', 'one', .2), result('C', 'one', .3),
  ] };
  const sizes = { A: { total: 10, active: 8 }, B: { total: 12, active: 5 }, C: { total: 2, active: {} } };
  const plot = axis => paretoPoints(data, [samples[0]], 'cer', sizes, axis)
    .map(p => [p.model.id, p.size, p.frontier]);
  assert.deepEqual(plot(), [['C', 2, true], ['A', 10, true], ['B', 12, false]]);
  assert.deepEqual(plot('active'), [['B', 5, true], ['A', 8, true]]);
});

test('active size gives each task equal weight and requires measurements for every selected image', () => {
  const tasks = [samples[0], { ...samples[1], selected_samples: 100 }];
  const data = { models: [model('A')], results: tasks.map(s => result('A', s.id, .1)) };
  const active = { one: { samples: 10, activeSum: 20 }, two: { samples: 100, activeSum: 800 } };
  const plot = selected => paretoPoints(data, selected, 'wer', { A: { total: 12, active } }, 'active');
  assert.equal(plot(tasks)[0].size, 5);
  assert.equal(plot([tasks[1]])[0].size, 8);
  assert.deepEqual(plot(samples), []);
  delete active.one;
  assert.deepEqual(plot(tasks), []);
});

test('Pleias pipelines appear overall and the standalone readers join on handwriting tasks', () => {
  const data = JSON.parse(readFileSync(new URL('../public/catalog.json', import.meta.url)));
  const pleias = (tasks, axis) => paretoPoints(data, tasks, 'wer', modelParameters, axis)
    .filter(p => p.model.id.startsWith('PleIAs/')).map(p => p.size);
  assert.deepEqual(pleias(data.sample_sets), [28351096, 28351096]);
  assert.equal(pleias(data.sample_sets, 'active').length, 2);
  const typewritten = data.sample_sets.find(s => s.id === 'line-recognition/danish-typewritten');
  assert.deepEqual(pleias([typewritten], 'active'), [3389217.484, 3389217.484]);
  const handwriting = data.sample_sets.filter(s => s.task === 'line-recognition' &&
    data.datasets.find(d => d.id === s.dataset_id).document_type === 'handwritten');
  assert.equal(handwriting.length, 4);
  for (const task of handwriting) {
    assert.deepEqual(pleias([task]), [8836517, 8836517, 28351096, 28351096]);
    const sizes = pleias([task], 'active');
    assert.equal(sizes.length, 4);
    assert.equal(sizes.filter(size => size === 8836517).length, 2);
  }
});

test('published plot values match existing mean and per-task scores for every benchmark and metric', () => {
  const data = JSON.parse(readFileSync(new URL('../public/catalog.json', import.meta.url)));
  // The Faroese LiteParse runs saved predictions without per-image component traces.
  const unprofiled = (id, sample) => ['llamaindex/OCRia-nano-1.0', 'llamaindex/OCRia-nano-1.5'].includes(id)
    && sample.dataset_id.startsWith('faroese-');
  for (const axis of ['total', 'active']) for (const benchmark of benchmarks) {
    const selected = data.sample_sets.filter(s => benchmark.sampleIds.includes(s.id));
    for (const metric of ['cer', 'wer']) for (const tasks of [selected, ...selected.map(s => [s])]) {
      const expected = rankModels(data, tasks, null, metric).filter(r => modelParameters[r.model.id]?.[axis]
        && !(axis === 'active' && tasks.some(s => unprofiled(r.model.id, s))));
      const points = paretoPoints(data, tasks, metric, modelParameters, axis);
      assert.equal(points.length, expected.length);
      for (const point of points) assert.equal(point.error, expected.find(r => r.model.id === point.model.id).metrics[metric]);
    }
  }
  for (const [id, count] of Object.entries(modelParameters)) {
    assert.ok(data.models.some(m => m.id === id));
    assert.ok(Number.isSafeInteger(count.total) && count.total > 0);
    if (typeof count.active === 'number') {
      assert.ok(Number.isSafeInteger(count.active) && count.active > 0 && count.active <= count.total);
    } else {
      for (const sample of data.sample_sets) {
        if (unprofiled(id, sample)) {
          assert.equal(count.active[sample.id], undefined);
          continue;
        }
        const { samples, activeSum } = count.active[sample.id];
        assert.equal(samples, sample.selected_samples);
        assert.ok(Number.isSafeInteger(activeSum) && activeSum > 0 && activeSum <= samples * count.total);
      }
    }
    const results = data.results.filter(r => r.model_id === id);
    if (id === 'qwen/qwen4-max') {
      assert.ok(count.source.startsWith('https://www.alibabacloud.com/'));
      assert.ok(results.every(r => r.model_revision === count.revision));
    } else {
      assert.match(count.revision, /^[a-f0-9]{40}$/);
    }
    if (results[0].inference_settings?.endpoint === 'https://openrouter.ai/api/v1/chat/completions') {
      // The public architecture commit and the version served by the API are separate identifiers.
      assert.ok(count.source);
      assert.ok(results.every(r => r.inference_settings.model === id && r.model_revision.startsWith(id.replace(/-1214$/, ''))));
    } else {
      assert.deepEqual([...new Set(results.map(r => r.model_revision))], [count.revision]);
    }
  }
});
