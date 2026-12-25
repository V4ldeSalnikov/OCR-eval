import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { allBenchmarks, benchmarks } from '../src/data/ocr-benchmarks.ts';
import { percent, rankModels } from '../src/lib/ocr-results.ts';

const snapshot = JSON.parse(readFileSync(new URL('../public/results.json', import.meta.url)));

test('Scandinavian v2 and Faroese OCR both include the two Faroese print tasks', () => {
  const data = JSON.parse(readFileSync(new URL('../public/catalog.json', import.meta.url)));
  const faroese = allBenchmarks.find(b => b.id === 'faroese');
  const scandinavian = allBenchmarks.find(b => b.id === 'scandinavian');
  const samples = faroese.sampleIds.map(id => data.sample_sets.find(s => s.id === id));
  assert.deepEqual(samples.map(s => s.selected_samples), [24, 23]);
  assert.deepEqual(scandinavian.languages, ['da', 'no', 'sv', 'fo']);
  assert.equal(scandinavian.sampleIds.length, 14);
  assert.deepEqual(new Set(scandinavian.sampleIds), new Set(allBenchmarks.slice(1).flatMap(b => b.sampleIds)));
  assert.ok(samples.every(s => s.task === 'page-transcription' && scandinavian.sampleIds.includes(s.id)));
  const results = data.results.filter(r => faroese.sampleIds.includes(r.sample_set_id));
  assert.equal(results.length, 90);
  assert.ok(results.every(r => r.completed_samples === r.selected_samples && r.public_report_url.endsWith(r.sample_set_id + '.json')));
  const combined = data.sample_sets.filter(s => scandinavian.sampleIds.includes(s.id));
  for (const metric of ['wer', 'cer']) {
    assert.equal(rankModels(data, samples, null, metric).length, 45);
    const ranked = rankModels(data, combined, null, metric);
    assert.equal(ranked.length, 45);
    const scores = data.results.filter(r => r.model_id === ranked[0].model.id && scandinavian.sampleIds.includes(r.sample_set_id));
    assert.equal(ranked[0].metrics[metric], scores.reduce((sum, r) => sum + r.corpus_metrics[metric], 0) / 14);
  }
  assert.equal(percent(0), '0.00%');
  assert.equal(percent(0.00001454), '<0.01%');
});

test('v1 benchmarks define fixed, unique tasks and language subsets', () => {
  assert.deepEqual(benchmarks.map(benchmark => benchmark.sampleIds.length), [11, 6, 2, 3]);
  assert.deepEqual(new Set(benchmarks[0].sampleIds), new Set(snapshot.sample_sets.map(sample => sample.id)));
  assert.deepEqual(new Set(benchmarks.slice(1).flatMap(benchmark => benchmark.sampleIds)), new Set(benchmarks[0].sampleIds));
  for (const benchmark of benchmarks) {
    assert.equal(new Set(benchmark.sampleIds).size, benchmark.sampleIds.length);
    for (const id of benchmark.sampleIds) {
      const sample = snapshot.sample_sets.find(sample => sample.id === id);
      const dataset = snapshot.datasets.find(dataset => dataset.id === sample.dataset_id);
      assert.ok(dataset.language_codes.every(language => benchmark.languages.includes(language)));
    }
    assert.equal(rankModels(snapshot, snapshot.sample_sets.filter(sample => benchmark.sampleIds.includes(sample.id)), null, 'cer').length, 18);
  }
});

test('mixed-input benchmarks weight tasks equally and require every supported task', () => {
  const samples = [{ id: 'lines', task: 'line-recognition', selected_samples: 1000 }, { id: 'pages', task: 'page-transcription', selected_samples: 100 }];
  const models = ['complete', 'line-only', 'missing-page'].map(id => ({ id, name: id, supported_tasks: id === 'line-only' ? ['line-recognition'] : ['line-recognition', 'page-transcription'] }));
  const results = models.flatMap(model => samples.filter(sample => model.id !== 'missing-page' || sample.id === 'lines').map(sample => ({
    model_id: model.id, sample_set_id: sample.id, status: 'completed', corpus_metrics: { cer: sample.id === 'lines' ? .02 : .08, wer: sample.id === 'lines' ? .1 : .3 },
  })));
  const rows = rankModels({ models, results }, samples, null, 'cer');
  assert.deepEqual(rows.map(row => row.model.id), ['complete']);
  assert.equal(rows[0].metrics.cer, .05);
  assert.equal(rows[0].metrics.wer, .2);
  assert.equal(rankModels({ models, results }, samples.slice(0, 1), null, 'cer').length, 3);
});


test('hosted evaluations appear in every benchmark with verified aggregate scores', () => {
  const expected = {
    'OpenAI/gpt-6.1-sol': [0.15307547525415924, 0.12993260784278457, 0.18604348535070933, 0.17738253667920853],
    'Mistral/mistral-ocr-4-1': [1.216733847, 1.938206130, 0.338016153, 0.359601079],
  };
  for (const [modelId, scores] of Object.entries(expected)) {
    assert.equal(snapshot.results.filter(result => result.model_id === modelId).length, 11);
    benchmarks.forEach((benchmark, index) => {
      const samples = snapshot.sample_sets.filter(sample => benchmark.sampleIds.includes(sample.id));
      const row = rankModels(snapshot, samples, null, 'cer').find(row => row.model.id === modelId);
      assert.ok(row, `${modelId} missing from ${benchmark.id}`);
      assert.ok(Math.abs(row.metrics.cer - scores[index]) < 1e-8);
    });
  }
  const index = JSON.parse(readFileSync(new URL('../public/examples/index.json', import.meta.url)));
  let predictions = 0;
  for (const group of index.groups) {
    for (const item of group.examples) {
      const example = JSON.parse(readFileSync(new URL(`../public/examples/${item.id}.json`, import.meta.url)));
      for (const modelId of Object.keys(expected)) assert.equal(example.predictions[modelId].inference_status, 'success');
      // The v1 index and current catalogue share images. Count only the archived models here.
      predictions += snapshot.models.filter(model => Object.hasOwn(example.predictions, model.id)).length;
    }
  }
  assert.equal(predictions, index.counts.predictions);
  assert.equal(predictions, 2220);
});

test('current examples include every evaluated model for their task', () => {
  const data = JSON.parse(readFileSync(new URL('../public/catalog.json', import.meta.url)));
  const index = JSON.parse(readFileSync(new URL('../public/examples/catalog.json', import.meta.url)));
  let predictions = 0;
  for (const group of index.groups) {
    const models = data.results.filter(r => r.sample_set_id === group.sample_set_id).map(r => r.model_id).sort();
    for (const { id } of group.examples) {
      const example = JSON.parse(readFileSync(new URL(`../public/examples/${id}.json`, import.meta.url)));
      assert.deepEqual(Object.keys(example.predictions).sort(), models);
      predictions += models.length;
    }
  }
  assert.equal(predictions, index.counts.predictions);
});
