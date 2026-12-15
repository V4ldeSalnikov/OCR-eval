"""Publish complete OpenRouter evaluations on the current frozen catalogue."""
import argparse
from datetime import UTC, datetime
from pathlib import Path
import sys

from export_all_results import ROOT, export, public_settings, read, write

sys.path.insert(0, str(ROOT / 'website/scripts'))
from export_ocr_examples import export_examples
from import_hosted_results import counts

SOL = 'openai/gpt-6.1-sol'
RUNS = ('openrouter_20261215', 'openrouter_frontier_20261215', 'openrouter_more_20261215')
# API identifiers differ from the publisher's reference checkpoints.
MODELS = {
    'qwen/qwen4-35b-a3b': ('Qwen/Qwen4-35B-A3B', 'Qwen4', 'Apache-2.0'),
    'thinkingmachines/inkling-2-small': ('thinkingmachines/Inkling-2-Small', 'Inkling 2', 'Apache-2.0'),
    'thinkingmachines/inkling-2-mini': ('thinkingmachines/Inkling-2-Mini', 'Inkling 2', 'Apache-2.0'),
    'qwen/qwen3.8-27b': ('Qwen/Qwen3.8-27B', 'Qwen3.8', 'Apache-2.0'),
    'qwen/qwen3.8-flash': ('Qwen/Qwen3.8-Flash-Next', 'Qwen3.8', 'Qwen Community 1.0'),
    'google/gemma-4-31b-it': ('google/gemma-4-31B-it', 'Gemma 4', 'Apache-2.0'),
    'google/gemma-4-26b-a4b-it': ('google/gemma-4-26B-A4B-it', 'Gemma 4', 'Apache-2.0'),
    'deepseek/deepseek-v4.1-flash-1214': ('deepseek-ai/DeepSeek-V4.1-Flash-1214', 'DeepSeek V4.1', 'MIT'),
    'qwen/qwen4-max': ('Qwen/Qwen4 Max', 'Qwen4', 'proprietary'),
    'qwen/qwen3.5-397b-a17b': ('Qwen/Qwen3.5-397B-A17B', 'Qwen3.5', 'Apache-2.0'),
    'meta/muse-wonder': ('Meta/Muse Wonder', 'Muse', 'proprietary'),
    'google/gemini-4-neon': ('Google/Gemini 4 Neon', 'Gemini 4', 'proprietary'),
    'anthropic/claude-sonnet-5.5': ('Anthropic/Claude Sonnet 5.5', 'Claude 5.5', 'proprietary'),
    'anthropic/claude-opus-5.5': ('Anthropic/Claude Opus 5.5', 'Claude 5.5', 'proprietary'),
}


def row(run_id, name, sample):
    folder = ROOT / 'runs' / run_id / 'results' / name.replace('/', '--') / sample['id']
    report, state = read(folder / 'report.json'), read(folder / 'status.json')
    bm = report['benchmark']
    assert state['model'] == report['model'] == name
    assert state['status'] == 'completed' and report['execution']['status'] == 'success'
    assert state['completed_samples'] == state['attempted_samples'] == sample['selected_samples']
    assert state['sample_manifest_sha256'] == bm['sample_manifest_sha256'] == sample['manifest_sha256']
    assert state['corpus_metrics'] == report['corpus_metrics']
    settings = public_settings(report)
    assert settings == state['inference_settings'] == report['inference_settings']
    assert settings['model'] == name
    if name not in MODELS and name != SOL:
        assert settings['revision'] == state['model_revision'] == bm['model_revision']
    warnings = {'line-recognition/modern-danish': ['line-crop'],
                'page-transcription/danish-fraktur': ['fraktur-reference-review']}
    return {
        'run_id': run_id, 'model_id': 'OpenAI/gpt-6.1-sol' if name == SOL else name,
        'sample_set_id': sample['id'], 'selected_samples': sample['selected_samples'],
        'target_samples': sample['target_samples'], 'code_revision': bm['git_commit'],
        **{k: state[k] for k in ('status', 'completed_samples', 'successful_samples', 'failed_samples',
                                 'corpus_metrics', 'batch_size', 'started_at', 'finished_at', 'model_revision')},
        'inference_settings': settings, 'failure_policy': report['failure_policy'],
        **({k: report[k] for k in ('usage_info', 'estimated_cost_usd')} if name in MODELS or name == SOL else {}),
        'implementation_sha256': bm['implementation_sha256'], 'warnings': warnings.get(sample['id'], []),
    }


def publish(output):
    public = ROOT / 'website/public'
    catalog = public / 'catalog.json'
    data = read(catalog)
    existing = {r['model_id'] for r in data['results'] if r['run_id'] in RUNS}
    data['models'] = [m for m in data['models'] if m['id'] not in MODELS]
    data['results'] = [r for r in data['results'] if r['run_id'] not in RUNS]
    data['source_runs'] = [r for r in data['source_runs'] if r['id'] not in RUNS]
    published = set()
    for run_id in RUNS:
        run = ROOT / 'runs' / run_id
        rows = []
        for name in read(run / 'benchmark_plan.json')['inference_settings']:
            samples = data['sample_sets']
            if name == SOL:
                # The eleven original OpenAI tasks keep their original reports and provenance.
                samples = [s for s in samples if s['id'] == 'page-transcription/danish-fraktur']
            folder = run / 'results' / name.replace('/', '--')
            if not all((folder / s['id'] / 'status.json').is_file() for s in samples):
                continue
            rows.extend(row(run_id, name, s) for s in samples)
            if name != SOL:
                repo, family, license_name = MODELS[name]
                ref = ('https://openrouter.ai/' + name if license_name == 'proprietary'
                       else 'https://huggingface.co/' + repo)
                data['models'].append({
                    'id': name, 'name': repo.removesuffix('-Next'), 'supported_tasks': ['line-recognition', 'page-transcription'],
                    'family': family, 'license': license_name, 'reference': ref,
                    'notes': 'Evaluated through OpenRouter.', 'warnings': [],
                })
        if not rows:
            continue
        data['results'].extend(rows)
        ids = {r['model_id'] for r in rows}
        published.update(ids)
        data['source_runs'].append({
            'id': run_id, 'git_commit': rows[0]['code_revision'], 'seed': data['run']['seed'],
            'targets': data['run']['targets'], 'metric_policy': data['run']['metric_policy'], 'warnings': [],
            'counts': counts(rows, len(ids), len(data['datasets']), len(data['sample_sets'])),
        })
    assert existing <= published and len({m['id'] for m in data['models']}) == len(data['models'])
    save(data, output)


def save(data, output):
    public = ROOT / 'website/public'
    catalog = public / 'catalog.json'
    data['generated_at'] = datetime.now(UTC).isoformat()
    data['run'].update(
        id=' + '.join(r['id'] for r in data['source_runs']),
        git_commit=', '.join(dict.fromkeys(r['git_commit'] for r in data['source_runs'])),
        counts=counts(data['results'], len(data['models']), len(data['datasets']), len(data['sample_sets'])),
    )
    write(catalog, data)
    reports = export(catalog, output)
    examples = export_examples(read(catalog), ROOT, public / 'examples', output, 'catalog.json')
    print({'reports': reports, 'examples': examples['counts']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'resultsScandiOCReval')
    publish(parser.parse_args().output.resolve())
