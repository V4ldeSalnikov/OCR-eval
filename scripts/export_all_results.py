"""Publish every completed leaderboard report without private runtime metadata."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics.metrics import FRAKTUR_DATASETS, cer, scoring_text, wer

REPOSITORY = 'https://github.com/V4ldeSalnikov/resultsScandiOCReval'
SECRET = re.compile(r'(?<![A-Za-z0-9_])(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|mstrl_[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9_.-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)')
PRIVATE_FIELDS = {'api_key', 'apikey', 'authorization', 'headers', 'response_headers',
                  'request_headers', 'access_token', 'client_secret', 'organization_id',
                  'project_id', 'raw_response', 'source_file', 'source_image_path',
                  'sample_manifest', 'prediction_checkpoints'}
SETTINGS = {'attention_implementation', 'chat_template_options', 'do_sample', 'document_type',
            'dtype', 'endpoint', 'eos_token_id', 'extract_footer', 'extract_header',
            'image_detail', 'image_encoding', 'image_options', 'image_patch_size',
            'image_processor', 'image_resize', 'include_blocks', 'include_image_base64',
            'max_new_tokens', 'max_pixels', 'min_pixels', 'model_id', 'model_revision',
            'output', 'per_task_settings', 'postprocessing', 'prompt', 'prompt_caching',
            'reasoning', 'sdk_version', 'service_tier', 'store', 'system_prompt',
            'table_format', 'thinking', 'user_prompt'}
LIGHTON_SETTINGS = {'use_cache', 'max_image_edge', 'checkpoint_key_mapping'}
PLEIAS_SETTINGS = {'model_repo', 'checkpoint', 'onnxruntime', 'device', 'threads', 'pipeline',
                   'config', 'input', 'routing', 'decoder', 'language_model', 'beam_width', 'hw_engram_lru'}
PROVENANCE = {'batch_size', 'model_revision', 'started_at', 'finished_at', 'code_revision',
              'implementation_sha256', 'runtime_guards', 'failure_policy', 'gpu_memory',
              'runtime_settings', 'usage_info', 'estimated_cost_usd'}
CASE_METADATA = {'doc_id', 'dpi', 'handle', 'lang', 'license', 'line_bbox', 'line_id',
                 'page', 'page_id', 'page_type', 'pdf_id', 'printed_page', 'publication_id', 'reference_tool',
                 'reference_type', 'revision', 'sequence', 'source', 'source_pdf_sha256',
                 'source_row', 'split', 'title', 'url', 'year'}
FRAKTUR_METADATA = {'id', 'book_id', 'book_title', 'author', 'scan_page', 'source_page',
                    'source_revision', 'source_timestamp', 'source_revision_url',
                    'source_history_url', 'source_wikitext_sha256', 'source_quality',
                    'source_quality_level', 'image_url', 'image_sha256', 'image_width',
                    'image_height', 'commons_file_url', 'commons_file_timestamp',
                    'commons_file_sha1', 'scan_credit', 'image_license', 'text_license',
                    'dataset_version', 'language', 'script', 'task', 'text_sha256',
                    'review_method', 'review_date'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_public(value, key=''):
    """Fail closed on private fields, credentials or machine paths in metadata."""
    if isinstance(value, dict):
        for field, item in value.items():
            assert field.lower() not in PRIVATE_FIELDS, f'Private field: {field}'
            check_public(item, field)
    elif isinstance(value, list):
        for item in value:
            check_public(item, key)
    elif isinstance(value, str):
        assert not SECRET.search(value), f'Credential pattern in field: {key}'
        if key not in {'reference', 'prediction', 'text'}:
            assert not re.search(r'(?<![A-Za-z0-9])[A-Za-z]:[\\/]|\\\\[^\\]+\\', value), f'Local path in field: {key}'


def write(path, value):
    check_public(value)
    # Preserve published bytes and checksums when only dictionary order differs.
    if path.exists() and read(path) == value:
        return
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def report_path(model_id, sample_set_id):
    return f"reports/{model_id.replace('/', '--')}/{sample_set_id}.json"


def results_dir(run):
    # Hugging Face jobs save their completed local and cloud predictions together.
    cloud = run / 'outputs/results'
    return cloud if cloud.is_dir() else run / 'results'


def public_settings(report):
    if report.get('inference_settings') is None:
        return None
    fields = SETTINGS
    if report['inference_settings'].get('endpoint') == 'https://openrouter.ai/api/v1/chat/completions':
        fields = fields | {'model', 'temperature', 'max_tokens', 'provider_routing', 'stream'}
    if report['model'] in {
        'datalab-to/indra-ocr', 'llamaindex/OCRia-nano-1.0', 'llamaindex/OCRia-nano-1.5',
        'nvidia/nemotron-ocr-v2', 'ibm-granite/granite-docling-v2-500m', 'PaddlePaddle/PaddleOCR-VL-1.8',
    }:
        fields = fields | {'model', 'revision', 'device', 'threads', 'mode', 'math', 'furniture', 'version',
                           'liteparse', 'ocr_backend', 'output_format', 'keep_headers_footers', 'num_workers',
                           'quiet', 'continue_on_page_error', 'torch', 'transformers', 'merge_level', 'checkpoint',
                           'batch_size', 'decode', 'fine_route', 'use_cache'}
    elif report['model'] in {'Yesianrohn/OpenOCRv2-CTC', 'Yesianrohn/OpenOCRv2-AR'}:
        fields = fields | {'model', 'revision', 'device', 'gpu', 'torch', 'transformers', 'opencv', 'numpy',
                           'pillow', 'checkpoint', 'recognizer', 'detector', 'batch_size', 'recognition_batch_size',
                           'micro_batch_size', 'detector_input', 'detector_score_threshold', 'nms_threshold',
                           'lines', 'pages', 'reading_order', 'drop_score', 'deduplicate', 'max_text_length',
                           'component_sizes'}
    elif report['model'] == 'Riksarkivet/swedish-lion-trocr-large-handwritten-char':
        fields = fields | {'device', 'size', 'num_beams', 'interpolate_pos_encoding', 'use_cache'}
    elif report['model'].startswith('Tesseract/'):
        fields = fields | {'engine', 'language', 'oem', 'psm', 'traineddata_sha256'}
    elif report['model'] == 'stepfun-ai/GOT-OCR-2.0-hf':
        fields = fields | {'stop_strings'}
    elif report['model'].startswith('PleIAs/'):
        fields = fields | PLEIAS_SETTINGS
    elif report['model'].startswith('lightonai/'):
        fields = fields | LIGHTON_SETTINGS
    return {k: v for k, v in report['inference_settings'].items() if k in fields}


def export(snapshot_path, output, ocr_root=ROOT):
    snapshot = read(snapshot_path)
    policy = ' On Fraktur tasks, long s (ſ) is scored as s in both reference and prediction.'
    if policy not in snapshot['run']['metric_policy']:
        snapshot['run']['metric_policy'] += policy
    samples = {s['id']: s for s in snapshot['sample_sets']}
    datasets = {d['id']: d for d in snapshot['datasets']}
    manifests, published, seen = {}, [], set()
    for row in snapshot['results']:
        identity = (row['model_id'], row['sample_set_id'])
        assert identity not in seen, 'Duplicate model/task result'
        seen.add(identity)
        assert row['status'] == 'completed'
        sample = samples[row['sample_set_id']]
        dataset_id = sample['dataset_id']
        run = ocr_root / 'runs' / row['run_id']
        # The original GPT entry uses OpenAI/ while OpenRouter uses openai/.
        model = row['model_id']
        if model == 'OpenAI/gpt-6.1-sol' and (row.get('inference_settings') or {}).get('model') == 'openai/gpt-6.1-sol':
            model = 'openai/gpt-6.1-sol'
        folder = results_dir(run) / model.replace('/', '--') / sample['id']
        raw = read(folder / 'report.json')
        state = read(folder / 'status.json')
        assert state['status'] == 'completed'
        assert raw['model'] == model and raw['task'] == sample['task']
        assert raw['benchmark']['sample_manifest_sha256'] == sample['manifest_sha256']
        if sample['id'] not in manifests:
            # Hosted runs reuse the frozen samples from the first local sweep.
            manifest_path = next(
                ocr_root / 'runs' / source['id'] / 'samples' / sample['id'] / 'manifest.json'
                for source in snapshot['source_runs']
                if (ocr_root / 'runs' / source['id'] / 'samples' / sample['id'] / 'manifest.json').exists()
            )
            assert sha256(manifest_path.read_bytes()).hexdigest() == sample['manifest_sha256']
            manifests[sample['id']] = read(manifest_path)
        manifest = manifests[sample['id']]
        cases = []
        for frozen, case in zip(manifest['cases'], raw['cases'], strict=True):
            assert (frozen['name'], frozen['reference']) == (case['name'], case['reference'])
            item = {key: case[key] for key in ('name', 'reference', 'prediction', 'cer', 'wer')}
            item['inference_status'] = case.get('inference_status', 'success')
            assert item['inference_status'] in {'success', 'failed'}
            if item['inference_status'] == 'failed':
                assert item['prediction'] == ''
            item['image_sha256'] = frozen['image_sha256']
            if model in {'Yesianrohn/OpenOCRv2-CTC', 'Yesianrohn/OpenOCRv2-AR'} and (
                'active_parameters' in case or 'detected_regions' in case
            ):
                item['active_parameters'] = case['active_parameters']
                if sample['task'] == 'page-transcription':
                    item['detected_regions'] = case['detected_regions']
            fields = CASE_METADATA | FRAKTUR_METADATA if sample['dataset_id'] == 'danish-fraktur' else CASE_METADATA
            item['metadata'] = {k: v for k, v in frozen['metadata'].items() if k in fields}
            pred = scoring_text(item['prediction'], dataset_id)
            ref = scoring_text(item['reference'], dataset_id)
            for key, metric in (('cer', cer), ('wer', wer)):
                value = metric(pred, ref)
                # Frozen runs may predate long-s normalisation. Check their original scores too.
                if abs(value - item[key]) >= 1e-12:
                    assert dataset_id in FRAKTUR_DATASETS
                    assert abs(metric(item['prediction'], item['reference']) - item[key]) < 1e-12
                item[key] = value
            cases.append(item)
        counts = Counter(case['inference_status'] for case in cases)
        assert len(cases) == row['completed_samples'] == row['selected_samples'] == sample['selected_samples']
        assert counts['failed'] == row['failed_samples'] and counts['success'] == row['successful_samples']
        predictions = [scoring_text(c['prediction'], dataset_id) for c in cases]
        references = [scoring_text(c['reference'], dataset_id) for c in cases]
        for key, metric in (('cer', cer), ('wer', wer)):
            actual = metric(predictions, references)
            saved = raw['corpus_metrics'][key]
            if abs(actual - saved) >= 1e-12:
                assert dataset_id in FRAKTUR_DATASETS
                original = metric([c['prediction'] for c in cases], [c['reference'] for c in cases])
                assert abs(original - saved) < 1e-12
            assert row['corpus_metrics'][key] in (saved, actual)
            row['corpus_metrics'][key] = actual
        public = {
            'schema_version': 1, 'run_id': row['run_id'], 'model_id': row['model_id'],
            'sample_set_id': sample['id'], 'dataset_id': sample['dataset_id'],
            'dataset_name': raw['dataset'], 'task': sample['task'], 'status': 'completed',
            'selected_samples': len(cases), 'completed_samples': len(cases),
            'successful_samples': counts['success'], 'failed_samples': counts['failed'],
            'corpus_metrics': row['corpus_metrics'],
            'manifest_sha256': sample['manifest_sha256'], 'source_revision': sample['source_revision'],
            'source_url': datasets[sample['dataset_id']]['source_url'], 'split': sample['split'],
            'reference_type': sample['reference_type'], 'seed': manifest['seed'],
            'sampling_method': manifest['sampling_method'],
            **{k: v for k, v in row.items() if k in PROVENANCE},
            'inference_settings': public_settings(raw),
            'cases': cases,
        }
        rel = report_path(*identity)
        if 'providers' in raw and raw.get('inference_settings', {}).get('endpoint') == 'https://openrouter.ai/api/v1/chat/completions':
            public.update(providers=raw['providers'], finish_reasons=raw['finish_reasons'])
        write(output / rel, public)
        row['public_report_url'] = f'{REPOSITORY}/blob/main/{rel}'
        published.append({'model_id': row['model_id'], 'run_id': row['run_id'],
                          'sample_set_id': sample['id'], 'report': rel,
                          'sha256': sha256((output / rel).read_bytes()).hexdigest(),
                          'samples': len(cases), 'failed_samples': counts['failed'],
                          'corpus_metrics': row['corpus_metrics']})
    counts = {'models': len(snapshot['models']), 'datasets': len(datasets), 'tasks': len(samples),
              'reports': len(published), 'predictions': sum(t['samples'] for t in published),
              'failed_predictions': sum(t['failed_samples'] for t in published)}
    write(output / 'leaderboard.json', snapshot)
    write(output / 'index.json', {'schema_version': 1, 'counts': counts, 'reports': published,
                                 'validation': {'passed': True, 'checks': [
                                     'completed attempts', 'frozen manifest hashes', 'reference alignment',
                                     'per-example and corpus CER/WER recomputation', 'leaderboard score equality',
                                     'failure counts', 'credential and private metadata scan']}})
    write(snapshot_path, snapshot)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=ROOT / 'website/public/results.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.snapshot.resolve(), args.output.resolve())))
