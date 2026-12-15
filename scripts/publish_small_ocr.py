"""Publish only the small OCR models with a verified score on every task."""
import argparse
from pathlib import Path

from export_all_results import ROOT, read
from publish_openrouter import counts, row, save

RUN = 'small_ocr_20261215'
MODELS = {
    'datalab-to/indra-ocr': ('Indra 1.2', 'Datalab OpenRAIL-M', 'OCR mode with maths and page furniture enabled.'),
    'llamaindex/OCRia-nano-1.0': ('OCRia Nano 1.0', 'OCRia Nano Model License', 'LiteParse with page headers and footers.'),
    'llamaindex/OCRia-nano-1.5': ('OCRia Nano 1.5', 'OCRia Nano Model License', 'LiteParse with page headers and footers.'),
    'nvidia/nemotron-ocr-v2': ('Nemotron OCR v2', 'NVIDIA Open Model License', 'Multilingual checkpoint with paragraph grouping.'),
    'ibm-granite/granite-docling-v2-500m': ('Granite Docling V2', 'Apache-2.0', 'OCR-only DocLang output converted to plain text.'),
    'PaddlePaddle/PaddleOCR-VL-1.8': ('PaddleOCR-VL 1.8', 'Apache-2.0', 'Standalone recognizer with the OCR prompt, without a separate layout detector.'),
}


def publish(output):
    data = read(ROOT / 'website/public/catalog.json')
    summary = read(ROOT / 'runs' / RUN / 'summary.json')
    ready = {m['model'] for m in summary['models']}
    existing = {r['model_id'] for r in data['results'] if r['run_id'] == RUN}
    assert ready and existing <= ready <= MODELS.keys()
    data['models'] = [m for m in data['models'] if m['id'] not in existing]
    data['results'] = [r for r in data['results'] if r['run_id'] != RUN]
    data['source_runs'] = [r for r in data['source_runs'] if r['id'] != RUN]
    rows = []
    for model, (label, license_name, notes) in MODELS.items():
        if model not in ready:
            continue
        provider = model.split('/')[0]
        repo = 'llamaindex/OCRia-nano' if provider == 'llamaindex' else model
        data['models'].append({
            'id': model, 'name': f'{provider}/{label}', 'supported_tasks': ['line-recognition', 'page-transcription'],
            'family': label.rsplit(' ', 1)[0], 'reference': 'https://huggingface.co/' + repo,
            'license': license_name, 'notes': notes, 'warnings': [],
        })
        rows.extend(row(RUN, model, s) for s in data['sample_sets'])
    assert len({m['id'] for m in data['models']}) == len(data['models'])
    data['results'].extend(rows)
    data['source_runs'].append({
        'id': RUN, 'git_commit': rows[0]['code_revision'], 'seed': data['run']['seed'],
        'targets': data['run']['targets'], 'metric_policy': data['run']['metric_policy'], 'warnings': [],
        'counts': counts(rows, len(ready), len(data['datasets']), len(data['sample_sets'])),
    })
    save(data, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'resultsScandiOCReval')
    publish(parser.parse_args().output.resolve())
