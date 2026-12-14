"""Publish the verified LightOnOCR and Pleias runs on the existing frozen tasks."""
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import sys

from export_all_results import ROOT, export, public_settings, read, results_dir, write
from models.model_registry import get_model_meta

sys.path.insert(0, str(ROOT / "website/scripts"))
from export_ocr_examples import export_examples
from import_hosted_results import counts

RUNS = {
    "lighton_hf_20261125": [f"lightonai/LightOnOCR-{v}" for v in ("2-1B", "3-0.8B", "3-1B", "3-4B")],
    "pleias_20261214": ["PleIAs/Pleias-OCR", "PleIAs/Pleias-OCR-Extended"],
    "pleias_handwriting_20261215": ["PleIAs/Pleias-OCR-Handwriting", "PleIAs/Pleias-OCR-Handwriting-LM"],
}
HANDWRITING = {"historical-danish", "modern-danish", "norhand", "riksarkivet-ood"}


def result(run_id, model_id, sample):
    folder = results_dir(ROOT / "runs" / run_id) / model_id.replace("/", "--") / sample["id"]
    report, state = read(folder / "report.json"), read(folder / "status.json")
    bm = report["benchmark"]
    assert state["status"] == "completed" and report["execution"]["status"] == "success"
    assert state["completed_samples"] == state["attempted_samples"] == sample["selected_samples"]
    assert state["sample_manifest_sha256"] == bm["sample_manifest_sha256"] == sample["manifest_sha256"]
    assert state["corpus_metrics"] == report["corpus_metrics"]
    assert bm["implementation_sha256"] in (state["implementation_sha256"], state.get("previous_implementation_sha256"))
    settings = public_settings(report)
    assert settings == state["inference_settings"] == report["inference_settings"]
    assert settings["model_revision"] == bm["model_revision"] == state["model_revision"]
    if model_id == "lightonai/LightOnOCR-3-1B":
        assert settings["checkpoint_key_mapping"]  # Only the corrected loader is valid.
    warnings = {"line-recognition/modern-danish": ["line-crop"],
                "page-transcription/danish-fraktur": ["fraktur-reference-review"]}
    return {
        "run_id": run_id, "model_id": model_id, "sample_set_id": sample["id"],
        **{k: state[k] for k in ("status", "completed_samples", "successful_samples", "failed_samples",
                                 "corpus_metrics", "batch_size", "started_at", "finished_at", "model_revision")},
        "selected_samples": sample["selected_samples"], "target_samples": sample["target_samples"],
        "code_revision": bm["git_commit"], "implementation_sha256": bm["implementation_sha256"],
        "inference_settings": settings, "runtime_guards": bm.get("runtime_guards"),
        "failure_policy": report["failure_policy"], "gpu_memory": bm.get("gpu_memory"),
        "warnings": warnings.get(sample["id"], []),
    }


def publish(output):
    public = ROOT / "website/public"
    catalog = public / "catalog.json"
    data = read(catalog)
    ids = {model for group in RUNS.values() for model in group}
    assert all((r["model_id"] in ids) == (r["run_id"] in RUNS) for r in data["results"])
    data["models"] = [m for m in data["models"] if m["id"] not in ids]
    data["results"] = [r for r in data["results"] if r["run_id"] not in RUNS]
    data["source_runs"] = [s for s in data["source_runs"] if s["id"] not in RUNS]
    for run_id, model_ids in RUNS.items():
        samples = data["sample_sets"]
        if run_id == "pleias_handwriting_20261215":
            samples = [s for s in samples if s["task"] == "line-recognition" and s["dataset_id"] in HANDWRITING]
            assert len(samples) == 4
        rows = []
        for model_id in model_ids:
            meta = get_model_meta(model_id)
            data["models"].append({
                "id": model_id, "name": model_id, "supported_tasks": list(meta.supported_tasks),
                "family": meta.family, "license": meta.license, "reference": meta.reference,
                "notes": meta.notes, "warnings": [],
            })
            rows.extend(result(run_id, model_id, sample) for sample in samples)
        data["results"].extend(rows)
        data["source_runs"].append({
            "id": run_id, "git_commit": rows[0]["code_revision"], "seed": data["run"]["seed"],
            "targets": {s["task"]: data["run"]["targets"][s["task"]] for s in samples},
            "metric_policy": data["run"]["metric_policy"], "warnings": [],
            "counts": counts(rows, len(model_ids), len({s["dataset_id"] for s in samples}), len(samples)),
        })
    data["generated_at"] = datetime.now(UTC).isoformat()
    data["run"].update(
        id=" + ".join(r["id"] for r in data["source_runs"]),
        git_commit=", ".join(dict.fromkeys(r["git_commit"] for r in data["source_runs"])),
        counts=counts(data["results"], len(data["models"]), len(data["datasets"]), len(data["sample_sets"])),
    )
    write(catalog, data)
    reports = export(catalog, output)
    examples = export_examples(read(catalog), ROOT, public / "examples", output, "catalog.json")
    return {"reports": reports, "examples": examples["counts"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "resultsScandiOCReval")
    print(json.dumps(publish(parser.parse_args().output.resolve())))
