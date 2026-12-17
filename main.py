# main.py

import json
import sys

from cli import parse_args
from models.model_registry import get_model_meta
from ocr_datasets.dataset_registry import get_dataset
from reports.evaluation_report import (
    build_evaluation_report,
    print_evaluation_report,
    save_evaluation_report,
)
from tasks.ocr_task import run_batch_ocr
from tasks.task_registry import get_task


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    source = get_dataset(args.dataset)
    task = get_task(args.task)
    model_meta = get_model_meta(args.model)
    model_meta.validate_task(task.id)
    sample_report = None
    if args.match_samples_from:
        sample_report = json.loads(args.match_samples_from.read_bytes())
        if sample_report["sample_set_id"] != f"{args.task}/{args.dataset}":
            raise ValueError("The sample report must match --task and --dataset.")
        if not sample_report.get("manifest_sha256") or len(sample_report["cases"]) != sample_report["selected_samples"]:
            raise ValueError("The sample report is incomplete.")
    dataset = task.build_dataset(
        source, args.max_examples,
        sample_cases=sample_report["cases"] if sample_report else None,
    )
    model = model_meta.load(task.id)
    if sample_report and hasattr(model, "configure_samples"):
        model.configure_samples(
            sample_report["sample_set_id"],
            [row["image_sha256"] for row in sample_report["cases"]],
            len(dataset.cases),
        )
    results = run_batch_ocr(model, dataset, batch_size=args.batch_size)
    report = build_evaluation_report(
        model,
        dataset,
        task,
        args.batch_size,
        results,
    )

    if sample_report:
        report["sample_set_id"] = sample_report["sample_set_id"]
        report["source_manifest_sha256"] = sample_report["manifest_sha256"]
    report_path = save_evaluation_report(report)
    print_evaluation_report(report)
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
