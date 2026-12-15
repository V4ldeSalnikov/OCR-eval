"""Verify the Pleias sizes in the Pareto chart without running inference.

Use the pinned Hub snapshots or pass --checkpoints with the two local release folders.
"""
# /// script
# requires-python = ">=3.12"
# dependencies = ["onnx==1.23.2", "numpy==2.5.2", "huggingface-hub==1.28.0"]
# ///
import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
import numpy as np
import onnx


# The pinned CPU constructors register these sessions, including lazy ones.
# Extended's manifest also lists specialists that neither constructor registers.
ENGINE_SHA256 = "4f1d787aaf64a038ec1efa5db9c4acc970f765d8733baec4b2aca42716f3903f"
GRAPHS = ("det", "orient2_page", "orient2_line", "route_v2_enc", "route_v2_page",
          "rec_base", "rec_cjk", "rec_rtl", "rec_world", "rec_hw_latin", "linenet",
          "math_enc", "math_dec", "rel2")
BASE = "PleIAs/Pleias-OCR"
EXTENDED = BASE + "-Extended"


def graph_parameters(path):
    graph = onnx.load(path, load_external_data=False).graph
    used = {name for node in graph.node for name in node.input}
    # These exports store learned FP32 weights as initializers. Constant nodes
    # contain graph operations such as shape and axis constants.
    if any(t.data_type != onnx.TensorProto.FLOAT or t.name not in used for t in graph.initializer):
        raise ValueError(f"Unexpected initializer in {path.name}")
    if any(node.op_type == "BatchNormalization" for node in graph.node):
        raise ValueError(f"Review running statistics in {path.name}")
    weights = {t.name: prod(t.dims) for t in graph.initializer}
    # The math decoder looks up tokens and positions with Gather.
    tables = {node.input[0] for node in graph.node if node.op_type == "Gather"}
    return sum(weights.values()), sum(n for name, n in weights.items() if name not in tables)


def pipeline(repo, revision, checkpoints):
    def file(name):
        if checkpoints:
            return checkpoints / repo.split("/")[1] / name
        return Path(hf_hub_download(repo, name, revision=revision))

    if sha256(file("pleias_ocr/engine.py").read_bytes()).hexdigest() != ENGINE_SHA256:
        raise ValueError("CPU engine changed. Verify its session list before counting.")
    manifest = json.loads(file("onnx/manifest.json").read_bytes())["models"]
    sizes = {key: graph_parameters(file("onnx/" + manifest[key])) for key in GRAPHS}
    embedding = np.load(file("onnx/" + manifest["rel2_gemb"]), allow_pickle=False).size
    return embedding + sum(n for n, _ in sizes.values()), {k: active for k, (_, active) in sizes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path)
    args = parser.parse_args()
    site = Path(__file__).resolve().parents[1]
    source = (site / "src/data/ocr-parameters.ts").read_text(encoding="utf-8")
    profiles = json.loads((site / "src/data/pleias-routes.json").read_bytes())
    catalog = json.loads((site / "public/catalog.json").read_bytes())
    samples = {s["id"]: s["selected_samples"] for s in catalog["sample_sets"]}
    records = {name: (int(total), active, rev)
               for name, total, active, rev in re.findall(
                   r"'([^']+)': onnx\((\d+), ([^,]+), '([a-f0-9]{40})',", source)}
    for repo in (BASE, EXTENDED):
        total, active, revision = records[repo]
        measured, sizes = pipeline(repo, revision, args.checkpoints)
        assert total == measured and active == f"routes['{repo}']", repo
        means = []
        for task, profile in profiles[repo].items():
            images = profile["samples"]
            counts = profile["graphUses"]
            assert images == samples[task] and all(0 < n <= images for n in counts.values()), task
            active_sum = sum(sizes[g] * n for g, n in counts.items())
            assert active_sum == profile["activeSum"] and 0 < active_sum <= images * total, task
            means.append(active_sum / images)
        assert set(profiles[repo]) == set(samples)
        print(f"{repo}: {total:,} total, {sum(means)/len(means):,.0f} mean active across {len(means)} tasks")
        if repo == EXTENDED:
            # The standalone reader has no embedding lookup. Engram is a statistical table.
            reader = sizes["rec_hw_latin"]
            for name in (BASE + "-Handwriting", BASE + "-Handwriting-LM"):
                assert records[name] == (reader, str(reader), revision), name
                print(f"{name}: {reader:,} active and total")


if __name__ == "__main__":
    main()
