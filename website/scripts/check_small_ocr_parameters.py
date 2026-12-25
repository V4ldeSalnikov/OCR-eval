"""Verify the small OCR Pareto counts from the component traces and optionally the pinned checkpoints.

With the original evaluation checkout use
python website/scripts/check_small_ocr_parameters.py runs/small_ocr_20261215
Omit the directory to verify the published per-task arithmetic without model files.
"""
import argparse
import json
from math import prod
from pathlib import Path
from statistics import mean

SITE = Path(__file__).resolve().parents[1]
PROFILES = SITE / "src/data/small-ocr-routes.json"
FOLDERS = {
    "datalab-to/indra-ocr": "indra/model",
    "llamaindex/OCRia-nano-1.0": "lp10_weights/ocria-nano",
    "llamaindex/OCRia-nano-1.5": "lp15_weights/ocria-nano",
    "nvidia/nemotron-ocr-v2": "nemotron-ocr-v2/model/v2_multilingual",
}


def onnx_counts(path):
    import onnx

    graph = onnx.load(path, load_external_data=False).graph
    lookups = {n.input[0] for n in graph.node if n.op_type == "Gather"}
    # Count quantised weights and biases once, omitting scales and zero points.
    quantized = {n.input[0] for n in graph.node if n.op_type == "DequantizeLinear"}
    auxiliary = {
        key for n in graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")
        for key in n.input[1:]
    }
    weights = {}
    for t in graph.initializer:
        if t.name in auxiliary or t.name.endswith(("running_mean", "running_var")):
            continue
        # Fixed graph constants, offsets and Fourier frequencies in the pinned exports.
        if t.name.startswith("/Constant_") or t.name in ("off", "m.four.freq"):
            continue
        if t.data_type == onnx.TensorProto.FLOAT or t.name in quantized:
            weights[t.name] = prod(t.dims)
    return sum(n for k, n in weights.items() if k not in lookups)


def component_counts(folder):
    counts = {}
    for path in folder.glob("*.onnx"):
        # OCRia ships signed and unsigned versions. Indra uses the KV-cache decoder.
        if not path.name.endswith(".u8.onnx") and path.name != "math_dec_step.onnx":
            counts[path.stem] = onnx_counts(path)
    axial = folder / "tablenet_axial.bin"
    if axial.exists():
        data = axial.read_bytes()
        assert data[:4] == b"TNET"
        end = 8 + int.from_bytes(data[4:8], "little")
        size = sum(prod(t["shape"]) for t in json.loads(data[8:end])["tensors"])
        assert size * 4 == len(data) - end
        counts["tablenet_axial"] = size
    for path in folder.glob("*.pth"):
        import torch

        # Use the checkpoint before GPU-specific zero padding of the classifier.
        state = torch.load(path, weights_only=True, map_location="meta")
        # This also omits running statistics and the positional lookup table.
        counts[path.stem] = sum(t.numel() for k, t in state.items() if k.endswith(("weight", "bias")))
    assert counts
    return dict(sorted(counts.items()))


def verify(checkpoints):
    data = json.loads(PROFILES.read_bytes())
    catalog = json.loads((SITE / "public/catalog.json").read_bytes())
    samples = {s["id"]: s["selected_samples"] for s in catalog["sample_sets"]}
    assert data.keys() == FOLDERS.keys()
    for model, record in data.items():
        weights = record["components"]
        if checkpoints:
            assert weights == component_counts(checkpoints / FOLDERS[model])
        results = [r for r in catalog["results"] if r["model_id"] == model]
        assert {r["model_revision"] for r in results} == {record["revision"]}
        # The Faroese LiteParse runs did not record per-image component traces.
        unprofiled = {"page-transcription/faroese-modern-print", "page-transcription/faroese-historical-print"} if model.startswith("llamaindex/OCRia-") else set()
        assert record["tasks"].keys() == samples.keys() - unprofiled
        means = []
        for task, row in record["tasks"].items():
            assert 0 <= row["replayDifferences"] <= samples[task]
            n, uses = row["samples"], row["graphUses"]
            assert n == samples[task] and all(0 < used <= n for used in uses.values())
            if "detector" in weights:
                assert uses["detector"] == n
                assert uses.get("recognizer", 0) == uses.get("relational", 0)
            else:
                assert uses["det"] == n
            active = sum(weights[k] * used for k, used in uses.items())
            assert 0 < active == row["activeSum"] <= n * sum(weights.values())
            means.append(active / n)
        print(f"{model}: {mean(means):,.0f} mean active")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="?")
    verify(parser.parse_args().checkpoints)
