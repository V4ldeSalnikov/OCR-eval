# ScandiOCR leaderboard

The leaderboard, dataset descriptions and prediction comparison are built with Astro
and deployed from this repository to [GitHub Pages](https://v4ldesalnikov.github.io/OCR-eval/).

With Node.js 24 installed:

```sh
cd website
npm ci
npm run dev
```

Open http://localhost:4321/OCR-eval/. Run `npm test` and `npm run build` before publishing.
Pushing changes here to `main` deploys the site through `.github/workflows/deploy-website.yml`.

`public/catalog.json` is the current leaderboard snapshot, including the Danish
Fraktur task in Scandinavian OCR v2 and Danish OCR v2. `public/results.json`
remains the archived Scandinavian OCR v1 snapshot.
`public/examples/catalog.json` indexes 120 attributed input images (10 per task)
and their saved predictions; `public/examples/index.json` retains the v1 gallery.
Full reports for every model
are stored in [resultsScandiOCReval](https://github.com/V4ldeSalnikov/resultsScandiOCReval).
The website builds from its checked-in snapshot and does not need API credentials.

To publish the completed reports from the local frozen runs, from the evaluator root:

```sh
python scripts/publish_lighton_pleias.py --output ../resultsScandiOCReval
python scripts/publish_openrouter.py --output ../resultsScandiOCReval
python scripts/publish_small_ocr.py --output ../resultsScandiOCReval
python scripts/publish_small_ocr.py --run openocrv2_20261215 --output ../resultsScandiOCReval
python scripts/publish_danish_fraktur.py --complete --output ../resultsScandiOCReval
```

These commands add LightOnOCR, Pleias, small OCR models and complete OpenRouter evaluations, then fill the missing Danish Fraktur scores for the 12 original configurations.
GPT-6.1 Sol keeps its original 11 reports and gains the OpenRouter Danish Fraktur result.
It verifies saved references, sample counts and scores, exports public fields, and
updates the report links in the website catalogue and exports the examples. It
preserves the archived v1 task lists and snapshot. The website uses the current
task lists in `allBenchmarks`, with Danish Fraktur included in the main and Danish
tables. It does not run model inference. To rebuild from the archived v1 snapshot,
run `python scripts/publish_danish_fraktur.py` first, then the commands above.
The scripts in `website/scripts/` rebuild aggregate snapshots and the example gallery
from the original local runs; use `--help` for their arguments.

## Pareto parameter counts

Run these checks from the evaluator root. The Transformers check reads model
configurations. The Pleias check reads the pinned ONNX weights without inference.

```sh
uv run website/scripts/check_parameter_counts.py
uv run website/scripts/check_pleias_parameters.py
python website/scripts/check_small_ocr_parameters.py
```

For an offline Pleias check, add `--checkpoints runs/pleias_20261214/checkpoints`
to the second command with the script dependencies already cached.

The [Pleias routing counts](src/data/pleias-routes.json) come from replaying
the frozen images with each CPU pipeline. For each image we recorded the set
of ONNX files called by `OrtSession.__call__` and checked the transcription
against the saved prediction. Each `graphUses` value counts images that ran
that graph. The check multiplies these frequencies by the graph sizes without
embedding tables to verify `activeSum`. The plot divides by the image count
for each task, then averages over the selected tasks.

The [Indra, OCRia Nano and Nemotron counts](src/data/small-ocr-routes.json)
use the same averaging rule. We traced Indra's ONNX sessions and LiteParse's
per-model calls, including the table networks, on the frozen inputs.
For Nemotron we traced the detector, recogniser and grouping network and
used each image's region count to exclude batch padding. `replayDifferences`
counts transcripts that differed from the saved predictions. Scores always
use the original predictions.

Indra and both OCRia versions reproduced all 6,497 saved outputs each.
The Nemotron replay used an L4 with the original L40S batch sizes. It
returned 2,263 different transcripts and detected regions in 6,415 images.
One of the 82 detector-only images had a nonempty original prediction.
The active count describes this replay, so the exact original count may differ.

The third check verifies the revisions, sample counts and arithmetic offline.
To recount the component weights, install `onnx` and `torch` and pass the
original checkpoint directory as an argument, e.g. `runs/small_ocr_20261215`.
The counts exclude lookup tables, quantisation metadata and duplicate
exports of the same network.

The [OpenOCRv2 counts](src/data/openocrv2-routes.json) are checked against the
per-image active parameters in the published CTC and AR reports. The detector
is included in both model totals and runs only on pages. The recogniser runs
on each line crop and on pages with at least one detected region.
