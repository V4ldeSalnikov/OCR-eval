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
python scripts/publish_danish_fraktur.py --complete --output ../resultsScandiOCReval
```

These commands add LightOnOCR, Pleias, small OCR models and complete OpenRouter evaluations, then fill the missing Danish Fraktur scores for the 12 original configurations.
GPT-6.1 Sol keeps its original 11 reports and gains the OpenRouter Danish Fraktur result.
It verifies saved references, sample counts and scores, exports public fields, and
updates the report links in the website catalogue and exports the examples. It
preserves the archived v1 task lists and snapshot. The website uses the current
task lists in `allBenchmarks`, with Danish Fraktur included in the main and Danish
tables. It does not run model inference. To rebuild from the archived v1 snapshot,
run `python scripts/publish_danish_fraktur.py` first, then the four commands above.
The scripts in `website/scripts/` rebuild aggregate snapshots and the example gallery
from the original local runs; use `--help` for their arguments.

## Pareto parameter counts

Run these checks from the evaluator root. The Transformers check reads model
configurations. The Pleias check reads the pinned ONNX weights without inference.

```sh
uv run website/scripts/check_parameter_counts.py
uv run website/scripts/check_pleias_parameters.py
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
