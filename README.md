# Blend

Blend is a serverless ML serving implementation based on chunked batching.

## Contents

- `blend/` - serving, configuration, routing and platform source
- `scripts/` - model asset download and Lambda source bundle creation
- `requirements.txt` - Python dependencies
- `Split_after_Merge__Cost_efficient_Serverless_ML_Serving_via_Chunked_Batching (1).pdf` - reference paper

`blend.control_plane.ControlPlaneService` runs the periodic workload detection,
configuration tuning and live-switching loop.

## Install

```bash
python -m pip install -r requirements.txt
```

## Run locally

The local runner accepts one batch JSON object per line and writes one JSON
result per completed batch. It uses six persistent model worker processes.
Diagnostics and telemetry are written to stderr.

```bash
PYTHONPATH=. python -m blend \
  --model-path /path/to/model.onnx \
  --labels-path /path/to/labels.txt
```

Example input:

```json
{"batchsize":2,"concurrency":2,"size":2,"file-type":"image","data":["<base64-image>","<base64-image>"],"request_arrival_offsets_ms":[-40,0],"isBase64Encoded":true}
```

For multi-request batches, `request_arrival_offsets_ms` is required. Offsets
are relative to batch receipt and must be ordered from the earliest request.

## Prepare a model

```bash
python scripts/download_assets.py \
  --source /path/to/model.onnx \
  --output-dir assets
```

`--source` also accepts an HTTP(S) URL. Existing files are skipped unless
`--force` is supplied.

## Build the Lambda source bundle

```bash
python scripts/build_lambda.py --output dist/blend-lambda.zip
```
