#!/usr/bin/env bash
# Downloads the official PP-DocLayout-S Paddle inference model and converts it to ONNX.
# Requires Python 3.11 (onnx 1.17 has no wheels for newer versions).
set -euo pipefail

PYTHON="${PYTHON:-python3.11}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$ROOT/.convert}"
OUT="$ROOT/public/models/pp_doclayout_s.onnx"
HF="https://huggingface.co/PaddlePaddle/PP-DocLayout-S/resolve/main"

mkdir -p "$WORK/model"
for f in inference.json inference.pdiparams inference.yml; do
  curl -fsSL -o "$WORK/model/$f" "$HF/$f"
done

if [ ! -d "$WORK/venv" ]; then
  "$PYTHON" -m venv "$WORK/venv"
  "$WORK/venv/bin/pip" install -q \
    paddlepaddle==3.3.1 paddle2onnx==2.1.0 onnx==1.17.0 onnxruntime==1.32.0 \
    onnx_graphsurgeon sympy setuptools pillow numpy
fi

"$WORK/venv/bin/paddle2onnx" \
  --model_dir "$WORK/model" \
  --model_filename inference.json \
  --params_filename inference.pdiparams \
  --save_file "$WORK/raw.onnx" \
  --opset_version 14

"$WORK/venv/bin/python" -I "$ROOT/tools/prepare_web_model.py" "$WORK/raw.onnx" "$OUT"

echo "Saved $OUT"
