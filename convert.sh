#!/usr/bin/env bash
# Convert a Qwen4-35B-A3B fine-tune (Hugging Face safetensors) to a .litertlm file that loads in LiteRT-LM.
#
#   convert.sh <checkpoint_dir> <donor.litertlm> <out.litertlm> [work_dir]
#
# checkpoint_dir  local copy of the fine-tune (same architecture and config as Qwen/Qwen4-35B-A3B)
# donor.litertlm  qwen4-35b-a3b.litertlm from litert-community/Qwen4-35B-A3B
# work_dir        scratch space, about 60 GB (default: <out>.work)
#
# CPU only. Measured on 16 cores: about 75 minutes, 69 GB peak memory.
set -euo pipefail
[ $# -ge 3 ] || { sed -n 2,10p "$0"; exit 2; }
CKPT=$(realpath "$1"); DONOR=$(realpath "$2"); OUT=$(realpath -m "$3"); WORK=$(realpath -m "${4:-$3.work}")
HERE=$(cd "$(dirname "$0")" && pwd)
# The exporter is Google's litert-torch pull request #1601 at this commit.
LITERT_TORCH_COMMIT=490ae9aa365cd8da7d372af73a099d1c76d696e1
JOBS=${JOBS:-$(nproc)}
MOD=litert_torch.generative.export_hf.model_ext.qwen4
mkdir -p "$WORK"; cd "$WORK"

if [ ! -d litert-torch ]; then
  git clone --filter=blob:none https://github.com/google-ai-edge/litert-torch
  git -C litert-torch fetch origin pull/1601/head
  git -C litert-torch checkout -q "$LITERT_TORCH_COMMIT"
  # Fix for the calibration step, which otherwise fails on every released transformers.
  git -C litert-torch apply "$HERE/litert-torch-calibration.patch"
fi
if [ ! -x venv/bin/python ]; then
  uv venv --python 3.12 venv
  # tf-nightly is needed by the converter and is missing from litert-torch's requirements.
  uv pip install --python venv/bin/python --prerelease allow -r "$HERE/requirements.lock.txt"
  uv pip install --python venv/bin/python --no-deps -e litert-torch
fi
PY="$WORK/venv/bin/python"
export CUDA_VISIBLE_DEVICES="" TMPDIR="$WORK/tmp"; mkdir -p "$TMPDIR"

# 1. Google's exporter: quantize, calibrate, export. Its output has the right weights but does not load.
if [ ! -f export/model.litertlm ]; then
  "$PY" -m $MOD.export --model_dir="$CKPT" --output_dir="$WORK/export" --work_dir="$WORK/stages" \
    --prequant_jobs="$JOBS" --calibration_threads="$JOBS" --keep_work_dir
fi
# 2. Write those weights into a copy of the published file.
"$PY" "$HERE/transplant.py" apply --donor "$DONOR" --source "$WORK/export/model.litertlm" \
  --map "$HERE/qwen4-35b-a3b.map.json" --out "$OUT" --report "$OUT.report.json"
echo "wrote $OUT (report: $OUT.report.json). $WORK can be deleted."
