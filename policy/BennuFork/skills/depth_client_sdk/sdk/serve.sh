#!/bin/bash
# Start the rd_depth server from anywhere:  bash ${RSI_RD_DEPTH_ROOT}/serve.sh <gpu> [port]
GPU=${1:?gpu index}; PORT=${2:-18765}
cd "$(dirname "$(readlink -f "$0")")"
PY=${RD_DEPTH_PYTHON:-${RSI_DEPTH_PYTHON}}
CUDA_VISIBLE_DEVICES=$GPU exec "$PY" -m rd_depth.server --port "$PORT" --device cuda:0
