#!/usr/bin/env bash

set -euo pipefail

MODELS_ROOT="${A2F_MODELS_ROOT:-/app/models}"
MODEL_SEED_ROOT="${A2F_MODEL_SEED_ROOT:-/app/model-seed}"
MODEL_JSON_PATH="${A2F_MODEL_JSON_PATH:-/app/models/mark/model.json}"
MODEL_DIR="$(dirname "${MODEL_JSON_PATH}")"
CONFIG_JSON_PATH="${A2F_CONFIG_JSON_PATH:-${MODEL_DIR}/config.json}"
PREPARE_MODELS="${A2F_PREPARE_MODELS:-}"
# The server runs one track per executor, so batch 1 engines keep the TensorRT
# execution context small. Raise this only for multi-track batching.
TRT_MAX_BATCH_SIZE="${A2F_TRT_MAX_BATCH_SIZE:-1}"
if ! [[ "${TRT_MAX_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
    echo "A2F_TRT_MAX_BATCH_SIZE must be a positive integer, got '${TRT_MAX_BATCH_SIZE}'" >&2
    exit 1
fi

export PYTHONPATH="/app/scripts/audio2x-common:${PYTHONPATH:-}"
export PATH="${TENSORRT_ROOT_DIR:-/usr}/bin:/opt/py310/bin:${PATH}"
export LD_LIBRARY_PATH="${TENSORRT_ROOT_DIR:-/usr}/lib:${LD_LIBRARY_PATH:-}"

derive_default_model_id() {
    local model_dir
    model_dir="$(dirname "${MODEL_JSON_PATH}")"
    if [[ "${model_dir}" == "${MODELS_ROOT}"/* ]]; then
        basename "${model_dir}"
        return 0
    fi
    echo "mark"
}

prepare_model() {
    local model_id="$1"
    local source_dir="${MODEL_SEED_ROOT}/${model_id}"
    local target_dir="${MODELS_ROOT}/${model_id}"

    if [[ ! -d "${source_dir}" ]]; then
        echo "Warning: model seed not found for '${model_id}' at ${source_dir}; skipping" >&2
        return 0
    fi

    mkdir -p "${target_dir}"

    if [[ ! -f "${target_dir}/model.json" ]]; then
        echo "Seeding model '${model_id}' into ${target_dir}"
        cp -a "${source_dir}/." "${target_dir}/"
    fi

    local engine_path="${target_dir}/network.trt"
    local marker_path="${engine_path}.max-batch"
    if [[ -f "${engine_path}" ]]; then
        if [[ -f "${marker_path}" && "$(tr -d '[:space:]' < "${marker_path}")" == "${TRT_MAX_BATCH_SIZE}" ]]; then
            return 0
        fi
        echo "Rebuilding TensorRT engine for model '${model_id}': max batch marker" \
            "'$(tr -d '[:space:]' < "${marker_path}" 2>/dev/null || echo missing)' != '${TRT_MAX_BATCH_SIZE}'"
        rm -f "${marker_path}"
    fi

    echo "Generating TensorRT engine for model '${model_id}' (max batch ${TRT_MAX_BATCH_SIZE})"

    export A2F_MODEL_SOURCE_DIR="${source_dir}"
    export A2F_MODEL_DIR="${target_dir}"
    export A2F_TRT_MAX_BATCH_SIZE="${TRT_MAX_BATCH_SIZE}"

    /opt/py310/bin/python - <<'PY'
import json
import os
import shutil
import sys
import tempfile
from os.path import join as opj

sys.path.insert(0, "/app/scripts/audio2x-common")
import audio2x.trt
from audio2x.common import TRT_DEVICE

model_dir = os.environ["A2F_MODEL_DIR"]
source_model_dir = os.environ["A2F_MODEL_SOURCE_DIR"]
max_batch = int(os.environ["A2F_TRT_MAX_BATCH_SIZE"])

# Mirrors audio2x.trt.convert_onnx_to_trt_from_folders, but overrides the batch
# defaults from trt_info.json. Only keys the model declares are overridden.
trt_info_fpath = opj(model_dir, "trt_info.json")
with open(trt_info_fpath, "r") as f:
    defaults = json.load(f).get("defaults", {})
overrides = {}
if "MAX_BATCH_SIZE" in defaults:
    overrides["MAX_BATCH_SIZE"] = max_batch
if "OPT_BATCH_SIZE" in defaults:
    overrides["OPT_BATCH_SIZE"] = min(int(defaults["OPT_BATCH_SIZE"]), max_batch)
print(f"TensorRT batch defaults {defaults} overridden with {overrides}", flush=True)

shutil.copy(opj(source_model_dir, "network.onnx"), opj(model_dir, "network.onnx"))
trt_command_param = audio2x.trt.load_default_trt_command_param(trt_info_fpath, overrides)
# trtexec doesn't support unicode paths; build in a temp folder, then move.
temp_trt_fpath = opj(tempfile.mkdtemp(), "network.trt")
audio2x.trt.convert_onnx_to_trt(
    opj(source_model_dir, "network.onnx"), temp_trt_fpath, TRT_DEVICE, extra_args=trt_command_param
)
if not os.path.isfile(temp_trt_fpath):
    sys.exit("trtexec did not produce an engine")
shutil.move(temp_trt_fpath, opj(model_dir, "network.trt"))
PY

    echo "${TRT_MAX_BATCH_SIZE}" > "${marker_path}"
    echo "TensorRT engine generated: ${engine_path} (max batch ${TRT_MAX_BATCH_SIZE}, marker ${marker_path})"
}

if [[ -z "${PREPARE_MODELS}" ]]; then
    PREPARE_MODELS="$(derive_default_model_id)"
fi

IFS=',' read -r -a model_ids <<< "${PREPARE_MODELS}"
for raw_model_id in "${model_ids[@]}"; do
    model_id="$(echo "${raw_model_id}" | tr -d '[:space:]')"
    if [[ -z "${model_id}" ]]; then
        continue
    fi
    prepare_model "${model_id}"
done

if [[ ! -f "${MODEL_DIR}/network.trt" ]]; then
    default_model_id="$(derive_default_model_id)"
    prepare_model "${default_model_id}"
fi

if [[ -n "${A2F_OVERRIDE_CONFIG_JSON_PATH:-}" ]]; then
    if [[ ! -f "${A2F_OVERRIDE_CONFIG_JSON_PATH}" ]]; then
        echo "A2F_OVERRIDE_CONFIG_JSON_PATH is set but file does not exist: ${A2F_OVERRIDE_CONFIG_JSON_PATH}" >&2
        exit 1
    fi

    cp "${A2F_OVERRIDE_CONFIG_JSON_PATH}" "${CONFIG_JSON_PATH}"
    echo "Applied config override: ${A2F_OVERRIDE_CONFIG_JSON_PATH} -> ${CONFIG_JSON_PATH}"
fi

exec /app/audio2face-api-server "$@"
