#!/usr/bin/env bash

set -euo pipefail

MODELS_ROOT="${A2F_MODELS_ROOT:-/app/models}"
MODEL_SEED_ROOT="${A2F_MODEL_SEED_ROOT:-/app/model-seed}"
MODEL_JSON_PATH="${A2F_MODEL_JSON_PATH:-/app/models/mark/model.json}"
MODEL_DIR="$(dirname "${MODEL_JSON_PATH}")"
CONFIG_JSON_PATH="${A2F_CONFIG_JSON_PATH:-${MODEL_DIR}/config.json}"
PREPARE_MODELS="${A2F_PREPARE_MODELS:-}"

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

    if [[ -f "${target_dir}/network.trt" ]]; then
        return 0
    fi

    echo "Generating TensorRT engine for model '${model_id}'"

    export A2F_MODEL_SOURCE_DIR="${source_dir}"
    export A2F_MODEL_DIR="${target_dir}"

    /opt/py310/bin/python - <<'PY'
import os
import sys

sys.path.insert(0, "/app/scripts/audio2x-common")
import audio2x.trt

model_dir = os.environ["A2F_MODEL_DIR"]
source_model_dir = os.environ["A2F_MODEL_SOURCE_DIR"]
audio2x.trt.convert_onnx_to_trt_from_folders(source_model_dir, model_dir)
PY

    echo "TensorRT engine generated: ${target_dir}/network.trt"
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
