# syntax=docker/dockerfile:1.7

FROM nvcr.io/nvidia/tensorrt:25.08-py3 AS sdk-builder

ARG A2X_GIT_URL=https://github.com/NVIDIA/Audio2Face-3D-SDK.git
ARG A2X_GIT_REF=main

ENV TENSORRT_ROOT_DIR=/usr

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    git \
    git-lfs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt
RUN git clone --depth 1 --branch "${A2X_GIT_REF}" "${A2X_GIT_URL}" Audio2Face-3D-SDK

WORKDIR /opt/Audio2Face-3D-SDK
RUN git lfs install && git lfs pull

ENV ZLIB_ROOT=/opt/Audio2Face-3D-SDK/_deps/target-deps/zlib/release

RUN ./fetch_deps.sh release
RUN export PATH="$PATH:/opt/Audio2Face-3D-SDK/_deps/build-deps/ninja" && \
    /opt/Audio2Face-3D-SDK/_deps/build-deps/cmake/bin/cmake \
    -B /opt/Audio2Face-3D-SDK/_build/release \
    -G Ninja \
    -S . \
    -DCMAKE_BUILD_TYPE=Release
RUN export PATH="$PATH:/opt/Audio2Face-3D-SDK/_deps/build-deps/ninja" && \
    /opt/Audio2Face-3D-SDK/_deps/build-deps/cmake/bin/cmake \
    --build /opt/Audio2Face-3D-SDK/_build/release \
    --target audio2x \
    --config release \
    --parallel

# SDK scripts require Python <= 3.10. Create an isolated 3.10 environment
# even if the base TensorRT image ships a newer system Python.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install uv
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.10 --seed /opt/py310
ENV PATH=/opt/py310/bin:${PATH}

RUN --mount=type=cache,target=/root/.cache/pip \
    /opt/py310/bin/python -m pip install \
    huggingface-hub==0.34.3 \
    numpy==1.23.5
RUN --mount=type=secret,id=hf_token,required=true \
    --mount=type=cache,target=/root/.cache/huggingface \
    bash -lc 'set -euo pipefail; export PATH="/opt/py310/bin:$PATH"; TOKEN="$(cat /run/secrets/hf_token)"; hf auth login --token "$TOKEN" --add-to-git-credential; HF_TOKEN="$TOKEN" HUGGINGFACE_HUB_TOKEN="$TOKEN" ./download_models.sh; hf auth logout || true'


FROM sdk-builder AS api-builder

# Overlay local API server sources only in this late stage so SDK/model layers
# remain cached when only API server code changes.
COPY . /tmp/audio2face-api-server
RUN rm -rf /opt/Audio2Face-3D-SDK/audio2face-api-server && \
    cp -r /tmp/audio2face-api-server /opt/Audio2Face-3D-SDK/audio2face-api-server

RUN /opt/Audio2Face-3D-SDK/_deps/build-deps/cmake/bin/cmake \
    -S /opt/Audio2Face-3D-SDK/audio2face-api-server \
    -B /opt/Audio2Face-3D-SDK/audio2face-api-server/build \
    -DCMAKE_BUILD_TYPE=Release
RUN /opt/Audio2Face-3D-SDK/_deps/build-deps/cmake/bin/cmake \
    --build /opt/Audio2Face-3D-SDK/audio2face-api-server/build \
    --parallel


FROM nvcr.io/nvidia/tensorrt:25.08-py3

WORKDIR /app

COPY --from=api-builder /opt/Audio2Face-3D-SDK/audio2face-api-server/build/audio2face-api-server /app/audio2face-api-server
COPY --from=api-builder /opt/Audio2Face-3D-SDK/audio2face-api-server/entrypoint.sh /app/entrypoint.sh
COPY --from=sdk-builder /opt/Audio2Face-3D-SDK/_build/release/audio2x-sdk/lib/libaudio2x.so /app/libaudio2x.so
COPY --from=sdk-builder /opt/Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3-mark /app/model-seed/mark
COPY --from=sdk-builder /opt/Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3.1-claire /app/model-seed/claire
COPY --from=sdk-builder /opt/Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v2.3.1-james /app/model-seed/james
COPY --from=sdk-builder /opt/Audio2Face-3D-SDK/_data/audio2face-models/audio2face-3d-v3.0 /app/model-seed/v3
COPY --from=sdk-builder /opt/Audio2Face-3D-SDK/audio2x-common/scripts /app/scripts/audio2x-common
COPY --from=sdk-builder /opt/py310 /opt/py310
COPY --from=sdk-builder /root/.local/share/uv /root/.local/share/uv

RUN chmod +x /app/entrypoint.sh

ENV TENSORRT_ROOT_DIR=/usr
ENV A2F_MODELS_ROOT=/app/models
ENV A2F_MODEL_SEED_ROOT=/app/model-seed
ENV A2F_PREPARE_MODELS=mark,claire,james,v3
ENV A2F_MODEL_JSON_PATH=/app/models/mark/model.json
ENV A2F_CONFIG_JSON_PATH=
ENV A2F_OVERRIDE_CONFIG_JSON_PATH=
ENV LD_LIBRARY_PATH=/app:/usr/lib:${LD_LIBRARY_PATH}

EXPOSE 8765

ENTRYPOINT ["/app/entrypoint.sh"]
