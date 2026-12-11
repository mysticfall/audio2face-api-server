# Audio2Face Docker API Server

This server exposes NVIDIA Audio2Face blendshape inference over HTTP so a client can request ARKit-compatible frames without linking native CUDA/TensorRT libraries directly.

## API

Base URL (default): `http://localhost:8765`

- `GET /health`
  - Success response (`200`): `{"status":"ok"}`

- `POST /blendshapes`
  - Request body must be raw PCM bytes, not JSON and not a WAV container.
  - Format: `float32`, mono, `16 kHz`, little-endian.
  - `Content-Length` must be divisible by 4.
   - Recommended header: `Content-Type: application/octet-stream`
   - Optional diagnostic correlation header: `X-Client-Stream-Id`. The server treats this value as opaque
     and includes it only in request lifecycle logs.
  - Optional query parameters for per-request runtime control:
    - `model`: model id under `A2F_MODELS_ROOT` (for example `mark`, `claire`, `james`, `v3`)
    - `mode`: `regression` (default) or `diffusion`
    - `execution`: `skin` (default), `all`, or comma list of `skin,tongue,jaw,eyes`
    - `fps`: output FPS for regression mode (default `60`)
    - `input_strength`: audio input strength scalar (default `1.0`)
    - `use_gpu_solver`: `true` or `false` (default `false`)
    - `identity_index`: diffusion identity index (default `0`)
    - `constant_noise`: diffusion flag (default `false`)
    - `emotion`: comma-separated explicit-emotion float vector override (for example `0,0,0.3,0,...`)
    - `emotion_blend`: blend factor between model default emotion and `emotion` (`0..1`, default `1`)
  - Success response (`200`) shape:

```json
{
  "fps": 60.0,
  "blendshape_names": ["browDownLeft", "browDownRight", "..."],
  "frames": [
    [0.0, 0.01, 0.0, "..."],
    [0.0, 0.02, 0.0, "..."]
  ]
}
```

Response field details:
- `fps` (`number`): output frame rate (currently 60).
- `blendshape_names` (`string[]`): names from the model solver in exact weight order.
- `frames` (`number[][]`): one array per output frame.
- `frames[i].Length == blendshape_names.Length` for every frame.
- `jaw_frames` (`(number[]|null)[]`, optional): per-frame jaw output when `execution` includes `jaw`.
- `eye_rotation_frames` (`(number[]|null)[]`, optional): per-frame eye rotation output when `execution` includes `eyes`.

- `POST /blendshapes/stream`
  - Accepts the same complete raw float32 mono 16 kHz PCM upload and regression query parameters as `/blendshapes`.
  - Supports `mode=regression` only. Requests for diffusion return `400`.
  - Returns `application/x-ndjson` using HTTP chunked transfer encoding. Each line is one JSON object, in this order:

```json
{"type":"metadata","fps":60.0,"blendshape_names":["browDownLeft","..."]}
{"type":"frame","index":0,"timestamp":0,"weights":[0.0,0.01],"jaw":[...],"eye_rotation":[...]}
{"type":"frame","index":1,"timestamp":267,"weights":[0.0,0.02]}
{"type":"complete","frame_count":2}
```

  - `metadata` is sent once before computation. `frame` records are sent in increasing `index` order as each frame completes. `timestamp` is the audio sample index at 16 kHz. `jaw` and `eye_rotation` are included only when produced by the selected execution option.
  - The request body is still fully uploaded before inference begins. Streaming reduces output buffering and delivers frames as they are computed; it does not support live audio input.

Notes on emotions:
- If `emotion` is provided, its length must exactly match the model emotion tensor size.
- `emotion` format is CSV floats with no brackets and no empty items (example: `0,0,0,0,0,0,0,0,1,0`).
- Final emotion tensor is `default_emotion * (1 - emotion_blend) + emotion * emotion_blend`.
- When `emotion` is omitted, model default emotion is used.

Model/mode compatibility:
- `mark`, `claire`, `james` -> use `mode=regression`
- `v3` -> use `mode=diffusion`
- The server now validates mismatches and returns `400` with a descriptive error.

Common error responses:
- `400`: bad request (for example empty body or body size not divisible by 4).
- `404`: unknown route.
- `500`: inference/runtime error.

The server includes CORS headers:
- `Access-Control-Allow-Origin: *`
- `Access-Control-Allow-Headers: content-type`
- `Access-Control-Allow-Methods: POST, GET, OPTIONS`

## Cancellation And Bounded I/O

The server processes accepted connections serially because inference uses one SDK executor at a
time. Socket reads for the request and socket writes for responses use monotonic deadlines: the
complete HTTP request must arrive within 30 seconds, and each response write operation has a
15-second deadline. A timed-out, closed, or errored connection is closed so the accept loop can
continue to the next client.

For `/blendshapes/stream`, the server checks whether the peer has disconnected immediately before
starting every `ComputeFrame` call. If the peer has gone away, it stops streaming and releases the
executor resources without computing another frame. An SDK call already running inside
`ComputeFrame` cannot be pre-empted; the disconnect check only prevents the next call.

## Diagnostics

Request lifecycle diagnostics are written to standard output with stable `request=<id> stage=<stage>`
records and request-relative monotonic elapsed durations. Normal traffic is bounded: accepted requests,
body completion, inference start, executor creation, stream readiness, first-frame readiness/sending,
periodic progress, one terminal outcome, and cleanup are recorded. Per-frame successful-send logs are
opt-in through `A2F_LOG_PER_FRAME`; bounded successful `first-frame-sent` and periodic `progress`
milestone logs remain enabled by default. Transport failures and disconnects always include their phase
and errno.

`X-Client-Stream-Id` is an optional opaque request header for correlating lifecycle records. Its absence
does not change request handling. Diagnostics never include request bodies, query strings, or model details.

Configure diagnostics only through environment variables:

- `A2F_LOG_PROGRESS_EVERY_FRAMES`: successful streaming-frame interval for progress records. Default: `60`.
  Invalid or zero values fall back to `60` and emit a configuration diagnostic.
- `A2F_LOG_PER_FRAME`: set to `true`, `1`, `yes`, or `on` to log every frame-ready boundary and successful
  frame send. Default: `false`.

## Build Docker Image

From repository root:

```bash
export HF_TOKEN=<your_huggingface_token>
export DOCKER_BUILDKIT=1

docker build --secret id=hf_token,env=HF_TOKEN .
```

Prerequisites for `HF_TOKEN`:
- Token must belong to a Hugging Face account that has accepted access for gated models (notably `nvidia/Audio2Emotion-v2.2`).
- Token needs read permission for public gated repos.

The builder stage does all of the following inside Docker:
- Clones `https://github.com/NVIDIA/Audio2Face-3D-SDK`
- Builds the SDK (`libaudio2x.so`) from source
- Creates an isolated Python 3.10 environment for SDK scripts
- Downloads models from Hugging Face using a BuildKit secret (`hf_token`)
- Builds `audio2face-api-server`

TensorRT engine conversion (`network.onnx` -> `network.trt`) is done at container startup, not at image build time. This is required because `trtexec` needs an actual NVIDIA driver/device, which standard Docker build steps do not expose.

No host CUDA/TensorRT runtime libraries or host-built SDK binaries are used.

## Build performance tips

- The Dockerfile is split so SDK/model generation runs before your local API-server overlay; when only `audio2face-api-server` changes, Docker reuses the heavy SDK/model layers.
- BuildKit cache mounts are enabled for apt, pip, uv, and Hugging Face caches.
- Avoid `--no-cache` unless debugging.

For persistent local cache across builder instances (optional):

```bash
export DOCKER_BUILDKIT=1
docker buildx build --load \
  --secret id=hf_token,env=HF_TOKEN \
  --cache-from type=local,src=.buildx-cache \
  --cache-to type=local,dest=.buildx-cache-new,mode=max \
  -f audio2face-api-server/Dockerfile \
  -t audio2face-api .
rm -rf .buildx-cache && mv .buildx-cache-new .buildx-cache
```

## Run Docker Container

```bash
docker run --rm --gpus all -p 8765:8765 \
  audio2face-api
```

On first start, the container generates model engines (`network.trt`) using the GPU and then starts the API server.

By default, all bundled models are prepared at startup (`mark,claire,james,v3`). You can override this list if you want faster startup or lower first-run GPU work:

```bash
docker run --rm --gpus all -p 8765:8765 \
  -e A2F_PREPARE_MODELS=mark,claire,james,v3 \
  audio2face-api
```

To reuse the generated engine across container recreations, mount a named volume:

```bash
docker volume create a2f-model-cache
docker run --rm --gpus all -p 8765:8765 \
  -v a2f-model-cache:/app/models \
  audio2face-api
```

### TensorRT Engine Batch Size

Engines are built with a maximum batch size of 1 by default. The NVIDIA model defaults (`MAX_BATCH_SIZE` 128 for the
regression models, 8 for `v3`) make TensorRT reserve an execution context sized for the full batch on every request.
For `mark` that is about 850 MiB of context memory, against under 10 MiB at batch 1, and the server's request peak
drops from about 1.5 GiB to about 0.55 GiB. The server runs one audio track per executor, so a larger batch brings no
speed benefit.

Set `A2F_TRT_MAX_BATCH_SIZE` to build larger engines, for example for multi-track batching. `OPT_BATCH_SIZE` is
clamped so it never exceeds the maximum, and only the batch variables that a model's `trt_info.json` declares are
overridden.

Each engine's batch size is recorded in `network.trt.max-batch` next to `network.trt`. At startup the container
rebuilds an engine when that marker is missing or does not match `A2F_TRT_MAX_BATCH_SIZE`, so engines in an existing
volume that were built before this setting are replaced automatically.

## Quick Test

```bash
curl http://localhost:8765/health
```

For `POST /blendshapes`, send binary float32 PCM bytes (not WAV container bytes).

Example (`bash`): create 1 second of silence (16k float32 mono) and post it.

```bash
python3 - <<'PY'
import struct
samples = [0.0] * 16000
with open("/tmp/a2f_1s_f32le.raw", "wb") as f:
    f.write(struct.pack("<" + "f" * len(samples), *samples))
PY

curl -X POST "http://localhost:8765/blendshapes" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @/tmp/a2f_1s_f32le.raw
```

Select a different prepared model per request:

```bash
curl -X POST "http://localhost:8765/blendshapes?model=claire" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @/tmp/a2f_1s_f32le.raw
```

Stream regression frames as NDJSON. `--no-buffer -N` makes curl print each record immediately:

```bash
curl --no-buffer -N -X POST "http://localhost:8765/blendshapes/stream?model=mark&mode=regression" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @/tmp/a2f_1s_f32le.raw
```

Use diffusion mode (requires a diffusion-capable model):

```bash
curl -X POST "http://localhost:8765/blendshapes?model=v3&mode=diffusion&identity_index=0&constant_noise=false" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @/tmp/a2f_1s_f32le.raw
```

Override emotion explicitly (example only; value count must match model expectation):

```bash
curl -X POST "http://localhost:8765/blendshapes?emotion=0,0,0,0,0,0,0,0,1,0&emotion_blend=0.7" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @/tmp/a2f_1s_f32le.raw
```

Minimal Godot C# request body packing example:

```csharp
using System;
using System.Buffers.Binary;

static byte[] ToF32LeBytes(float[] pcm)
{
    var bytes = new byte[pcm.Length * 4];
    for (int i = 0; i < pcm.Length; i++)
    {
        var bits = BitConverter.SingleToUInt32Bits(pcm[i]);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(i * 4, 4), bits);
    }
    return bytes;
}
```

## Optional config.json override

If you want to override only `config.json` from the host, mount a single file and set `A2F_OVERRIDE_CONFIG_JSON_PATH`:

```bash
docker run --rm --gpus all \
  -p 8765:8765 \
  -v "$(pwd)/config.json:/overrides/config.json:ro" \
  -e A2F_OVERRIDE_CONFIG_JSON_PATH=/overrides/config.json \
  audio2face-api
```
