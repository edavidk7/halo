"""Serve thinkingmachines/Inkling-2-Mini on Modal (1x H200) using Halo's public Inkling-2 vLLM image.

Setup (once):
    pip install modal
    modal setup
    # If HF_TOKEN is needed for gated repos:
    # modal secret create hf-token HF_TOKEN=hf_...

Deploy:
    modal deploy scripts/environments/modal_serve_inkling2_mini.py

Benchmark against the deployed HTTPS URL:
    python3 scripts/environments/benchmark_optics.py \
      --dataset /tmp/optics_benchmark_30.jsonl --limit 9 \
      --provider openai --base_url https://<your-modal-url>/v1 \
      --model inkling2-mini --episode_timeout_s 180 --per_turn_timeout_s 60 \
      --concurrency 3 --output /tmp/bench_inkling2_mini.jsonl
"""

import subprocess

import modal

APP_NAME = "halo-inkling2-mini-vllm"
VLLM_IMAGE_URI = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
MODEL_ID = "thinkingmachines/Inkling-2-Mini"
SERVED_MODEL_NAME = "inkling2-mini"
VLLM_PORT = 8000

image = (
    modal.Image.from_registry(VLLM_IMAGE_URI)
    .entrypoint([])
    .env({"HF_HOME": "/hf_cache"})
)
hf_cache = modal.Volume.from_name("halo-inkling2-mini-hf-cache", create_if_missing=True)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/hf_cache": hf_cache},
    scaledown_window=300,  # auto-stop after 5 min idle to protect credits
    timeout=1800,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=VLLM_PORT, startup_timeout=600)
def serve():
    cmd = [
        "vllm",
        "serve",
        MODEL_ID,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--quantization",
        "inkling2",
        "--max-model-len",
        "16384",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "inkling",
        "--reasoning-parser",
        "inkling",
        "--trust-remote-code",
    ]
    subprocess.Popen(cmd)
