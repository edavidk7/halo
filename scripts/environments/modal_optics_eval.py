"""Score Inkling-2-Mini (or a vLLM-ready trained copy) on the optical black-box eval split on one Modal H200.

    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/environments/modal_optics_eval.py --out-name base-eval60

Builds the eval-split boxes, serves the model with vLLM (Inkling tool and reasoning parsers) and plays them through
benchmark_optics.py; results land in the volume under runs/optics/<out-name>.
"""
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
volume = modal.Volume.from_name("halo-lensenv-runs", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "OPENAI_API_KEY": "local"})
    .add_local_dir(REPO / "halo" / "environments", "/workspace/halo/environments")
    .add_local_dir(REPO / "scripts" / "environments", "/workspace/scripts/environments")
)
app = modal.App("optics-eval", image=image)

STUB = """
import sys, types
for name, rel in (("halo", "halo"), ("halo.environments", "halo/environments"), ("halo.environments.tasks", "halo/environments/tasks")):
    m = types.ModuleType(name); m.__path__ = ["/workspace/" + rel]; sys.modules[name] = m
"""


@app.function(gpu="H200", cpu=16, memory=65536, volumes={"/mnt/halo": volume}, timeout=4 * 3600)
def evaluate(model: str, n: int, out_name: str, max_tokens: int, temperature: float, concurrency: int,
             effort: str, limit: int) -> str:
    out = Path("/mnt/halo/runs/optics") / out_name
    out.mkdir(parents=True, exist_ok=True)
    ds = out / "eval_dataset.jsonl"
    subprocess.run(["python", "-c", STUB + f"""
import runpy; sys.argv = ['g', '--num_examples', '{n}', '--seed', '0', '--split', 'eval', '--output', '{ds}']
runpy.run_path('/workspace/scripts/environments/generate_optics_dataset.py', run_name='__main__')"""], check=True)
    vllm_log = (out / "vllm.log").open("w")  # noqa: SIM115 - held open for the server's lifetime
    server = subprocess.Popen(
        ["vllm", "serve", model, "--port", "8000", "--served-model-name", "policy", "--max-model-len", "65536",
         "--gpu-memory-utilization", "0.85", "--moe-backend", "triton", "--enable-prefix-caching",
         "--quantization", "inkling2", "--enable-auto-tool-choice", "--tool-call-parser", "inkling",
         "--reasoning-parser", "inkling"],
        stdout=vllm_log, stderr=subprocess.STDOUT)
    for _ in range(360):
        if server.poll() is not None:
            raise RuntimeError("vllm exited: " + (out / "vllm.log").read_text()[-3000:])
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            break
        except Exception:
            time.sleep(5)
    t0 = time.time()
    res = subprocess.run(["python", "-c", STUB + f"""
import runpy; sys.argv = ['b', '--dataset', '{ds}', '--provider', 'openai', '--base_url', 'http://127.0.0.1:8000/v1',
  '--model', 'policy', '--output', '{out / 'results.jsonl'}', '--concurrency', '{concurrency}',
  '--temperature', '{temperature}', '--max_tokens', '{max_tokens}', '--max_turns', '24',
  '--episode_timeout_s', '3600', '--per_turn_timeout_s', '900', '--thinking_level', '{effort}',
  '--limit', '{limit}']
runpy.run_path('/workspace/scripts/environments/benchmark_optics.py', run_name='__main__')"""],
        capture_output=True, text=True)
    (out / "benchmark.log").write_text(res.stdout + "\n" + res.stderr)
    server.terminate()
    vllm_log.close()
    volume.commit()
    return f"exit {res.returncode} in {time.time() - t0:.0f}s\n" + res.stdout[-4000:] + res.stderr[-3000:]


@app.local_entrypoint()
def main(model: str = "thinkingmachines/Inkling-2-Mini", n: int = 60, out_name: str = "base-eval60",
         max_tokens: int = 8192, temperature: float = 0.0, concurrency: int = 16,
         effort: str = "medium", limit: int = 60) -> None:
    print(evaluate.remote(model, n, out_name, max_tokens, temperature, concurrency, effort, limit))
