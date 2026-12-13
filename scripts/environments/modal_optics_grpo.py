"""Iterated Offline GRPO of Inkling-2-Mini on the optical black-box, one Modal H200 at a time.

    # Score a model (Hub ID or a vLLM-ready volume path) on the eval split:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run scripts/environments/modal_optics_grpo.py --mode eval \\
        --out-name base-eval60
    # Train: per round, collect groups on fresh train-split boxes, run Halo Offline GRPO, merge, export, eval:
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach scripts/environments/modal_optics_grpo.py --mode train \\
        --run-name grpo1 --rounds 3

Each stage writes under runs/optics/<run-name>/round<r>/ in the volume, and a rerun reuses every finished stage.
"""

import json
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import modal

BASE_MODEL = "thinkingmachines/Inkling-2-Mini"
REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")
RUNS = Path("/mnt/halo/runs/optics")
GRPO_TEMPLATE = "examples/grpo/offline/inkling2/inkling2-mini-optics-lora.yaml"
volume = modal.Volume.from_name("halo-lensenv-runs", version=2)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "OPENAI_API_KEY": "local"})
    .add_local_dir(REPO / "halo" / "environments", "/workspace/halo/environments")
    .add_local_dir(REPO / "scripts" / "environments", "/workspace/scripts/environments")
)
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({
        "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp",
        "HALO_DATA_ROOT": "/mnt/halo", "HALO_IN_CONTAINER": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(REPO / GRPO_TEMPLATE, f"/workspace/{GRPO_TEMPLATE}")
)
app = modal.App("optics-grpo")

# The vLLM image lacks Halo's training stack, so the optics package is imported without halo/__init__.py.
STUB = """
import sys, types, runpy
for name, rel in (("halo", "halo"), ("halo.environments", "halo/environments"), ("halo.environments.tasks", "halo/environments/tasks")):
    m = types.ModuleType(name); m.__path__ = ["/workspace/" + rel]; sys.modules[name] = m
"""


def _run_script(script: str, args: list[str], log: Path | None = None) -> None:
    code = STUB + f"sys.argv = ['{script}'] + {args!r}\nrunpy.run_path('/workspace/scripts/environments/{script}', " \
                  "run_name='__main__')"
    print(f"$ {script} {' '.join(args)}", flush=True)
    if log is None:
        subprocess.run(["python", "-c", code], check=True)
        return
    with log.open("w") as fh:
        proc = subprocess.Popen(["python", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:  # type: ignore[union-attr]
            print(line, end="", flush=True)
            fh.write(line)
            fh.flush()
    if proc.wait() != 0:
        raise RuntimeError(f"{script} exited with {proc.returncode}; see {log}")


def _served_path(model: str) -> str:
    """vLLM loads the release or a merged checkpoint's release-layout export."""
    return model if model == BASE_MODEL else model + "_vllm"


@contextmanager
def _vllm(model: str, log: Path) -> Iterator[str]:
    with log.open("w") as fh:
        server = subprocess.Popen(
            ["vllm", "serve", _served_path(model), "--port", "8000", "--served-model-name", "policy",
             "--max-model-len", "65536", "--gpu-memory-utilization", "0.85", "--moe-backend", "triton",
             "--enable-prefix-caching", "--quantization", "inkling2", "--enable-auto-tool-choice",
             "--tool-call-parser", "inkling", "--reasoning-parser", "inkling"],
            stdout=fh, stderr=subprocess.STDOUT)
        try:
            for _ in range(360):
                if server.poll() is not None:
                    raise RuntimeError("vllm exited: " + log.read_text()[-3000:])
                try:
                    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
                    break
                except Exception:  # noqa: BLE001 - not listening yet
                    time.sleep(5)
            else:
                raise RuntimeError("vllm not healthy after 30 min")
            yield "http://127.0.0.1:8000/v1"
        finally:
            server.terminate()
            server.wait(timeout=120)


def _boxes(out: Path, split: str, n: int, seed: int) -> Path:
    path = out / f"{split}_boxes.jsonl"
    if not path.exists():
        _run_script("generate_optics_dataset.py", ["--num_examples", str(n), "--seed", str(seed), "--split", split,
                                                   "--output", str(path)])
    return path


def _eval_report(results: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    totals = [r["scores"]["total"] for r in rows]
    mean = sum(totals) / len(totals)
    var = sum((t - mean) ** 2 for t in totals) / max(1, len(totals) - 1)
    report: dict[str, Any] = {"n": len(rows), "mean": round(mean, 4), "stderr": round((var / len(totals)) ** 0.5, 4),
                              "self_submitted": sum(bool(r["submitted"]) and not r.get("forced_submit") for r in rows)}
    for key in ("center", "port_type", "port_param"):
        report[key] = round(sum(r["scores"][key] for r in rows) / len(rows), 4)
    for diff in ("easy", "medium", "hard"):
        sub = [r["scores"]["total"] for r in rows if r["difficulty"] == diff]
        if sub:
            report[diff] = round(sum(sub) / len(sub), 4)
    report["by_id"] = {r["id"]: r["scores"]["total"] for r in rows}
    return report


_VLLM_FN = {"image": vllm_image, "gpu": "H200", "cpu": 16, "memory": 65536, "volumes": {"/mnt/halo": volume}}


@app.function(**_VLLM_FN, timeout=4 * 3600)
def evaluate(model: str, out_dir: str, n: int = 60, max_tokens: int = 8192, concurrency: int = 16,
             effort: str = "medium") -> dict[str, Any]:
    """Greedy eval on the first ``n`` eval-split boxes through benchmark_optics; writes eval_report.json."""
    volume.reload()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    boxes = _boxes(out, "eval", n, 0)
    with _vllm(model, out / "vllm.log") as url:
        _run_script("benchmark_optics.py", [
            "--dataset", str(boxes), "--provider", "openai", "--base_url", url, "--model", "policy",
            "--output", str(out / "results.jsonl"), "--concurrency", str(concurrency), "--temperature", "0",
            "--max_tokens", str(max_tokens), "--max_turns", "24", "--episode_timeout_s", "3600",
            "--per_turn_timeout_s", "900", "--thinking_level", effort], log=out / "benchmark.log")
    report = {"model": model, **_eval_report(out / "results.jsonl")}
    (out / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.function(**_VLLM_FN, timeout=8 * 3600)
def collect(model: str, out_dir: str, n_boxes: int, box_seed: int, group_size: int, answer_samples: int,
            temperature: float, concurrency: int) -> dict[str, Any]:
    """Sampled train-split episodes of ``model`` turned into Offline GRPO groups (collect_optics_grpo.py)."""
    volume.reload()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    boxes = _boxes(out, "train", n_boxes, box_seed)
    with _vllm(model, out / "vllm.log") as url:
        _run_script("collect_optics_grpo.py", [
            "--dataset", str(boxes), "--base_url", url, "--output_dir", str(out), "--group_size", str(group_size),
            "--answer_samples", str(answer_samples), "--temperature", str(temperature),
            "--concurrency", str(concurrency)], log=out / "collect.log")
    volume.commit()
    return json.loads((out / "summary.json").read_text())


def _shard_keys(shard: Path) -> set[str]:
    with shard.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    return {k for k in header if k != "__metadata__"}


def _export_for_vllm(merged_dir: str) -> str:
    """Write ``<merged_dir>_vllm``: the release with the merged checkpoint's non-expert tensors swapped in.

    vLLM's Inkling 2 build loads only the release layout (its own config.json and quantized expert banks). The adapters
    train attention alone, so the experts stay the release's. Raises if the merge holds a tensor the release lacks.
    """
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - container-only dependency
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    release = Path(snapshot_download(BASE_MODEL))
    src, dst = Path(merged_dir), Path(merged_dir + "_vllm")
    merged_files = {k: f for f in src.glob("*.safetensors") for k in _shard_keys(f)}
    release_keys = {k for f in release.glob("*.safetensors") for k in _shard_keys(f)}
    if unknown := sorted(k for k in merged_files if k not in release_keys):
        raise RuntimeError(f"merged tensors absent from the release, which vLLM would not load: {unknown[:5]}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    handles = {f: safe_open(f, "pt") for f in set(merged_files.values())}
    for f in release.iterdir():
        if f.suffix == ".safetensors":
            tensors = load_file(f)
            for k, t in tensors.items():
                if k in merged_files and ".mlp.experts." not in k:
                    tensors[k] = handles[merged_files[k]].get_tensor(k).to(t.dtype)
            save_file(tensors, dst / f.name, metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy2(f, dst / f.name)
    return str(dst)


@app.function(image=halo_image, gpu="H200", volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def train(model: str, dataset: str, round_dir: str, overrides: dict[str, Any]) -> str:
    """Halo Offline GRPO (LoRA) from ``model`` on ``dataset``, merged to bf16 and exported for vLLM."""
    import yaml  # noqa: PLC0415 - container-only dependency

    volume.reload()
    rd = Path(round_dir)
    cfg = yaml.safe_load(Path("/workspace", GRPO_TEMPLATE).read_text())
    cfg.update(model_name_or_path=model, dataset=dataset, output_dir=str(rd / "ckpt_lora"), **overrides)
    cfg_path = rd / "offline_grpo.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with (rd / "train.log").open("w") as fh:
        proc = subprocess.Popen(["python", "scripts/training/grpo/offline.py", str(cfg_path)], cwd="/workspace",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:  # type: ignore[union-attr]
            print(line, end="", flush=True)
            fh.write(line)
    volume.commit()
    if proc.wait() != 0:
        raise RuntimeError(f"offline GRPO exited with {proc.returncode}; see {rd / 'train.log'}")
    ckpts = sorted((rd / "ckpt_lora").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    merged = str(rd / "ckpt_merged")
    subprocess.run(["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir",
                    str(ckpts[-1] if ckpts else rd / "ckpt_lora"), "--output_dir", merged], cwd="/workspace",
                   check=True)
    _export_for_vllm(merged)
    volume.commit()
    return merged


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, cpu=4, memory=16384, timeout=1800)
def check_render(dataset: str, n: int = 2) -> str:
    """Render the first ``n`` groups through offline GRPO's own row renderer and show where prompt and replies meet."""
    import sys  # noqa: PLC0415

    from datasets import load_dataset  # noqa: PLC0415 - container-only dependency
    from transformers import AutoTokenizer  # noqa: PLC0415

    sys.path.insert(0, "/workspace/scripts/training/grpo")
    from offline import render_offline_grpo_row  # noqa: PLC0415

    volume.reload()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    ds = load_dataset("json", data_files=dataset, split="train")
    out = []
    for kind in ("first_move", "answer"):
        rows = [r for r in ds if r["kind"] == kind][:n]
        for row in rows:
            rendered = render_offline_grpo_row(dict(row), tok, "tools", "reasoning_effort")
            prompt = rendered["prompt"]
            out.append(f"===== {kind} {row['group_id']}: prompt {len(tok(prompt)['input_ids'])} tokens\n"
                       f"--- prompt head ---\n{prompt[:1500]}\n--- prompt tail ---\n{prompt[-1500:]}\n"
                       f"--- completion 0 ---\n{rendered['completions'][0][:2500]}\n--- end ---")
    return "\n".join(out)


@app.function(image=halo_image, volumes={"/mnt/halo": volume}, cpu=2, memory=8192, timeout=24 * 3600)
def orchestrate(run_name: str, rounds: int, n_boxes: int, group_size: int, answer_samples: int, temperature: float,
                concurrency: int, n_eval: int, start_model: str, overrides: dict[str, Any]) -> dict[str, Any]:
    """Rounds of (collect -> train -> eval); each stage whose output already exists in the volume is skipped."""
    work = RUNS / run_name
    work.mkdir(parents=True, exist_ok=True)
    summary_path = work / "run_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    def save() -> None:
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
        volume.commit()

    current = start_model
    for r in range(1, rounds + 1):
        rd = work / f"round{r}"
        merged = rd / "ckpt_merged"
        volume.reload()
        if not (Path(str(merged) + "_vllm") / "config.json").exists():
            if not (rd / "summary.json").exists():
                summary[f"round{r}_collect"] = collect.remote(current, str(rd), n_boxes, 1000 * r, group_size,
                                                              answer_samples, temperature, concurrency)
                save()
            train.remote(current, str(rd / "offline_grpo.jsonl"), str(rd), overrides)
        current = str(merged)
        volume.reload()
        report_path = rd / "eval" / "eval_report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else evaluate.remote(
            current, str(rd / "eval"), n_eval)
        summary[f"round{r}_eval"] = {k: v for k, v in report.items() if k != "by_id"}
        print(f"[round {r}] eval {report['mean']} ± {report['stderr']} (n={report['n']})", flush=True)
        save()
    summary["final_model"] = current
    save()
    return summary


@app.local_entrypoint()
def main(mode: str = "eval", model: str = BASE_MODEL, out_name: str = "base-eval60", n_eval: int = 60,
         run_name: str = "grpo1", rounds: int = 3, n_boxes: int = 32, group_size: int = 4, answer_samples: int = 4,
         temperature: float = 0.8, concurrency: int = 32, dataset: str = "", overrides: str = "{}") -> None:
    if mode == "eval":
        res: Any = evaluate.remote(model, str(RUNS / out_name), n_eval)
        res = {k: v for k, v in res.items() if k != "by_id"}
    elif mode == "collect":
        res = collect.remote(model, str(RUNS / run_name / "round1"), n_boxes, 1000, group_size, answer_samples,
                             temperature, concurrency)
    elif mode == "check-render":
        print(check_render.remote(dataset))
        return
    elif mode == "train":
        res = orchestrate.remote(run_name, rounds, n_boxes, group_size, answer_samples, temperature, concurrency,
                                 n_eval, model, json.loads(overrides))
    else:
        raise ValueError(f"unknown mode {mode!r}; use eval, collect, check-render or train")
    print(json.dumps(res, indent=2))
