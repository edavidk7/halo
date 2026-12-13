"""Score an Inkling 2 model on the optical black-box eval split: serve it with vLLM, play the boxes, write a report.

Runs inside the public vLLM Inkling 2 image (``eval_optics.sh`` launches it there from a clean checkout):

    python scripts/environments/eval_optics.py --model thinkingmachines/Inkling-2-Mini --seed 0 --output_dir out/base-s0
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[1]
# The vLLM image carries torch but not Halo's training stack, so halo/__init__.py must not run: the optics package
# is imported through bare namespace modules instead.
_STUB = """
import sys, types, runpy
for name, rel in (("halo", "halo"), ("halo.environments", "halo/environments"),
                  ("halo.environments.tasks", "halo/environments/tasks")):
    m = types.ModuleType(name); m.__path__ = [{repo!r} + "/" + rel]; sys.modules[name] = m
sys.argv = [{script!r}] + {args!r}
runpy.run_path({path!r}, run_name="__main__")
"""
VLLM_ARGS = ("--max-model-len", "65536", "--gpu-memory-utilization", "0.85", "--moe-backend", "triton",
             "--enable-prefix-caching", "--quantization", "inkling2", "--enable-auto-tool-choice",
             "--tool-call-parser", "inkling", "--reasoning-parser", "inkling")


def run_optics_script(script: str, args: list[str], log: Path | None = None) -> None:
    """Run one of the optics scripts in this directory under the namespace stub; raises on a non-zero exit."""
    code = _STUB.format(repo=str(REPO), script=script, args=args, path=str(SCRIPTS / script))
    print(f"$ {script} {' '.join(args)}", flush=True)
    if log is None:
        subprocess.run([sys.executable, "-c", code], check=True)
        return
    with log.open("w") as fh:
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        for line in proc.stdout:  # type: ignore[union-attr]
            print(line, end="", flush=True)
            fh.write(line)
            fh.flush()
    if proc.wait() != 0:
        raise RuntimeError(f"{script} exited with {proc.returncode}; see {log}")


@contextmanager
def serve_vllm(model: str, log: Path, port: int = 8000) -> Iterator[str]:
    """Serve ``model`` (a Hub ID or a release-layout directory) as ``policy``; yields the OpenAI base URL."""
    with log.open("w") as fh:
        server = subprocess.Popen(["vllm", "serve", model, "--port", str(port), "--served-model-name", "policy",
                                   *VLLM_ARGS], stdout=fh, stderr=subprocess.STDOUT)
        try:
            for _ in range(360):
                if server.poll() is not None:
                    raise RuntimeError("vllm exited: " + log.read_text()[-3000:])
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                    break
                except OSError:
                    time.sleep(5)
            else:
                raise RuntimeError("vllm not healthy after 30 min")
            yield f"http://127.0.0.1:{port}/v1"
        finally:
            server.terminate()
            server.wait(timeout=120)


def build_boxes(out: Path, split: str, n: int, seed: int) -> Path:
    """Generate ``n`` boxes of ``split`` from ``seed`` into ``out``, once."""
    path = out / f"{split}_boxes.jsonl"
    if not path.exists():
        run_optics_script("generate_optics_dataset.py", ["--num_examples", str(n), "--seed", str(seed),
                                                         "--split", split, "--output", str(path)])
    return path


def build_report(results: Path) -> dict[str, Any]:
    """Mean grade with its standard error, components, self-submissions and per-box grades."""
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    totals = [r["scores"]["total"] for r in rows]
    mean = sum(totals) / len(totals)
    var = sum((t - mean) ** 2 for t in totals) / max(1, len(totals) - 1)
    report: dict[str, Any] = {"n": len(rows), "mean": round(mean, 4), "stderr": round((var / len(totals)) ** 0.5, 4),
                              "self_submitted": sum(bool(r["submitted"]) and not r.get("forced_submit") for r in rows),
                              "errors": sum(bool(r["error"]) for r in rows),
                              "shots": round(sum(r["shots_used"] for r in rows) / len(rows), 2)}
    for key in ("center", "port_type", "port_param"):
        report[key] = round(sum(r["scores"][key] for r in rows) / len(rows), 4)
    for diff in ("easy", "medium", "hard"):
        sub = [r["scores"]["total"] for r in rows if r["difficulty"] == diff]
        if sub:
            report[diff] = round(sum(sub) / len(sub), 4)
    report["by_id"] = {r["id"]: r["scores"]["total"] for r in rows}
    return report


def evaluate_served(url: str, boxes: Path, out: Path, temperature: float, seed: int | None, max_tokens: int,
                    concurrency: int, effort: str) -> dict[str, Any]:
    """Play ``boxes`` against the server at ``url``; writes results.jsonl and eval_report.json under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    args = ["--dataset", str(boxes), "--provider", "openai", "--base_url", url, "--model", "policy",
            "--output", str(out / "results.jsonl"), "--concurrency", str(concurrency),
            "--temperature", str(temperature), "--max_tokens", str(max_tokens), "--max_turns", "24",
            "--episode_timeout_s", "3600", "--per_turn_timeout_s", "900", "--thinking_level", effort]
    if seed is not None:
        args += ["--seed", str(seed)]
    run_optics_script("benchmark_optics.py", args, log=out / "benchmark.log")
    report = {"temperature": temperature, "seed": seed, **build_report(out / "results.jsonl")}
    (out / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini",
                        help="Hub ID or directory in the release layout")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0], help="One full pass per sampling seed")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--num_boxes", type=int, default=60, help="First N eval-split boxes (box seed 0)")
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--effort", default="medium", help="Inkling 2 reasoning_effort")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    boxes = build_boxes(args.output_dir, "eval", args.num_boxes, 0)
    summary = {}
    with serve_vllm(args.model, args.output_dir / "vllm.log") as url:
        for seed in args.seeds:
            report = evaluate_served(url, boxes, args.output_dir / f"seed{seed}", args.temperature, seed,
                                     args.max_tokens, args.concurrency, args.effort)
            summary[f"seed{seed}"] = {k: v for k, v in report.items() if k != "by_id"}
            print(f"[seed {seed}] mean {report['mean']} ± {report['stderr']} (n={report['n']})", flush=True)
    means = [s["mean"] for s in summary.values()]
    summary["model"] = args.model
    summary["mean_over_seeds"] = round(sum(means) / len(means), 4)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
