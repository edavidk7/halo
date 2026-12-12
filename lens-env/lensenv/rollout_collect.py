"""JAX-free rollout collector and Halo dataset builder for Iterative Offline RL (Path 1).

Talks to any lensenv `Runner` (`HTTPRunner`, `StatefulModalRunner`, or `LocalRunner`) and any `ChatClient`
(`TransformersClient` for `thinkingmachines/Inkling-2-Mini`, or `OpenAICompatibleClient`).

Subcommands:
    python -m lensenv.rollout_collect baseline-sft --runner-url http://127.0.0.1:8765 \\
        --level 2 --n-episodes 64 --out data/sft_warmstart.jsonl
    python -m lensenv.rollout_collect rollouts --runner-url http://127.0.0.1:8765 \\
        --client transformers --model thinkingmachines/Inkling-2-Mini \\
        --level 2 --n-seeds 32 --group-size 4 --out-dir data/round1
    python -m lensenv.rollout_collect eval --runner-url http://127.0.0.1:8765 \\
        --client transformers --model thinkingmachines/Inkling-2-Mini \\
        --level 2 --n-episodes 24 --out-dir evals/round1
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from lensenv.agent_prompt import (
    content_parts,
    format_action,
    history_reply,
    parse_action,
    system_prompt,
    trim_images,
)
from lensenv.env import LensEnv
from lensenv.halo_data import (
    baseline_demo_to_sft_row,
    read_jsonl,
    rollout_to_sft_row,
    rollouts_to_offline_grpo_rows,
    rollouts_to_preference_rows,
    write_jsonl,
)
from lensenv.levels import get_config
from lensenv.llm_clients import ChatClient, build_client
from lensenv.runner.base import Runner
from lensenv.runner.http import HTTPRunner

MAX_IMAGES_IN_CONTEXT = 8
MAX_ERROR_STREAK = 3


def run_remote_episode(
    runner: Runner,
    client: ChatClient,
    *,
    level: int,
    seed: int,
    split: str = "train",
    categories: list[str] | None = None,
    visual: bool | None = None,
    max_images: int = MAX_IMAGES_IN_CONTEXT,
    prefix_actions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Play one full episode through `runner`, optionally replaying `prefix_actions` before sampling from `client`."""
    env = LensEnv(runner, level=level, categories=categories, split=split, visual=visual)
    obs = env.reset(seed)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(obs)},
        {"role": "user", "content": content_parts("Observation:", obs)},
    ]
    actions_taken: list[dict[str, Any]] = []
    turn_logs: list[dict[str, Any]] = []
    reward = 0.0
    info: dict[str, Any] = {}
    errors_in_a_row = 0

    try:
        # Deterministic replay of earlier actions for decision-step branching.
        for replay_action in prefix_actions or []:
            if env.done:
                break
            messages.append({"role": "assistant", "content": format_action(replay_action)})
            result, reward, done, info = env.step(replay_action)
            actions_taken.append(replay_action)
            if done:
                break
            header = "Tool result:" if result.get("ok") else "Tool error (fix and retry):"
            messages.append({"role": "user", "content": content_parts(header, result)})

        fork_msg_idx = len(messages)
        first_sampled_reply: str | None = None

        while not env.done:
            t0 = time.perf_counter()
            reply = client.complete(trim_images(messages, max_images))
            latency = round(time.perf_counter() - t0, 2)
            if first_sampled_reply is None:
                first_sampled_reply = reply
            try:
                action = parse_action(reply)
            except ValueError as err:
                action = None
                result, reward, done, info = env.step(None, invalid_reply_error=str(err))
            else:
                actions_taken.append(action)
                result, reward, done, info = env.step(action)
            messages.append({"role": "assistant", "content": history_reply(action)})

            errors_in_a_row = errors_in_a_row + 1 if not result.get("ok") else 0
            turn_logs.append({
                "turn": len(turn_logs) + 1,
                "action": action,
                "ok": bool(result.get("ok")),
                "latency_s": latency,
                "budget_remaining": result.get("budget_remaining"),
                "reply": reply,
            })
            if done:
                break
            header = "Tool result:" if result.get("ok") else "Tool error (fix and retry):"
            messages.append({"role": "user", "content": content_parts(header, result)})
            if errors_in_a_row >= MAX_ERROR_STREAK:
                messages[-1]["content"].insert(
                    0,
                    {"type": "text", "text": "Several errors in a row: re-read the tool format and error messages."},
                )
    finally:
        env.close(forfeit=False)

    return {
        "level": level,
        "seed": seed,
        "split": split,
        "visual": bool(obs.get("visual", False)),
        "reward": float(reward),
        "info": info,
        "messages": messages,
        "prompt_messages": messages[:fork_msg_idx],
        "completion_text": first_sampled_reply or "",
        "actions_taken": actions_taken,
        "turn_logs": turn_logs,
        "n_turns": len(turn_logs),
        "turn": len(prefix_actions or []),
    }


def collect_baseline_sft(
    runner: Runner,
    *,
    level: int,
    n_episodes: int,
    start_seed: int = 0,
    split: str = "train",
    policy: str = "staged",
    visual: bool = False,
    min_score: float = 0.0,
    out_path: str | Path,
    image_dir: str | Path | None = None,
    max_images: int = MAX_IMAGES_IN_CONTEXT,
) -> dict[str, Any]:
    """Generate cold-start SFT JSONL rows from scripted baseline demonstrations on `split` seeds."""
    if split != "train":
        raise ValueError(f"refusing to build SFT training data from split={split!r}; use split='train'")
    img_dir = Path(image_dir) if image_dir else None
    rows: list[dict[str, Any]] = []
    scores: list[float] = []
    for seed in range(start_seed, start_seed + n_episodes):
        demo = runner.call(
            "baseline_demo",
            {"level": level, "seed": seed, "split": split, "policy": policy, "visual": visual},
        )
        score = float(demo["record"]["score"])
        scores.append(score)
        if score >= min_score:
            rows.append(
                baseline_demo_to_sft_row(
                    demo, image_dir=img_dir, max_images=max_images, strip_images=not visual
                )
            )
    dest = write_jsonl(rows, out_path)
    return {
        "out_path": str(dest),
        "level": level,
        "policy": policy,
        "visual": visual,
        "n_requested": n_episodes,
        "n_kept": len(rows),
        "mean_score": round(statistics.mean(scores), 4) if scores else 0.0,
    }


def collect_policy_rollouts(
    runner: Runner,
    client: ChatClient,
    *,
    level: int,
    seeds: list[int],
    group_size: int = 4,
    split: str = "train",
    visual: bool = False,
    max_images: int = MAX_IMAGES_IN_CONTEXT,
    fork_turns: int = 0,
    min_sft_score: float = 0.7,
    min_pref_gap: float = 0.05,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Collect G rollouts per seed (plus optional mid-episode forks) and export Halo SFT / Offline GRPO / DPO JSONLs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_dir = out / "images" if visual else None

    raw_rollouts: list[dict[str, Any]] = []
    grpo_items: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []

    for seed in seeds:
        seed_rollouts: list[dict[str, Any]] = []
        for _ in range(group_size):
            ep = run_remote_episode(
                runner, client, level=level, seed=seed, split=split, visual=visual, max_images=max_images
            )
            ep["group_id"] = f"l{level}_s{seed}_t0"
            seed_rollouts.append(ep)
            raw_rollouts.append(ep)
            grpo_items.append(ep)
            if ep["reward"] >= min_sft_score:
                sft_rows.append(
                    rollout_to_sft_row(ep, image_dir=img_dir, max_images=max_images, strip_images=not visual)
                )

        # Optional mid-episode decision forks: replay the best episode's prefix up to turn `t` and sample G branches.
        if fork_turns > 0 and seed_rollouts:
            anchor = max(seed_rollouts, key=lambda r: r["reward"])
            valid_actions = anchor["actions_taken"]
            for t in range(1, min(fork_turns + 1, len(valid_actions))):
                prefix = valid_actions[:t]
                for _ in range(group_size):
                    branch = run_remote_episode(
                        runner,
                        client,
                        level=level,
                        seed=seed,
                        split=split,
                        visual=visual,
                        max_images=max_images,
                        prefix_actions=prefix,
                    )
                    branch["group_id"] = f"l{level}_s{seed}_t{t}"
                    grpo_items.append(branch)

    grpo_rows = rollouts_to_offline_grpo_rows(
        grpo_items, image_dir=img_dir, max_images=max_images, strip_images=not visual
    )
    pref_rows = rollouts_to_preference_rows(
        grpo_items, image_dir=img_dir, max_images=max_images, strip_images=not visual, min_score_gap=min_pref_gap
    )

    write_jsonl(
        [
            {k: v for k, v in r.items() if k not in ("messages", "prompt_messages")}
            for r in raw_rollouts
        ],
        out / "rollouts_meta.jsonl",
    )
    write_jsonl(sft_rows, out / "sft.jsonl")
    write_jsonl(grpo_rows, out / "offline_grpo.jsonl")
    write_jsonl(pref_rows, out / "preference.jsonl")

    scores = [r["reward"] for r in raw_rollouts]
    summary = {
        "model": client.name,
        "level": level,
        "split": split,
        "visual": visual,
        "n_seeds": len(seeds),
        "group_size": group_size,
        "n_rollouts": len(raw_rollouts),
        "mean_reward": round(statistics.mean(scores), 4) if scores else 0.0,
        "std_reward": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0,
        "n_sft_rows": len(sft_rows),
        "n_offline_grpo_groups": len(grpo_rows),
        "n_preference_pairs": len(pref_rows),
        "files": {
            "sft": str((out / "sft.jsonl").resolve()),
            "offline_grpo": str((out / "offline_grpo.jsonl").resolve()),
            "preference": str((out / "preference.jsonl").resolve()),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def evaluate_policy_remote(
    runner: Runner,
    client: ChatClient,
    *,
    level: int,
    n_episodes: int,
    start_seed: int | None = None,
    split: str = "eval",
    visual: bool = False,
    max_images: int = MAX_IMAGES_IN_CONTEXT,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Single-command reproducible evaluation of a base or post-trained checkpoint over `split='eval'` seeds.

    Seeds are absolute and each split owns a disjoint range, so `start_seed` defaults to the split's first seed.
    """
    if start_seed is None:
        start_seed = get_config().splits[split][0]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for seed in range(start_seed, start_seed + n_episodes):
        ep = run_remote_episode(
            runner, client, level=level, seed=seed, split=split, visual=visual, max_images=max_images
        )
        records.append({
            "seed": seed,
            "level": level,
            "split": split,
            "reward": ep["reward"],
            "n_turns": ep["n_turns"],
            "info": ep["info"],
            "turn_logs": ep["turn_logs"],
        })
    write_jsonl(records, out / "eval_episodes.jsonl")
    return _write_eval_report(out, client.name, level, split, visual, records)


def _write_eval_report(out: Path, model: str, level: int, split: str, visual: bool,
                       records: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(r["reward"]) for r in records]
    stderr = (statistics.stdev(scores) / (len(scores) ** 0.5)) if len(scores) > 1 else 0.0
    report = {
        "model": model,
        "level": level,
        "split": split,
        "visual": visual,
        "n_episodes": len(records),
        "mean_reward": round(statistics.mean(scores), 4) if scores else 0.0,
        "stderr": round(stderr, 4),
        "rewards": {r["seed"]: r["reward"] for r in records},
    }
    (out / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def evaluate_seeds(
    runners: list[Runner],
    client: ChatClient,
    *,
    level: int,
    seeds: list[int],
    split: str = "eval",
    visual: bool = False,
    max_images: int = MAX_IMAGES_IN_CONTEXT,
    parallel: int = 16,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Score `client` on `seeds`, `parallel` episodes at a time spread over `runners`; one record per seed.

    Each seed writes `seed<N>/eval_episodes.jsonl`, and a seed whose file exists is read back, so a rerun resumes.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def one(i_seed: tuple[int, int]) -> dict[str, Any]:
        i, seed = i_seed
        seed_dir = out / f"seed{seed}"
        done = seed_dir / "eval_episodes.jsonl"
        if not done.exists():
            evaluate_policy_remote(runners[i % len(runners)], client, level=level, n_episodes=1, start_seed=seed,
                                   split=split, visual=visual, max_images=max_images, out_dir=seed_dir)
        record = read_jsonl(done)[-1]
        print(f"[eval] seed {seed}: reward {record['reward']:.4f}", flush=True)
        return record

    with ThreadPoolExecutor(parallel) as pool:
        records = list(pool.map(one, enumerate(seeds)))
    return _write_eval_report(out, client.name, level, split, visual, records)


def _make_runner(runner_url: str | None, use_modal: bool, timeout: float) -> Runner:
    if use_modal:
        from lensenv.runner.modal_app import StatefulModalRunner  # noqa: PLC0415 - optional modal dependency

        return StatefulModalRunner()
    if runner_url:
        return HTTPRunner(runner_url, timeout=timeout)
    from lensenv.runner.local import LocalRunner  # noqa: PLC0415 - optional local JAX fallback

    return LocalRunner()


def _make_client(args: argparse.Namespace) -> ChatClient:
    kwargs: dict[str, Any] = {"temperature": args.temperature, "max_tokens": args.max_tokens}
    if args.client == "transformers":
        kwargs["adapter_path"] = args.adapter_path
    elif args.client == "openai" and args.base_url:
        kwargs["base_url"] = args.base_url
    return build_client(args.client, args.model, **kwargs)


def _add_runner_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--runner-url", default=None,
                   help="lensenv HTTP server URL (e.g. http://127.0.0.1:8765); eval takes a comma-separated list")
    p.add_argument("--modal", action="store_true", help="Use StatefulModalRunner (Modal T4 worker)")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--visual", action="store_true", help="Include data/PSF/model/residual PNG observations")


def _add_client_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--client", choices=("transformers", "openai", "tinker"), default="transformers")
    p.add_argument("--model", required=True, help="Hub ID or checkpoint path (e.g. thinkingmachines/Inkling-2-Mini)")
    p.add_argument("--adapter-path", default=None, help="Optional PEFT LoRA adapter directory (transformers client)")
    p.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=2048)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect lensenv demonstrations, rollouts, and evals for Halo.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("baseline-sft", help="Export scripted baseline demonstrations to Halo SFT JSONL")
    _add_runner_args(p_demo)
    p_demo.add_argument("--level", type=int, required=True)
    p_demo.add_argument("--n-episodes", type=int, default=64)
    p_demo.add_argument("--start-seed", type=int, default=0)
    p_demo.add_argument("--policy", choices=("staged", "oracle", "oneshot"), default="staged")
    p_demo.add_argument("--min-score", type=float, default=0.5)
    p_demo.add_argument("--out", required=True)
    p_demo.add_argument("--image-dir", default=None)

    p_roll = sub.add_parser("rollouts", help="Collect grouped policy rollouts and export Halo SFT/GRPO/DPO datasets")
    _add_runner_args(p_roll)
    _add_client_args(p_roll)
    p_roll.add_argument("--level", type=int, required=True)
    p_roll.add_argument("--n-seeds", type=int, default=32)
    p_roll.add_argument("--start-seed", type=int, default=0)
    p_roll.add_argument("--group-size", type=int, default=4)
    p_roll.add_argument("--fork-turns", type=int, default=0, help="Number of mid-episode turns to fork per seed")
    p_roll.add_argument("--min-sft-score", type=float, default=0.7)
    p_roll.add_argument("--out-dir", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a base or trained checkpoint on held-out eval seeds")
    _add_runner_args(p_eval)
    _add_client_args(p_eval)
    p_eval.add_argument("--level", type=int, required=True)
    p_eval.add_argument("--n-episodes", type=int, default=24)
    p_eval.add_argument("--start-seed", type=int, default=None, help="Default: first seed of the eval split")
    p_eval.add_argument("--parallel", type=int, default=1, help="Episodes played at a time")
    p_eval.add_argument("--out-dir", required=True)

    args = parser.parse_args(argv)
    if args.cmd == "eval":
        urls = args.runner_url.split(",") if args.runner_url else [None]
        runners = [_make_runner(url, args.modal, args.timeout) for url in urls]
        start = get_config().splits["eval"][0] if args.start_seed is None else args.start_seed
        res = evaluate_seeds(
            runners,
            _make_client(args),
            level=args.level,
            seeds=list(range(start, start + args.n_episodes)),
            visual=args.visual,
            parallel=args.parallel,
            out_dir=args.out_dir,
        )
        print(json.dumps(res, indent=2))
        return 0

    runner = _make_runner(args.runner_url, args.modal, args.timeout)
    if args.cmd == "baseline-sft":
        res = collect_baseline_sft(
            runner,
            level=args.level,
            n_episodes=args.n_episodes,
            start_seed=args.start_seed,
            policy=args.policy,
            visual=args.visual,
            min_score=args.min_score,
            out_path=args.out,
            image_dir=args.image_dir,
        )
    else:
        client = _make_client(args)
        seeds = list(range(args.start_seed, args.start_seed + args.n_seeds))
        res = collect_policy_rollouts(
            runner,
            client,
            level=args.level,
            seeds=seeds,
            group_size=args.group_size,
            visual=args.visual,
            fork_turns=args.fork_turns,
            min_sft_score=args.min_sft_score,
            out_dir=args.out_dir,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
