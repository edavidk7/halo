"""Local tests for Path 1 Halo dataset conversion, rollout collection, and Inkling-2-Mini configs (no JAX)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from lensenv.agent_prompt import parse_action
from lensenv.halo_data import (
    baseline_demo_to_sft_row,
    has_image_parts,
    openai_to_halo_messages,
    read_jsonl,
    rollouts_to_offline_grpo_rows,
    rollouts_to_preference_rows,
)
from lensenv.rollout_collect import (
    collect_baseline_sft,
    collect_policy_rollouts,
    evaluate_policy_remote,
    evaluate_seeds,
)

TINY_PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-payload"
TINY_PNG_B64 = base64.b64encode(TINY_PNG_BYTES).decode("ascii")
TINY_DATA_URI = f"data:image/png;base64,{TINY_PNG_B64}"


def _sample_obs(visual: bool = True) -> dict[str, Any]:
    obs: dict[str, Any] = {
        "task_id": "sim_l1_s0",
        "real_data": False,
        "level": 1,
        "visual": visual,
        "description": "Synthetic test lens",
        "image": {"npix": 64, "pixel_scale": 0.08},
        "psf": {"kernel": [[1.0]]},
        "noise": {"background_rms": 0.01, "exposure_time": 100.0},
        "budget": {"total": 25000, "remaining": 25000},
        "max_turns": 6,
        "dsl": "mass: SIS | SIE",
        "tools": {
            "fit": '{"tool": "fit", "spec": {...}, "method": "MAP"}',
            "submit": '{"tool": "submit", "fit": "<fit_id>", "claims": {...}}',
        },
        "claims_required": ["mass_family", "external_shear", "subhalo", "noise_as_given"],
    }
    if visual:
        obs["image"]["data_png"] = TINY_PNG_B64
        obs["psf"]["png"] = TINY_PNG_B64
    return obs


def test_openai_to_halo_messages_converts_images_and_text(tmp_path):
    msgs = [
        {"role": "system", "content": "You are an astrophysicist."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Observation:"},
                {"type": "image_url", "image_url": {"url": TINY_DATA_URI}},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]},
    ]

    # File mode saves PNGs to disk and replaces image_url with Halo's `{"type": "image", "image": path}`.
    halo_file = openai_to_halo_messages(msgs, image_dir=tmp_path / "imgs", image_prefix="ep0")
    assert halo_file[0] == {"role": "system", "content": "You are an astrophysicist."}
    assert halo_file[2] == {"role": "assistant", "content": "Part A\nPart B"}
    img_part = halo_file[1]["content"][1]
    assert img_part["type"] == "image"
    assert Path(img_part["image"]).read_bytes() == TINY_PNG_BYTES

    # Inline data URI mode keeps data: URI under `image` (never `image_url`).
    halo_uri = openai_to_halo_messages(msgs, image_dir=None)
    assert halo_uri[1]["content"][1] == {"type": "image", "image": TINY_DATA_URI}

    # Text-only strip collapses user message to plain string with no image parts.
    halo_text = openai_to_halo_messages(msgs, strip_images=True)
    assert halo_text[1] == {"role": "user", "content": "Observation:"}
    assert not has_image_parts(halo_text)


def test_baseline_demo_to_sft_row_produces_parseable_halo_sft(tmp_path):
    fit_action = {"tool": "fit", "spec": {"mass": [{"type": "SIE"}], "source": [{"type": "SERSIC"}]}, "method": "MAP"}
    submit_action = {
        "tool": "submit",
        "fit": "fit_1",
        "claims": {"mass_family": "SIE", "external_shear": False, "subhalo": False, "noise_as_given": True},
    }
    demo = {
        "observation": _sample_obs(visual=True),
        "turns": [
            {"turn": 1, "action": fit_action, "result": {"ok": True, "fit_id": "fit_1", "bic": 120.0}},
            {"turn": 2, "action": submit_action, "result": {"ok": True, "score": 0.95}},
        ],
        "record": {"score": 0.95, "level": 1, "seed": 4, "policy": "staged"},
    }
    row = baseline_demo_to_sft_row(demo, image_dir=tmp_path / "imgs")
    prompt = row["prompt"]
    assert prompt[0]["role"] == "system"
    assert prompt[-1]["role"] == "assistant"
    assert sum(1 for m in prompt if m["role"] == "assistant") == 2
    # Every assistant reply must parse back to the exact tool call.
    asst_replies = [m["content"] for m in prompt if m["role"] == "assistant"]
    assert parse_action(asst_replies[0]) == fit_action
    assert parse_action(asst_replies[1]) == submit_action
    # No OpenAI `image_url` parts may survive into Halo SFT rows.
    for msg in prompt:
        if isinstance(msg["content"], list):
            assert all(p["type"] != "image_url" for p in msg["content"])


def test_offline_grpo_and_preference_conversion_enforces_halo_invariants(tmp_path):
    shared_prompt = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "obs"},
                {"type": "image_url", "image_url": {"url": TINY_DATA_URI}},
            ],
        },
    ]
    rollouts = [
        {"group_id": "g1", "level": 1, "seed": 0, "turn": 0, "prompt_messages": shared_prompt,
         "completion_text": "```json\n{\"tool\": \"fit\"}\n```", "reward": 0.9},
        {"group_id": "g1", "level": 1, "seed": 0, "turn": 0, "prompt_messages": shared_prompt,
         "completion_text": "```json\n{\"tool\": \"submit\"}\n```", "reward": 0.2},
        # Tied group should be dropped by default.
        {"group_id": "g_tied", "level": 1, "seed": 1, "turn": 0, "prompt_messages": shared_prompt,
         "completion_text": "a", "reward": 0.5},
        {"group_id": "g_tied", "level": 1, "seed": 1, "turn": 0, "prompt_messages": shared_prompt,
         "completion_text": "b", "reward": 0.5},
    ]

    grpo_rows = rollouts_to_offline_grpo_rows(rollouts, image_dir=tmp_path / "imgs", drop_ties=True)
    assert len(grpo_rows) == 1
    row = grpo_rows[0]
    assert row["rewards"] == [0.9, 0.2]
    assert has_image_parts(row["prompt"])
    assert all(not has_image_parts(c) for c in row["completions"])
    assert all(len(c) == 1 and c[0]["role"] == "assistant" for c in row["completions"])

    pref_rows = rollouts_to_preference_rows(rollouts, image_dir=tmp_path / "imgs", min_score_gap=0.1)
    assert len(pref_rows) == 1
    assert pref_rows[0]["chosen_score"] == 0.9
    assert pref_rows[0]["rejected_score"] == 0.2

    # Non-finite reward must fail loud.
    bad = [
        {**rollouts[0], "group_id": "g_bad", "reward": float("nan")},
        {**rollouts[1], "group_id": "g_bad", "reward": 0.1},
    ]
    with pytest.raises(ValueError, match="non-finite"):
        rollouts_to_offline_grpo_rows(bad)


class _StubRunner:
    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}

    def call(self, job: str, payload: dict[str, Any]) -> dict[str, Any]:
        if job == "baseline_demo":
            return {
                "observation": _sample_obs(visual=bool(payload.get("visual"))),
                "turns": [
                    {"turn": 1, "action": {"tool": "submit", "fit": "fit_1", "claims": {}},
                     "result": {"ok": True, "score": 0.85}},
                ],
                "record": {"score": 0.85, "level": payload["level"], "seed": payload["seed"], "policy": "staged"},
            }
        if job == "session_start":
            sid = f"sid_{len(self._sessions) + 1}"
            self._sessions[sid] = {"seed": payload["seed"], "steps": 0}
            return {"session_id": sid, "observation": _sample_obs(visual=bool(payload.get("visual")))}
        if job == "session_step":
            sid = payload["session_id"]
            st = self._sessions[sid]
            st["steps"] += 1
            action = payload.get("action") or {}
            if action.get("tool") == "submit":
                score = 0.9 if action.get("fit") == "good" else 0.2
                self._sessions.pop(sid, None)
                return {"result": {"ok": True, "score": score}, "done": True, "reward": score, "info": {"score": score}}
            return {
                "result": {"ok": True, "fit_id": "good" if action.get("tag") == "good" else "bad",
                           "budget_remaining": 20000},
                "done": False,
                "reward": 0.0,
                "info": {},
            }
        if job == "session_close":
            self._sessions.pop(payload["session_id"], None)
            return {"closed": True, "session_id": payload["session_id"]}
        raise KeyError(job)


class _AlternatingClient:
    name = "stub-inkling-2-mini"

    def __init__(self) -> None:
        self._calls = 0

    def complete(self, messages: list[dict[str, Any]]) -> str:
        self._calls += 1
        has_tool_result = any(
            m["role"] == "user"
            and (
                (isinstance(m["content"], str) and m["content"].startswith("Tool result:"))
                or (isinstance(m["content"], list) and m["content"][0]["text"].startswith("Tool result:"))
            )
            for m in messages
        )
        if not has_tool_result:
            tag = "good" if self._calls % 2 == 1 else "bad"
            return f"```json\n{json.dumps({'tool': 'fit', 'tag': tag})}\n```"
        fit_id = "good" if self._calls % 2 == 1 else "bad"
        return f"```json\n{json.dumps({'tool': 'submit', 'fit': fit_id, 'claims': {}})}\n```"


def test_collect_baseline_sft_refuses_eval_split(tmp_path):
    with pytest.raises(ValueError, match="split='train'"):
        collect_baseline_sft(_StubRunner(), level=1, n_episodes=2, split="eval", out_path=tmp_path / "bad.jsonl")

    summary = collect_baseline_sft(_StubRunner(), level=1, n_episodes=3, split="train", out_path=tmp_path / "sft.jsonl")
    assert summary["n_kept"] == 3
    assert len(read_jsonl(tmp_path / "sft.jsonl")) == 3


def test_collect_policy_rollouts_and_fork_turns_and_eval(tmp_path):
    runner = _StubRunner()
    client = _AlternatingClient()

    summary = collect_policy_rollouts(
        runner,
        client,
        level=1,
        seeds=[0, 1],
        group_size=2,
        visual=True,
        fork_turns=1,
        min_sft_score=0.7,
        out_dir=tmp_path / "round1",
    )
    assert summary["n_rollouts"] == 4
    grpo_rows = read_jsonl(tmp_path / "round1" / "offline_grpo.jsonl")
    # Turn-0 and turn-1 forked groups should appear, and every completion must be image-free.
    turns_seen = {r["turn"] for r in grpo_rows}
    assert 1 in turns_seen
    for row in grpo_rows:
        assert has_image_parts(row["prompt"])
        assert all(not has_image_parts(c) for c in row["completions"])

    eval_report = evaluate_policy_remote(
        runner, client, level=1, n_episodes=4, split="eval", visual=False, out_dir=tmp_path / "eval1"
    )
    assert eval_report["n_episodes"] == 4
    assert 0.0 <= eval_report["mean_reward"] <= 1.0


def test_halo_inkling2_mini_configs_match_model_invariants():
    root = Path(__file__).resolve().parents[1] / "halo_configs"
    sft = yaml.safe_load((root / "inkling2-mini-sft-lora.yaml").read_text())
    grpo = yaml.safe_load((root / "inkling2-mini-offline-grpo-lora.yaml").read_text())

    for cfg in (sft, grpo):
        assert cfg["model_name_or_path"] == "thinkingmachines/Inkling-2-Mini"
        assert cfg["pad_token"] == "<|endoftext|>"
        assert cfg["moe_balancing"] == "none"
        assert cfg["use_peft"] is True
        # Halo refuses freeze_vision_tower alongside adapters (PEFT already freezes the base).
        assert not cfg.get("freeze_vision_tower", False)
        # Must target text tower `.linear` modules only (vision tower also has q/k/v_proj).
        assert "language_model" in cfg["lora_target_modules"]
        assert ".linear" in cfg["lora_target_modules"]
        assert cfg["per_device_train_batch_size"] == 1

    # SFT-VLM requires packing=false and assistant_message_template with train_on_completions_only.
    assert sft["packing"] is False
    assert sft["train_on_completions_only"] is True
    assert sft["assistant_message_template"] == "<|message_model|>"

    # Offline GRPO image-group invariants: chunked logprobs, generate_eval_examples=false, no num_eval_examples.
    assert grpo["use_chunked_grpo_logprobs"] is True
    assert grpo["generate_eval_examples"] is False
    assert "num_eval_examples" not in grpo


class _UnusableClient:
    name = "unusable"

    def complete(self, messages):
        raise AssertionError("a finished seed must be read back, not replayed")


def test_evaluate_seeds_runs_in_parallel_and_resumes(tmp_path):
    seeds = [1_000_000, 1_000_001, 1_000_002]
    report = evaluate_seeds([_StubRunner(), _StubRunner()], _AlternatingClient(), level=1, seeds=seeds,
                            visual=False, parallel=2, out_dir=tmp_path / "eval")
    assert report["n_episodes"] == 3
    assert sorted(report["rewards"]) == seeds
    assert all((tmp_path / "eval" / f"seed{s}" / "eval_episodes.jsonl").exists() for s in seeds)

    again = evaluate_seeds([_StubRunner()], _UnusableClient(), level=1, seeds=seeds, visual=False, parallel=2,
                           out_dir=tmp_path / "eval")
    assert again["rewards"] == report["rewards"]
    assert again["mean_reward"] == report["mean_reward"]
