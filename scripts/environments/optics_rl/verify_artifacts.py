#!/usr/bin/env python3
"""Black-box acceptance & regression verification for the 3D Optical Black-Box RL pipeline."""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import subprocess
import sys
from typing import Any

_DEFAULT_PRIOR_BASELINE = pathlib.Path(
    "/home/danielct/.gemini/antigravity/brain/72b3d1f6-a07b-4c8c-a155-ae8a98168871/scratch/bench_inkling2_mini.jsonl"
)
_DEFAULT_PRIOR_B30 = pathlib.Path(
    "/home/danielct/.gemini/antigravity/brain/72b3d1f6-a07b-4c8c-a155-ae8a98168871/scratch/optics_benchmark_30.jsonl"
)

_PROTECTED_EXACT = {
    "scripts/environments/benchmark_optics.py",
    "scripts/environments/generate_optics_dataset.py",
    ".github/sensitive-paths",
    "pyproject.toml",
    "uv.lock",
    "CLAUDE.md",
    "AGENTS.md",
}

_PROTECTED_PREFIXES = (
    "halo/",
    "lens-env/",
    "Dockerfile",
)

_EVAL_SCORE_WEIGHTS = (
    ("center", 0.25),
    ("port_type", 0.35),
    ("port_param", 0.40),
)

_DIFFICULTIES = ("easy", "medium", "hard")
_SPLIT_SEED_SPAN = 1_000_000_000


class VerificationError(Exception):
    """Raised when a black-box acceptance check fails."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise VerificationError(f"Missing required JSONL file: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise VerificationError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
            if not isinstance(obj, dict):
                raise VerificationError(f"Expected JSON object at {path}:{lineno}")
            rows.append(obj)
    return rows


def _is_protected_path(rel_path: str) -> bool:
    norm = rel_path.lstrip("./")
    if norm in _PROTECTED_EXACT:
        return True
    return any(norm.startswith(prefix) for prefix in _PROTECTED_PREFIXES)


def check_git_tree_safety(repo_root: pathlib.Path) -> list[str]:
    """Verify no unapproved modifications to protected files or directories."""
    notes: list[str] = []
    violations: list[str] = []

    diff_proc = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode != 0:
        raise VerificationError(f"git diff failed: {diff_proc.stderr.strip()}")
    for line in diff_proc.stdout.splitlines():
        path = line.strip()
        if path and _is_protected_path(path):
            violations.append(f"modified tracked protected path: {path}")

    status_proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if status_proc.returncode != 0:
        raise VerificationError(f"git status failed: {status_proc.stderr.strip()}")
    for line in status_proc.stdout.splitlines():
        if not line.strip():
            continue
        raw_path = line[3:].strip()
        paths = [p.strip() for p in raw_path.split(" -> ")]
        for p in paths:
            if _is_protected_path(p):
                violations.append(f"git status touches protected path ({line[:2]}): {p}")

    if violations:
        raise VerificationError("Git tree safety violation(s):\n  - " + "\n  - ".join(violations))

    notes.append("Git tree safety: 0 modifications in protected paths (halo/, lens-env/, benchmark/generator scripts, sensitive files).")
    return notes


def check_datasets_and_disjointness(
    artifacts_dir: pathlib.Path,
    prior_baseline_path: pathlib.Path,
    prior_b30_path: pathlib.Path,
) -> tuple[list[str], dict[str, set[str]]]:
    """Verify dataset integrity, matched-9 alignment, difficulty balance, and strict disjointness."""
    matched9 = _read_jsonl(artifacts_dir / "matched9.jsonl")
    train_boxes = _read_jsonl(artifacts_dir / "train_boxes.jsonl")
    heldout_eval = _read_jsonl(artifacts_dir / "heldout_eval.jsonl")
    b30 = _read_jsonl(prior_b30_path)
    prior_2048 = _read_jsonl(prior_baseline_path)

    if len(b30) < 9:
        raise VerificationError(f"{prior_b30_path} has fewer than 9 rows ({len(b30)})")
    b30_first9 = b30[:9]

    if len(matched9) != 9:
        raise VerificationError(f"matched9.jsonl must have 9 rows, found {len(matched9)}")
    if len(prior_2048) != 9:
        raise VerificationError(f"prior baseline {prior_baseline_path} must have 9 rows, found {len(prior_2048)}")
    if not train_boxes:
        raise VerificationError("train_boxes.jsonl is empty")
    if len(heldout_eval) != 18:
        raise VerificationError(f"heldout_eval.jsonl must have 18 rows, found {len(heldout_eval)}")

    # Check IDs and canonical box_spec match between matched9, b30[:9], and prior_2048
    m9_by_id = {r.get("id"): r for r in matched9}
    b30_9_by_id = {r.get("id"): r for r in b30_first9}
    p2048_ids = {r.get("id") for r in prior_2048}

    if len(m9_by_id) != 9 or None in m9_by_id:
        raise VerificationError("matched9.jsonl has missing or duplicate IDs")
    if set(m9_by_id.keys()) != set(b30_9_by_id.keys()):
        raise VerificationError(
            f"matched9 IDs {sorted(m9_by_id)} do not match optics_benchmark_30[:9] IDs {sorted(b30_9_by_id)}"
        )
    if set(m9_by_id.keys()) != p2048_ids:
        raise VerificationError(
            f"matched9 IDs {sorted(m9_by_id)} do not match prior 2048 baseline IDs {sorted(p2048_ids)}"
        )

    for row_id, m9_row in m9_by_id.items():
        b30_row = b30_9_by_id[row_id]
        if _canonical_json(m9_row.get("box_spec")) != _canonical_json(b30_row.get("box_spec")):
            raise VerificationError(f"Canonical box_spec mismatch for {row_id} between matched9.jsonl and b30[:9]")

    # Check within-file uniqueness & canonical box_spec extraction
    def _extract_keys(rows: list[dict[str, Any]], name: str) -> tuple[set[str], set[int], set[str]]:
        ids: set[str] = set()
        seeds: set[int] = set()
        specs: set[str] = set()
        for idx, r in enumerate(rows):
            rid = r.get("id")
            if not isinstance(rid, str) or not rid:
                raise VerificationError(f"{name}[{idx}] missing string id")
            if rid in ids:
                raise VerificationError(f"Duplicate id {rid!r} in {name}")
            ids.add(rid)

            seed = r.get("seed")
            if seed is not None:
                if not isinstance(seed, int) or isinstance(seed, bool):
                    raise VerificationError(f"{name}[{idx}] invalid seed {seed!r}")
                if seed in seeds:
                    raise VerificationError(f"Duplicate seed {seed} in {name}")
                seeds.add(seed)

            spec = r.get("box_spec")
            if not isinstance(spec, dict):
                raise VerificationError(f"{name}[{idx}] missing box_spec dict")
            spec_key = _canonical_json(spec)
            if spec_key in specs:
                raise VerificationError(f"Duplicate canonical box_spec in {name} (id={rid})")
            specs.add(spec_key)
        return ids, seeds, specs

    m9_ids, m9_seeds, m9_specs = _extract_keys(matched9, "matched9.jsonl")
    train_ids, train_seeds, train_specs = _extract_keys(train_boxes, "train_boxes.jsonl")
    held_ids, held_seeds, held_specs = _extract_keys(heldout_eval, "heldout_eval.jsonl")
    _, b30_seeds, b30_specs = _extract_keys(b30, "optics_benchmark_30.jsonl")

    # Seed range checks for train_boxes & heldout_eval
    if len(train_seeds) != len(train_boxes):
        raise VerificationError("train_boxes.jsonl rows must all declare integer seeds")
    for s in train_seeds:
        if not (1_000_000 <= s < _SPLIT_SEED_SPAN):
            raise VerificationError(
                f"train_boxes.jsonl seed {s} outside safe train range [1_000_000, {_SPLIT_SEED_SPAN})"
            )
    if len(held_seeds) != len(heldout_eval):
        raise VerificationError("heldout_eval.jsonl rows must all declare integer seeds")
    for s in held_seeds:
        if not (_SPLIT_SEED_SPAN <= s < 2 * _SPLIT_SEED_SPAN):
            raise VerificationError(
                f"heldout_eval.jsonl seed {s} outside eval split range [{_SPLIT_SEED_SPAN}, {2 * _SPLIT_SEED_SPAN})"
            )

    # Disjointness checks
    overlap_checks = [
        ("train vs matched9 (seeds)", train_seeds & m9_seeds),
        ("train vs b30 (seeds)", train_seeds & b30_seeds),
        ("train vs heldout_eval (seeds)", train_seeds & held_seeds),
        ("heldout_eval vs matched9 (seeds)", held_seeds & m9_seeds),
        ("heldout_eval vs b30 (seeds)", held_seeds & b30_seeds),
        ("train vs matched9 (box_spec)", train_specs & m9_specs),
        ("train vs b30 (box_spec)", train_specs & b30_specs),
        ("train vs heldout_eval (box_spec)", train_specs & held_specs),
        ("heldout_eval vs matched9 (box_spec)", held_specs & m9_specs),
        ("heldout_eval vs b30 (box_spec)", held_specs & b30_specs),
    ]
    for label, overlap in overlap_checks:
        if overlap:
            raise VerificationError(f"Disjointness failure for {label}: {len(overlap)} overlapping item(s)")

    # Balanced difficulties
    def _check_balance(rows: list[dict[str, Any]], name: str) -> collections.Counter[str]:
        counts = collections.Counter(r.get("difficulty") for r in rows)
        if set(counts.keys()) != set(_DIFFICULTIES):
            raise VerificationError(f"{name} must contain exactly difficulties {_DIFFICULTIES}, got {dict(counts)}")
        if len(set(counts.values())) != 1:
            raise VerificationError(f"{name} difficulties are not balanced: {dict(counts)}")
        return counts

    m9_counts = _check_balance(matched9, "matched9.jsonl")
    train_counts = _check_balance(train_boxes, "train_boxes.jsonl")
    held_counts = _check_balance(heldout_eval, "heldout_eval.jsonl")

    notes = [
        f"Datasets & disjointness: matched9={len(matched9)} ({dict(m9_counts)}), "
        f"train={len(train_boxes)} ({dict(train_counts)}), heldout={len(heldout_eval)} ({dict(held_counts)}); "
        "0 seed/box_spec overlaps across train/heldout/matched9/b30."
    ]
    return notes, {"matched9": m9_ids, "train": train_ids, "heldout": held_ids}


def check_cpu_tests_and_template_probe(artifacts_dir: pathlib.Path) -> list[str]:
    """Verify cpu_tests.log (19 passed, exit 0) and template_probe.json prefix invariants."""
    cpu_log_path = artifacts_dir / "cpu_tests.log"
    if not cpu_log_path.is_file():
        raise VerificationError(f"Missing CPU test log: {cpu_log_path}")
    cpu_log = cpu_log_path.read_text(encoding="utf-8")

    if "test_optical_black_box.py" not in cpu_log:
        raise VerificationError("cpu_tests.log does not reference test_optical_black_box.py")
    if "19 passed" not in cpu_log:
        raise VerificationError("cpu_tests.log does not report '19 passed'")
    if "pytest_exit_code=0" not in cpu_log:
        raise VerificationError("cpu_tests.log does not report 'pytest_exit_code=0'")
    if re.search(r"\b\d+\s+(failed|error|errors)\b", cpu_log, flags=re.IGNORECASE):
        raise VerificationError("cpu_tests.log contains failed/error count")

    probe_path = artifacts_dir / "template_probe.json"
    if not probe_path.is_file():
        raise VerificationError(f"Missing template probe JSON: {probe_path}")
    try:
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VerificationError(f"Invalid JSON in {probe_path}: {exc}") from exc

    if not probe.get("resolved_arguments_is_dict", False):
        raise VerificationError("template_probe.json: resolved_arguments_is_dict must be true")

    for section_name in ("turn0_probe", "multiturn_probe"):
        section = probe.get(section_name)
        if not isinstance(section, dict):
            raise VerificationError(f"template_probe.json missing {section_name}")
        completions = section.get("completions")
        if not isinstance(completions, dict) or not completions:
            raise VerificationError(f"template_probe.json {section_name}.completions is empty")
        for case_name, case in completions.items():
            for flag in ("render_prompt_completions_ok", "starts_with_add_gen_false", "starts_with_add_gen_true"):
                if case.get(flag) is not True:
                    raise VerificationError(
                        f"template_probe.json {section_name}.{case_name}.{flag} is {case.get(flag)!r} (expected True)"
                    )

    traj_lengths = probe.get("trajectory_lengths")
    if not isinstance(traj_lengths, dict) or not traj_lengths:
        raise VerificationError("template_probe.json missing trajectory_lengths")
    for label, entry in traj_lengths.items():
        for flag in (
            "render_prompt_completions_ok",
            "fits_max_prompt_10240",
            "fits_max_completion_6144",
            "fits_total_16384",
        ):
            if entry.get(flag) is not True:
                raise VerificationError(
                    f"template_probe.json trajectory_lengths.{label}.{flag} is {entry.get(flag)!r} (expected True)"
                )

    return [
        "CPU tests & template probe: 19 passed (exit 0); turn0 & multiturn prefix invariants passed across all cases."
    ]


def compute_eval_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall and per-difficulty metrics from an evaluation JSONL."""
    def _summarize(bucket: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(bucket)
        totals = [float(r["scores"]["total"]) for r in bucket]
        centers = [float(r["scores"]["center"]) for r in bucket]
        port_types = [float(r["scores"]["port_type"]) for r in bucket]
        port_params = [float(r["scores"]["port_param"]) for r in bucket]
        shots = [float(r["shots_used"]) for r in bucket]
        submitted = [bool(r["submitted"]) for r in bucket]
        self_sub = [bool(r["submitted"]) and not bool(r.get("forced_submit", False)) for r in bucket]
        forced_sub = [bool(r.get("forced_submit", False)) for r in bucket]
        mean_tot = sum(totals) / n
        se_tot = (
            math.sqrt(sum((x - mean_tot) ** 2 for x in totals) / (n - 1)) / math.sqrt(n)
            if n > 1
            else 0.0
        )
        self_scores = [float(r["scores"]["total"]) for r, s in zip(bucket, self_sub, strict=True) if s]
        return {
            "n": n,
            "total": mean_tot,
            "se": se_tot,
            "center": sum(centers) / n,
            "port_type": sum(port_types) / n,
            "port_param": sum(port_params) / n,
            "shots": sum(shots) / n,
            "submit_rate": sum(submitted) / n,
            "submit_pct": 100.0 * sum(submitted) / n,
            "self_submit_count": sum(self_sub),
            "self_submit_rate": sum(self_sub) / n,
            "self_submit_pct": 100.0 * sum(self_sub) / n,
            "forced_submit_count": sum(forced_sub),
            "self_submitted_mean": (sum(self_scores) / len(self_scores)) if self_scores else None,
        }

    by_diff: dict[str, Any] = {}
    for diff in _DIFFICULTIES:
        bucket = [r for r in rows if r.get("difficulty") == diff]
        if bucket:
            by_diff[diff] = _summarize(bucket)

    return {
        "overall": _summarize(rows),
        "by_difficulty": by_diff,
        "by_id": {
            str(r["id"]): {
                "total": float(r["scores"]["total"]),
                "center": float(r["scores"]["center"]),
                "port_type": float(r["scores"]["port_type"]),
                "port_param": float(r["scores"]["port_param"]),
                "shots_used": int(r["shots_used"]),
                "submitted": bool(r["submitted"]),
                "forced_submit": bool(r.get("forced_submit", False)),
                "self_submitted": bool(r["submitted"]) and not bool(r.get("forced_submit", False)),
            }
            for r in rows
        },
    }


def validate_eval_jsonl(
    path: pathlib.Path,
    expected_ids: set[str],
    expected_count: int,
    label: str,
) -> tuple[dict[str, Any], str]:
    """Validate row count, IDs, zero errors/timeouts, finite bounded scores, and weight formula."""
    rows = _read_jsonl(path)
    if len(rows) != expected_count:
        raise VerificationError(f"{label} ({path}): expected {expected_count} rows, found {len(rows)}")

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            raise VerificationError(f"{label}[{idx}] missing string id")
        if rid in seen_ids:
            raise VerificationError(f"{label} has duplicate id {rid!r}")
        seen_ids.add(rid)

        if row.get("error") is not None:
            raise VerificationError(f"{label} row {rid} has error={row.get('error')!r}")
        if row.get("timed_out"):
            raise VerificationError(f"{label} row {rid} has timed_out=True")

        scores = row.get("scores")
        if not isinstance(scores, dict):
            raise VerificationError(f"{label} row {rid} missing scores dict")

        for field in ("total", "center", "port_type", "port_param"):
            val = scores.get(field)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                raise VerificationError(f"{label} row {rid} invalid score {field}={val!r}")
            if not (0.0 <= float(val) <= 1.0):
                raise VerificationError(f"{label} row {rid} score {field}={val} outside [0, 1]")

        expected_total = sum(w * float(scores[k]) for k, w in _EVAL_SCORE_WEIGHTS)
        actual_total = float(scores["total"])
        if abs(actual_total - expected_total) > 1e-5:
            raise VerificationError(
                f"{label} row {rid} total={actual_total} != weighted sum {expected_total:.6f}"
            )

    if seen_ids != expected_ids:
        missing = sorted(expected_ids - seen_ids)
        extra = sorted(seen_ids - expected_ids)
        raise VerificationError(f"{label} ID mismatch: missing={missing}, extra={extra}")

    metrics = compute_eval_metrics(rows)
    ov = metrics["overall"]
    note = (
        f"{label}: n={ov['n']}, total={ov['total']:.4f}±{ov['se']:.4f}, "
        f"center={ov['center']:.4f}, port_type={ov['port_type']:.4f}, port_param={ov['port_param']:.4f}, "
        f"self_submit={ov['self_submit_pct']:.1f}% ({ov['self_submit_count']}/{ov['n']}), shots={ov['shots']:.2f}"
    )
    return metrics, note


def _find_numeric_fields(obj: Any, predicate: Any, prefix: str = "") -> list[tuple[str, float]]:
    found: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            if predicate(str(k).lower()) and isinstance(v, (int, float)) and not isinstance(v, bool):
                found.append((sub, float(v)))
            else:
                found.extend(_find_numeric_fields(v, predicate, sub))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_find_numeric_fields(item, predicate, f"{prefix}[{i}]"))
    return found


def check_training_metrics(artifacts_dir: pathlib.Path) -> tuple[dict[str, Any], str]:
    """Validate artifacts/optics_rl/training_metrics.json for finite loss/KL and kept_groups > 0."""
    path = artifacts_dir / "training_metrics.json"
    if not path.is_file():
        raise VerificationError(f"Missing training metrics file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise VerificationError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict) or not data:
        raise VerificationError(f"{path} must be a non-empty JSON object")

    loss_vals = _find_numeric_fields(
        data,
        lambda k: k in {"loss", "kl", "kld"} or k.endswith(("_loss", "_kl", "_kld")),
    )
    if not loss_vals:
        raise VerificationError(f"{path} contains no recognizable loss or KL numeric fields")
    for field_path, val in loss_vals:
        if not math.isfinite(val):
            raise VerificationError(f"{path} non-finite metric {field_path}={val!r}")

    kept_vals = _find_numeric_fields(
        data,
        lambda k: k in {"kept", "kept_groups", "num_kept_groups"} or ("kept" in k and "group" in k),
    )
    if not kept_vals:
        raise VerificationError(f"{path} contains no kept_groups / kept numeric fields")
    for field_path, val in kept_vals:
        if val <= 0:
            raise VerificationError(f"{path} reports non-positive kept count at {field_path}={val}")

    return data, f"training_metrics.json: {len(loss_vals)} finite loss/KL entries, kept groups={kept_vals}"


def _build_allowed_report_numbers(
    eval_metrics_by_name: dict[str, dict[str, Any]],
    training_metrics: dict[str, Any],
) -> list[float]:
    """Collect all valid computed numbers (exact and 1..4 decimal rounded) from JSONL/JSON artifacts."""
    allowed: set[float] = set()

    def _add(val: float | int | None) -> None:
        if val is None or isinstance(val, bool):
            return
        f = float(val)
        if not math.isfinite(f):
            return
        allowed.add(f)

    def _walk_any(obj: Any) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                _walk_any(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk_any(v)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            _add(obj)

    for m in eval_metrics_by_name.values():
        _walk_any(m)
        # Also allow percentage forms (0..100) for scores/rates in [0, 1] and deltas between models
        for bucket in [m["overall"], *m["by_difficulty"].values()]:
            for k in ("total", "se", "center", "port_type", "port_param", "submit_rate", "self_submit_rate"):
                if bucket.get(k) is not None:
                    _add(100.0 * float(bucket[k]))

    # Allow pairwise deltas between any two evaluated models (overall, per-diff, and per-box)
    names = list(eval_metrics_by_name.keys())
    for i, a_name in enumerate(names):
        for b_name in names[i + 1 :]:
            ma = eval_metrics_by_name[a_name]
            mb = eval_metrics_by_name[b_name]
            for k in (
                "total",
                "center",
                "port_type",
                "port_param",
                "shots",
                "submit_pct",
                "self_submit_pct",
                "submit_rate",
                "self_submit_rate",
            ):
                va = ma["overall"].get(k)
                vb = mb["overall"].get(k)
                if va is not None and vb is not None:
                    fa = float(va)
                    fb = float(vb)
                    _add(fa - fb)
                    _add(fb - fa)
                    if k in ("total", "center", "port_type", "port_param"):
                        _add(100.0 * (fb - fa))
                        _add(100.0 * (fa - fb))
                    if fa > 0:
                        _add(fb / fa)
                        _add(100.0 * (fb - fa) / fa)
                    if fb > 0:
                        _add(fa / fb)
                        _add(100.0 * (fa - fb) / fb)
            for diff in _DIFFICULTIES:
                da = ma["by_difficulty"].get(diff)
                db = mb["by_difficulty"].get(diff)
                if da and db:
                    for k in ("total", "center", "port_type", "port_param", "shots", "submit_pct", "self_submit_pct"):
                        fa = float(da[k])
                        fb = float(db[k])
                        _add(fa - fb)
                        _add(fb - fa)
                        if k in ("total", "center", "port_type", "port_param"):
                            _add(100.0 * (fb - fa))
                            _add(100.0 * (fa - fb))
            for box_id, ba in ma["by_id"].items():
                bb = mb["by_id"].get(box_id)
                if bb:
                    for k in ("total", "center", "port_type", "port_param", "shots_used"):
                        _add(float(ba[k]) - float(bb[k]))
                        _add(float(bb[k]) - float(ba[k]))

    _walk_any(training_metrics)
    return sorted(allowed)


def _number_matches_any(value: float, text_token: str, allowed: list[float]) -> bool:
    clean = text_token.lstrip("+-").rstrip("%")
    if "." in clean:
        decimals = len(clean.split(".", 1)[1])
        tol = 0.55 * (10.0 ** (-decimals)) + 1e-6
    else:
        tol = 0.5 + 1e-6
    return any(abs(value - candidate) <= tol for candidate in allowed)


_METRIC_HEADER_HINTS = (
    "total",
    "center",
    "port_type",
    "port_param",
    "type",
    "param",
    "score",
    "self",
    "submit",
    "shots",
    "delta",
    "easy",
    "medium",
    "hard",
    "loss",
    "kl",
    "reward",
    "se",
)


def check_report_and_images(
    repo_root: pathlib.Path,
    eval_metrics_by_name: dict[str, dict[str, Any]],
    training_metrics: dict[str, Any],
) -> list[str]:
    """Validate optical_boxes_RL_finetune_results.md, linked PNGs, and table numbers."""
    report_path = repo_root / "optical_boxes_RL_finetune_results.md"
    if not report_path.is_file():
        raise VerificationError(f"Missing final report: {report_path}")
    text = report_path.read_text(encoding="utf-8")
    if len(text.strip()) < 200:
        raise VerificationError(f"Final report {report_path} is unexpectedly short ({len(text.strip())} chars)")

    # Check linked images: ![alt](path)
    img_links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    png_links = [link.strip() for link in img_links if ".png" in link.lower()]
    if not png_links:
        raise VerificationError("Final report contains no linked .png comparison graphs")

    verified_imgs: list[str] = []
    for raw_link in png_links:
        clean_link = raw_link.split()[0].strip("<>")
        img_path = pathlib.Path(clean_link)
        if not img_path.is_absolute():
            img_path = (report_path.parent / img_path).resolve()
        if not img_path.is_file():
            raise VerificationError(f"Linked PNG does not exist on disk: {raw_link} -> {img_path}")
        size = img_path.stat().st_size
        if size == 0:
            raise VerificationError(f"Linked PNG is empty (0 bytes): {img_path}")
        header = img_path.read_bytes()[:8]
        if header != b"\x89PNG\r\n\x1a\n":
            raise VerificationError(f"Linked PNG has invalid PNG header: {img_path}")
        verified_imgs.append(f"{img_path.name} ({size} bytes)")

    # Verify headline overall scores for each required eval run appear in the report (3 or 4 decimal places)
    for run_name in (
        "prior_2048_matched9",
        "baseline_4096_matched9",
        "finetuned_4096_matched9",
        "finetuned_4096_heldout",
    ):
        total = eval_metrics_by_name[run_name]["overall"]["total"]
        candidates = {f"{total:.3f}", f"{total:.4f}", f"{total:.2f}"}
        if not any(c in text for c in candidates):
            raise VerificationError(
                f"Final report missing overall total score for {run_name} (expected one of {sorted(candidates)})"
            )

    # Verify numeric cells inside metric markdown tables match computed JSONL/JSON metrics
    allowed = _build_allowed_report_numbers(eval_metrics_by_name, training_metrics)
    mismatches: list[str] = []
    table_num_count = 0
    lines = text.splitlines()
    in_metric_table = False
    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            in_metric_table = False
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if all(re.fullmatch(r"[:\-\s]+", c or "-") for c in cells):
            continue
        # Detect header row by checking whether this line precedes a separator row
        next_line = lines[lineno].strip() if lineno < len(lines) else ""
        if next_line.startswith("|") and all(
            re.fullmatch(r"[:\-\s]+", c.strip() or "-") for c in next_line.strip("|").split("|")
        ):
            header_low = " ".join(cells).lower()
            in_metric_table = any(re.search(rf"\b{h}\b", header_low) for h in _METRIC_HEADER_HINTS)
            continue
        if not in_metric_table:
            continue
        for cell in cells:
            for match in re.finditer(r"(?<![A-Za-z0-9_])([+-]?\d+\.\d+%?)(?![A-Za-z0-9_])", cell):
                tok = match.group(1)
                val = float(tok.rstrip("%"))
                table_num_count += 1
                if not _number_matches_any(val, tok, allowed):
                    mismatches.append(f"line {lineno}: token {tok!r} in cell {cell!r}")

    if table_num_count == 0:
        raise VerificationError("Final report contains no numeric metric table values")
    if mismatches:
        raise VerificationError(
            "Final report contains table metric(s) not matching computed JSONL/JSON values:\n  - "
            + "\n  - ".join(mismatches[:20])
        )

    return [
        f"Report & graphs: {report_path.name} verified ({table_num_count} decimal metric-table values matched); "
        f"PNGs verified: {', '.join(verified_imgs)}"
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Black-box acceptance verification for the 3D Optical Black-Box RL pipeline."
    )
    parser.add_argument(
        "--stage",
        choices=["m1", "all"],
        default="m1",
        help="Verification stage: 'm1' (Milestone 1 interim check) or 'all' (full Gate 1 / final check).",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path("."),
        help="Path to halo-private repository root.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=pathlib.Path,
        default=None,
        help="Path to artifacts directory (default: <repo-root>/artifacts/optics_rl).",
    )
    parser.add_argument(
        "--prior-baseline",
        type=pathlib.Path,
        default=_DEFAULT_PRIOR_BASELINE,
        help="Path to prior 2048-thinking-budget baseline JSONL.",
    )
    parser.add_argument(
        "--prior-b30",
        type=pathlib.Path,
        default=_DEFAULT_PRIOR_B30,
        help="Path to prior 30-box benchmark JSONL.",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    artifacts_dir = (args.artifacts_dir or (repo_root / "artifacts" / "optics_rl")).resolve()

    notes: list[str] = []
    try:
        notes.extend(check_git_tree_safety(repo_root))
        ds_notes, id_sets = check_datasets_and_disjointness(
            artifacts_dir,
            args.prior_baseline.resolve(),
            args.prior_b30.resolve(),
        )
        notes.extend(ds_notes)
        notes.extend(check_cpu_tests_and_template_probe(artifacts_dir))

        eval_metrics_by_name: dict[str, dict[str, Any]] = {}
        prior_2048_metrics, prior_2048_note = validate_eval_jsonl(
            args.prior_baseline.resolve(),
            id_sets["matched9"],
            9,
            "prior_2048_matched9",
        )
        eval_metrics_by_name["prior_2048_matched9"] = prior_2048_metrics
        notes.append(prior_2048_note)

        base_4096_metrics, base_4096_note = validate_eval_jsonl(
            artifacts_dir / "baseline_4096_matched9.jsonl",
            id_sets["matched9"],
            9,
            "baseline_4096_matched9",
        )
        eval_metrics_by_name["baseline_4096_matched9"] = base_4096_metrics
        notes.append(base_4096_note)

        if args.stage == "all":
            ft_m9_metrics, ft_m9_note = validate_eval_jsonl(
                artifacts_dir / "finetuned_4096_matched9.jsonl",
                id_sets["matched9"],
                9,
                "finetuned_4096_matched9",
            )
            eval_metrics_by_name["finetuned_4096_matched9"] = ft_m9_metrics
            notes.append(ft_m9_note)

            ft_held_metrics, ft_held_note = validate_eval_jsonl(
                artifacts_dir / "finetuned_4096_heldout.jsonl",
                id_sets["heldout"],
                18,
                "finetuned_4096_heldout",
            )
            eval_metrics_by_name["finetuned_4096_heldout"] = ft_held_metrics
            notes.append(ft_held_note)

            base_held_path = artifacts_dir / "baseline_4096_heldout.jsonl"
            if base_held_path.is_file():
                base_held_metrics, base_held_note = validate_eval_jsonl(
                    base_held_path,
                    id_sets["heldout"],
                    18,
                    "baseline_4096_heldout",
                )
                eval_metrics_by_name["baseline_4096_heldout"] = base_held_metrics
                notes.append(base_held_note)

            training_metrics, train_note = check_training_metrics(artifacts_dir)
            notes.append(train_note)
            notes.extend(check_report_and_images(repo_root, eval_metrics_by_name, training_metrics))

    except VerificationError as exc:
        print(f"FAIL [{args.stage}]: {exc}", file=sys.stderr)
        return 1

    print(f"PASS [{args.stage}]: All checks succeeded.")
    for item in notes:
        print(f"  - {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
