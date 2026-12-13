#!/usr/bin/env python3
"""Prepare matched-9, disjoint training, and disjoint held-out eval datasets for 3D Optical Black-Box RL."""

import argparse
import json
import pathlib
import sys
import types
from collections import Counter
from typing import Any

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    import torch  # noqa: F401
except ModuleNotFoundError:
    for _mod_name, _rel in (
        ("halo", "halo"),
        ("halo.environments", "halo/environments"),
        ("halo.environments.tasks", "halo/environments/tasks"),
    ):
        if _mod_name not in sys.modules:
            _pkg = types.ModuleType(_mod_name)
            _pkg.__path__ = [str(_REPO_ROOT / _rel)]
            sys.modules[_mod_name] = _pkg

from halo.environments.tasks.optics.generator import generate_dataset_rows  # noqa: E402

DEFAULT_BENCHMARK_30 = pathlib.Path(
    "/home/danielct/.gemini/antigravity/brain/72b3d1f6-a07b-4c8c-a155-ae8a98168871/scratch/optics_benchmark_30.jsonl"
)
DEFAULT_PRIOR_2048_RESULTS = pathlib.Path(
    "/home/danielct/.gemini/antigravity/brain/72b3d1f6-a07b-4c8c-a155-ae8a98168871/scratch/bench_inkling2_mini.jsonl"
)
DEFAULT_OUT_DIR = _REPO_ROOT / "artifacts" / "optics_rl"
TRAIN_START_SEED = 1_000_000
TRAIN_EXTRA_START_SEED = 2_000_000
EVAL_START_SEED = 0
EVAL_LARGE_START_SEED = 3_000_000


def _canonical_spec(spec: dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True)


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _extract_matched9_and_b30_seeds(
    benchmark_30_path: pathlib.Path,
    prior_results_path: pathlib.Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[int]]:
    """Return (matched9_rows, all_30_rows, all_30_seeds) after verifying exact ID/box_spec matches."""
    b30_rows = _load_jsonl(benchmark_30_path)
    if len(b30_rows) != 30:
        raise ValueError(f"Expected 30 rows in {benchmark_30_path}, found {len(b30_rows)}")

    prior_rows = _load_jsonl(prior_results_path)
    if len(prior_rows) != 9:
        raise ValueError(f"Expected 9 rows in {prior_results_path}, found {len(prior_rows)}")
    prior_by_id = {row["id"]: row for row in prior_rows}

    matched9 = b30_rows[:9]
    matched9_ids = {row["id"] for row in matched9}
    if matched9_ids != set(prior_by_id):
        raise ValueError(f"ID mismatch between matched9 {sorted(matched9_ids)} and prior {sorted(prior_by_id)}")

    for row in matched9:
        prior_gt = prior_by_id[row["id"]]["ground_truth"]
        if _canonical_spec(row["box_spec"]) != _canonical_spec(prior_gt):
            raise ValueError(f"box_spec mismatch against prior ground_truth for {row['id']}")

    # Cross-check against generate_dataset_rows(30, seed=42, split="train") to pin exact box_seeds.
    reproduced_b30 = generate_dataset_rows(num_examples=30, seed=42, split="train")
    b30_seeds: list[int] = []
    for idx, (orig, repro) in enumerate(zip(b30_rows, reproduced_b30, strict=True)):
        if _canonical_spec(orig["box_spec"]) != _canonical_spec(repro["box_spec"]):
            raise ValueError(f"Row {idx} of {benchmark_30_path} does not match seed=42 train generation")
        b30_seeds.append(int(repro["seed"]))

    return matched9, b30_rows, b30_seeds


def _assert_pairwise_disjoint(
    named_sets: dict[str, tuple[list[dict[str, Any]], list[int]]],
    *,
    allowed_subset_pairs: frozenset[frozenset[str]] = frozenset({frozenset({"matched9", "b30_all"})}),
) -> None:
    """Assert zero overlap of both box seed and canonical box_spec across all disjoint dataset pairs."""
    names = list(named_sets)
    for i, name_a in enumerate(names):
        rows_a, seeds_a = named_sets[name_a]
        seed_set_a = set(seeds_a)
        spec_set_a = {_canonical_spec(r["box_spec"]) for r in rows_a}
        if len(seed_set_a) != len(seeds_a):
            raise AssertionError(f"Duplicate seeds inside {name_a}")
        if len(spec_set_a) != len(rows_a):
            raise AssertionError(f"Duplicate box_specs inside {name_a}")

        for name_b in names[i + 1 :]:
            if frozenset({name_a, name_b}) in allowed_subset_pairs:
                continue
            rows_b, seeds_b = named_sets[name_b]
            seed_overlap = seed_set_a & set(seeds_b)
            spec_overlap = spec_set_a & {_canonical_spec(r["box_spec"]) for r in rows_b}
            if seed_overlap:
                raise AssertionError(f"Seed overlap between {name_a} and {name_b}: {sorted(seed_overlap)[:5]}")
            if spec_overlap:
                raise AssertionError(f"box_spec overlap between {name_a} and {name_b}: {len(spec_overlap)} boxes")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare matched-9, train, and held-out eval datasets")
    parser.add_argument("--benchmark_30", type=pathlib.Path, default=DEFAULT_BENCHMARK_30)
    parser.add_argument("--prior_2048", type=pathlib.Path, default=DEFAULT_PRIOR_2048_RESULTS)
    parser.add_argument("--out_dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--num_train", type=int, default=45)
    parser.add_argument("--num_train_extra", type=int, default=96)
    parser.add_argument("--num_eval", type=int, default=18)
    parser.add_argument("--num_eval_large", type=int, default=60)
    parser.add_argument("--train_seed", type=int, default=TRAIN_START_SEED)
    parser.add_argument("--train_extra_seed", type=int, default=TRAIN_EXTRA_START_SEED)
    parser.add_argument("--eval_seed", type=int, default=EVAL_START_SEED)
    parser.add_argument("--eval_large_seed", type=int, default=EVAL_LARGE_START_SEED)
    args = parser.parse_args()

    matched9, b30_rows, b30_seeds = _extract_matched9_and_b30_seeds(args.benchmark_30, args.prior_2048)

    train_rows = generate_dataset_rows(num_examples=args.num_train, seed=args.train_seed, split="train")
    for idx, row in enumerate(train_rows):
        row["id"] = f"optics_train_{row['difficulty']}_{idx:04d}"

    extra_rows: list[dict[str, Any]] = []
    if args.num_train_extra > 0:
        extra_rows = generate_dataset_rows(
            num_examples=args.num_train_extra, seed=args.train_extra_seed, split="train"
        )
        for idx, row in enumerate(extra_rows):
            row["id"] = f"optics_train_extra_{row['difficulty']}_{idx:04d}"

    eval_rows = generate_dataset_rows(num_examples=args.num_eval, seed=args.eval_seed, split="eval")
    for idx, row in enumerate(eval_rows):
        row["id"] = f"optics_eval_{row['difficulty']}_{idx:04d}"

    eval_large_rows: list[dict[str, Any]] = []
    if args.num_eval_large > 0:
        eval_large_rows = generate_dataset_rows(num_examples=args.num_eval_large, seed=args.eval_large_seed, split="eval")
        for idx, row in enumerate(eval_large_rows):
            row["id"] = f"optics_eval_large_{row['difficulty']}_{idx:04d}"

    named_sets: dict[str, tuple[list[dict[str, Any]], list[int]]] = {
        "train_boxes": (train_rows, [int(r["seed"]) for r in train_rows]),
        "matched9": (matched9, b30_seeds[:9]),
        "b30_all": (b30_rows, b30_seeds),
        "heldout_eval": (eval_rows, [int(r["seed"]) for r in eval_rows]),
    }
    if extra_rows:
        named_sets["train_boxes_extra"] = (extra_rows, [int(r["seed"]) for r in extra_rows])
    if eval_large_rows:
        named_sets["heldout_eval_large"] = (eval_large_rows, [int(r["seed"]) for r in eval_large_rows])

    _assert_pairwise_disjoint(named_sets)

    out_dir = args.out_dir
    _write_jsonl(out_dir / "matched9.jsonl", matched9)
    _write_jsonl(out_dir / "train_boxes.jsonl", train_rows)
    if extra_rows:
        _write_jsonl(out_dir / "train_boxes_extra.jsonl", extra_rows)
    _write_jsonl(out_dir / "heldout_eval.jsonl", eval_rows)
    if eval_large_rows:
        _write_jsonl(out_dir / "heldout_eval_large.jsonl", eval_large_rows)

    print("=== Dataset Preparation & Disjointness Verification ===")
    summary_items = [
        ("matched9", matched9, b30_seeds[:9]),
        ("b30_all", b30_rows, b30_seeds),
        ("train_boxes", train_rows, [int(r["seed"]) for r in train_rows]),
    ]
    if extra_rows:
        summary_items.append(("train_boxes_extra", extra_rows, [int(r["seed"]) for r in extra_rows]))
    summary_items.append(("heldout_eval", eval_rows, [int(r["seed"]) for r in eval_rows]))
    if eval_large_rows:
        summary_items.append(("heldout_eval_large", eval_large_rows, [int(r["seed"]) for r in eval_large_rows]))
    for label, rows, seeds in summary_items:
        diffs = dict(Counter(r["difficulty"] for r in rows))
        print(f"  {label:<18} n={len(rows):>2}  seeds=[{min(seeds)}..{max(seeds)}]  diffs={diffs}")
    print("  Disjointness: 0 seed overlaps and 0 canonical box_spec overlaps across all disjoint pairs.")


if __name__ == "__main__":
    main()
