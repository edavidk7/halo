#!/usr/bin/env python3
"""Generate a reproducible JSONL benchmark dataset of 3D optical black-box puzzles.

Usage:
    python3 scripts/environments/generate_optics_dataset.py --num_examples 30 --seed 42 --output /tmp/optics_bench.jsonl
"""

import argparse
import json
import pathlib
import sys
import types
from collections import Counter

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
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

from halo.environments.tasks.optics.generator import Difficulty, generate_dataset_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3D Optical Black-Box JSONL dataset")
    parser.add_argument("--num_examples", type=int, default=30, help="Total number of puzzles to generate")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed within the split")
    parser.add_argument("--split", default="train", choices=["train", "eval"], help="Disjoint box-seed range to draw from")
    parser.add_argument(
        "--difficulties",
        nargs="+",
        default=["easy", "medium", "hard"],
        choices=["easy", "medium", "hard"],
        help="Difficulty tiers to cycle across",
    )
    parser.add_argument("--easy_budget", type=int, default=12)
    parser.add_argument("--medium_budget", type=int, default=16)
    parser.add_argument("--hard_budget", type=int, default=20)
    parser.add_argument("--output", type=pathlib.Path, required=True, help="Output JSONL file path")
    args = parser.parse_args()

    budgets: dict[Difficulty, int] = {
        "easy": args.easy_budget,
        "medium": args.medium_budget,
        "hard": args.hard_budget,
    }
    rows = generate_dataset_rows(
        num_examples=args.num_examples,
        seed=args.seed,
        difficulties=tuple(args.difficulties),  # type: ignore[arg-type]
        max_experiments_by_difficulty=budgets,
        split=args.split,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(rows):
            row["id"] = f"optics_{args.split}_{row['difficulty']}_{idx:04d}"
            f.write(json.dumps(row) + "\n")

    diff_counts = Counter(r["difficulty"] for r in rows)
    center_counts = Counter(r["box_spec"]["center"]["kind"] for r in rows)
    port_counts = Counter(
        elem["kind"]
        for r in rows
        for elem in r["box_spec"]["ports"].values()
        if elem["kind"] != "empty"
    )
    print(f"Wrote {len(rows)} puzzles to {args.output}")
    print(f"  Difficulties: {dict(diff_counts)}")
    print(f"  Central elements: {dict(center_counts)}")
    print(f"  Active port elements: {dict(port_counts)}")


if __name__ == "__main__":
    main()
