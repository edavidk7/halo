#!/usr/bin/env python3
"""Summarize optical black-box eval JSONLs per model and draw the comparison figures for the results report."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-6 of the validated light palette, assigned to models in a fixed order.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
TEXT_INK = "#3a3a3a"
GRID_INK = "#e4e4e4"
DIFFICULTIES = ("easy", "medium", "hard")
SUB_SCORES = ("center", "port_type", "port_param")


def _load(path: pathlib.Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def _mean_se(values: list[float]) -> tuple[float, float]:
    if not values:
        return math.nan, math.nan
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan
    return statistics.mean(values), se


def summarize(rows: dict[str, dict], base: dict[str, dict] | None) -> dict:
    """Mean ± SE of every score, self-submit rate, shots, and the paired difference to `base` on shared ids."""
    vals = list(rows.values())
    out = {"n": len(vals)}
    out["total"] = _mean_se([r["scores"]["total"] for r in vals])
    for key in SUB_SCORES:
        out[key] = _mean_se([r["scores"][key] for r in vals])
    out["self_submit"] = sum(bool(r["submitted"]) and not r["forced_submit"] for r in vals) / len(vals)
    out["shots"] = statistics.mean(r["shots_used"] for r in vals)
    out["budget_used"] = statistics.mean(r["shots_used"] / r["max_experiments"] for r in vals)
    out["by_difficulty"] = {
        d: _mean_se([r["scores"]["total"] for r in vals if r["difficulty"] == d]) for d in DIFFICULTIES
    }
    if base is not None:
        shared = sorted(set(rows) & set(base))
        diffs = [rows[i]["scores"]["total"] - base[i]["scores"]["total"] for i in shared]
        out["paired_delta"] = _mean_se(diffs)
        out["wins"] = sum(d > 1e-9 for d in diffs)
        out["losses"] = sum(d < -1e-9 for d in diffs)
    return out


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_INK)
    ax.tick_params(colors=TEXT_INK, labelsize=9)
    ax.yaxis.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_bars(ax: plt.Axes, groups: list[str], models: list[str], values, errors) -> None:
    width = 0.8 / len(models)
    for m_idx, model in enumerate(models):
        xs = [g + (m_idx - (len(models) - 1) / 2) * width for g in range(len(groups))]
        ax.bar(
            xs,
            values[m_idx],
            width * 0.92,
            yerr=errors[m_idx],
            color=SERIES_COLORS[m_idx],
            label=model,
            error_kw={"ecolor": TEXT_INK, "elinewidth": 1, "capsize": 2},
            edgecolor="white",
            linewidth=1,
        )
    ax.set_xticks(range(len(groups)), groups)
    _style(ax)


def plot(summaries: dict[str, dict[str, dict]], eval_set: str, out_dir: pathlib.Path) -> list[pathlib.Path]:
    models = list(summaries[eval_set])
    s = summaries[eval_set]
    paths = []

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), gridspec_kw={"width_ratios": [3, 1.6, 1.6]})
    groups = ["total", *SUB_SCORES]
    _grouped_bars(
        axes[0],
        ["Total", "Center", "Port type", "Port params"],
        models,
        [[s[m][g][0] for g in groups] for m in models],
        [[s[m][g][1] for g in groups] for m in models],
    )
    axes[0].set_ylabel("Mean score (± 1 SE)", color=TEXT_INK)
    axes[0].set_title(f"Scores on {eval_set}", color=TEXT_INK, fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    for ax, key, title in (
        (axes[1], "self_submit", "Episodes the model submits itself (%)"),
        (axes[2], "budget_used", "Experiment budget used (%)"),
    ):
        rates = [s[m][key] * 100 for m in models]
        bars = ax.bar(range(len(models)), rates, 0.6, color=SERIES_COLORS[: len(models)], edgecolor="white")
        for bar, rate in zip(bars, rates, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, rate + 1, f"{rate:.0f}%", ha="center", fontsize=8, color=TEXT_INK)
        ax.set_xticks(range(len(models)), models, rotation=20, ha="right")
        ax.set_ylim(0, 105)
        ax.set_title(title, color=TEXT_INK, fontsize=10, loc="left")
        _style(ax)
    fig.tight_layout()
    path = out_dir / f"{eval_set}_scores.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    _grouped_bars(
        ax,
        list(DIFFICULTIES),
        models,
        [[s[m]["by_difficulty"][d][0] for d in DIFFICULTIES] for m in models],
        [[s[m]["by_difficulty"][d][1] for d in DIFFICULTIES] for m in models],
    )
    ax.set_ylabel("Mean total score (± 1 SE)", color=TEXT_INK)
    ax.set_title(f"Total score by difficulty, {eval_set}", color=TEXT_INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / f"{eval_set}_by_difficulty.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)
    return paths


def markdown_table(summary: dict[str, dict]) -> str:
    head = "| Model | n | Total ± SE | Δ vs base (paired) ± SE | W/L | Center | Type | Params | Self-submit | Budget used |\n"
    head += "|---|---|---|---|---|---|---|---|---|---|\n"
    lines = []
    for model, s in summary.items():
        delta = (
            f"{s['paired_delta'][0]:+.3f} ± {s['paired_delta'][1]:.3f}" if "paired_delta" in s else "—"
        )
        wl = f"{s['wins']}/{s['losses']}" if "wins" in s else "—"
        lines.append(
            f"| {model} | {s['n']} | {s['total'][0]:.3f} ± {s['total'][1]:.3f} | {delta} | {wl} | "
            f"{s['center'][0]:.3f} | {s['port_type'][0]:.3f} | {s['port_param'][0]:.3f} | "
            f"{s['self_submit']:.0%} | {s['budget_used']:.0%} |"
        )
    return head + "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        action="append",
        required=True,
        help="EVAL_SET:MODEL=PATH; the first MODEL listed for an eval set is the paired baseline.",
    )
    parser.add_argument("--out_dir", type=pathlib.Path, required=True)
    args = parser.parse_args()

    loaded: dict[str, dict[str, dict[str, dict]]] = {}
    for spec in args.spec:
        eval_set, rest = spec.split(":", 1)
        model, path = rest.split("=", 1)
        loaded.setdefault(eval_set, {})[model] = _load(pathlib.Path(path))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, dict]] = {}
    for eval_set, by_model in loaded.items():
        base = next(iter(by_model.values()))
        summaries[eval_set] = {
            m: summarize(rows, None if rows is base else base) for m, rows in by_model.items()
        }
        for path in plot(summaries, eval_set, args.out_dir):
            print(f"wrote {path}")
        print(f"\n### {eval_set}\n\n{markdown_table(summaries[eval_set])}")
    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
