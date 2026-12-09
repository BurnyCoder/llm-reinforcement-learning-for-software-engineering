"""Global context: draw every README, paper, poster, and social image from tracked evidence.

Each `draw_*` function paints one panel onto caller-supplied Matplotlib axes, so the
standalone figures, the 16:9 X/Twitter summary, and the NeurIPS-style poster compose the
same panels instead of duplicating plotting code. All values come from `Evidence`.

Graph-integrity rules applied everywhere: bar axes start at zero, denominators are shown,
paired 95% intervals are drawn whenever they exist, colors follow the colorblind-safe
Okabe–Ito palette, and point estimates without intervals are labelled as such.

Sources:
- https://matplotlib.org/3.11.1/api/_as_gen/matplotlib.pyplot.subplots.html
- https://matplotlib.org/3.11.1/api/_as_gen/matplotlib.animation.PillowWriter.html
- https://jfly.uni-koeln.de/color/ (Okabe & Ito colorblind-safe palette)
"""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

# The non-interactive Agg backend renders files without a display server.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from minibug_rl.reporting.blocks import (
    STATUS_LABELS,
    count,
    interval,
    number,
    select_internal_examples,
    signed,
    takeaways,
)
from minibug_rl.reporting.evidence import REPOSITORY, Evidence, interval_rows

# Default output directory referenced by README.md, the paper, and the site.
ASSET_DIRECTORY = REPOSITORY / "docs" / "assets"
# Okabe–Ito colors: base, trained, control, smoke, improvement, regression, tie.
COLORS = {
    "base": "#E69F00",
    "trained": "#0072B2",
    "control": "#7F7F7F",
    "smoke": "#CC79A7",
    "improved": "#009E73",
    "regressed": "#D55E00",
    "tied": "#BBBBBB",
}
STATUS_COLORS = {
    "success": "#009E73",
    "invalid_structure": "#D55E00",
    "runtime_error": "#56B4E9",
    "timeout": "#CC79A7",
    "policy_violation": "#000000",
}
SYSTEM_LABELS = {
    "base": "Base\nmodel",
    "trained": "100-step\nGRPO",
    "control": "Unchanged bug\n(do nothing)",
    "smoke": "2-step\nsmoke",
}
# Forest-plot colours per comparison (Okabe–Ito blue, orange, sky blue).
INTERVAL_COLORS = {
    "trained_vs_base": "#0072B2",
    "base_vs_control": "#E69F00",
    "trained_vs_control": "#56B4E9",
}
# Public links printed on the social summary and the poster.
REPOSITORY_URL = "github.com/BurnyCoder/llm-reinforcement-learning-for-software-engineering"
MODEL_URL = "huggingface.co/BurnyCoder/qwen2.5-coder-0.5b-swe-rl"


def _style() -> None:
    """Apply one consistent, readable style to every figure."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


# ---- Results panels ----------------------------------------------------------------------


def _bars(
    ax: Axes,
    keys: Sequence[str],
    values: Sequence[float],
    labels: Sequence[str],
    title: str,
    *,
    ymax: float,
    note: str | None = None,
) -> None:
    """Draw zero-based bars with value labels and one colour per system."""
    positions = range(len(keys))
    bars = ax.bar(positions, values, color=[COLORS[key] for key in keys], width=0.65)
    for bar, label in zip(bars, labels, strict=True):
        ax.annotate(
            label,
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_xticks(list(positions), [SYSTEM_LABELS[key] for key in keys], fontsize=9)
    ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=11)
    if note:
        ax.text(0.5, -0.32, note, transform=ax.transAxes, ha="center", fontsize=8.5, color="#444")


def draw_results_overview(axes: Sequence[Axes], evidence: Evidence) -> None:
    """Six side-by-side metric panels: base vs 100-step vs controls."""
    systems = {system.key: system for system in evidence.systems()}
    test = evidence.run_summary["final_internal_test"]
    n_val, n_test, n_ext = evidence.validation_tasks, evidence.test_tasks, evidence.external_tasks
    n_cand = evidence.test_candidates
    has_control = "control" in systems

    def present(keys: Sequence[str]) -> list[str]:
        return [key for key in keys if key in systems]

    keys = present(["base", "trained", "smoke", "control"])
    values = [float(systems[key].validation_solved or 0) for key in keys]
    _bars(
        axes[0],
        keys,
        values,
        [count(int(v), n_val) for v in values],
        f"Validation greedy full repairs\n(of {n_val}; higher is better)",
        ymax=n_val * 1.18,
    )
    keys = present(["base", "trained", "control"])
    values = [float(systems[key].test_solved or 0) for key in keys]
    _bars(
        axes[1],
        keys,
        values,
        [count(int(v), n_test) for v in values],
        f"Internal-test greedy full repairs\n(of {n_test}; higher is better)",
        ymax=n_test * 1.18,
    )
    values = [float(systems[key].test_hidden or 0) for key in keys]
    low, high = evidence.interval("test")[1:]
    _bars(
        axes[2],
        keys,
        values,
        [number(v, 3) for v in values],
        "Internal-test mean hidden-test fraction\n(primary metric; higher is better)",
        ymax=1.18,
        note=f"100-step − base: {signed(evidence.interval('test')[0])}, 95% CI {interval(low, high)}",
    )
    keys2 = ["base", "trained"]
    values = [
        float(test[name]["observed_sampled_success_at_4_tasks"]) for name in ("base", "selected")
    ]
    _bars(
        axes[3],
        keys2,
        values,
        [count(int(v), n_test) for v in values],
        f"Internal-test observed sampled success@4\n(of {n_test}; higher is better)",
        ymax=n_test * 1.18,
    )
    values = [
        float(test[name]["status_counts"]["invalid_structure"]) for name in ("base", "selected")
    ]
    _bars(
        axes[4],
        keys2,
        values,
        [count(int(v), n_cand) for v in values],
        f"Internal-test invalid-structure outputs\n(of {n_cand} candidates; lower is better)",
        ymax=max(values) * 1.3 + 1,
        note="Point estimate; no interval computed",
    )
    keys = present(["base", "trained", "control"])
    passed = [int(systems[key].external_passed or 0) for key in keys]
    values = [value / n_ext for value in passed]
    e_low, e_high = evidence.interval("external")[1:]
    _bars(
        axes[5],
        keys,
        values,
        [count(value, n_ext) for value in passed],
        f"HumanEvalFix greedy pass@1\n({n_ext} external tasks; higher is better)",
        ymax=max(max(values) * 1.4, 0.05),
        note=f"100-step − base: {signed(evidence.interval('external')[0])}, 95% CI {interval(e_low, e_high)}",
    )
    if not has_control:
        axes[2].text(0.5, 0.95, "control pending", transform=axes[2].transAxes, ha="center")


def draw_difference_intervals(ax: Axes, evidence: Evidence) -> None:
    """Forest plot of paired differences with 95% percentile-bootstrap intervals."""
    rows = interval_rows(evidence)
    for index, (group, _, difference, lower, upper) in enumerate(reversed(rows)):
        colour = INTERVAL_COLORS[group]
        ax.plot([lower, upper], [index, index], color=colour, linewidth=3, solid_capstyle="round")
        ax.plot(difference, index, "o", color=colour, markersize=9, markeredgecolor="white")
        verdict = "above 0" if lower > 0 else "below 0" if upper < 0 else "includes 0"
        ax.text(
            1.02,
            index,
            f"{signed(difference, 3)} {interval(lower, upper, 3)}  ({verdict})",
            transform=ax.get_yaxis_transform(),
            va="center",
            fontsize=9,
        )
    ax.axvline(0, color="#333", linewidth=1, linestyle="--")
    ax.set_yticks(range(len(rows)), [row[1] for row in reversed(rows)], fontsize=9.5)
    ax.set_xlabel("Paired difference (after − before); dot = mean, bar = 95% bootstrap interval")
    ax.set_title(
        "Paired differences: an interval crossing the dashed 0 line is not a demonstrated effect"
    )


def _short(task_id: str) -> str:
    """Shorten a task ID such as `validation_transpose_042` to `transpose`."""
    parts = task_id.split("_")
    return "_".join(parts[1:-1])


def draw_task_deltas(ax: Axes, evidence: Evidence, split: str) -> None:
    """Dumbbell plot of per-task greedy hidden fraction, base → 100-step (and control)."""
    base = evidence.task_map(split, "base")
    trained = evidence.task_map(split, "trained")
    control = evidence.task_map(split, "control") if evidence.control is not None else {}
    order = sorted(base, key=lambda task: (trained[task] - base[task], task))
    for row, task in enumerate(order):
        delta = trained[task] - base[task]
        colour = COLORS["improved" if delta > 0 else "regressed" if delta < 0 else "tied"]
        if delta != 0:
            ax.add_patch(
                FancyArrowPatch(
                    (base[task], row),
                    (trained[task], row),
                    arrowstyle="-|>",
                    mutation_scale=14,
                    color=colour,
                    linewidth=2.2,
                    shrinkA=6,
                    shrinkB=6,
                )
            )
        ax.plot(base[task], row, "o", color=COLORS["base"], markersize=9, zorder=3)
        ax.plot(trained[task], row, "o", color=COLORS["trained"], markersize=7, zorder=4)
        if task in control:
            ax.plot(control[task], row, "x", color=COLORS["control"], markersize=8, mew=2, zorder=2)
    ax.set_yticks(range(len(order)), [_short(task) for task in order], fontsize=9)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("Greedy hidden-test fraction for the task")
    title = "Validation (selection set)" if split == "validation" else "Internal test (held out)"
    ax.set_title(f"{title}: {len(order)} tasks")
    ax.grid(axis="x", alpha=0.3)


def draw_failure_categories(ax: Axes, evidence: Evidence) -> None:
    """Stacked candidate-status counts for every evaluated system and split."""
    counts = evidence.status_counts()
    labels = list(counts)
    for row, label in enumerate(labels):
        left = 0
        for status, colour in STATUS_COLORS.items():
            value = counts[label].get(status, 0)
            if not value:
                continue
            ax.barh(row, value, left=left, color=colour, edgecolor="white", height=0.7)
            # Segments narrower than three candidates are too thin for a readable label.
            if value >= 3:
                ax.text(
                    left + value / 2,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                )
            left += value
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    total = sum(counts[labels[0]].values())
    ax.set_xlim(0, total)
    ax.set_xlabel(f"Candidates per system (12 greedy + 48 sampled = {total})")
    ax.set_title("What happened to every evaluated candidate")
    # Explicit proxies keep every category in the legend, including ones absent from row 0.
    handles = [Rectangle((0, 0), 1, 1, color=colour) for colour in STATUS_COLORS.values()]
    ax.legend(
        handles,
        [STATUS_LABELS[status] for status in STATUS_COLORS],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=5,
        frameon=False,
        fontsize=9,
    )


# ---- Training panels ---------------------------------------------------------------------


def _curve(evidence: Evidence) -> list[dict[str, Any]]:
    """Return per-step training records or fail with an actionable message."""
    if evidence.training_curve is None:
        raise RuntimeError("Run `uv run minibug-report extract` before drawing training curves")
    return list(evidence.training_curve["steps"])


def _rolling(values: Sequence[float], window: int) -> list[float]:
    """Trailing rolling mean that uses all available points at the start."""
    return [
        sum(values[max(0, i - window + 1) : i + 1]) / (i - max(0, i - window + 1) + 1)
        for i in range(len(values))
    ]


def draw_reward(ax: Axes, evidence: Evidence, upto: int | None = None) -> None:
    """Per-step mean reward with a 10-step rolling mean and the published 25-step windows."""
    steps = _curve(evidence)[:upto]
    x = [row["step"] for row in steps]
    reward = [row["reward"] for row in steps]
    ax.plot(
        x, reward, color=COLORS["trained"], alpha=0.35, linewidth=1, marker=".", label="per step"
    )
    ax.plot(
        x,
        _rolling(reward, 10),
        color=COLORS["trained"],
        linewidth=2.5,
        label="10-step rolling mean",
    )
    if upto is None:
        for window in evidence.run_summary["training"]["main"]["reward_window_means"]:
            first, last = (int(part) for part in window["steps"].split("-"))
            ax.hlines(
                window["mean"],
                first,
                last,
                color=COLORS["base"],
                linewidth=3,
                label="25-step window mean" if first == 1 else "_nolegend_",
            )
    ax.axhline(2.1, color="#333", linestyle=":", linewidth=1)
    ax.text(1, 2.2, "maximum possible reward 2.1 (all hidden tests + bonus + valid)", fontsize=8.5)
    ax.set_xlim(0, 101)
    ax.set_ylim(-0.4, 2.4)
    ax.set_xlabel("GRPO optimizer step")
    ax.set_ylabel("Mean reward of 4 completions")
    ax.set_title("Training reward (train tasks only)")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False)


def draw_training_curves(axes: Sequence[Axes], evidence: Evidence) -> None:
    """Reward, reward spread, completion length, and loss over the 100 main steps."""
    steps = _curve(evidence)
    main = evidence.run_summary["training"]["main"]
    x = [row["step"] for row in steps]
    draw_reward(axes[0], evidence)
    std = [row["reward_std"] for row in steps]
    axes[1].plot(x, std, color=COLORS["smoke"], linewidth=1.5, label="reward std within group")
    zero = [row["step"] for row in steps if row["frac_reward_zero_std"] == 1.0]
    axes[1].plot(
        zero,
        [0] * len(zero),
        "|",
        color=COLORS["regressed"],
        markersize=12,
        mew=2,
        label=f"zero-variance step ({len(zero)} of {len(steps)}; no learning signal)",
    )
    axes[1].set_title(
        f"GRPO signal: longest zero-variance streak {main['longest_consecutive_zero_reward_std_steps']} "
        f"(stop rule {main['collapse_stop_threshold']})"
    )
    axes[1].set_xlabel("GRPO optimizer step")
    axes[1].set_ylabel("Reward standard deviation")
    axes[1].legend(fontsize=8.5, frameon=False, loc="upper right")
    length = [row["completion_mean_length"] for row in steps]
    clipped = [row["step"] for row in steps if row["completion_clipped_ratio"] > 0]
    axes[2].plot(x, length, color=COLORS["improved"], linewidth=1.8, label="mean completion length")
    axes[2].plot(
        clipped,
        [256] * len(clipped),
        "v",
        color=COLORS["regressed"],
        label=f"steps with clipped completions ({len(clipped)})",
    )
    axes[2].axhline(256, color="#333", linestyle=":", linewidth=1)
    axes[2].set_ylim(0, 280)
    axes[2].set_title("Completion length (limit 256 tokens)")
    axes[2].set_xlabel("GRPO optimizer step")
    axes[2].set_ylabel("Tokens")
    axes[2].legend(fontsize=8.5, frameon=False, loc="upper right")
    axes[3].plot(x, [row["loss"] for row in steps], color="#444", linewidth=1.5)
    axes[3].axhline(0, color="#999", linewidth=0.8)
    axes[3].set_title("DR-GRPO loss (not a convergence measure in policy-gradient RL)")
    axes[3].set_xlabel("GRPO optimizer step")
    axes[3].set_ylabel("Loss")


# ---- Architecture ------------------------------------------------------------------------


def _box(
    ax: Axes, x: float, y: float, w: float, h: float, text: str, colour: str, *, size: float = 9.5
) -> None:
    """Draw one rounded pipeline box with centred, wrapped text."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=colour,
            edgecolor="#333",
            linewidth=1.2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, wrap=True)


def _arrow(
    ax: Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    text: str = "",
    colour: str = "#333",
    style: str = "-|>",
    curve: float = 0.0,
    label_at: tuple[float, float] | None = None,
    fontsize: float = 8,
) -> None:
    """Draw one arrow between pipeline boxes, labelled above its midpoint or at `label_at`."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=16,
            color=colour,
            linewidth=1.6,
            connectionstyle=f"arc3,rad={curve}",
        )
    )
    if text:
        x, y = label_at or ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + 0.025)
        ax.text(
            x,
            y,
            text,
            ha="center",
            fontsize=fontsize,
            color=colour,
            style="italic",
        )


def draw_architecture(ax: Axes, evidence: Evidence, *, size: float = 9.5) -> None:
    """Paper-style diagram of data flow, reward routing, trust boundary, and evaluation."""
    data = evidence.run_summary["data"]
    training = evidence.config["training"]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Trust boundary: candidate code runs only in the shaded untrusted region.
    ax.add_patch(
        Rectangle(
            (0.505, 0.36),
            0.2,
            0.27,
            facecolor="#FDE7DD",
            edgecolor="#D55E00",
            linestyle="--",
            linewidth=1.5,
        )
    )
    ax.text(
        0.605,
        0.605,
        "untrusted: model code",
        ha="center",
        fontsize=size - 1.5,
        color="#D55E00",
        fontweight="bold",
    )
    ax.add_patch(
        Rectangle(
            (0.72, 0.36),
            0.27,
            0.27,
            facecolor="#E3F4EC",
            edgecolor="#009E73",
            linestyle="--",
            linewidth=1.5,
        )
    )
    ax.text(
        0.855,
        0.605,
        "trusted host: hidden answers stay here",
        ha="center",
        fontsize=size - 1.5,
        color="#007A5A",
        fontweight="bold",
    )
    blue, grey, yellow, purple = "#DCEBF7", "#EEEEEE", "#FFF4D6", "#F2E3EE"
    _box(
        ax,
        0.01,
        0.72,
        0.17,
        0.2,
        f"{data['curriculum_tasks']} repository-authored\nPython repair tasks\n"
        f"{data['train_tasks']} train / {data['validation_tasks']} val / "
        f"{data['internal_final_test_tasks']} test",
        grey,
        size=size,
    )
    _box(
        ax,
        0.22,
        0.72,
        0.17,
        0.2,
        "Prompt\nspec + buggy function\n+ 2 public examples\n(no hidden answers)",
        grey,
        size=size,
    )
    _box(
        ax,
        0.43,
        0.72,
        0.2,
        0.2,
        f"Policy\nQwen2.5-Coder-0.5B-Instruct\n+ rank-{training['lora_rank']} LoRA (BF16)",
        blue,
        size=size,
    )
    _box(
        ax,
        0.68,
        0.72,
        0.18,
        0.2,
        f"{training['num_generations']} sampled repairs\nper prompt\n"
        f"T = {training['temperature']}, top-p = {training['top_p']}",
        blue,
        size=size,
    )
    _box(
        ax,
        0.29,
        0.40,
        0.19,
        0.2,
        "Host AST + policy check\ninvalid → −0.3\nprohibited → −1.0\n(+ deterministic cache)",
        yellow,
        size=size,
    )
    _box(
        ax,
        0.515,
        0.40,
        0.18,
        0.18,
        "Fresh Docker container\nno network, read-only,\nnon-root, CPU/mem/PID/\ntime limits",
        "#FBD3C2",
        size=size - 0.5,
    )
    _box(
        ax,
        0.735,
        0.40,
        0.24,
        0.18,
        "Compare outputs with\nhidden expected values\nreward = pass fraction\n"
        "+ 1.0 full solve + 0.1 valid",
        "#CDEBDC",
        size=size - 0.5,
    )
    _box(
        ax,
        0.03,
        0.40,
        0.2,
        0.2,
        "TRL GRPO update\nadvantage = r − group mean\nDR-GRPO loss, β = 0\n"
        "only LoRA weights change",
        purple,
        size=size,
    )
    _box(
        ax,
        0.03,
        0.06,
        0.25,
        0.2,
        "Validation-only selection\ncheckpoint + budget locked\nbefore any final scoring",
        grey,
        size=size,
    )
    _box(
        ax,
        0.36,
        0.06,
        0.27,
        0.2,
        f"Locked evaluation\n{data['internal_final_test_tasks']} internal test "
        f"+ {data['external_tasks']} HumanEvalFix\npaired bootstrap 95% intervals",
        grey,
        size=size,
    )
    _box(
        ax,
        0.71,
        0.06,
        0.27,
        0.2,
        "Export + publish\nLoRA adapter + merged model\nre-downloaded and reload-checked",
        grey,
        size=size,
    )
    _arrow(ax, (0.18, 0.82), (0.22, 0.82))
    _arrow(ax, (0.39, 0.82), (0.43, 0.82))
    _arrow(ax, (0.63, 0.82), (0.68, 0.82))
    _arrow(ax, (0.77, 0.72), (0.40, 0.60), fontsize=size * 0.85, text="completions", curve=0.15)
    _arrow(ax, (0.48, 0.50), (0.515, 0.50))
    _arrow(ax, (0.695, 0.49), (0.735, 0.49))
    _arrow(ax, (0.29, 0.45), (0.23, 0.45), fontsize=size * 0.85, text="penalty", colour="#D55E00")
    _arrow(
        ax,
        (0.855, 0.40),
        (0.20, 0.38),
        fontsize=size * 0.85,
        text="scalar reward (train tasks only)",
        curve=-0.12,
        label_at=(0.53, 0.335),
    )
    _arrow(
        ax,
        (0.13, 0.60),
        (0.47, 0.72),
        fontsize=size * 0.85,
        text="LoRA update",
        colour="#7B4B94",
        curve=-0.25,
    )
    _arrow(ax, (0.28, 0.16), (0.36, 0.16))
    _arrow(ax, (0.63, 0.16), (0.71, 0.16))
    _arrow(
        ax,
        (0.13, 0.40),
        (0.13, 0.26),
        fontsize=size * 0.85,
        text="checkpoints",
        colour="#555",
        label_at=(0.19, 0.32),
    )


# ---- Example panel -----------------------------------------------------------------------


def draw_example(ax: Axes, evidence: Evidence, *, size: float = 9.0) -> None:
    """Text panel with the rule-selected internal improvement: bug on top, outputs below."""
    if evidence.examples is None:
        raise RuntimeError("Run `uv run minibug-report extract` before drawing examples")
    from minibug_rl.parser import parse_candidate

    improved, _ = select_internal_examples(evidence.task_scores)
    example = next(
        item for item in evidence.examples["internal_test"] if item["task_id"] == improved
    )
    function_name = example["function_name"]

    def code(system: str) -> str:
        output = example["systems"][system]
        parsed = parse_candidate(output["completion"], function_name)
        return (parsed.code if parsed.valid else output["completion"]).strip()

    ax.axis("off")
    base, trained = example["systems"]["base"], example["systems"]["trained"]
    specification = textwrap.fill(example["specification"], width=70)
    # Long free text is excluded from constrained layout so it cannot shrink the panel.
    ax.text(
        0,
        1,
        f"Largest held-out improvement: {improved}",
        fontsize=size + 1,
        fontweight="bold",
        va="top",
        transform=ax.transAxes,
        in_layout=False,
    )
    ax.text(
        0, 0.93, specification, fontsize=size - 1, va="top", transform=ax.transAxes, in_layout=False
    )
    # Blocks are stacked so long code lines never collide; base and trained follow the bug.
    blocks = [
        ("Buggy function (input)", example["buggy_code"].strip(), "#EEEEEE", 0.80),
        (
            f"Base model output: {base['passed']}/{base['total']} hidden cases",
            code("base"),
            "#FCE8C8",
            0.53,
        ),
        (
            f"100-step model output: {trained['passed']}/{trained['total']} hidden cases",
            code("trained"),
            "#D7E7F5",
            0.26,
        ),
    ]
    for title, source, colour, y in blocks:
        ax.text(
            0,
            y,
            title,
            fontsize=size,
            fontweight="bold",
            transform=ax.transAxes,
            va="top",
            in_layout=False,
        )
        ax.text(
            0,
            y - 0.035,
            source,
            fontsize=size - 3.5,
            family="monospace",
            va="top",
            transform=ax.transAxes,
            in_layout=False,
            bbox={"facecolor": colour, "edgecolor": "#999", "boxstyle": "round,pad=0.4"},
        )


def draw_output_triplet(axes: Sequence[Axes], evidence: Evidence, task_id: str) -> None:
    """One internal-test task as three code panels: do-nothing control, base, 100-step."""
    if evidence.examples is None:
        raise RuntimeError("Run `uv run minibug-report extract` before drawing examples")
    from minibug_rl.parser import parse_candidate

    example = next(
        item for item in evidence.examples["internal_test"] if item["task_id"] == task_id
    )
    control = None
    if evidence.control is not None:
        control = next(
            r for r in evidence.control["records"]["internal"] if r["task_id"] == task_id
        )
    panels = [
        ("Unchanged bug (do-nothing control)", example["buggy_code"].strip(), control, "control")
    ]
    for system, label in (("base", "Base model"), ("trained", "100-step GRPO")):
        output = example["systems"][system]
        parsed = parse_candidate(output["completion"], example["function_name"])
        source = (parsed.code if parsed.valid else output["completion"]).strip()
        panels.append((label, source, output, system))
    for ax, (label, source, outcome, key) in zip(axes, panels, strict=True):
        ax.axis("off")
        score = (
            "not run" if outcome is None else f"{outcome['passed']}/{outcome['total']} hidden cases"
        )
        status = (
            "" if outcome is None else f", {STATUS_LABELS.get(outcome.get('status', ''), 'ran')}"
        )
        ax.set_title(f"{label}\n{score}{status}", fontsize=10, color=COLORS[key], loc="left")
        ax.text(
            0,
            1,
            source,
            fontsize=7.5,
            family="monospace",
            va="top",
            transform=ax.transAxes,
            bbox={"facecolor": "#F6F6F6", "edgecolor": COLORS[key], "boxstyle": "round,pad=0.5"},
        )


def examples_figure(evidence: Evidence, directory: Path) -> Path:
    """Rule-selected improvement and regression with control, base, and trained outputs."""
    improved, regressed = select_internal_examples(evidence.task_scores)
    figure = plt.figure(figsize=(15, 5.0), layout="constrained")
    rows = figure.subfigures(2, 1, squeeze=False)[:, 0]
    for row, (task_id, kind) in zip(
        rows, ((improved, "improvement"), (regressed, "regression")), strict=True
    ):
        row.suptitle(
            f"Largest internal-test {kind}: {task_id}",
            fontsize=12,
            fontweight="bold",
            x=0.01,
            ha="left",
        )
        draw_output_triplet(row.subplots(1, 3), evidence, task_id)
    return _save(figure, directory / "examples.png")


# ---- Figure writers ----------------------------------------------------------------------


def _save(figure: Figure, path: Path, dpi: int = 150) -> Path:
    """Write one PNG and release its memory."""
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    return path


def architecture_figure(evidence: Evidence, directory: Path) -> Path:
    """Standalone paper-style architecture diagram."""
    figure, ax = plt.subplots(figsize=(15, 7.2))
    draw_architecture(ax, evidence)
    ax.set_title("MiniBug-RL: test-reward GRPO for single-function Python repair", fontsize=14)
    return _save(figure, directory / "architecture.png")


def results_figure(evidence: Evidence, directory: Path) -> Path:
    """Six-panel side-by-side results overview."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    draw_results_overview(list(axes.flat), evidence)
    figure.suptitle(
        "Held-out results: base model vs 100-step GRPO model vs controls",
        fontsize=15,
        fontweight="bold",
    )
    figure.subplots_adjust(hspace=0.75, wspace=0.3)
    return _save(figure, directory / "results-overview.png")


def intervals_figure(evidence: Evidence, directory: Path) -> Path:
    """Forest plot of every paired difference with its interval."""
    rows = len(interval_rows(evidence))
    figure, ax = plt.subplots(figsize=(13, 1.2 + 0.55 * rows))
    draw_difference_intervals(ax, evidence)
    return _save(figure, directory / "difference-intervals.png")


def task_deltas_figure(evidence: Evidence, directory: Path) -> Path:
    """Per-task dumbbells for validation and the internal test."""
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    draw_task_deltas(axes[0], evidence, "validation")
    draw_task_deltas(axes[1], evidence, "test")
    handles = [
        Line2D([], [], marker="o", linestyle="", color=COLORS["base"], label="base model"),
        Line2D([], [], marker="o", linestyle="", color=COLORS["trained"], label="100-step model"),
        Line2D([], [], color=COLORS["improved"], linewidth=2, label="improved"),
        Line2D([], [], color=COLORS["regressed"], linewidth=2, label="regressed"),
    ]
    if evidence.control is not None:
        handles.append(
            Line2D(
                [],
                [],
                marker="x",
                linestyle="",
                mew=2,
                color=COLORS["control"],
                label="unchanged bug (do nothing)",
            )
        )
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    figure.suptitle("Every task, before and after training (greedy decoding)", fontweight="bold")
    figure.subplots_adjust(bottom=0.16, wspace=0.35)
    return _save(figure, directory / "paired-task-deltas.png")


def failure_figure(evidence: Evidence, directory: Path) -> Path:
    """Stacked status counts."""
    figure, ax = plt.subplots(figsize=(12, 4.6))
    draw_failure_categories(ax, evidence)
    return _save(figure, directory / "failure-categories.png")


def training_figure(evidence: Evidence, directory: Path) -> Path:
    """Four training-diagnostic panels."""
    figure, axes = plt.subplots(2, 2, figsize=(15, 9))
    draw_training_curves(list(axes.flat), evidence)
    figure.suptitle(
        "100-step GRPO training run (per optimizer step)", fontsize=15, fontweight="bold"
    )
    figure.subplots_adjust(hspace=0.4, wspace=0.22)
    return _save(figure, directory / "training-curves.png")


def training_gif(evidence: Evidence, directory: Path) -> Path:
    """Animated reward curve that builds up step by step."""
    steps = len(_curve(evidence))
    figure, ax = plt.subplots(figsize=(8, 4.5))
    frames = [*range(2, steps + 1, 2), *([steps] * 12)]

    def update(upto: int) -> None:
        ax.clear()
        draw_reward(ax, evidence, upto=upto)
        ax.set_title(f"GRPO training reward, step {upto}/{steps}")

    animation = FuncAnimation(figure, update, frames=frames)
    path = directory / "training-reward.gif"
    animation.save(path, writer=PillowWriter(fps=8), dpi=80)
    plt.close(figure)
    return path


def summary_figure(evidence: Evidence, directory: Path) -> Path:
    """16:9 one-image summary for an X/Twitter post."""
    figure = plt.figure(figsize=(16, 9))
    grid = figure.add_gridspec(
        3,
        4,
        height_ratios=[0.14, 1, 0.34],
        hspace=0.55,
        wspace=0.45,
        left=0.03,
        right=0.98,
        top=0.95,
        bottom=0.04,
    )
    title = figure.add_subplot(grid[0, :])
    title.axis("off")
    title.text(
        0,
        0.75,
        "MiniBug-RL · Can unit-test rewards teach a 0.5B code model to fix bugs on a laptop GPU?",
        fontsize=19,
        fontweight="bold",
    )
    title.text(
        0,
        0.05,
        "Qwen2.5-Coder-0.5B-Instruct · 100 steps of GRPO + rank-16 LoRA · reward = hidden "
        "unit tests run in Docker · 36/12/12 tasks + 164 HumanEvalFix",
        fontsize=12.5,
        color="#333",
    )
    draw_architecture(figure.add_subplot(grid[1, :2]), evidence, size=7.2)
    panels = [figure.add_subplot(grid[1, 2]), figure.add_subplot(grid[1, 3])]
    test = evidence.run_summary["final_internal_test"]
    n_cand = evidence.test_candidates
    values = [
        float(test[name]["status_counts"]["invalid_structure"]) for name in ("base", "selected")
    ]
    _bars(
        panels[0],
        ["base", "trained"],
        values,
        [count(int(v), n_cand) for v in values],
        "Invalid outputs, held out\n(lower is better)",
        ymax=max(values) * 1.35 + 1,
    )
    systems = {system.key: system for system in evidence.systems()}
    keys = [key for key in ("base", "trained", "control") if key in systems]
    hidden = [float(systems[key].test_hidden or 0) for key in keys]
    _bars(
        panels[1],
        keys,
        hidden,
        [number(v, 3) for v in hidden],
        "Mean hidden-test fraction, held out\n(higher is better)",
        ymax=1.2,
    )
    footer = figure.add_subplot(grid[2, :])
    footer.axis("off")
    works, fails = takeaways(evidence)
    footer.text(0, 1.0, works, fontsize=13, color="#007A5A", fontweight="bold", va="top")
    footer.text(
        0,
        0.68,
        textwrap.fill(fails, 150),
        fontsize=13,
        color="#B3471B",
        fontweight="bold",
        va="top",
    )
    footer.text(0, 0.02, f"{REPOSITORY_URL}  ·  {MODEL_URL}", fontsize=11, color="#555")
    return _save(figure, directory / "summary-x.png", dpi=100)


def _text_panel(ax: Axes, text: str, *, size: float) -> None:
    """Render a free-text poster panel that never participates in layout."""
    ax.axis("off")
    ax.text(
        0,
        1,
        text,
        fontsize=size,
        va="top",
        linespacing=1.5,
        transform=ax.transAxes,
        in_layout=False,
    )


def poster_figure(evidence: Evidence, directory: Path) -> Path:
    """Landscape three-column NeurIPS-style poster composed from the shared panels."""
    works, fails = takeaways(evidence)
    with plt.rc_context({"font.size": 15, "axes.titlesize": 16}):
        figure = plt.figure(figsize=(36, 24), layout="constrained")
        header, body = figure.subfigures(2, 1, squeeze=False, height_ratios=[0.07, 0.93])[:, 0]
        header.set_facecolor("#0B3C5D")
        header.text(
            0.01,
            0.55,
            "MiniBug-RL: Unit-Test-Reward GRPO for Tiny-Model Python Repair on One 8 GB GPU",
            color="white",
            fontsize=44,
            fontweight="bold",
        )
        header.text(
            0.01,
            0.12,
            f"Libor “Burny” Burian · Hypercurious Lab · {REPOSITORY_URL} · {MODEL_URL}",
            color="#DDEBF5",
            fontsize=24,
        )
        left, middle, right = body.subfigures(1, 3, width_ratios=[1, 1.2, 1], wspace=0.02)
        intro, architecture, example = left.subplots(3, 1, height_ratios=[0.8, 0.9, 1.4])
        _text_panel(
            intro,
            "Question\n"
            + textwrap.fill(
                "Does reinforcement learning from hidden unit-test rewards make a 0.5B code "
                "model better at repairing short Python functions on consumer hardware, with "
                "leakage-checked splits and sandboxed execution?",
                width=62,
            )
            + "\n\nAnswer from one training seed\n"
            + textwrap.fill(works, width=62)
            + "\n"
            + textwrap.fill(fails, width=62),
            size=17,
        )
        draw_architecture(architecture, evidence, size=11)
        draw_example(example, evidence, size=15)
        results, intervals = middle.subfigures(2, 1, height_ratios=[1.7, 1])
        draw_results_overview(list(results.subplots(2, 3).flat), evidence)
        draw_difference_intervals(intervals.subplots(), evidence)
        reward, failures, limits = right.subplots(3, 1, height_ratios=[1, 0.9, 0.8])
        draw_reward(reward, evidence)
        draw_failure_categories(failures, evidence)
        _text_panel(
            limits,
            "Limitations\n• One training seed; 12 internal test tasks; wide intervals.\n"
            "• Validation chose the checkpoint, so it is not unbiased evidence.\n"
            "• HumanEvalFix used a 3 s deadline (BigCode harness: 10 s).\n"
            "• Runtime errors and timeouts rose; some invalid outputs became\n"
            "   runnable but wrong.\n"
            "• Docker is defense in depth, not a perfect security boundary.\n"
            "• On the internal test, neither model's mean hidden fraction beats\n"
            "   handing back the unchanged bug (post-hoc control, record 005).\n\n"
            "Next\n• More seeds, shuffled-reward control, reward ablations,\n"
            "   unbiased pass@k with more samples.",
            size=17,
        )
        return _save(figure, directory / "poster.png", dpi=72)


def build_figures(
    evidence: Evidence, directory: Path = ASSET_DIRECTORY, *, gif: bool = True
) -> list[Path]:
    """Render every figure into `directory` and return the written paths."""
    _style()
    directory.mkdir(parents=True, exist_ok=True)
    paths = [
        architecture_figure(evidence, directory),
        results_figure(evidence, directory),
        intervals_figure(evidence, directory),
        task_deltas_figure(evidence, directory),
        failure_figure(evidence, directory),
        training_figure(evidence, directory),
        examples_figure(evidence, directory),
        summary_figure(evidence, directory),
        poster_figure(evidence, directory),
    ]
    if gif:
        paths.append(training_gif(evidence, directory))
    return paths
