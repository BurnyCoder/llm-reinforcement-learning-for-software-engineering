"""Global context: keep every generated public number tied to checked evidence.

These tests use only the standard library and repository code, so CI runs them without
CUDA wheels. The figure test is skipped automatically when Matplotlib is unavailable.

Sources:
- https://docs.pytest.org/en/stable/how-to/skipping.html#skipping-on-a-missing-import-dependency
- https://docs.python.org/3.12/library/re.html
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from minibug_rl.reporting import blocks
from minibug_rl.reporting.control import (
    ExternalOutcome,
    InternalOutcome,
    analyze,
    summarize_internal,
    unchanged_buggy_body,
)
from minibug_rl.reporting.evidence import REPOSITORY, Evidence
from minibug_rl.reporting.extract import split_training_segments, training_curve
from minibug_rl.reporting.site import SITE_DATA, render_site_data
from minibug_rl.task_data import load_tasks

# One `\newcommand{\Name}{value}` per line in the generated paper macro file.
MACRO = re.compile(r"\\newcommand\{\\(\w+)\}\{(.*)\}")


@pytest.fixture(scope="module")
def evidence() -> Evidence:
    """Load the committed evidence once for the whole module."""
    return Evidence.load()


def test_number_formatting_uses_unicode_minus_and_visible_denominators() -> None:
    """Signed values and intervals use the typographic minus; counts keep denominators."""
    assert blocks.signed(-0.00416666) == "\u22120.0042"
    assert blocks.signed(0.0625) == "+0.0625"
    assert blocks.interval(-0.2916666, 0.2625) == "[\u22120.2917, 0.2625]"
    assert blocks.count(7, 12) == "7/12"


def test_interval_verdict_never_claims_an_effect_when_zero_is_inside() -> None:
    """Only an interval wholly on one side of zero earns a directional verdict."""
    assert blocks.interval_verdict(-0.1, 0.2).startswith("Unclear")
    assert blocks.interval_verdict(0.01, 0.2).startswith("Better")
    assert blocks.interval_verdict(-0.3, -0.01).startswith("Worse")


def test_example_selection_rule_is_fixed_by_code(evidence: Evidence) -> None:
    """README examples are the largest change in each direction, ties broken by task ID."""
    assert blocks.select_internal_examples(evidence.task_scores) == (
        "test_pair_sums_055",
        "test_trace_059",
    )
    assert blocks.select_external_examples(evidence.task_scores) == ("Python/69", "Python/62")


def test_results_table_reads_published_values(evidence: Evidence) -> None:
    """Rendered cells equal the values recorded in run-summary.json and task-scores.json."""
    table = blocks.results_table(evidence)
    assert "| Validation greedy full repairs (12 tasks) | 7/12 | 8/12 |" in table
    assert "\u22120.0042 [\u22120.2917, 0.2625]" in table
    assert "37/164 (0.2256)" in table
    assert "38/164 (0.2317)" in table
    assert "| 19/60 | 1/60 |" in table


def test_trim_lines_drops_blank_edges_but_keeps_indentation() -> None:
    """Shown code keeps its first-line indentation; only whitespace-only edge lines go."""
    assert (
        blocks.trim_lines("    \n\n    frq = 1\n    return frq\n  \n")
        == "    frq = 1\n    return frq"
    )
    assert blocks.trim_lines("") == ""


def test_headline_reports_the_do_nothing_floor_when_control_exists(evidence: Evidence) -> None:
    """The top-of-README claim states that neither model beats the control on the internal test."""
    text = blocks.headline(evidence)
    assert "19/60 to 1/60" in text
    if evidence.control is None:
        assert "doing nothing" not in text
        return
    assert "**Against doing nothing:**" in text
    assert "[\u22120.0625, 0.3125]" in text and "[\u22120.1292, 0.3500]" in text


def test_control_record_block_is_current(evidence: Evidence) -> None:
    """Experiment 005's generated results region equals a fresh render of the control evidence."""
    if evidence.control is None:
        pytest.skip("control evidence not created yet")
    path = REPOSITORY / "reports/experiments/005-unchanged-bug-control.md"
    record = path.read_text(encoding="utf-8")
    assert blocks.render_blocks(record, evidence, blocks.RECORD_BLOCKS) == record


def test_replace_block_requires_exactly_one_marker_pair() -> None:
    """Missing or duplicated markers fail loudly instead of silently skipping a block."""
    text = "a\n<!-- generated:x:start -->\nold\n<!-- generated:x:end -->\nb"
    replaced = blocks.replace_block(text, "x", "new \\1 value")
    assert "new \\1 value" in replaced and "old" not in replaced
    with pytest.raises(ValueError, match="exactly one"):
        blocks.replace_block("no markers", "x", "body")


def test_committed_paper_macros_equal_fresh_render(evidence: Evidence) -> None:
    """Every paper macro value is regenerated from evidence, not typed by hand."""
    committed = dict(MACRO.findall((REPOSITORY / "paper/generated-results.tex").read_text()))
    rendered = dict(MACRO.findall(blocks.paper_macros(evidence)))
    assert committed == rendered
    # The original published values remain exactly reproduced by the generator.
    assert rendered["TrainSeconds"] == "1,174.08"
    assert rendered["TestInterval"] == "[-0.2917,\\ 0.2625]"


def test_readme_generated_blocks_are_current(evidence: Evidence) -> None:
    """README.md must equal a fresh render of all generated regions."""
    readme = (REPOSITORY / "README.md").read_text(encoding="utf-8")
    assert blocks.render_readme(readme, evidence) == readme


def test_site_data_is_current(evidence: Evidence) -> None:
    """The interactive site's data file must equal a fresh render."""
    assert SITE_DATA.read_text(encoding="utf-8") == render_site_data(evidence)


def _metric(step: int, reward: float, **extra: float) -> dict[str, float]:
    """Build one synthetic TRL metric row with every extracted field."""
    return {
        "step": step,
        "reward": reward,
        "reward_std": 0.0 if extra.get("zero") else 1.0,
        "frac_reward_zero_std": 1.0 if extra.get("zero") else 0.0,
        "loss": 0.1,
        "grad_norm": 0.2,
        "learning_rate": 1e-5,
        "entropy": 0.3,
        "completions/mean_length": 50.0,
        "completions/clipped_ratio": extra.get("clipped", 0.0),
        "step_time": 1.0,
    }


def test_training_curve_extracts_main_segment_and_verifies_aggregates() -> None:
    """The main segment is separated from smoke steps and checked against the summary."""
    rows = [
        _metric(1, 0.0),
        _metric(2, 0.0),
        {"step": 2, "train_runtime": 1.0},
        _metric(1, 1.0, zero=True),
        _metric(2, 2.0, clipped=0.25),
        {"step": 2, "train_runtime": 2.0},
    ]
    assert [len(segment) for segment in split_training_segments(rows)] == [2, 2]
    summary = {
        "steps": 2,
        "reward_mean_over_100_steps": 1.5,
        "reward_min": 1.0,
        "reward_max": 2.0,
        "zero_reward_std_steps": 1,
        "steps_with_nonzero_completion_clipped_ratio": 1,
        "maximum_completion_clipped_ratio": 0.25,
        "reward_window_means": [{"steps": "1-2", "mean": 1.5}],
    }
    curve = training_curve(rows, summary, "digest")
    assert [step["reward"] for step in curve["steps"]] == [1.0, 2.0]
    with pytest.raises(ValueError, match="reward_mean"):
        training_curve(rows, {**summary, "reward_mean_over_100_steps": 9.0}, "digest")


def test_control_analysis_applies_preregistered_rules(evidence: Evidence) -> None:
    """Synthetic all-fail outcomes satisfy H1, falsify H2, and give model-minus-control means."""
    tasks = load_tasks(REPOSITORY / "data/minibug_tasks.json")
    internal = [
        InternalOutcome(task.id, task.split, "success", 0, len(task.hidden_tests), 0.1)
        for task in tasks
    ]
    external = [
        ExternalOutcome(f"Python/{index}", "failed", "AssertionError", False)
        for index in range(164)
    ]
    result = analyze(internal, external, evidence, samples=200, seed=42)
    assert result["hypotheses"]["H1_no_free_solves"]["holds"] is True
    assert result["hypotheses"]["H2_nonzero_partial_floor"]["test"]["holds"] is False
    trained_minus_control = result["paired_intervals"]["test"]["trained"]["mean_difference"]
    assert trained_minus_control == pytest.approx(
        evidence.run_summary["final_internal_test"]["selected"]["greedy_hidden_test_fraction"]
    )
    assert summarize_internal(internal, "validation")["tasks"] == 12


def test_unchanged_buggy_body_reassembles_the_exact_buggy_program() -> None:
    """The control's external candidate must equal the dataset's exact buggy program."""
    from types import SimpleNamespace

    from minibug_rl.external_eval import build_python_candidate

    prompt = 'def add_one(x):\n    """Return x plus one."""\n'
    task = SimpleNamespace(completion_prefix=prompt, buggy_source=prompt + "    return x + 2\n")
    candidate = build_python_candidate(task, unchanged_buggy_body(task))  # type: ignore[arg-type]
    assert candidate.endswith(task.buggy_source.rstrip())
    # The aborted first run's slice joined the body to the docstring's closing quotes.
    wrong = build_python_candidate(task, task.buggy_source[len(prompt) :])  # type: ignore[arg-type]
    assert '"""    return' in wrong


def test_control_evidence_matches_its_preregistered_shape(evidence: Evidence) -> None:
    """Committed control evidence covers every task and links its preregistration."""
    if evidence.control is None:
        pytest.skip("control evidence not created yet")
    control = evidence.control
    assert control["preregistration"] == "reports/experiments/005-unchanged-bug-control.md"
    assert control["environment"]["cuda_visible_devices"] == ""
    assert len(control["records"]["internal"]) == 60
    assert len(control["records"]["external"]) == 164
    assert (REPOSITORY / control["preregistration"]).exists()


def test_figures_render_every_asset(evidence: Evidence, tmp_path: Path) -> None:
    """All figures render from evidence into a fresh directory."""
    pytest.importorskip("matplotlib")
    from minibug_rl.reporting.figures import build_figures

    paths = build_figures(evidence, tmp_path, gif=False)
    assert {path.name for path in paths} >= {
        "architecture.png",
        "results-overview.png",
        "difference-intervals.png",
        "paired-task-deltas.png",
        "failure-categories.png",
        "training-curves.png",
        "examples.png",
        "summary-x.png",
        "poster.png",
    }
    assert all(path.stat().st_size > 10_000 for path in paths)


def test_examples_evidence_never_contains_absent_tasks(evidence: Evidence) -> None:
    """Example evidence covers exactly the internal test split and the changed external tasks."""
    if evidence.examples is None:
        pytest.skip("examples evidence not created yet")
    internal = {item["task_id"] for item in evidence.examples["internal_test"]}
    assert internal == set(evidence.task_scores["internal_test"]["base"])
    changes = evidence.task_scores["external_humanevalfix"]["selected_minus_base"]
    external = {item["task_id"] for item in evidence.examples["external_changed"]}
    assert external == set(changes["improved"]) | set(changes["regressed"])
    assert json.dumps(evidence.examples)  # serializable without custom types
