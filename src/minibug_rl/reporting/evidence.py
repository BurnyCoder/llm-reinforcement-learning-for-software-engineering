"""Global context: one typed view over the checked evidence that every report number uses.

README blocks, paper macros, figures, and the GitHub Pages dataset all call
`Evidence.load()` and the system summaries below, so a value is derived exactly once
from `reports/evidence/*.json` and can never be typed by hand into a public surface.

Sources:
- https://docs.python.org/3.12/library/json.html
- https://docs.python.org/3.12/library/hashlib.html#hashlib.file_digest
- https://docs.python.org/3.12/library/dataclasses.html
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The repository root is three parents above `src/minibug_rl/reporting/evidence.py`.
REPOSITORY = Path(__file__).resolve().parents[3]
# Every public number is read from this tracked directory and nowhere else.
EVIDENCE_DIRECTORY = REPOSITORY / "reports" / "evidence"
# The completed reference run whose untracked raw logs feed `extract`.
REFERENCE_RUN_ID = "20260904T021845Z-minibug-rl-main"

# Evidence files produced by later CPU-only steps; their absence is allowed before creation.
TRAINING_CURVE_FILE = "training-curve.json"
EXAMPLES_FILE = "examples.json"
CONTROL_FILE = "control-unchanged-bug.json"
TIMING_FILE = "evaluation-timing.json"


def load_json(path: Path) -> dict[str, Any]:
    """Read one UTF-8 JSON object and refuse any other top-level shape."""
    # Evidence files are small, so one full read keeps parsing simple and atomic.
    value = json.loads(path.read_text(encoding="utf-8"))
    # Every evidence document in this repository is a JSON object at its root.
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def write_json(path: Path, value: Any) -> None:
    """Write deterministic, human-diffable JSON with a trailing newline."""
    # Stable indentation and key order make regenerated evidence reviewable in Git diffs.
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    """Hash a file in streaming mode so large raw logs never load into memory at once."""
    # `hashlib.file_digest` reads in chunks and returns the same digest as `sha256sum`.
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class SystemResult:
    """Summarize one compared system with the same fields on every public surface."""

    # Stable key used by figures, the site, and table ordering.
    key: str
    # Human-readable name shown in tables and legends.
    label: str
    # Experimental role: method, baseline, or control.
    role: str
    # Short description of what was trained or changed.
    updates: str
    # Validation greedy full solves, or None when the system was not evaluated there.
    validation_solved: int | None
    # Validation mean greedy hidden-test fraction.
    validation_hidden: float | None
    # Internal-test greedy full solves.
    test_solved: int | None
    # Internal-test mean greedy hidden-test fraction.
    test_hidden: float | None
    # Internal-test candidates with invalid structure, or None when not defined.
    test_invalid: int | None
    # HumanEvalFix greedy passes out of `external_tasks`.
    external_passed: int | None


@dataclass(frozen=True)
class Evidence:
    """Hold every evidence document that public reports are allowed to read."""

    # Aggregates, identities, hardware, training diagnostics, and limitations.
    run_summary: dict[str, Any]
    # Paired per-task greedy scores and exact changed-task lists.
    task_scores: dict[str, Any]
    # Resolved public training configuration of the reference run.
    config: dict[str, Any]
    # Per-step main-run training metrics, once `extract` has created them.
    training_curve: dict[str, Any] | None
    # Concrete base-versus-trained examples, once `extract` has created them.
    examples: dict[str, Any] | None
    # Unchanged-buggy-code control outcomes, once `control` has created them.
    control: dict[str, Any] | None
    # HumanEvalFix wall times and peak memory from hash-verified raw logs, once `extract` ran.
    timing: dict[str, Any] | None = None

    @classmethod
    def load(cls, directory: Path = EVIDENCE_DIRECTORY) -> Evidence:
        """Load required evidence and any optional later-stage evidence that exists."""

        # Optional files are created by later CPU-only commands and may be absent at first.
        def optional(name: str) -> dict[str, Any] | None:
            path = directory / name
            return load_json(path) if path.exists() else None

        return cls(
            run_summary=load_json(directory / "run-summary.json"),
            task_scores=load_json(directory / "task-scores.json"),
            config=load_json(directory / "resolved-config.json"),
            training_curve=optional(TRAINING_CURVE_FILE),
            examples=optional(EXAMPLES_FILE),
            control=optional(CONTROL_FILE),
            timing=optional(TIMING_FILE),
        )

    # ---- Task counts -------------------------------------------------------------------

    @property
    def validation_tasks(self) -> int:
        """Return the number of validation tasks recorded for the run."""
        return int(self.run_summary["data"]["validation_tasks"])

    @property
    def test_tasks(self) -> int:
        """Return the number of locked internal final-test tasks."""
        return int(self.run_summary["final_internal_test"]["tasks"])

    @property
    def test_candidates(self) -> int:
        """Return candidate records per system on the internal test (greedy plus sampled)."""
        return int(self.run_summary["final_internal_test"]["record_count_per_system"])

    @property
    def external_tasks(self) -> int:
        """Return the number of frozen HumanEvalFix tasks."""
        return int(self.run_summary["external_humanevalfix"]["base"]["tasks"])

    # ---- Per-task score maps -----------------------------------------------------------

    def task_map(self, split: str, system: str) -> dict[str, float]:
        """Return per-task greedy scores for one split and system key.

        `split` is `validation`, `test`, or `external`; `system` is `base`, `trained`,
        `smoke`, or `control`. External scores are expanded from passed-task lists.
        """
        # The control is read from its own evidence file with identical task keys.
        if system == "control":
            if self.control is None:
                raise KeyError("control evidence has not been created yet")
            return {key: float(value) for key, value in self.control["scores"][split].items()}
        if split == "external":
            external = self.task_scores["external_humanevalfix"]
            # Every task not listed as passed has score zero by the documented encoding.
            source = "base" if system == "base" else "selected_train"
            passed = set(external[source]["passed_tasks"])
            task_ids = [f"Python/{index}" for index in range(int(external["task_count"]))]
            return {task_id: float(task_id in passed) for task_id in task_ids}
        # Internal keys differ by split because validation stored all candidates.
        names = {
            "validation": {"base": "base", "trained": "train", "smoke": "smoke"},
            "test": {"base": "base", "trained": "selected_train"},
        }
        section = self.task_scores["validation" if split == "validation" else "internal_test"]
        return {key: float(value) for key, value in section[names[split][system]].items()}

    # ---- System summaries --------------------------------------------------------------

    def systems(self) -> list[SystemResult]:
        """Return the compared systems in public table order: method, baseline, controls."""
        validation = self.run_summary["validation"]
        test = self.run_summary["final_internal_test"]
        external = self.run_summary["external_humanevalfix"]
        rows = [
            SystemResult(
                key="trained",
                label="100-step GRPO + LoRA",
                role="Method",
                updates="100 GRPO steps, rank-16 LoRA, seed 42",
                validation_solved=int(validation["train"]["greedy_solved"]),
                validation_hidden=float(validation["train"]["greedy_hidden_test_fraction"]),
                test_solved=int(test["selected"]["greedy_solved"]),
                test_hidden=float(test["selected"]["greedy_hidden_test_fraction"]),
                test_invalid=int(test["selected"]["status_counts"]["invalid_structure"]),
                external_passed=int(external["selected"]["passed"]),
            ),
            SystemResult(
                key="base",
                label="Base Qwen2.5-Coder-0.5B-Instruct",
                role="Baseline",
                updates="none",
                validation_solved=int(validation["base"]["greedy_solved"]),
                validation_hidden=float(validation["base"]["greedy_hidden_test_fraction"]),
                test_solved=int(test["base"]["greedy_solved"]),
                test_hidden=float(test["base"]["greedy_hidden_test_fraction"]),
                test_invalid=int(test["base"]["status_counts"]["invalid_structure"]),
                external_passed=int(external["base"]["passed"]),
            ),
            SystemResult(
                key="smoke",
                label="2-step smoke adapter",
                role="Control (near-untrained)",
                updates="2 GRPO steps, 2 generations",
                validation_solved=int(validation["smoke"]["greedy_solved"]),
                validation_hidden=float(validation["smoke"]["greedy_hidden_test_fraction"]),
                test_solved=None,
                test_hidden=None,
                test_invalid=None,
                external_passed=None,
            ),
        ]
        # The do-nothing control joins the table only after its evidence exists.
        if self.control is not None:
            summary = self.control["summary"]
            rows.append(
                SystemResult(
                    key="control",
                    label="Unchanged buggy code",
                    role="Control (do nothing, post-hoc)",
                    updates="no model; original bug resubmitted",
                    validation_solved=int(summary["validation"]["full_solves"]),
                    validation_hidden=float(summary["validation"]["mean_hidden_fraction"]),
                    test_solved=int(summary["test"]["full_solves"]),
                    test_hidden=float(summary["test"]["mean_hidden_fraction"]),
                    test_invalid=None,
                    external_passed=int(summary["external"]["passed"]),
                )
            )
        return rows

    def status_counts(self) -> dict[str, dict[str, int]]:
        """Return candidate status counts for every internally evaluated system and split."""
        validation = self.run_summary["validation"]
        test = self.run_summary["final_internal_test"]
        return {
            "Validation · base": dict(validation["base"]["status_counts"]),
            "Validation · 2-step smoke": dict(validation["smoke"]["status_counts"]),
            "Validation · 100-step": dict(validation["train"]["status_counts"]),
            "Test · base": dict(test["base"]["status_counts"]),
            "Test · 100-step": dict(test["selected"]["status_counts"]),
        }

    def interval(self, split: str) -> tuple[float, float, float]:
        """Return (mean difference, lower, upper) of trained minus base for one split."""
        if split == "validation":
            section = self.task_scores["validation"]["train_minus_base"]
        elif split == "test":
            section = self.task_scores["internal_test"]["selected_minus_base"]
        else:
            section = self.task_scores["external_humanevalfix"]["selected_minus_base"]
        lower, upper = section["bootstrap_95_interval"]
        return float(section["mean"]), float(lower), float(upper)

    def control_interval(self, split: str, system: str) -> tuple[float, float, float]:
        """Return (mean difference, lower, upper) of system minus unchanged-bug control."""
        if self.control is None:
            raise KeyError("control evidence has not been created yet")
        entry = self.control["paired_intervals"][split][system]
        return float(entry["mean_difference"]), float(entry["lower_95"]), float(entry["upper_95"])


def interval_rows(evidence: Evidence) -> list[tuple[str, str, float, float, float]]:
    """Return (group, label, difference, lower, upper) rows for every paired comparison.

    Groups name the comparison: `trained_vs_base`, `base_vs_control`, and
    `trained_vs_control`; figures and the site colour rows by group.
    """
    names = {
        "validation": "validation hidden fraction",
        "test": "internal-test hidden fraction",
        "external": "HumanEvalFix pass@1",
    }
    rows = [
        (
            "trained_vs_base",
            f"100-step \u2212 base \u00b7 {names[split]}",
            *evidence.interval(split),
        )
        for split in ("validation", "test", "external")
    ]
    if evidence.control is not None:
        for system, group, label in (
            ("base", "base_vs_control", "base \u2212 do-nothing"),
            ("trained", "trained_vs_control", "100-step \u2212 do-nothing"),
        ):
            rows += [
                (group, f"{label} \u00b7 {names[split]}", *evidence.control_interval(split, system))
                for split in ("validation", "test", "external")
            ]
    return rows
