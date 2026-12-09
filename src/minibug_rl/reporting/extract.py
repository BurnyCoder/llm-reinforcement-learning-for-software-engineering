"""Global context: turn untracked raw run logs into small, checked, tracked evidence files.

The reference run's raw logs stay out of Git (they are large and contain every rollout).
This module extracts only what public figures and examples need:

* `training-curve.json`: the 100 main-run GRPO steps from `metrics.jsonl`, whose SHA-256
  must equal the digest recorded in `run-summary.json`, cross-checked against every
  published training aggregate.
* `examples.json`: every internal-test greedy completion of the base and selected models,
  replayed case by case in the Docker sandbox to recover actual-versus-expected values
  (the replay must reproduce each recorded score), plus every HumanEvalFix task whose
  pass/fail status changed.

Nothing here loads a model or uses a GPU; candidate code runs only inside Docker.

Sources:
- https://huggingface.co/docs/trl/v1.12.0/en/grpo_trainer#logged-metrics
- https://github.com/huggingface/datasets/blob/5.0.1/src/datasets/load.py
- https://docs.docker.com/reference/cli/docker/container/run/
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

from minibug_rl.reporting.evidence import (
    EVIDENCE_DIRECTORY,
    REFERENCE_RUN_ID,
    REPOSITORY,
    load_json,
    sha256_file,
)
from minibug_rl.sandbox import SandboxResult, run_candidate
from minibug_rl.schemas import RepairTask
from minibug_rl.task_data import load_tasks, tasks_for_split

# Per-step fields kept from TRL's logged metrics, mapped to short stable evidence names.
CURVE_FIELDS = {
    "reward": "reward",
    "reward_std": "reward_std",
    "frac_reward_zero_std": "frac_reward_zero_std",
    "loss": "loss",
    "grad_norm": "grad_norm",
    "learning_rate": "learning_rate",
    "entropy": "entropy",
    "completions/mean_length": "completion_mean_length",
    "completions/clipped_ratio": "completion_clipped_ratio",
    "step_time": "step_seconds",
}
# Recorded evaluation labels in `generations.jsonl` for the two compared systems.
INTERNAL_LABELS = {"base": "base-test-final", "trained": "selected-test-final"}
EXTERNAL_LABELS = {"base": "base-humanevalfix", "trained": "selected-humanevalfix"}
# Recorded internal statuses and the sandbox status a faithful replay must produce.
REPLAY_STATUS = {
    "success": "success",
    "invalid_structure": "invalid_candidate",
    "policy_violation": "policy_rejected",
    "runtime_error": "runtime_error",
    "timeout": "timeout",
}
# Floating-point tolerance for re-deriving published means from per-step values.
TOLERANCE = 1e-9

# A replay function receives (code, function name, hidden cases) and returns host results.
Replay = Callable[[str, str, Sequence[Any]], SandboxResult]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Parse every non-empty JSON Lines record of one append-only run log."""
    # Each line is one complete record, so a line-oriented parse preserves log order.
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def recorded_digest(run_summary: dict[str, Any], relative_path: str) -> str:
    """Return the SHA-256 that `run-summary.json` recorded for one raw artifact path."""
    # The manifest is the frozen identity list captured when the run was summarized.
    for entry in run_summary["artifact_manifest"]:
        if entry["path"] == relative_path:
            return str(entry["sha256"])
    raise KeyError(f"{relative_path} has no recorded digest in run-summary.json")


def split_training_segments(rows: Iterable[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split `metrics.jsonl` into trainer calls; each call ends with a summary record.

    TRL logs one record per optimizer step and a final record containing `train_runtime`.
    The reference run made two calls: the 2-step smoke run and the 100-step main run.
    """
    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for row in rows:
        # The trainer's closing summary record terminates the current training call.
        if "train_runtime" in row:
            segments.append(current)
            current = []
        else:
            current.append(row)
    # Steps after the last summary would mean an interrupted call that cannot be described.
    if current:
        raise ValueError("metrics.jsonl ends with an unterminated training segment")
    return segments


def training_curve(
    rows: list[dict[str, Any]], main_summary: dict[str, Any], source_sha256: str
) -> dict[str, Any]:
    """Build the per-step main-run curve and prove it reproduces published aggregates."""
    segments = split_training_segments(rows)
    # Exactly two trainer calls are expected: smoke first, then the locked 100-step run.
    if len(segments) != 2:
        raise ValueError(f"expected smoke and main training segments, found {len(segments)}")
    main = segments[1]
    steps = [int(row["step"]) for row in main]
    # Contiguous 1..N steps prove no step was dropped or duplicated in the log.
    if steps != list(range(1, int(main_summary["steps"]) + 1)):
        raise ValueError("main-run steps are not exactly 1..max_steps")
    curve = [
        {"step": row["step"], **{short: row[name] for name, short in CURVE_FIELDS.items()}}
        for row in main
    ]
    rewards = [float(row["reward"]) for row in curve]
    # Each check re-derives a value already published in run-summary.json.
    checks = {
        "reward_mean_over_100_steps": mean(rewards),
        "reward_min": min(rewards),
        "reward_max": max(rewards),
        "zero_reward_std_steps": sum(float(row["frac_reward_zero_std"]) == 1.0 for row in curve),
        "steps_with_nonzero_completion_clipped_ratio": sum(
            float(row["completion_clipped_ratio"]) > 0 for row in curve
        ),
        "maximum_completion_clipped_ratio": max(
            float(row["completion_clipped_ratio"]) for row in curve
        ),
    }
    for name, derived in checks.items():
        if not math.isclose(float(derived), float(main_summary[name]), abs_tol=TOLERANCE):
            raise ValueError(f"{name} from metrics.jsonl ({derived}) != published value")
    # The 25-step window means are the published learning-trajectory summary.
    for window in main_summary["reward_window_means"]:
        first, last = (int(part) for part in window["steps"].split("-"))
        derived = mean(rewards[first - 1 : last])
        if not math.isclose(derived, float(window["mean"]), abs_tol=TOLERANCE):
            raise ValueError(f"reward window {window['steps']} does not match the summary")
    return {
        "schema_version": 1,
        "run_id": REFERENCE_RUN_ID,
        "source": f"logs/{REFERENCE_RUN_ID}/metrics.jsonl",
        "source_sha256": source_sha256,
        "segment": "main 100-step GRPO run (the 2-step smoke segment is excluded)",
        "field_meanings": {
            "reward": "Mean total reward of the 4 sampled completions at this optimizer step.",
            "reward_std": "Standard deviation of those 4 rewards; 0 means no GRPO signal.",
            "frac_reward_zero_std": "Fraction of prompt groups with zero reward variance.",
            "loss": "TRL DR-GRPO loss value logged for the step.",
            "completion_mean_length": "Mean completion length in tokens.",
            "completion_clipped_ratio": "Fraction of completions cut at the 256-token limit.",
        },
        "verified_against_run_summary": sorted([*checks, "reward_window_means"]),
        "steps": curve,
    }


def _greedy_rows(
    generations: list[dict[str, Any]], split: str, labels: dict[str, str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Index exactly one recorded greedy generation per (system, task)."""
    indexed: dict[str, dict[str, dict[str, Any]]] = {system: {} for system in labels}
    for row in generations:
        metadata = row.get("metadata", {})
        # Only scored evaluation records carry an `evaluation` label.
        if row.get("split") != split or metadata.get("evaluation") not in labels.values():
            continue
        # Internal sampled draws are excluded; external evaluation recorded greedy only.
        if metadata.get("mode", "greedy") != "greedy":
            continue
        system = next(key for key, label in labels.items() if label == metadata["evaluation"])
        if row["task_id"] in indexed[system]:
            raise ValueError(f"duplicate greedy record for {system} {row['task_id']}")
        indexed[system][row["task_id"]] = row
    return indexed


def _case_record(case: Any) -> dict[str, Any]:
    """Serialize one hidden or public test case without changing its JSON values."""
    return {"args": list(case.args), "kwargs": dict(case.kwargs), "expected": case.expected}


def replay_internal_completion(
    task: RepairTask, row: dict[str, Any], replay: Replay
) -> dict[str, Any]:
    """Re-score one recorded completion case by case and require the recorded outcome."""
    metadata = row["metadata"]
    status = str(metadata["status"])
    # The recorded passed count comes from the reward breakdown logged at evaluation time.
    recorded_passed = int(metadata["breakdown"]["passed"])
    result = replay(row["completion"], task.function_name, task.hidden_tests)
    # A different status or passed count means the replay is not the recorded experiment.
    if result.status != REPLAY_STATUS[status]:
        raise ValueError(f"{task.id}: replay status {result.status} != recorded {status}")
    if result.passed_count != recorded_passed:
        raise ValueError(f"{task.id}: replay passed {result.passed_count} != {recorded_passed}")
    return {
        "completion": row["completion"],
        "status": status,
        "hidden_fraction": float(metadata["hidden_fraction"]),
        "passed": recorded_passed,
        "total": len(task.hidden_tests),
        "reward": float(metadata["reward"]),
        # Actual values exist only when the candidate ran to completion inside Docker.
        "case_results": [{"actual": case.actual, "passed": case.passed} for case in result.cases],
    }


def internal_examples(
    tasks: Sequence[RepairTask],
    generations: list[dict[str, Any]],
    task_scores: dict[str, Any],
    replay: Replay,
) -> list[dict[str, Any]]:
    """Build every internal-test example with both systems' outputs and per-case results."""
    rows = _greedy_rows(generations, "test", INTERNAL_LABELS)
    recorded = {
        "base": task_scores["internal_test"]["base"],
        "trained": task_scores["internal_test"]["selected_train"],
    }
    examples = []
    for task in tasks_for_split(tasks, "test"):
        systems = {}
        for system in INTERNAL_LABELS:
            row = rows[system][task.id]
            # The generation log and the paired-score evidence must agree before replay.
            if not math.isclose(
                float(row["metadata"]["hidden_fraction"]), float(recorded[system][task.id])
            ):
                raise ValueError(f"{task.id}: generation log disagrees with task-scores.json")
            systems[system] = replay_internal_completion(task, row, replay)
        examples.append(
            {
                "task_id": task.id,
                "family": task.family,
                "difficulty": task.difficulty,
                "function_name": task.function_name,
                "specification": task.specification,
                "buggy_code": task.buggy_code,
                "public_tests": [_case_record(case) for case in task.public_tests],
                "hidden_tests": [_case_record(case) for case in task.hidden_tests],
                "systems": systems,
            }
        )
    return examples


def _generated_body(candidate_source: str, prefix: str) -> str:
    """Return the model-generated function body that follows the benchmark prefix."""
    # Candidate assembly is `imports + prefix.rstrip() + body`, so the body follows the prefix.
    anchor = prefix.rstrip()
    position = candidate_source.find(anchor)
    if position < 0:
        raise ValueError("candidate source does not contain the benchmark prompt prefix")
    return candidate_source[position + len(anchor) :]


def external_examples(
    generations: list[dict[str, Any]],
    task_scores: dict[str, Any],
    rows_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build every HumanEvalFix task whose pass/fail outcome changed after training."""
    changes = task_scores["external_humanevalfix"]["selected_minus_base"]
    changed = [(task, "improved") for task in changes["improved"]] + [
        (task, "regressed") for task in changes["regressed"]
    ]
    indexed = _greedy_rows(generations, "external_test", EXTERNAL_LABELS)
    examples = []
    for task_id, change in changed:
        dataset_row = rows_by_id[task_id]
        prefix = str(dataset_row["prompt"])
        systems = {}
        for system in EXTERNAL_LABELS:
            metadata = indexed[system][task_id]["metadata"]
            systems[system] = {
                "generated_body": _generated_body(str(metadata["candidate_source"]), prefix),
                "status": metadata["status"],
                "passed": bool(metadata["passed"]),
                "error_type": metadata.get("error_type"),
            }
        examples.append(
            {
                "task_id": task_id,
                "change": change,
                "entry_point": dataset_row["entry_point"],
                "bug_type": dataset_row["bug_type"],
                "failure_symptoms": dataset_row["failure_symptoms"],
                "buggy_source": prefix + str(dataset_row["buggy_solution"]),
                "canonical_body": dataset_row["canonical_solution"],
                "systems": systems,
            }
        )
    return examples


def external_timing(directory: Path, run_summary: dict[str, Any]) -> dict[str, Any]:
    """Read HumanEvalFix wall time and peak memory from manifest-verified evaluation files."""
    systems: dict[str, Any] = {}
    for system, label in EXTERNAL_LABELS.items():
        relative = f"logs/{REFERENCE_RUN_ID}/external-evaluation-{label}.json"
        path = directory / f"external-evaluation-{label}.json"
        # Each file must be byte-identical to the one hashed into the published run summary.
        digest = sha256_file(path)
        if digest != recorded_digest(run_summary, relative):
            raise ValueError(f"{relative} SHA-256 differs from run-summary.json")
        summary = load_json(path)["summary"]
        systems[system] = {
            "source": relative,
            "source_sha256": digest,
            "duration_seconds": summary["duration_seconds"],
            "peak_vram_bytes": summary["peak_vram_bytes"],
        }
    return {"schema_version": 1, "run_id": REFERENCE_RUN_ID, "external_humanevalfix": systems}


def load_humanevalpack_rows() -> dict[str, dict[str, Any]]:
    """Load the pinned HumanEvalPack Python rows (CPU, network on first use) by task ID."""
    # Local import keeps the stdlib-only report tests free of the datasets dependency.
    from datasets import load_dataset  # type: ignore[import-untyped]

    from minibug_rl.external_eval import (
        DATASET_CONFIG,
        DATASET_ID,
        DATASET_REVISION,
        DATASET_SPLIT,
    )

    # The immutable revision is the same one the reference evaluation used.
    dataset = load_dataset(
        DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT, revision=DATASET_REVISION
    )
    return {str(row["task_id"]): dict(row) for row in dataset}


def run_extract(image: str, *, run_directory: Path | None = None) -> dict[str, Path]:
    """Write training-curve, examples, and evaluation-timing evidence from the raw logs."""
    from minibug_rl.external_eval import DATASET_ID, DATASET_REVISION
    from minibug_rl.reporting.evidence import write_json

    directory = run_directory or REPOSITORY / "logs" / REFERENCE_RUN_ID
    run_summary = load_json(EVIDENCE_DIRECTORY / "run-summary.json")
    task_scores = load_json(EVIDENCE_DIRECTORY / "task-scores.json")
    # The raw metric log must be byte-identical to the one summarized at publication.
    metrics_path = directory / "metrics.jsonl"
    metrics_sha256 = sha256_file(metrics_path)
    expected = recorded_digest(run_summary, f"logs/{REFERENCE_RUN_ID}/metrics.jsonl")
    if metrics_sha256 != expected:
        raise ValueError("metrics.jsonl SHA-256 differs from run-summary.json")
    curve = training_curve(read_jsonl(metrics_path), run_summary["training"]["main"], expected)
    # `generations.jsonl` has no recorded digest, so its digest is recorded here instead.
    generations_path = directory / "generations.jsonl"
    generations = read_jsonl(generations_path)
    tasks = load_tasks(REPOSITORY / "data" / "minibug_tasks.json")

    # Replays use the immutable image ID, never a mutable tag, exactly like reward calls.
    def replay(code: str, function_name: str, cases: Sequence[Any]) -> SandboxResult:
        return run_candidate(code, function_name, cases, image=image)

    examples = {
        "schema_version": 1,
        "run_id": REFERENCE_RUN_ID,
        "source": f"logs/{REFERENCE_RUN_ID}/generations.jsonl",
        "source_sha256": sha256_file(generations_path),
        "replay_sandbox_image_id": image,
        "replay_rule": (
            "Every internal-test greedy completion was re-run in a fresh Docker container; "
            "extraction stops unless the replay reproduces the recorded status and passed count."
        ),
        "hidden_tests_note": (
            "Hidden cases are public in data/minibug_tasks.json for evaluation transparency; "
            "they never appeared in any model prompt."
        ),
        "humanevalpack": {
            "dataset": DATASET_ID,
            "revision": DATASET_REVISION,
            "license": "MIT",
        },
        "internal_test": internal_examples(tasks, generations, task_scores, replay),
        "external_changed": external_examples(generations, task_scores, load_humanevalpack_rows()),
    }
    outputs = {
        "training_curve": EVIDENCE_DIRECTORY / "training-curve.json",
        "examples": EVIDENCE_DIRECTORY / "examples.json",
        "timing": EVIDENCE_DIRECTORY / "evaluation-timing.json",
    }
    write_json(outputs["training_curve"], curve)
    write_json(outputs["examples"], examples)
    write_json(outputs["timing"], external_timing(directory, run_summary))
    return outputs
