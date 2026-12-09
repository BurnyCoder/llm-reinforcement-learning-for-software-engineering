"""Global context: run the preregistered unchanged-buggy-code control (experiment 005).

The control policy returns every task's original bug unchanged. It measures how much
hidden-test credit a "do nothing" policy earns, so the base and trained models' partial
credit can be read against a floor. The protocol is fixed in
`reports/experiments/005-unchanged-bug-control.md`; this module implements it without
new scoring logic:

* internal tasks reuse `reward.score_completion` with the shared `DockerSandbox`;
* HumanEvalFix reuses `external_eval.load_humanevalfix`, `build_python_candidate`, and
  `DockerPythonTestSandbox` under the same 3-second deadline;
* intervals reuse `metrics.paired_bootstrap_interval` (10,000 resamples, seed 42).

No model is loaded, nothing is generated, and the process refuses to run with a visible GPU.

Sources:
- https://docs.docker.com/reference/cli/docker/container/run/
- https://huggingface.co/datasets/bigcode/humanevalpack/blob/9a41762f73a8cb23bb5811b73d5aab164efcf378/README.md
- https://docs.python.org/3.12/library/subprocess.html
"""

from __future__ import annotations

import os
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

from minibug_rl.metrics import paired_bootstrap_interval
from minibug_rl.reporting.evidence import (
    CONTROL_FILE,
    EVIDENCE_DIRECTORY,
    REPOSITORY,
    Evidence,
    sha256_file,
    write_json,
)

# The preregistration that fixed this protocol before any control outcome existed.
PREREGISTRATION = "reports/experiments/005-unchanged-bug-control.md"
# Internal splits are reported separately; validation and test carry the primary metric.
INTERNAL_SPLITS = ("train", "validation", "test")
# Placeholder prompt text written to the generation log because no model was queried.
NO_PROMPT = "(no prompt: unchanged-buggy-code control; no model was loaded or queried)"


@dataclass(frozen=True)
class InternalOutcome:
    """Store one internal control candidate's reward-path result."""

    # Task ID and split connect the outcome to paired model scores.
    task_id: str
    split: str
    # Reward-path status: success, runtime_error, timeout, invalid_structure, policy_violation.
    status: str
    # Hidden cases passed and evaluated for this task.
    passed: int
    total: int
    # The training reward the unchanged bug would have received.
    reward: float

    @property
    def hidden_fraction(self) -> float:
        """Return the fraction of hidden cases passed (0 when no case completed)."""
        return self.passed / self.total if self.total else 0.0

    @property
    def solved(self) -> bool:
        """Return whether every hidden case passed."""
        return self.total > 0 and self.passed == self.total


@dataclass(frozen=True)
class ExternalOutcome:
    """Store one HumanEvalFix control candidate's assertion-runner result."""

    # Benchmark task ID such as `Python/0`.
    task_id: str
    # Runner status: passed, failed, or timeout.
    status: str
    # Exception class reported by the isolated runner, when any.
    error_type: str | None
    # Whether BigCode stop-word postprocessing changed the buggy body before execution.
    postprocessing_changed_body: bool

    @property
    def passed(self) -> bool:
        """Return whether every benchmark assertion passed."""
        return self.status == "passed"


def require_cpu_only() -> None:
    """Refuse to run unless CUDA devices are hidden from this process."""
    # An empty CUDA_VISIBLE_DEVICES hides every GPU from CUDA-aware libraries.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' so the CPU-only control cannot use a GPU")


def docker_server_version() -> str:
    """Return the Docker Engine version that executed the control containers."""
    # The Go template prints only the server version string.
    return subprocess.run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()


def git_identity() -> dict[str, Any]:
    """Return the source commit and whether the working tree had uncommitted changes."""

    # Both Git commands are read-only and run from the repository root.
    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], check=True, capture_output=True, text=True, cwd=REPOSITORY
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def summarize_internal(outcomes: Sequence[InternalOutcome], split: str) -> dict[str, Any]:
    """Aggregate one internal split with the same macro-mean definition as experiment 004."""
    selected = [outcome for outcome in outcomes if outcome.split == split]
    if not selected:
        raise ValueError(f"no control outcomes for split {split}")
    return {
        "tasks": len(selected),
        "full_solves": sum(outcome.solved for outcome in selected),
        "mean_hidden_fraction": mean(outcome.hidden_fraction for outcome in selected),
        "mean_reward": mean(outcome.reward for outcome in selected),
        "status_counts": dict(sorted(Counter(outcome.status for outcome in selected).items())),
    }


def summarize_external(outcomes: Sequence[ExternalOutcome]) -> dict[str, Any]:
    """Aggregate HumanEvalFix pass@1 and status counts for the control."""
    if not outcomes:
        raise ValueError("no external control outcomes")
    statuses = Counter(outcome.status for outcome in outcomes)
    return {
        "tasks": len(outcomes),
        "passed": statuses.get("passed", 0),
        "failed": statuses.get("failed", 0),
        "timeouts": statuses.get("timeout", 0),
        "pass_at_1": statuses.get("passed", 0) / len(outcomes),
        "postprocessing_changed_bodies": sum(
            outcome.postprocessing_changed_body for outcome in outcomes
        ),
        "error_types": dict(
            sorted(Counter(outcome.error_type or "none" for outcome in outcomes).items())
        ),
    }


def analyze(
    internal: Sequence[InternalOutcome],
    external: Sequence[ExternalOutcome],
    evidence: Evidence,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Apply the preregistered analysis: summaries, paired intervals, and hypothesis checks."""
    scores: dict[str, dict[str, float]] = {
        split: {o.task_id: o.hidden_fraction for o in internal if o.split == split}
        for split in INTERNAL_SPLITS
    }
    scores["external"] = {outcome.task_id: float(outcome.passed) for outcome in external}
    summary: dict[str, Any] = {
        split: summarize_internal(internal, split) for split in INTERNAL_SPLITS
    }
    summary["external"] = summarize_external(external)
    # Paired model-minus-control intervals use the run's exact bootstrap estimator and seed.
    intervals = {
        split: {
            system: paired_bootstrap_interval(
                scores[split], evidence.task_map(split, system), samples=samples, seed=seed
            )
            for system in ("base", "trained")
        }
        for split in ("validation", "test", "external")
    }
    total_solves = sum(summary[split]["full_solves"] for split in INTERNAL_SPLITS)
    hypotheses = {
        "H1_no_free_solves": {
            "holds": total_solves == 0 and summary["external"]["passed"] == 0,
            "internal_full_solves": total_solves,
            "external_passed": summary["external"]["passed"],
        },
        "H2_nonzero_partial_floor": {
            split: {
                "holds": summary[split]["mean_hidden_fraction"] > 0,
                "mean_hidden_fraction": summary[split]["mean_hidden_fraction"],
            }
            for split in ("validation", "test")
        },
        "model_minus_control_interval_above_zero": {
            split: {system: entry["lower_95"] > 0 for system, entry in by_system.items()}
            for split, by_system in intervals.items()
        },
    }
    return {
        "scores": scores,
        "summary": summary,
        "paired_intervals": intervals,
        "hypotheses": hypotheses,
    }


def run_internal(
    image: str,
    log_candidate: Callable[[str, str, str, dict[str, Any]], None],
) -> list[InternalOutcome]:
    """Score every curriculum task's unchanged bug through the training reward path."""
    from minibug_rl.reward import score_completion
    from minibug_rl.sandbox import DockerSandbox
    from minibug_rl.task_data import load_tasks

    executor = DockerSandbox(image=image)
    outcomes = []
    for task in load_tasks(REPOSITORY / "data" / "minibug_tasks.json"):
        # Same parser, same container policy, same host comparison as every training reward.
        breakdown = score_completion(
            task.buggy_code, task.function_name, task.hidden_tests, executor
        )
        outcome = InternalOutcome(
            task_id=task.id,
            split=task.split,
            status=breakdown.status,
            passed=breakdown.passed,
            total=len(task.hidden_tests),
            reward=breakdown.total,
        )
        log_candidate(
            task.id, task.split, task.buggy_code, {**vars(outcome), "error": breakdown.error}
        )
        outcomes.append(outcome)
    return outcomes


def unchanged_buggy_body(task: Any) -> str:
    """Return the buggy suffix that `build_python_candidate` turns back into the buggy program.

    BigCode right-strips the prompt before appending a generation, so the suffix must start
    right after the stripped prefix (keeping the prompt's final newline). Slicing after the
    unstripped prefix glued the first body line onto the docstring in the aborted first run.
    """
    return str(task.buggy_source[len(task.completion_prefix.rstrip()) :])


def run_external(
    image: str,
    log_candidate: Callable[[str, str, str, dict[str, Any]], None],
) -> list[ExternalOutcome]:
    """Run every HumanEvalFix buggy solution through the frozen assertion protocol."""
    from minibug_rl.external_eval import (
        build_python_candidate,
        load_humanevalfix,
        postprocess_python_completion,
    )
    from minibug_rl.external_sandbox import DockerPythonTestSandbox

    executor = DockerPythonTestSandbox(image=image)
    outcomes = []
    for task in load_humanevalfix():
        # Reassembly through the frozen BigCode path must reproduce the dataset's buggy program.
        buggy_body = unchanged_buggy_body(task)
        candidate = build_python_candidate(task, buggy_body)
        execution = executor.execute(task.tests, candidate)
        # Infrastructure failures invalidate the experiment rather than counting as failures.
        if execution.status == "infrastructure_error":
            raise RuntimeError(f"{task.id}: sandbox infrastructure failed: {execution.error}")
        outcome = ExternalOutcome(
            task_id=task.id,
            status=execution.status,
            error_type=execution.error_type,
            postprocessing_changed_body=postprocess_python_completion(buggy_body)
            != buggy_body.rstrip(),
        )
        log_candidate(task.id, task.split, candidate, {**vars(outcome), "error": execution.error})
        outcomes.append(outcome)
    return outcomes


def run_control(image: str) -> dict[str, Any]:
    """Execute experiment 005 end to end and write `control-unchanged-bug.json`."""
    from minibug_rl.external_eval import DATASET_REVISION
    from minibug_rl.run_logging import RunLogger, utc_timestamp

    require_cpu_only()
    evidence = Evidence.load()
    identity = evidence.run_summary["identity"]
    # The curriculum and manifest must be the exact bytes the reference run used.
    hashes = {
        "curriculum_sha256": sha256_file(REPOSITORY / "data" / "minibug_tasks.json"),
        "split_manifest_sha256": sha256_file(REPOSITORY / "data" / "split_manifest.json"),
    }
    for name, digest in hashes.items():
        if digest != identity[name]:
            raise RuntimeError(f"{name} differs from the reference run identity")
    run_id = f"{utc_timestamp()}-unchanged-bug-control"
    with RunLogger.create(REPOSITORY / "logs", run_id=run_id) as logger:
        logger.message("control_start", "Unchanged-buggy-code control started.", image=image)

        # Each candidate is persisted completely before its outcome, like model generations.
        def log_candidate(task_id: str, split: str, source: str, outcome: dict[str, Any]) -> None:
            generation_id = logger.generation(
                task_id=task_id,
                split=split,
                prompt=NO_PROMPT,
                completion=source,
                metadata={"control": "unchanged-buggy-code"},
            )
            logger.generation_outcome(
                generation_id=generation_id, task_id=task_id, split=split, metadata=outcome
            )

        internal = run_internal(image, log_candidate)
        external = run_external(image, log_candidate)
        training = evidence.config["training"]
        analysis = analyze(
            internal,
            external,
            evidence,
            samples=int(evidence.config["evaluation"]["bootstrap_samples"]),
            seed=int(training["seed"]),
        )
        result = {
            "schema_version": 1,
            "experiment": "005-unchanged-bug-control",
            "classification": "post-hoc control; no model, no GPU",
            "preregistration": PREREGISTRATION,
            "recorded_at_utc": utc_timestamp(),
            "log_directory": f"logs/{run_id}",
            "source": git_identity(),
            "environment": {
                "sandbox_image_id": image,
                "docker_server": docker_server_version(),
                "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "humanevalpack_revision": DATASET_REVISION,
                **hashes,
            },
            "deviations": [
                "Recorded reference image sha256:a869cd1d… was no longer present; the runner was "
                "rebuilt from sandbox/, which differs from producing commit 7027bc5 only in comments.",
                "Docker Engine differs from the reference run's recorded 29.4.1.",
                "The preregistered external slice buggy_source[len(completion_prefix):] dropped "
                "the newline that BigCode's right-stripped prefix needs, so 140 of the first 143 "
                "HumanEvalFix candidates were SyntaxErrors. That first execution "
                "(logs/20261208T235034Z-unchanged-bug-control) was stopped and kept as "
                "diagnostic evidence; this run slices after completion_prefix.rstrip(), which "
                "reassembles exactly the dataset's buggy program.",
            ],
            "records": {
                "internal": [{**vars(o), "hidden_fraction": o.hidden_fraction} for o in internal],
                "external": [vars(o) for o in external],
            },
            **analysis,
        }
        logger.write_json("control-result.json", result)
        logger.message("control_complete", "Unchanged-buggy-code control finished.")
    write_json(EVIDENCE_DIRECTORY / CONTROL_FILE, result)
    return result
