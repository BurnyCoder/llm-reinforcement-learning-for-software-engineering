"""Global context: build the data file behind the interactive GitHub Pages explorer.

`site/index.html` is a static page that fetches `site/data.json`. This module derives that
JSON only from `Evidence`, so the interactive charts show exactly the numbers in the
README, the paper, and `reports/evidence/`. Key order is fixed, so `--check` can detect drift.

Sources:
- https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages
- https://docs.python.org/3.12/library/dataclasses.html#dataclasses.asdict
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from minibug_rl.parser import parse_candidate
from minibug_rl.reporting.blocks import STATUS_LABELS, select_internal_examples, takeaways
from minibug_rl.reporting.evidence import REPOSITORY, Evidence, interval_rows
from minibug_rl.reporting.glossary import GLOSSARY

# The published data file read by `site/index.html`.
SITE_DATA = REPOSITORY / "site" / "data.json"
# Fields of each training step that the site plots.
TRAINING_FIELDS = (
    "step",
    "reward",
    "reward_std",
    "frac_reward_zero_std",
    "completion_mean_length",
    "completion_clipped_ratio",
    "loss",
)


def _executed_code(completion: str, function_name: str) -> str:
    """Return the code the reward path executed, or the raw output when it was invalid."""
    parsed = parse_candidate(completion, function_name)
    return parsed.code if parsed.valid else completion


def _internal_examples(evidence: Evidence) -> list[dict[str, Any]]:
    """Attach display-ready executed code to every internal-test example."""
    if evidence.examples is None:
        raise RuntimeError("Run `uv run minibug-report extract` before building the site data")
    examples = []
    for item in evidence.examples["internal_test"]:
        systems = {
            name: {
                **output,
                "executed_code": _executed_code(output["completion"], item["function_name"]),
            }
            for name, output in item["systems"].items()
        }
        examples.append({**item, "systems": systems})
    return examples


def site_data(evidence: Evidence) -> dict[str, Any]:
    """Assemble every dataset the interactive explorer renders."""
    if evidence.training_curve is None:
        raise RuntimeError("Run `uv run minibug-report extract` before building the site data")
    works, fails = takeaways(evidence)
    splits: dict[str, dict[str, dict[str, float]]] = {}
    for split in ("validation", "test"):
        systems = ["base", "trained", *(["smoke"] if split == "validation" else [])]
        if evidence.control is not None:
            systems.append("control")
        splits[split] = {system: evidence.task_map(split, system) for system in systems}
    improved, regressed = select_internal_examples(evidence.task_scores)
    return {
        "generated_by": "uv run minibug-report build (from reports/evidence/*.json)",
        "run_id": evidence.run_summary["run"]["id"],
        "takeaways": {"works": works, "not_shown": fails},
        "counts": {
            "validation_tasks": evidence.validation_tasks,
            "test_tasks": evidence.test_tasks,
            "test_candidates": evidence.test_candidates,
            "external_tasks": evidence.external_tasks,
        },
        "systems": [asdict(system) for system in evidence.systems()],
        "intervals": [
            {"group": group, "label": label, "difference": d, "lower": lo, "upper": hi}
            for group, label, d, lo, hi in interval_rows(evidence)
        ],
        "tasks": splits,
        "status_labels": STATUS_LABELS,
        "status_counts": evidence.status_counts(),
        "training": [
            {field: step[field] for field in TRAINING_FIELDS}
            for step in evidence.training_curve["steps"]
        ],
        "reward_windows": evidence.run_summary["training"]["main"]["reward_window_means"],
        "examples": {
            "default_internal": [improved, regressed],
            "internal": _internal_examples(evidence),
            "external": evidence.examples["external_changed"] if evidence.examples else [],
        },
        "control": None
        if evidence.control is None
        else {
            "summary": evidence.control["summary"],
            "hypotheses": evidence.control["hypotheses"],
        },
        "glossary": [asdict(entry) for entry in GLOSSARY],
    }


def render_site_data(evidence: Evidence) -> str:
    """Serialize the site dataset deterministically."""
    return json.dumps(site_data(evidence), indent=1, ensure_ascii=False) + "\n"
