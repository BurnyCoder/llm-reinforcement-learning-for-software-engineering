"""Global context: `minibug-report`, the one command that regenerates every public number.

Subcommands:

* `extract`  — CPU + Docker: build tracked training-curve and example evidence from the
  reference run's untracked raw logs (needs `logs/20260904T021845Z-minibug-rl-main/`).
* `control`  — CPU + Docker: run preregistered experiment 005 (unchanged-buggy-code control).
* `build`    — CPU only: regenerate README blocks, paper macros, site data, and all figures.
  `build --check` regenerates the text outputs in memory and fails on any drift.

GPU use is impossible by construction: Docker-using commands hide CUDA devices before any
import that could touch them, and no command loads a model.

Source: https://docs.python.org/3.12/library/argparse.html#sub-commands
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from minibug_rl.reporting.evidence import REPOSITORY, Evidence

# Text outputs that `build` writes and `build --check` verifies.
README = REPOSITORY / "README.md"
PAPER_MACROS = REPOSITORY / "paper" / "generated-results.tex"
CONTROL_RECORD = REPOSITORY / "reports" / "experiments" / "005-unchanged-bug-control.md"


def build_parser() -> argparse.ArgumentParser:
    """Declare the reporting subcommands."""
    parser = argparse.ArgumentParser(
        prog="minibug-report",
        description="Regenerate MiniBug-RL evidence, tables, figures, and site data on CPU.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("extract", "extract training-curve and example evidence from raw run logs"),
        ("control", "run the preregistered unchanged-buggy-code control (experiment 005)"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--image", default="minibug-rl-sandbox:local", help="local image tag")
        command.add_argument(
            "--no-build", action="store_true", help="reuse the existing tag instead of rebuilding"
        )
    build = commands.add_parser("build", help="regenerate README blocks, macros, site, figures")
    build.add_argument("--check", action="store_true", help="fail if text outputs are stale")
    build.add_argument("--no-figures", action="store_true", help="skip Matplotlib rendering")
    return parser


def _text_outputs(evidence: Evidence) -> dict[Path, str]:
    """Render every generated text file in memory."""
    from minibug_rl.reporting.blocks import (
        RECORD_BLOCKS,
        paper_macros,
        render_blocks,
        render_readme,
    )
    from minibug_rl.reporting.site import SITE_DATA, render_site_data

    return {
        README: render_readme(README.read_text(encoding="utf-8"), evidence),
        PAPER_MACROS: paper_macros(evidence),
        CONTROL_RECORD: render_blocks(
            CONTROL_RECORD.read_text(encoding="utf-8"), evidence, RECORD_BLOCKS
        ),
        SITE_DATA: render_site_data(evidence),
    }


def run_build(*, check: bool, figures: bool) -> int:
    """Regenerate (or verify) all text outputs, then render figures."""
    evidence = Evidence.load()
    outputs = _text_outputs(evidence)
    if check:
        stale = [
            path
            for path, text in outputs.items()
            if not path.exists() or path.read_text(encoding="utf-8") != text
        ]
        for path in stale:
            print(f"stale: {path.relative_to(REPOSITORY)}", file=sys.stderr)
        return 1 if stale else 0
    for path, text in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.relative_to(REPOSITORY)}")
    if figures:
        from minibug_rl.reporting.figures import build_figures

        for path in build_figures(evidence):
            print(f"wrote {path.relative_to(REPOSITORY)}")
    return 0


def _docker_image(tag: str, *, build: bool) -> str:
    """Optionally rebuild the runner image, then return its immutable ID."""
    from minibug_rl.sandbox import build_sandbox_image, resolve_image_id

    if build:
        build_sandbox_image(REPOSITORY / "sandbox", image=tag)
    return resolve_image_id(tag)


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch one reporting subcommand."""
    arguments = build_parser().parse_args(argv)
    if arguments.command == "build":
        return run_build(check=arguments.check, figures=not arguments.no_figures)
    # Hide every GPU before any library that could initialize CUDA is imported.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    image = _docker_image(arguments.image, build=not arguments.no_build)
    print(f"sandbox image: {image}")
    if arguments.command == "extract":
        from minibug_rl.reporting.extract import run_extract

        for path in run_extract(image).values():
            print(f"wrote {path.relative_to(REPOSITORY)}")
        return 0
    from minibug_rl.reporting.control import run_control

    result = run_control(image)
    print(f"wrote reports/evidence/control-unchanged-bug.json ({result['log_directory']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
