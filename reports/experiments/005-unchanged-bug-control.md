# Experiment 005: unchanged-buggy-code control

**Classification:** post-hoc, no-training control added after experiments 002–004 were complete and published

**Compute:** CPU and Docker only; no GPU, no model loading, no generation

**Status:** preregistered before any control outcome existed; results are appended below the preregistration without editing it

## Why this control exists

Experiment 004 compared the selected 100-step adapter only with the untouched base model. That comparison cannot say how much of either model's *partial* hidden-test credit is above what a policy earns by doing nothing. The reported internal metric, mean greedy hidden-test fraction, gives partial credit per passed hidden case. A buggy function may still pass some hidden cases, so a "do-nothing" policy that returns the buggy function unchanged can earn a non-zero score. This control measures that floor.

The control cannot influence any model decision: checkpoint 100, the 100-step budget, and every published artifact were fixed in experiments 003–004 (see [`run-summary.json`](../evidence/run-summary.json)). It is therefore labelled post-hoc and is reported regardless of outcome.

## Protocol (fixed before execution)

**Control policy.** For every task, the candidate is the task's original buggy source, unchanged. No model is loaded and no text is generated.

**Internal MiniBug tasks.** All 60 curriculum tasks are scored, and analysis splits are reported separately as train (36), validation (12), and internal test (12). Each candidate goes through the exact training/evaluation reward path, `reward.score_completion(task.buggy_code, task.function_name, task.hidden_tests, DockerSandbox(image=<resolved image ID>))`. That path runs the AST and policy parser, a fresh resource-limited Docker container, and a host-side comparison against hidden expected values. Each task has one deterministic record (mode `greedy`, sample index 0). There are no sampled records, so observed sampled success@4 is not defined for this control.

**External HumanEvalFix tasks.** All 164 Python tasks are loaded from `bigcode/humanevalpack` at pinned revision `9a41762f73a8cb23bb5811b73d5aab164efcf378` through `external_eval.load_humanevalfix()`. The candidate body is the dataset's buggy body (`task.buggy_source` minus `task.completion_prefix`). It is assembled through the same `build_python_candidate` function used for model outputs, and run with `DockerPythonTestSandbox` under the same 3-second deadline. The number of tasks whose buggy body is changed by the BigCode stop-word postprocessing is recorded as a diagnostic.

**Environment.** The curriculum and split-manifest SHA-256 must equal the recorded identities (`f5049138…`, `9e30a088…`) or the run stops. The sandbox image is rebuilt from the current `sandbox/` directory and its resolved image ID is recorded and passed to every call. The process runs with `CUDA_VISIBLE_DEVICES` set to an empty string. Every request summary and outcome is written to a timestamped run directory, `logs/<UTC>-unchanged-bug-control/`. Docker infrastructure or protocol failures stop the run; they are never scored.

**Comparators.** These are the recorded per-task greedy scores of the base model and the selected 100-step adapter in [`task-scores.json`](../evidence/task-scores.json) (validation: `base`, `train`; internal test: `base`, `selected_train`; HumanEvalFix: `base`, `selected_train`).

## Hypotheses

- **H1 (no free solves):** the unchanged buggy code fully solves 0 tasks on every internal split and passes 0 of 164 HumanEvalFix tasks. For internal tasks this is expected by construction, because the prepare-phase canary required every authored bug to fail at least one hidden case. For HumanEvalFix, each buggy solution is constructed to fail its tests.
- **H2 (non-zero partial floor):** the unchanged buggy code's mean greedy hidden-test fraction is strictly above 0 on both validation and internal test.

## Primary metric and analysis plan

- **Primary metric:** mean greedy hidden-test fraction (macro mean over tasks) on validation and on the internal test.
- **Primary comparisons:** paired per-task differences *model − control* for base and for the selected adapter on each split. Each uses a 95% interval from `metrics.paired_bootstrap_interval` with 10,000 resamples and seed 42, the same estimator as experiment 004.
- **Secondary metrics:** greedy full solves per split; status counts; the mean training reward the control would receive (`pass_fraction + solve_bonus + structure_reward + penalties`); HumanEvalFix pass@1 with paired *model − control* intervals from the same estimator.
- No other comparisons are planned. Any additional analysis will be labelled exploratory.

## Falsification and interpretation rules

- Any full solve, internal or external, falsifies H1 and is reported as a curriculum or benchmark defect.
- A control hidden fraction of exactly 0 on a split falsifies H2 for that split.
- If a paired *model − control* interval lies entirely above 0, that model shows measurable repair above doing nothing on that split. If it includes 0, the run cannot distinguish that model from doing nothing on the primary metric. Either way, the interval is reported as computed.

## Known deviations from the producing run

- The recorded sandbox image `sha256:a869cd1dffb8c87afad1bb1302106cb9f5cb580641c7391bb73f4ab077f140d9` is no longer present locally. Since producing commit `7027bc5`, the files under `sandbox/` and the Docker transport differ only in comments, so the rebuilt image is functionally the same runner with a different ID.
- The local Docker Engine is 29.9.3; the producing run recorded 29.4.1.
- The control is post-hoc and was not part of the producing commit's protocol.

## Results (appended after execution; the preregistration above is unchanged)

**Executions.** The first execution (`logs/20261208T235034Z-unchanged-bug-control`) was stopped after 143 of 164 HumanEvalFix candidates. The preregistered external slice, `buggy_source[len(completion_prefix):]`, dropped the newline that `build_python_candidate` needs: following BigCode, that function right-strips the prompt before appending a body, so the first buggy line was glued onto the docstring's closing quotes and 140 of the 143 candidates were `SyntaxError`s. Those outcomes measured the harness defect, not the benchmark, so they are kept only as diagnostic evidence. The fix slices after `completion_prefix.rstrip()`, and a unit test proves the reassembled candidate equals the dataset's buggy program (`tests/test_reporting.py`). The rerun below used the identical internal path, the same image, and a clean source commit. One internal difference between the two executions is disclosed: in the aborted run, `train_title_words_029` timed out at the 3-second host deadline while the machine was also rendering figures; in the rerun it completed. This affects only a train-split task, not a hypothesis, but it shows that a 3-second wall-clock deadline is load-sensitive.

<!-- generated:control-results:start -->
<!-- Generated by `uv run minibug-report build` from reports/evidence/. Edit src/minibug_rl/reporting/blocks.py, not this block. -->

| Split | Tasks | Full solves | Mean hidden fraction | Mean reward | Statuses |
|---|---:|---:|---:|---:|---|
| train | 36 | 0 | 0.3819 | 0.4819 | ran 36 |
| validation | 12 | 0 | 0.4583 | 0.5583 | ran 12 |
| test | 12 | 0 | 0.4833 | 0.5833 | ran 12 |

HumanEvalFix: 0/164 passed (pass@1 0.0000), 3 timeouts; error types: AssertionError 155, IndexError 2, Timeout 3, TypeError 1, ValueError 1, ZeroDivisionError 2. BigCode stop-word postprocessing changed 0 buggy bodies.

- **H1 (no free solves):** **supported**: 0 internal full solves and 0 HumanEvalFix passes.
- **H2 (non-zero partial floor, validation):** **supported**: mean hidden fraction 0.4583.
- **H2 (non-zero partial floor, test):** **supported**: mean hidden fraction 0.4833.

Paired model − control differences (10,000 percentile-bootstrap resamples, seed 42):

| Metric | Unchanged buggy code | Base − control [95%] | 100-step − control [95%] |
|---|---:|---:|---:|
| Validation mean hidden fraction (12 tasks) | 0.4583 | +0.3125 [0.1042, 0.5208] | +0.3750 [0.1875, 0.5625] |
| Internal-test mean hidden fraction (12 tasks) | 0.4833 | +0.1250 [−0.0625, 0.3125] | +0.1208 [−0.1292, 0.3500] |
| HumanEvalFix pass@1 (164 tasks) | 0.0000 | +0.2256 [0.1646, 0.2927] | +0.2317 [0.1707, 0.2988] |
| Full solves by unchanged bug (all 60 internal tasks; HumanEvalFix) | 0; 0 | — | — |

**Execution identity.** Source commit `ef6becc57ec8fb84e1e06da94d82bda9a7e4c481` (working tree clean); sandbox image `sha256:b33cfa6f2586b735d2727e8dcf38e88603d8761638d9700272587426efb49f22`; Docker Engine 29.9.3; `CUDA_VISIBLE_DEVICES=''`; HumanEvalPack revision `9a41762f73a8cb23bb5811b73d5aab164efcf378`; raw log `logs/20261208T235548Z-unchanged-bug-control` (not distributed).

**Recorded deviations.**

- Recorded reference image sha256:a869cd1d… was no longer present; the runner was rebuilt from sandbox/, which differs from producing commit 7027bc5 only in comments.
- Docker Engine differs from the reference run's recorded 29.4.1.
- The preregistered external slice buggy_source[len(completion_prefix):] dropped the newline that BigCode's right-stripped prefix needs, so 140 of the first 143 HumanEvalFix candidates were SyntaxErrors. That first execution (logs/20261208T235034Z-unchanged-bug-control) was stopped and kept as diagnostic evidence; this run slices after completion_prefix.rstrip(), which reassembles exactly the dataset's buggy program.

<!-- generated:control-results:end -->

**Interpretation.** Both hypotheses are supported: no task is solved by leaving the bug in place, and unrepaired code still earns substantial partial hidden-test credit, because most authored bugs break only some hidden cases. That floor changes how experiment 004 reads. On validation, both models' mean hidden fraction lies measurably above doing nothing. On the held-out internal test, neither the base model's nor the 100-step model's paired interval against the control excludes zero, so with 12 tasks this run cannot distinguish either model's *partial-credit* score from returning the bug unchanged. Full repairs are a different matter: the control solves none, while both models solve several tasks (greedy full solves in experiment 004). Full-solve counts were a secondary metric without a preregistered interval, so this contrast is descriptive. On HumanEvalFix, the control passes nothing, so both models' passes are, trivially, above the do-nothing floor.

**Consequence for reporting.** Mean hidden-test fraction mixes repair with credit for code that already worked on some inputs. Future records should report the control floor beside it, or use a floor-corrected metric such as full-solve rate or hidden cases newly passed relative to the buggy program; any such metric must be preregistered before use.
