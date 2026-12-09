"""Global context: the single glossary rendered into README.md and the GitHub Pages site.

Every jargon term used on public surfaces gets a plain-language explanation and an
expert explanation here, once, so the README table and the interactive site cannot drift.
Expert statements describe this repository's exact settings (see `training.py`,
`reward.py`, `sandbox.py`) and link to a primary source for the general concept.

Sources are the links stored in each entry.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GlossaryEntry:
    """Explain one term for a layperson and for a machine-learning practitioner."""

    # The term exactly as it appears in prose and tables.
    term: str
    # One or two sentences without jargon.
    layman: str
    # Precise definition including this repository's exact setting.
    expert: str
    # Primary source for the general concept (paper, official docs, or code).
    source: str


GLOSSARY: tuple[GlossaryEntry, ...] = (
    GlossaryEntry(
        "Reinforcement learning (RL)",
        "Learning by trial and error from a score, instead of copying worked answers.",
        "Optimizing a policy to maximize the expected reward of its own sampled outputs; here "
        "the reward is computed by executing generated code against hidden unit tests.",
        "http://incompleteideas.net/book/the-book-2nd.html",
    ),
    GlossaryEntry(
        "GRPO",
        "For each task the model writes 4 attempts; attempts that score above the group "
        "average become more likely, the rest less likely.",
        "Group Relative Policy Optimization: the advantage of each completion is its reward "
        "minus its group's mean, with no learned value model. This run uses TRL's `dr_grpo` "
        "loss, `scale_rewards='none'`, β = 0, and masks truncated completions.",
        "https://arxiv.org/abs/2402.03300",
    ),
    GlossaryEntry(
        "DR-GRPO",
        "A variant of GRPO that removes two length and difficulty biases from the update.",
        "Dr. GRPO normalizes the loss by a fixed generation budget instead of each "
        "completion's length and does not divide advantages by the group standard deviation.",
        "https://arxiv.org/abs/2503.20783",
    ),
    GlossaryEntry(
        "KL penalty β",
        "A leash that keeps the model close to its original behavior; this run uses no leash.",
        "Coefficient of the KL-divergence term to a frozen reference policy; β = 0 omits the "
        "term and the reference model entirely.",
        "https://huggingface.co/docs/trl/v1.12.0/en/grpo_trainer",
    ),
    GlossaryEntry(
        "LoRA",
        "Instead of changing all of the model's weights, train small add-on matrices "
        "(about 1.75% extra numbers) that nudge its behavior.",
        "Low-rank adaptation: each frozen linear weight W gets a trainable update (α/r)·BA "
        "with rank r = 16 and α = 32 on all linear layers, dropout 0.",
        "https://arxiv.org/abs/2106.09685",
    ),
    GlossaryEntry(
        "PEFT",
        "The Hugging Face library that adds LoRA to a model.",
        "Parameter-Efficient Fine-Tuning library; version 0.20.0 supplies `LoraConfig`, "
        "adapter saving/loading, and `merge_and_unload`.",
        "https://huggingface.co/docs/peft/v0.20.0/package_reference/lora",
    ),
    GlossaryEntry(
        "Adapter vs merged model",
        "The small add-on file versus a full model with the add-on already baked in.",
        "`adapter/` holds only the PEFT LoRA tensors; the repository root holds W + (α/r)·BA "
        "merged into the base weights so Transformers can load it directly.",
        "https://huggingface.co/docs/peft/v0.20.0/package_reference/lora",
    ),
    GlossaryEntry(
        "Reward",
        "The score each attempt receives during training.",
        "Hidden-test pass fraction + 1.0 full-solve bonus + 0.1 for one valid function; "
        "invalid structure −0.3, prohibited construct −1.0, runtime error or timeout "
        "0.1 − 0.25 = −0.15. Range −1.0 to 2.1.",
        "https://huggingface.co/docs/trl/v1.12.0/en/grpo_trainer",
    ),
    GlossaryEntry(
        "Public examples / hidden tests",
        "The model sees two example inputs with answers and is graded on four other secret "
        "ones it never sees.",
        "Each task has 2 public JSON cases in the prompt and 4 (one task: 5) hidden cases; "
        "hidden expected values never leave the host process, only call inputs enter Docker.",
        "https://arxiv.org/abs/2107.03374",
    ),
    GlossaryEntry(
        "Hidden-test fraction",
        "Partial credit: the share of a task's secret tests that an answer passes.",
        "Per task, passed/total hidden cases; reported as the macro mean over tasks (each task "
        "weighs equally), not a pooled ratio of assertions.",
        "https://arxiv.org/abs/2107.03374",
    ),
    GlossaryEntry(
        "Greedy vs sampled decoding",
        "Always picking the most likely next token versus rolling weighted dice.",
        "Greedy: `do_sample=False`, one deterministic candidate per task. Sampled: "
        "temperature 0.9, top-p 0.95, four candidates per task.",
        "https://github.com/huggingface/transformers/blob/v5.16.1/docs/source/en/generation_strategies.md",
    ),
    GlossaryEntry(
        "pass@1",
        "The share of tasks solved on the first and only try.",
        "Fraction of tasks whose single greedy candidate passes every test (n = 1).",
        "https://arxiv.org/abs/2107.03374",
    ),
    GlossaryEntry(
        "Observed sampled success@4",
        "The share of tasks where at least one of four random attempts fully worked.",
        "Empirical indicator over exactly four recorded draws per task; it is not the "
        "unbiased pass@k estimator of Chen et al. (2021), which needs n > k samples.",
        "https://arxiv.org/abs/2107.03374",
    ),
    GlossaryEntry(
        "Paired bootstrap 95% interval",
        "A range showing how much a difference could move by luck with so few tasks; if it "
        "includes 0, the run cannot tell whether the difference is real.",
        "Resample per-task after-minus-before differences with replacement 10,000 times "
        "(`random.Random(42)`), take the rounded empirical 2.5% and 97.5% indices.",
        "https://doi.org/10.1214/aos/1176344552",
    ),
    GlossaryEntry(
        "Train / validation / test split",
        "Practice problems, quiz problems used to pick the final model, and final-exam "
        "problems never used for any choice.",
        "36 / 12 / 12 tasks; validation chose the checkpoint and budget; the internal test "
        "and HumanEvalFix were model-scored only after both were locked.",
        "https://arxiv.org/abs/2108.02497",
    ),
    GlossaryEntry(
        "Data leakage",
        "Accidentally letting exam answers or near-copies of exam questions into practice.",
        "Prevented by alpha-normalized, literal-masked AST fingerprints that may not cross "
        "splits, no public case duplicating a hidden case, and no hidden values in prompts.",
        "https://arxiv.org/abs/2108.02497",
    ),
    GlossaryEntry(
        "Docker sandbox",
        "A locked box in which untrusted generated code runs without touching the computer.",
        "Fresh container per candidate: no network, read-only root, non-root UID, all "
        "capabilities dropped, 16 MiB noexec tmpfs, CPU/memory/PID/wall-time limits. It "
        "shares the host kernel, so it is defense in depth, not a perfect boundary.",
        "https://docs.docker.com/reference/cli/docker/container/run/",
    ),
    GlossaryEntry(
        "HumanEvalFix",
        "An outside set of 164 buggy Python functions written by researchers; a fairer "
        "check than tasks written for this project.",
        "Python HumanEvalFixDocs from HumanEvalPack (OctoPack) at a pinned revision, BigCode "
        "harness prompt and stop rules, one greedy candidate, 3-second deadline (the harness "
        "uses 10 s, so scores are not leaderboard-identical).",
        "https://arxiv.org/abs/2308.07124",
    ),
    GlossaryEntry(
        "Zero-variance group / reward collapse",
        "All four attempts got the same score, so that task teaches the model nothing.",
        "Group reward std = 0 gives zero advantage; training stops if more than 80% of groups "
        "have zero variance for 20 consecutive logged steps.",
        "https://huggingface.co/docs/trl/v1.12.0/en/grpo_trainer",
    ),
    GlossaryEntry(
        "BF16",
        "A compact number format that halves memory compared with standard 32-bit floats.",
        "bfloat16: 8 exponent bits and 7 mantissa bits; used for weights and computation.",
        "https://docs.pytorch.org/docs/2.14/tensors.html",
    ),
    GlossaryEntry(
        "Checkpoint",
        "A saved snapshot of the model during training.",
        "Trainer state plus LoRA weights saved every 25 steps; `checkpoint-100` was selected "
        "on validation and locked before final scoring.",
        "https://github.com/huggingface/transformers/blob/v5.16.1/docs/source/en/main_classes/trainer.md",
    ),
    GlossaryEntry(
        "Unchanged-bug control",
        "A do-nothing baseline: hand the buggy code back unchanged and see what score it gets.",
        "Post-hoc control (experiment 005) that resubmits each original bug through the exact "
        "reward and HumanEvalFix paths to measure the partial-credit floor.",
        "https://arxiv.org/abs/2108.02497",
    ),
)
