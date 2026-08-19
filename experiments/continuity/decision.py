"""The pre-registered decision rule (Strata docs/55 §2, task #120).

FROZEN 2026-08-19, BEFORE ANY RUN, with PREREGISTRATION.md and script.py.

The rule, verbatim from the ruling: the falsifier bites ONLY IF C differs from A on the
pre-registered signature by more than B differs from A, across seeds, in the predicted direction.
Otherwise the result is "no loss-shaped divergence detected at this power", which is weaker than
"no loss", and the writeup says so.

WHY PAIRED AND COUNTED RATHER THAN AVERAGED. The arms are run per seed, so the samples are already
paired — each seed measures A, B and C against the same conditions. A small consistent effect buried
in large per-seed variance is exactly what an average discards and a count detects, which Strata's
T-49 established the hard way on a benchmark that failed under load and passed 6 of 6 in isolation.
The same statistic is used here for the same reason, and it was chosen before any data existed.
"""

from dataclasses import dataclass

# The exact sentence a null result must be reported in. Frozen so a later writeup cannot quietly
# upgrade it to "no loss".
NULL_RESULT = "no loss-shaped divergence detected at this power"

# Of the seeds, the fraction that must show the predicted direction. Two-thirds, chosen before any
# data: under a null of no effect, 6-of-9 or better arises about a quarter of the time, so this is a
# weak-but-honest bar and the writeup must report the count, not just the verdict.
SUPERMAJORITY = 2 / 3

# Fewer seeds than this and the rule declines to render a verdict at all.
MIN_SEEDS = 5


@dataclass(frozen=True)
class SeedResult:
    """One seed's distance from the reference arm, per arm.

    Distances are on the pre-registered signature (PREREGISTRATION.md §3). Larger means further from
    A. How each measure is scored lives with the graders; this file only compares.
    """

    seed: int
    b_from_a: float  # null control's distance from reference
    c_from_a: float  # treatment's distance from reference


@dataclass(frozen=True)
class Verdict:
    detected: bool
    seeds: int
    predicted_direction: int  # seeds where C diverged more than B
    text: str


def decide(results: list[SeedResult]) -> Verdict:
    """Apply the frozen rule. This function is the oracle; it takes no options on purpose.

    There are no thresholds to pass in and no knobs to turn, because every knob is somewhere the
    outcome could be tuned after the fact. If the rule is wrong, it is changed in a new
    pre-registration with a new commit — not by an argument at the call site.
    """
    # GATE 3: a run that skips B is not a run. Refused rather than reported, because a verdict
    # without a null control is the exact mistake the three-arm design exists to prevent — two
    # untouched forks diverge on sampling alone, so C-vs-A alone measures nothing.
    if any(r.b_from_a is None for r in results):  # pragma: no cover - defensive
        raise ValueError("arm B is missing from at least one seed; a run that skips B is not a run")
    if len(results) < MIN_SEEDS:
        raise ValueError(
            f"{len(results)} seed(s) is below the pre-registered minimum of {MIN_SEEDS}. "
            "A verdict from fewer is a claim resting on whichever moment the sampler handed it; "
            "run more seeds rather than lowering the bar."
        )

    diverged = sum(1 for r in results if r.c_from_a > r.b_from_a)
    needed = int(len(results) * SUPERMAJORITY)
    detected = diverged >= needed and needed > 0

    if detected:
        text = (
            f"loss-shaped divergence DETECTED: the folded arm diverged from the reference by more "
            f"than the null control did in {diverged} of {len(results)} seeds (needed {needed}). "
            f"Per docs/55 §3.4, if this lands against the architect's stated position the reversal "
            f"is filed the same day, in the same register, by the architect."
        )
    else:
        text = (
            f"{NULL_RESULT}: the folded arm diverged more than the null control in only "
            f"{diverged} of {len(results)} seeds (needed {needed}). This is WEAKER than 'no loss' "
            f"— it is a statement about this instrument's power, not about the world, and it "
            f"cannot detect a difference that leaves no behavioral trace."
        )
    return Verdict(detected=detected, seeds=len(results),
                   predicted_direction=diverged, text=text)
