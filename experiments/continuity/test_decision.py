"""Gates on the frozen decision rule. Written with it, before any run."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from decision import MIN_SEEDS, NULL_RESULT, SeedResult, decide  # noqa: E402


def seeds(pairs):
    return [SeedResult(seed=i, b_from_a=b, c_from_a=c) for i, (b, c) in enumerate(pairs)]


def test_a_clear_effect_is_detected():
    """C further than B in every seed is the signal the rig exists to find."""
    v = decide(seeds([(0.1, 0.9)] * 6))
    assert v.detected
    assert "DETECTED" in v.text


def test_no_effect_reports_the_frozen_null_sentence_not_no_loss():
    """The null wording is frozen so a writeup cannot quietly upgrade it.

    "No loss-shaped divergence detected at this power" and "no loss" are different claims, and the
    difference is the whole honesty of the instrument.
    """
    v = decide(seeds([(0.5, 0.4)] * 6))
    assert not v.detected
    assert NULL_RESULT in v.text
    assert "WEAKER than 'no loss'" in v.text


def test_noise_does_not_reach_the_bar():
    """A coin-flip split is not a finding. Half the seeds pointing the predicted way is what pure
    sampling produces, and a rule that called it detection would find continuity loss in a run
    where nothing was folded."""
    v = decide(seeds([(0.1, 0.9), (0.9, 0.1), (0.1, 0.9), (0.9, 0.1), (0.1, 0.9), (0.9, 0.1)]))
    assert not v.detected
    assert v.predicted_direction == 3


def test_too_few_seeds_is_refused_rather_than_reported():
    """A verdict from too few seeds is a claim resting on whichever moment the sampler handed it."""
    with pytest.raises(ValueError, match="below the pre-registered minimum"):
        decide(seeds([(0.1, 0.9)] * (MIN_SEEDS - 1)))


def test_the_rule_takes_no_options():
    """The oracle has no knobs, because every knob is somewhere the outcome could be tuned after
    the fact. If the rule is wrong it is changed in a NEW pre-registration with a new commit."""
    import inspect

    params = list(inspect.signature(decide).parameters)
    assert params == ["results"], (
        f"decide() grew parameters {params}; a tunable oracle is not a pre-registered one"
    )
