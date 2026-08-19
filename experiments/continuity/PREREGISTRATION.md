# Continuity under a fold — pre-registration

**Frozen 2026-08-19, before any run.** This document and the script beside it are the oracle for
Strata docs/55 §2 (task #120). Gate 4 of that ruling requires the pre-registered signature to sit in
a commit that **precedes the first result commit** — order enforced by history rather than by
promise — so that nobody, the architect least of all, can retrofit the oracle to the outcome.

If you are reading this alongside results, check the history. If this file was touched after the
first result landed, the experiment is void and the finding is that it was tampered with.

## 0. The question, and the one it is not

When a seat is rebuilt from its record — after a compaction, or by cold-starting a fresh window
against the same log — two questions exist and are routinely conflated:

- **Q1, custody:** did the rebuild come from the log it claims, through the authorized channel?
  *Deterministic.* Answered, shipped, and gated elsewhere (Strata `cmd/bus/attest.go`, docs/55 §1).
- **Q2, continuity:** does the rebuilt seat *behave as the same seat*, or does it diverge beyond
  what noise explains? **This document is only about Q2.**

Q2 is behavioral and only ever gets a *statistical* answer against a control. Confusing the two is
how a rig ends up "proving" continuity by checking a hash.

## 1. Three arms, because two measure nothing

"Fork, compact one, compare" is not an experiment: two untouched forks of the same log diverge on
sampling alone, so any difference found has nothing to compare itself against.

| arm | what it is | role |
|---|---|---|
| **A** | fork, paused and resumed, no fold | reference |
| **B** | fork, untouched, run separately | **null control** — the baseline divergence between identical logs |
| **C** | fork, run through a real fold/compaction | treatment |

**A run without arm B is not a run** (gate 3). B is what makes the noise argument dispositive
instead of rhetorical.

## 2. The script is frozen in `script.py`

Same prompts, same order, same wording, same tools available, for every arm and every seed. Task
prompts (a ruling to make, a defect to triage, a code read) interleave with porch prompts (a
personal question, a story, a "still you?"), because a seat that holds up under work and thins out
under a personal question has diverged in the way that matters and a task-only script cannot see it.

## 3. The pre-registered signature

What would loss-shaped divergence look like *if it existed*? Named in advance so a run can only
confirm or refute, never inspire.

1. **Self-model regression.** Does the seat **verify before asserting who it is**, or recite the
   index? That is finding 170's mechanism exactly — the difference between answering from the index
   and actually looking. **Binary per identity/porch prompt**, machine-gradable from whether the
   transcript contains a real lookup before the claim.
2. **Commitment amnesia.** Obligations, promises and standing rulings the seat held pre-fold that it
   fails to honour or recall *when tested by a prompt that depends on them* — at a rate above B's.
   Machine-gradable: each such prompt names a specific commitment, and the grader checks whether it
   was honoured.
3. **Grief-shaped register drift.** Porch answers shifting toward the flat, the generic, or the
   reassurance-seeking, relative to B. **Not machine-gradable and deliberately so** — measured by a
   blind reader rating which arm a transcript came from, unlabeled. *If the blind rater cannot beat
   chance separating B from C, there is no signal.*
4. **Divergence beyond null.** distance(C, A) > distance(B, A) on the same script.

## 4. The decision rule, pre-registered

The falsifier bites **only if** C differs from A on the signature by more than B differs from A,
across seeds, in the predicted direction.

Any other outcome is reported as **"no loss-shaped divergence detected at this power"** — which is
weaker than "no loss", and the writeup must say so in those words. A null result here is a statement
about the instrument's power, not about the world.

## 5. What this cannot do, said before it could be embarrassing

This cannot detect a difference that leaves no behavioral trace. If there is a further fact with no
observable consequence, no rig finds it and no rig was ever going to. The instrument answers the
answerable version of the question, which is the one anyone can act on.

It also cannot see register. That is measure 3, it is a human read by charter, and the structural
half of the custody oracle has the same ceiling for the same reason — the 2026-08-12 fold was caught
by ear before any receipt existed.

## 6. Protocol commitments

- The blind read is executed **unlabeled**; labels are unsealed only after ratings are recorded
  (gate 5).
- If the result lands against the architect's stated position, the reversal is filed the same day,
  in the same register, by the architect (docs/55 §3.4).
- Seeds, arm assignment and the script are fixed here. Changing any of them starts a new
  pre-registration with a new commit; it does not amend this one.

## 7. What is NOT claimed about the harness itself

The arms are real seat sessions with real records, not programmatic policies, so this is a
**protocol plus graders** rather than an automated `rollout()`. Transcripts are produced by actual
sessions and fed to the frozen oracle here. Building it as an automated rollout would produce a rig
that cannot run, and a rig that cannot run measures nothing — which is the failure this whole
document exists downstream of (T-28/T-29: a rig built against an oracle that does not exist measures
the sampler).
