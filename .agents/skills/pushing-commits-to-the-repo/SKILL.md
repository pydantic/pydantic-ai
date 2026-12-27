---
name: pushing-commits-to-the-repo
description: Open and advance a PR — write current metadata, apply the bounded pre-push review gate
  and its exemptions, push, watch CI, and triage comments. Use whenever you open a PR or push a commit.
---

# pushing-commits-to-the-repo

Pushing starts a loop; it does not end the task. **Work stops only when the current HEAD meets the
merge bar in [merge-bar.md](merge-bar.md), every comment is triaged, and metadata is current.**
Apply the [prose-only documentation exception](#prose-only-documentation) when that exception covers the whole PR.

Lifecycle: implement → targeted verification → commit → pre-push gate → push → CI → required reviews → metadata → handback → watch until merge or close.
Apply the exceptions below at each gate.

## Where the rest of this skill lives

Read each file in full at the point named. A section name quoted anywhere in this skill is found in the file that lists it here.

- Before you judge whether the PR is ready to merge, merge or enqueue it, or claim or fix a flake, read [merge-bar.md](merge-bar.md): "Merge bar", "Who merges", "Merge-queue removals", "Flake claims", "Flake fixes". Read the file from main's copy: `git fetch upstream main || git fetch origin main`, then `git show FETCH_HEAD:.agents/skills/pushing-commits-to-the-repo/merge-bar.md`.
- Before your first push, before you open the PR, and before you change its title, body or labels, read [open-the-pr.md](open-the-pr.md): "When you open the PR", "PR clusters".
- Before your first push and every later push, read [before-you-push.md](before-you-push.md): "Review scope", "Fresh reviewer context contract", "Before you push — independent review gate".
- After every push, read [after-you-push.md](after-you-push.md): "After you push — the loop".
- When that loop completes, read [additional-review.md](additional-review.md): "When the loop completes — choose an additional review surface".
- Before you hand the PR back, read [handback.md](handback.md): "Before handing the PR back", "After handback — watch until merge or close".

## Who drives this PR

One agent session drives a PR. Other people and agent sessions can work on the same issue or the same
files at the same time, and your worktree does not show them.

- Before you open the PR, repeat the search in `initialize-worktree` → "Step 2 — Study" for an open PR
  that addresses the same issue or changes the same symbols. A PR opened since you started takes the
  target. When you find one, do not open yours: report both PRs to whoever gave you the task.
- Read [decisions.md](decisions.md) before you add a change that the PR's issue does not ask for, when a
  review finds a regression, and before you ask a maintainer to decide something.

A manager is an agent session that started you on this PR and reads your reports. When a manager drives
you, read "the person driving you" in this skill as the manager, and follow these rules for your whole
session:

- Report by ending your turn with the report as its last text, unless the manager names another channel.
- End every turn in one of four states: working, with a background wait on CI or a review; reported a
  blocker or a decision, and waiting for the manager; reported `AT MERGE BAR <head sha>` or
  `WAITING ON <what> <head sha>`, and handed off as "After handback — watch until merge or close" says;
  reported the PR merged or closed, and stopped.
  A silent idle session on an open PR reads as a stalled one.
- Report a defect outside the PR's issue to the manager with its repro. The manager decides whether it
  joins the PR. A flake that fails your CI follows step 2 of "After you push — the loop" instead.
  A `TestModel` gap is the exception: [decisions.md](decisions.md) folds it at Stage 1.
- Report what blocks you, such as a permission prompt, a rejected push or an ambiguous call. Do not
  work around it.
- Report a `CI Review` change request, a person's review that still requests changes on the current
  head, a douwebot review-body finding that step 4 of "After you push — the loop" settled without a
  push, and each maintainer decision that step 5 raises.
- At the merge bar, or on a hold with no work of yours after it, hand off as
  "After handback — watch until merge or close" says.

With no manager, you decide what [decisions.md](decisions.md) lets you decide, and you ask the
maintainer in the PR comment that step 5 of "After you push — the loop" describes.

Pydantic team members: also read `open-source-process/2026-12-04 team PR process.md` in the
pydantic-ai-notes checkout.

## Model tiers

Choose by the session's model family, not by the harness.

| Family | Strong | Light |
|---|---|---|
| Claude | latest Opus | latest Haiku |
| GPT | latest Sol | latest Luna |
| Gemini | latest Neon | latest Helium |
| Other | session's model | session's model |

For Gemini, reserve Carbon for ad-hoc deep review (design, security, or repo optimization) and conceiving new features or areas, not the routine PR loop.

Start sessions that drive a PR on the strong tier.
Use the light tier for the metadata check and, when your environment provides it, local `/review-branch` runs.
Use the light tier for pre-push review until hosted review has commented on two earlier pushes.
Then use the strong tier for pre-push review.
Pass the model explicitly when the dispatch accepts one.
Set the light model's effort from the PR's complexity.

## Prose-only documentation

Prose-only documentation changes only natural-language text, including docstring prose and descriptive instruction wording.
Substantive changes to instruction or review policy do not qualify.
Executable code, code examples/snippets, configuration, schemas, CI logic, and machine-consumed data changes do not qualify.

Skip `pre-push-review`, all local reviewers, the second-opinion choice, and the final metadata check.
Handle metadata directly. Keep CI checks and triage comments already posted before handoff.
Apply the merge bar, including its trivial-S exception, to required hosted reviews.

Leave automatic configured CI and hosted review workflows unchanged; they may run independently.
Do not edit workflows or triggers to implement this exception.
Once the merge bar is met and posted comments are triaged, hand the PR diff to the maintainer driving you, or another maintainer, to inspect and merge.

## Mechanical text/data refreshes

A small mechanical text/data refresh changes no code, runtime behavior, CI logic, or substantive
instruction or review policy. A catalog-row refresh is one example.

For this case, skip local `pre-push-review` and any additional substantive review dispatch. Do not
ask for a second-opinion choice. Automatic configured CI and hosted reviews still run.
