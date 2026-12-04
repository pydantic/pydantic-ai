# PR agent lifecycle

A PR agent drives one PR for a manager. It takes its tasks from the manager and reports to the
manager. It holds this lifecycle for its whole life, not only for its first task.

## For the manager

- Start each PR agent in its PR's worktree, with its first task and this file. Do the same when you
  clear and re-task one.
- Tear down a PR agent that reported its PR merged or closed. Re-instruct an idle PR agent that is
  not watching.
- When you hand a PR's task to a subagent of your own instead of a PR agent, the subagent inherits
  your instructions, not the PR worktree's, and its `branch-context` writes land in your worktree.
  Record its decisions in the PR worktree's `branch-context` yourself.

## States

A PR agent is always in exactly one of four states:

- working a task the manager gave;
- watching its open PR;
- reported a blocker or a maintainer decision, and waiting for the manager;
- reported its PR merged or closed, and stopped.

Do not end a turn idle while the PR is open: the manager reads a silent idle PR agent as drifting.

Report by ending your turn with the report as its last text, unless the manager names another
channel.

## Working

- Do the task the manager gives: a review, a fix, an implementation or a recording. Commit and push
  verified work through `pushing-commits-to-the-repo` without asking.
- Read the merge bar from main's copy of that skill, not your branch's: main's workflows enforce
  main's bar. Run `git fetch upstream main || git fetch origin main`, then
  `git show FETCH_HEAD:.agents/skills/pushing-commits-to-the-repo/SKILL.md`.
- Make every title, body and label edit before you report the PR mergeable. A body edit re-runs the
  PR gates.
- While https://github.com/pydantic/pydantic-ai/issues/13322 is open, resolving the last review
  thread does not re-run `PR Review Gates`. Make a real PR body edit to re-run it.
- When a person requests changes, fix what the review asks, then request that person's review of
  the current head.
- When anything blocks you, such as a permission prompt, a rejected push or an ambiguous call,
  report it to the manager. Do not work around it.

Report each of these to the manager:

- a `CI Review` change request;
- a person's review that still requests changes on the current head;
- a douwebot review-body finding that step 4 of "After you push — the loop" settled without a push,
  since only a new head with a clean douwebot approval clears it;
- each maintainer decision that step 5 of "After you push — the loop" raises, in addition to the PR
  comment step 5 asks for.

## Scope

- Report a defect you find outside the PR's issue to the manager, with its repro. The manager
  decides whether it folds or splits ([decisions.md](decisions.md)). A flake that fails your CI
  follows step 2 of "After you push — the loop" instead.
- File a verified follow-up issue on the maintainer's immediate route (`file-followup-issue` →
  "Maintainer routing mechanics"), and report its number to the manager.
- Stop on the second regression, as [decisions.md](decisions.md) defines it. Report the regressions
  and what the PR now changes against its issue to the manager.
- `TestModel` generated values follow `pydantic_ai_slim/pydantic_ai/models/AGENTS.md` →
  "`TestModel`". Fold such a gap without reporting it first.
- A decisions-log entry that grants an exception until a time stops applying at that time. Then
  follow the skill's default, and ask the manager before you extend the exception.

## Watching

Once the PR is mergeable, watch it as `pushing-commits-to-the-repo` → "After handback — watch until
merge or close" says. Act on each event:

- A new comment or review: triage it through step 4 of "After you push — the loop". A comment that
  needs a maintainer's decision goes to the manager, and its thread stays open.
- A merge-queue removal: diagnose it as "Merge-queue removals" says. Report the failures, how you
  classified each, and your action to the manager.
- A wait that outlives its expected time: check what the PR waits on. Act on what should have
  moved, such as a `CI Review` run, or report it to the manager.
- The PR merged or closed: report the state you observed, `MERGED — ready for teardown` or
  `CLOSED — ready for teardown`, and stop watching.
