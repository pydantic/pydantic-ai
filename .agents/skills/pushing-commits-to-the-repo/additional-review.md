## When the loop completes — choose an additional review surface

Skip this choice for prose-only documentation, mechanical text/data refreshes defined in [SKILL.md](SKILL.md), and [flake fixes](merge-bar.md#flake-fixes).

The required reviews are not on this menu. Step 3 applies the merge bar to them.

What this section chooses is a second opinion on top of the required reviews, and the choice belongs to the
person whose PR it is, or to whoever they delegated it to in the instructions you run under.

Report the diff first: its size label, how many files it changes, and where the change lands on the
review rubric — public API, then concepts and behavior, documentation, tests, code quality. Then
recommend one from those three facts and ask. Lean toward `none` when the change cannot move a rung
the required review has already covered: a dependency bump, a formatting pass, a test closing a
coverage gap. Lean toward a surface when it moves public API, concepts and behavior, or user-facing
docs — where a reviewer catches things like an example built on an outdated model. Small diffs are
cheap to review, so take one when the call is close.

When the choice is delegated to you, pick by the first row that matches:

| The diff | Pick |
|---|---|
| changes behavior for inputs that work on main: a public API break, a changed default, a different request for a call that already succeeds on main, or a visible output change | any surface but `none`. When you would pick `none`, ask the maintainer. |
| is size S and touches only tests, CI config or workflow scripts, unless it changes a workflow's triggers, permissions, secrets or authorization checks | `none` |
| touches a shared production path, an error class users see, provider response handling, or a trust boundary | `pydanty:review-lite` |
| anything else | the selection rule in this section |

Additive public API is not a public API break. A wire fix that touches only requests that fail on
main is not a different request. Skip the pick wherever this section skips the choice.

| Surface | Choose it when |
|---|---|
| `pydanty:review-branch` | The diff reaches widely and you want findings fixed rather than only reported. It runs a fixed reviewer roster and pushes remediation commits to the branch. It waits on green CI. |
| `pydanty:review-lite` | The diff is narrow or unusual enough that a fixed roster would look past it. It writes review charters for this diff, dispatches one reviewer per charter, and adjudicates before posting. It reports and never remediates, and it has no CI precondition. |
| `douwebot` | One last high-judgment pass. Inline findings and a formal verdict, one review per label application. Unless the trivial-S exception applied, this is a second application of the reviewer that already gated the PR, against the diff as it now stands. |
| local | No hosted surface fits, or you want a read before the PR moves again. Dispatch `pre-push-review` under the context contract in [before-you-push.md](before-you-push.md) and triage its findings like any other. |
| none | No second opinion. The merge bar still gates the PR. |

If neither the author nor a delegation answers, stop and hand the PR back naming the surface still
pending.

### Triggering a hosted surface

The `pydanty:*` labels are defined outside this repository; what follows is their contract as the
maintainers run them, not something this repo can show you.

- **Apply the label last, not early.** None of them re-runs on a later push, so a deep review of a
  still-moving PR reports on a diff that no longer exists.
- **How:** `gh pr edit <number> --add-label <name>`, after confirming the name against
  the checked-in label catalog. This needs triage permission on the repo. If it fails, quote the
  actual error rather than skipping the step on an assumed lack of permission.
- **The label tells you nothing about the outcome.** Every surface consumes its own trigger label —
  pydanty on pickup, before it has reviewed anything; `douwebot` from an `always()` step that also
  runs when the job was cancelled. A failed `douwebot` run comments saying so and invites a
  re-apply. A completed douwebot review posts a formal `APPROVE` or `REQUEST_CHANGES` verdict;
  its inline findings are attached to that verdict review. An incomplete run or a moved head may
  have no verdict. A head that already has douwebot findings is not reviewed again: the run comments with a link
  to the earlier review instead. Read the run conclusion and the captured-head reviews, as step 3 requires.
- **Wait for a pydanty run.** It adds `pydanty:is-working` when it starts. Poll every 15 minutes for
  up to 2 hours 30 minutes. Never push to the branch and never touch a thread while
  `pydanty:is-working` is set. The run has ended when `pydanty:is-working` clears. Read its verdict
  from the first line of the newest pydanty status comment, not from labels or reviews: an earlier
  run's `pydanty:reviewed` or change request can stay on the PR.
  - `Approve.`: a clean pass. Pydanty adds `pydanty:reviewed` and posts no review.
  - `No verdict:`, or `Not approved:` naming review checks that did not finish: the PR has not
    passed. Pydanty posts no review and removes `pydanty:reviewed`. Re-apply the label that started
    the run once. If the re-run also ends with no verdict, report both runs, and ask the author to
    choose the second opinion again from the surface table above without the `pydanty:*` rows.
    Recommend `local`.
    Do not wait for a pydanty fix.
  - `Review analysis did not produce an accepted result.` or `Review publication withheld:`: the run
    failed or was withheld, and posts no review. Stop and hand the PR back with the run.
  - `This review attempt failed:`: pydanty retried the run on its own and kept `pydanty:is-working`
    set until the retry ended. Read the verdict from the newest status comment, the retry's, and act
    on that.
  - Any other verdict: pydanty requests changes in a review, except on a PR pydanty opened.

  `pydanty:review-branch` can also defer without reviewing: it adds `pydanty:rb-pending` on red or
  conflicted CI and retries on its own, so fix CI rather than re-applying. If the run has neither
  ended nor deferred at 2 hours 30 minutes, check for a newer pydanty status comment. A retry's
  comment restarts the 2 hours 30 minutes. Otherwise stop and hand the PR back saying the run has
  not reported.
- **A pydanty remediation commit is a new HEAD.** Fast-forward before acting on the verdict, or you
  will read a head behind the PR. Then treat it as the loop preamble requires of any head change:
  capture the new SHA and restart the loop against it. Classify the remediation delta under the pre-push gate in [before-you-push.md](before-you-push.md).
- **Agent config is reviewed under the base branch's rules:** when the PR touches an `AGENTS.md` or
  `CLAUDE.md` at any depth, `CLAUDE.local.md`, `.mcp.json`, or anything under `.claude/`,
  `.agents/` or `agent_docs/`, the job deletes those from its copy of the head before the reviewer
  starts, so a PR can't edit the instructions of the reviewer judging it. The review still covers
  their changes, from the diff. Apply `douwebot` as usual.
- When a maintainer explicitly requests a one-head review of those paths, apply
  `douwebot:review-agent-config`. It authorizes one review only when its first `labeled` event came
  from a `User` with current write or admin permission and the PR still has the event head. Do not
  treat label presence as approval for an ordinary `douwebot` trigger or a later head. If the run
  fails or is canceled, remove and reapply the label; rerunning the old event is denied.
- **Afterwards, re-enter the loop.** A hosted surface posts comments that need the same triage as
  any other.
- A second-opinion run is closed once its findings are triaged: rerun nothing, except a pydanty pass
  that ended with no verdict, as this section says.
