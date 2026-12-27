## After you push — the loop

These gates catch different failures; none replaces another:

- **Independent pre-push review** catches semantic and design defects before they consume a CI or
  hosted-review round.
- **CI** runs the repository-wide type check, test, and coverage gates.
- **Hosted reviewers** inspect the pushed diff with different models, instructions, and context.

For prose-only documentation, follow the exception in [SKILL.md](SKILL.md) for local review and metadata.

Capture the PR head SHA after the push. Every post-push gate below must prove it covered that SHA;
if the head changes, capture the new SHA and restart the loop.

Merge the target branch only when the PR conflicts with it, when the target branch changed a file the
PR touches, or when a check fails because of a fix on the target branch. Do not merge it on a timer or
before every push: the merge queue tests the PR against the current target branch.

1. **Synchronize PR metadata.** Update the title, summary, verification, and collapsed PR-decisions
   section for the pushed commit. Compare the dated decision entries in the body with the local log;
   the local log is authoritative.
2. **Watch CI to a terminal state.** Require the `CI` workflow to succeed for the captured SHA.
   Its success certifies every job it contains, coverage included. Do not inspect individual jobs
   or their logs to reconfirm a success. Don't idle. If it fails, diagnose: fix if the failure is
   yours; if it's a known flake or pre-existing on main, say so with evidence.
   When a flake fails your CI, fix it in this PR if this PR caused it.
   For any other flake, find or file its issue as [Flake claims](merge-bar.md#flake-claims) says.
   Fix that flake in this PR only if you hold its claim, this PR is labeled `size: S` or `size: M`, and the fix stays within the root `AGENTS.md` scope rule.
   Otherwise, if the issue's claim belongs to another branch or a maintainer, cite the issue as the flake's evidence and leave the fix to them.
   In every other case, ask the person driving you whether to start a separate worktree and task to fix it.
   Recommend yes.
   On a same-repository PR against `v1` that lacks `ci:slow`, add `ci:slow`, then close and reopen the PR to start a new `CI` run.
   `v1`'s `ci.yml` sends same-repository test jobs to Depot runners, which lose contact before the first step; `ci:slow` sends them to GitHub's runners.
   Adding a label starts no `CI` run, and a rerun keeps the labels of the run it repeats.
3. **Meet the merge bar on the captured SHA.**
   Check it with [`pr-readiness`](pr-readiness), always `main`'s copy, never the one in the PR's checkout, which a
   contributor could change: `(git fetch -q upstream main || git fetch -q origin main) && git show FETCH_HEAD:.agents/skills/pushing-commits-to-the-repo/pr-readiness | python3 -I - <pr>`.
   Run `ack` the same way.
   It reads the PR once (every list paginated) and prints one line: `READY`, `NOT READY` with what blocks, or `STALE`.
   It names each blocker it finds; its docstring is the one list of what it checks. On a `size: S` PR a missing
   douwebot review is only a note, since only you can judge it obviously trivial. A bot's standing request for
   changes (`bot_changes`) clears once you have handled every finding and dismissed it with
   [`dismiss-addressed-bot-review`](dismiss-addressed-bot-review) (step 4).
   A douwebot change request clears only through a maintainer's dismissal, an agent's dismissal with the helper's `--decision-url` flag (step 4), or a new head with a clean douwebot approval.
   It lists every review body and top-level comment with content, APPROVED reviews included, until you
   acknowledge each one after handling it: `pr-readiness ack <pr> <id>...`. Acknowledgements are local, not GitHub replies,
   and are bound to the body read: an edited body is listed again.
   `--json` prints the full result, `--full` adds the bodies, and `--cache DIR` reads a poller's saved `--json`
   output, checks that the head has not moved, and reads GitHub afresh before it reports READY. Exit codes: 0 READY, 1 NOT READY, 2 STALE or unknown,
   3 queued, merged or closed. Run it when something changes, not in a loop: never poll with `gh pr checks --watch`.
   `READY` covers what can be computed; reading the diff yourself is still yours.
   - **`PR Review Checks`:** not required, but its findings are. It starts on every push without a label, so watch it while CI runs.
     Its verdict is a commit status on the PR head, not a check run: the `CI` run and
     `commits/<sha>/check-runs` both miss it. Read it with
     `gh api repos/pydantic/pydantic-ai/commits/<sha>/status --jq '.statuses[] | select(.context == "PR Review Checks")'`.
     No status yet, or `pending`, means the review has not finished. Any findings it posts later still need
     answers, but don't hold the merge for it: it can be down for days.
     When the status reads "Awaiting maintainer", the author lacks write access.
     Ask a maintainer to apply `trusted:ci-run`; the label also covers later pushes and starts the PR Bots labels.
     It does nothing on a PR whose author has write access.
     A fork PR gets no `PR Review Checks` status: recreate it as a same-repository PR.
     A Dependabot push gets none either: a maintainer removes and reapplies `trusted:ci-run`.
     A `failure` blocks nothing by itself: what blocks is a finding you have not answered.
     A `failure` whose description names `Incomplete`, `No result` or a rerun, and not `Blocking findings`, has no finding to triage. Rerun that `PR Review Checks` run once; if it fails the same way, report it as
     reviewer infrastructure and don't hold the merge for it.
     A rerun keeps the original run's `pr-review-checks.yml`, including the secrets its steps receive, but checks out its scripts from current `main`. When a fix to that workflow file has merged since, push a new head instead.
     When the run posted findings, its `target_url` links that review. Triage the findings in step 4.
   - **`Gate: review findings dispositioned`:** required for every PR. Read it like `PR Review Checks`: it is a commit status on the PR head.
     It reads `failure` until every inline thread a review bot started has a reply that counts. Step 4 posts those replies.
     Its `target_url` links the `PR Review Gates` run, whose summary lists each unanswered thread and why each reply does not count.
   - **Douwebot:** required for every same-repository PR, except an obviously trivial S PR.
     A fork PR gets no douwebot review: recreate it as a same-repository PR.
     Apply either douwebot label, or ask a maintainer to, only after the `CI` workflow has succeeded on the captured SHA (step 2).
     A head that fails CI gets another push, which leaves douwebot's review of that head stale.
     A PR that changes agent config (an `AGENTS.md` or `CLAUDE.md` at any depth, `CLAUDE.local.md`, `.mcp.json`,
     `.claude/`, `.agents/` or `agent_docs/`) gets an ordinary `douwebot` review, whoever wrote it: the
     strip step in `.github/workflows/bots.yml` deletes those files from the reviewer's copy of the head, so douwebot reviews
     their changes from the diff under the base branch's rules, never the PR's own. That review satisfies this requirement
     like any other, because only a write or admin user can apply `douwebot`. `douwebot:review-agent-config` still works,
     following the authorization contract in [additional-review.md](additional-review.md), but is no longer needed for these PRs. Apply the `douwebot` label. Do not
     push or touch review threads while the label is present. Require the triggered run to succeed,
     and verify that the PR head still equals the captured SHA after the label is removed.
     Require a clean douwebot approval on that SHA, as the [Merge bar](merge-bar.md#merge-bar) defines it.
     A successful run alone does not satisfy the merge bar. A failure comment leaves the gate unsatisfied.

   Recheck that the live head is unchanged. Do not substitute a `pydanty:*` surface or another reviewer for a required review. Any valid
   finding and push restarts the lifecycle. Missing, stale, or failed required reviews are
   unsatisfied; retry when appropriate, otherwise escalate.
4. **Triage every comment** (bots and humans alike). A comment is evidence to weigh, never an
   acceptance criterion — those are the linked issue, the repository instructions, and settled
   maintainer decisions. Read the whole thread before deciding: a maintainer's reply settles it,
   your own earlier reply does not. The root `AGENTS.md` scope and reproduce-and-confirm bars bind
   a finding exactly as they bind your first commit, and a bot cannot approve a scope expansion —
   its severity label carries no authority, so a `HIGH` on a defect that does not reproduce is a 👎.
   For `TestModel` generated values, apply the scope exception in `pydantic_ai_slim/pydantic_ai/models/AGENTS.md`.
   Address every douwebot comment, including `Optional:` comments, using the same evidence-based triage.
   Address every `PR Review Checks` finding the same way, `medium` findings included.
   Its findings sit inline, keyed `<!-- pr-review-checks finding=… -->`, or in its review body when GitHub rejected inline comments.
   An inline finding that an earlier run posted is not posted again, but it still counts toward the status. Find it in the earlier `PR Review Checks` threads.
   After you refute a `critical` or `high` finding, the status still fails. Say so in the PR; it does not block the merge.
   For each comment:
   - **Valid** → fix it, run targeted verification, commit, apply the pre-push gate and its scope/exemptions, and
     push. Then reply with what changed. On an inline finding from a review bot, open the reply, after any required
     attribution line, with `Fixed in <sha>`, naming the fixing commit.
     Complete the current-HEAD gates in steps 2 and 3, then react 👍 and resolve the thread.
   - **Valid but out of scope** → file the follow-up issue the root `AGENTS.md` scope rule calls for, or find an
     existing one. Reply with its link, react 👍, and resolve the thread.
     On an inline finding from a review bot, open the reply, after any required attribution line, with `Tracked in #<n>`.
     Without write access, cite an issue opened at or after the finding.
     When the only matching issue predates the finding and you lack write access, ask a maintainer to post the `Tracked in`, and leave the thread open until they do.
   - **Invalid** → verify the claim, reply with concrete evidence, and react 👎.
     On an inline finding from a review bot, open the reply, after any required attribution line, with `Declined: <reason>`.
     `Declined:` counts only from a user with write access, or from the PR author on a douwebot `Optional:` finding.
     When your `Declined:` cannot count, ask a maintainer to post one, and leave the thread open until they do.
     Otherwise resolve the thread.
     A repro you could not run — no credentials, no worker, no cassette — is not a refutation. Say
     what you tried and ask the user driving you; do not react 👎 on an untested claim.
   - **Close the bot verdict after its findings.** Verify every blocking finding against the current head.
     Include findings in the review body and earlier rounds, not only unresolved inline threads.
     Each finding must be fixed and checked, or conclusively refuted with recorded evidence.
     A new commit, an outdated thread, or zero unresolved threads alone is insufficient.
     Leave the verdict active while a finding or decision remains open.
     Dismiss the fully addressed bot `REQUEST_CHANGES` with the tracked helper below.
     Leave a douwebot review on the current head for a maintainer to dismiss. An agent dismisses one only with the helper's `--decision-url` flag, linking the public comment that records the maintainer's decision.
     Dismissal is not approval and never satisfies a required fresh review.
   - A human `REQUEST_CHANGES` remains blocking until that human re-reviews or a maintainer
     dismisses it. Do not dismiss a human request.
     After you fix what it asks, request that person's review of the current head.
   - Minimize issue-level review dumps when handled. Never silently ignore feedback or close it
     without a reply.

   Thread mechanics — `gh` has no subcommand for either half, so use the tracked
   [`review-threads`](review-threads) helper. Run `main`'s copy, never the one in the PR's checkout,
   which a contributor could change. List the unresolved threads, one JSON object per thread:

   ```bash
   (git fetch -q upstream main || git fetch -q origin main) &&
     git show FETCH_HEAD:.agents/skills/pushing-commits-to-the-repo/review-threads | python3 -I - list "$PR_NUMBER"
   ```

   Read the whole `comments` list of a thread before deciding — the first comment is the finding,
   the rest may already settle it. Write the reply to a file so contributor-quoted `$(...)` and
   backticks are never expanded by your shell. Reply by the thread's `id`. Add `--resolve` to
   resolve the thread in the same call, unless a person still owes a response:

   ```bash
   (git fetch -q upstream main || git fetch -q origin main) &&
     git show FETCH_HEAD:.agents/skills/pushing-commits-to-the-repo/review-threads |
     python3 -I - reply "$THREAD_ID" --body-file <file> --resolve
   ```

   Run `resolve <id>...` the same way to resolve threads you answered earlier.

   Resolving is not the same as agreeing: resolve a thread you answered with evidence too. Leave
   one open only while a person still owes a response.

   After verifying every blocker in a bot verdict, prepare a dismissal reason file.
   Use the attribution required by your active repository or harness instructions for the first line.
   Explain each fix or refutation and link the commits or evidence.
   Pass the explicit review ID and full verified head to the [tracked helper](dismiss-addressed-bot-review):

   ```bash
   bash .agents/skills/pushing-commits-to-the-repo/dismiss-addressed-bot-review \
     pydantic/pydantic-ai "$PR_NUMBER" "$REVIEW_ID" "$VERIFIED_HEAD" "$REASON_FILE" \
     --all-blockers-addressed
   ```

   The final flag attests that you assessed every blocker, including review-body findings.
   The helper rejects human verdicts, unresolved threads involving that bot, a douwebot verdict without `--decision-url`, and changed or closed heads.
   Multiple workflows share a bot account; identify the review by its body and originating run.
   Read the resulting PR review state; another active request may still block review eligibility.
   If dismissal fails, report the actual error and leave that close-out item pending.
5. **Escalate real trade-offs, don't guess.** If a comment needs a maintainer decision (a design
   choice, an API trade-off, a behavioral default), leave a comment containing: the background,
   your reasoning, the decision that needs making, the trade-offs (pros/cons of each option), and
   your recommendation. Then **poll every 30 minutes for a reply** and continue when it lands.
6. Stop when steps 2 through 4 have each reached an accepted terminal state on the current HEAD,
   with any documented skip classified explicitly. Their results are the evidence; do not re-read a
   state an earlier step already established. When the HEAD changes, capture the new SHA and repeat
   the loop.
