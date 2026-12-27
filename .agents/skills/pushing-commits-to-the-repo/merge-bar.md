## Merge bar

[Who merges](#who-merges) says who merges a PR that meets this bar.
Read the bar from main's copy of this skill, not your branch's: main's workflows enforce main's bar.
Run `git fetch upstream main || git fetch origin main`, then `git show FETCH_HEAD:.agents/skills/pushing-commits-to-the-repo/merge-bar.md`.
A body edit re-runs the PR gates, so make every title, body and label edit before you report the PR mergeable.
While https://github.com/pydantic/pydantic-ai/issues/13322 is open, resolving the last review thread does not re-run `PR Review Gates`.
Make a real PR body edit to re-run it.

| Size label | Needs |
|---|---|
| S | CI green, `Gate: review findings dispositioned` passed, and a clean douwebot approval. An obviously trivial S PR needs CI green and `Gate: review findings dispositioned` passed only. |
| M, L, XL | CI green, `Gate: review findings dispositioned` passed, and a clean douwebot approval. |

Judge an S PR trivial only for string fixes or a clearly positive one-file docs update.
State that judgment in the PR body.
Until a size label exists, do not claim the trivial-S exception.
Clean means douwebot's latest non-dismissed completed verdict on the current head is `APPROVE`.
It also means no douwebot findings on that head except settled optional findings.
A settled optional finding is an inline comment on that approval that starts with `Optional:` and whose review thread is resolved.
Blocking findings and review-body findings block, resolved or not. An unresolved optional finding blocks.
A maintainer's dismissal of a douwebot review, made directly or by an agent with the helper's `--decision-url` flag (step 4), sets aside that review's body findings. Its inline findings still block.
A resolved `Optional:` finding is settled only on a non-dismissed approval, so dismissing an approval makes its resolved `Optional:` findings block again.
The head still needs a clean douwebot approval of its own.
Address every douwebot comment, including `Optional:` comments.
After addressing comments, obtain a clean approval on the resulting head.
Resolve every review thread.

Douwebot posts as `github-actions[bot]` through the trusted [PR Bots publisher](../../../.github/workflows/bots.yml).
Verify its successful run and `<!-- douwebot:review run=<id> head=<sha> engine=<claude|opencode|opencode-refuseless> -->` receipt.
Legacy receipts omit `engine` or carry `engine=opencode-zai` or `engine=opencode-deepinfra`.
Retired gh-aw review workflows (`CI Review`, `UI security review`) used the same bot account with separate gh-aw receipts; they cannot satisfy this bar.
Associate inline comments with the `head=` in their parent review's receipt, or with the comment's `original_commit_id` when the parent has none, because GitHub can move both a review's and a comment's `commit_id` after a push.
A clean, maintainer-authorized `douwebot:review-agent-config` approval satisfies the same requirement for protected paths.
A human approval does not substitute for douwebot.

`PR Review Gates` enforces the douwebot approval on M/L/XL against the recomputed size and exactly one matching label.
On size S the douwebot approval remains a manual judgment. `Gate: review findings dispositioned` applies at every size.
Review enforcement skips merge groups after admission, except `Gate: .github changes by a maintainer`, which judges each pull request the group carries.
On M, L and XL, the `Gate: clean douwebot approval` status reads `failure` until the head has a clean douwebot approval.
Its description `Requires a marked, successful douwebot approval on the current head.` means douwebot has not approved this head.
If douwebot already reviewed the head, triage its findings in step 4; otherwise trigger douwebot as step 3 of the loop says. Do not debug that failure as a CI failure.

`PR Review Checks` is not part of the merge bar: the `main` ruleset, which is the source of truth for required checks, does not require it.
Its findings still count. Triage each one in step 4, and each inline one needs its reply for `Gate: review findings dispositioned`.
[`.github/workflows/AGENTS.md`](../../../.github/workflows/AGENTS.md#pr-review-checks-reviews-every-same-repository-pull-request-head) and [`publish_pr_review_checks.py`](../../../.github/scripts/publish_pr_review_checks.py) define the workflow and its verdict.
A maintainer can turn its status green despite its findings by applying `pr-review-checks:accepted`. That label covers only the current head; a push removes it.
Never apply `pr-review-checks:accepted` yourself.
`PR Review Checks` posts as `github-actions[bot]` with its own `<!-- pr-review-checks run=… head=… -->` receipt. Its comments are not douwebot comments.

### Who merges

Adding a PR to the merge queue counts as merging it.
A maintainer with merge rights (Douwe, Aditya, Mike or David) merges at the merge bar.
Merge a PR yourself only in these two cases.

**A flake fix.** Once its head meets the merge bar, add it to the merge queue yourself.
Enqueue it after the final metadata check.
[Flake fixes](#flake-fixes) defines a flake fix.

**A re-enqueue.** Re-enqueue a PR the merge queue removed when all of these hold:

- A maintainer enqueued it, or you enqueued it as a flake fix.
- The removal's `reason` is `failed_checks`, or one of these with its condition:
  - `branch_protection_failure`: every check on the merge group succeeded, and no commit landed on `main` since the removal.
  - `checks_timed_out`: the merge group's test jobs never started, the newest `CI` run on `main` that ran the test jobs succeeded, and no queued run has waited more than 10 minutes: `gh api --paginate 'repos/pydantic/pydantic-ai/actions/runs?status=queued&per_page=100' --jq '.workflow_runs[].created_at'` prints no `created_at` older than 10 minutes.
- No maintainer asked to hold the PR since that enqueue.
- Since that enqueue, the PR changed only by merging `main` without conflicts, or by commits that meet the [Flake fixes](#flake-fixes) conditions other than the size label. Outside the flake-fixed test module and its cassettes and snapshots, `git diff main...<enqueued-head>` equals `git diff main...HEAD`, with `main` freshly fetched. If you cannot establish the head at enqueue, hand the PR to a maintainer.
- You pushed every commit since that enqueue.
- Its current head meets the merge bar again.

Re-enqueue after a `branch_protection_failure` or `checks_timed_out` removal once, pinned to the current head: `gh pr merge <number> --auto --match-head-commit <head-sha>`.
When the merge queue removes the PR again with the same reason, stop and hand the PR to a maintainer with both removals and the merge group's checks.

In every other case, hand the PR to a maintainer.
For a removed PR, comment that it is ready to re-enqueue once its current head meets the merge bar again.

### Merge-queue removals

A merge-queue removal posts no comment and leaves the PR open. Detect it as a new `removed_from_merge_queue` event in `gh api --paginate repos/pydantic/pydantic-ai/issues/<number>/timeline` while the PR is still open; a merge logs the same event.
Read the removal's `reason` from the PR's GraphQL `timelineItems(itemTypes: [REMOVED_FROM_MERGE_QUEUE_EVENT])`. The REST timeline event omits it.
Diagnose the failed jobs of the PR's newest `merge_group` run (`head_branch` `gh-readonly-queue/main/pr-<number>-<sha>`) as step 2 of "After you push — the loop" requires.
A merge group cancels its run once a job fails or times out, so most of its cancelled jobs neither passed nor failed. The `cancel-after-<job>` job that ran names the cause; a timed-out job also ends `cancelled`, and its log says it exceeded the maximum execution time.
After diagnosing, post a PR comment that names each failed job and its cause, with evidence: your fix commit, a known flake, or a failure already on `main`.
[Who merges](#who-merges) says whether you re-enqueue it.

### Flake claims

Claim a flake through its GitHub issue before you fix it, so that two agents never fix the same flake.

1. Search the open issues for the failing test: `gh issue list -R pydantic/pydantic-ai --state open --search '<test name> in:title'`. Also search the closed `flake` issues: `gh issue list -R pydantic/pydantic-ai --state closed --label flake --search '<test name> in:title'`. If a closed issue's fix PR has merged to `main`, merge `main` into your branch instead of fixing the flake again.
2. If no open issue names the test, file one. Title it `Flaky <test node id>`, label it `flake`, and link the failing CI run in the body.
3. Cite the issue as evidence that the failure is a known flake.
4. A claim is a comment on the issue that says you are fixing the flake and names your branch. Agents often share one GitHub account, so a claim is yours only when it names your branch.
5. A claim expires one hour after it is posted, unless an open fix PR closes the issue. List the PRs that close the issue with `gh issue view <issue> --json closedByPullRequestsReferences`, then read each one's state with `gh pr view <number> --json state`. If an unexpired claim names another branch, do not fix the flake.
6. A plain assignment with no claim comment is a maintainer's own claim. It does not expire. Leave that flake to them.
7. To claim an unclaimed issue, or one whose claim expired, post your claim comment. Also assign yourself when you can, as a visible marker. Claim the issue before you write the fix. Open the fix PR within one hour of the claim.
8. The fix PR closes the issue: put `Closes #<issue>` in its body.

A flake that this PR's diff introduced needs no issue. Fix it in this PR.

### Flake fixes

A flake fix removes the source of nondeterminism that makes a test fail intermittently, so it passes deterministically.
The trivial-S exception does not apply: require a clean douwebot approval.
All of these must hold:

- The PR body links a CI run where the test failed.
- Unless this PR's own diff introduced the flake, the PR body closes the flake's issue, and you claimed that issue before you wrote the fix, as [Flake claims](#flake-claims) says.
- The PR body names the root cause and a reproduction that fails without the fix and passes with it.
  Force the failure, for example with a `pytest-randomly` seed, a forced ordering or a frozen clock.
  Or run the test repeatedly, and report its failure count without the fix and zero failures in at least as many runs with it.
- Every changed file is the failing test's module, or a cassette or snapshot of it.
- The PR is labeled `size: S` or `size: M`.
- The diff removes no test.
- The diff adds no `skip`, `skipif`, `xfail`, `flaky` or rerun marker.
- The diff deletes no assertion.
- The diff loosens no assertion: no wider tolerance, longer timeout or weaker matcher. Replacing a short readiness wait with `READINESS_WAIT_TIMEOUT` from `tests/_timeouts.py`, as `agent_docs/concurrency.md` recommends, is not a longer timeout. Neither is replacing a real wait with `LONG_TIMEOUT` and advancing a `Clock`, both from `tests/clock_utils.py`: the test makes the deadline pass instead of waiting for it.
- The diff adds no real wait or in-test retry. A `sleep` or a polling loop is a real wait; waiting on an `Event` is not.

If any condition fails, hand the PR to a maintainer.
