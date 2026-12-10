# Naming

Check names are what humans and agents refer to when they talk about CI, so they are
descriptive rather than generic. Two reviewers perform the same role — the
maintainer-voice standards review, driven by the repo's `AGENTS.md` and
`agent_docs/*.md` — on different engines and different cadences:

| Name | Where | Runs when |
|------|-------|-----------|
| `CI Review` | `pydantic-ai-pr-review.md` | when a user with write access or higher **approves** the PR's current head, on applying the **`final-review` label**, or on dispatch, once `CI` has passed on that head. Never in the merge queue. Z.AI Coding Plan engine, submits formal `REQUEST_CHANGES` for verified HIGH or CRITICAL findings, `COMMENT` for incomplete coverage without those findings, and `APPROVE` after complete coverage without them. Same-repo PRs only. |
| `douwebot` | `bots.yml` | only when a `User` with `write` or `admin` permission applies the **`douwebot` label** to a same-repository PR. Claude Opus 5.5 reviews. A rejected Claude subscription window reruns the review with `opencode-go/deepseek-v4.1-flash` and its [Coding Plan fallback](#opencode-falls-back-from-opencode-go-to-the-glm-coding-plan). Deletes the label when it finishes. A trusted publisher posts structured findings as one formal `APPROVE`, `REQUEST_CHANGES`, or incomplete `COMMENT` review. |
| `douwebot:review-agent-config` | `bots.yml` | one explicit review request for one PR head; the labeling sender must be a `User` with current `write` or `admin` permission. The label is not standing approval. |

`douwebot` treats every finding as blocking unless its comment starts with `Optional:`. Repository-rule violations in `AGENTS.md` or `agent_docs/*.md` are blocking and cannot be marked `Optional:`. It returns `REQUEST_CHANGES` while any blocking finding remains outstanding, including unaddressed findings from earlier review rounds, without duplicating comments. It returns `APPROVE` after a complete review with no outstanding blocking findings; optional findings may remain, always inline, so that resolving their threads settles them. The prompt keeps an approval's discussion empty: discussion has no thread, so nothing would settle a point made there. Incomplete coverage returns `INCOMPLETE`, which the publisher records as `COMMENT`. A host-verified closed PR or moved head needs no publication and ends successfully. A new review cannot clear douwebot findings already on a head, so a later request for that head skips the review and comments with a link to the review that left them; an approval's optional findings stop blocking once their threads are resolved; a head with a clean approval, an incomplete review or a failed run is reviewed again, an incomplete one to complete its coverage even when its findings already block the head. The reviewer assesses choices against issue guidance and repository standards; a missing issue link or separate human sign-off alone does not block review. Both review labels use the OpenCode fallback. It has read, grep and glob tools, but no live GitHub or Git commands. It uses the prefetched review context and returns `INCOMPLETE` if missing information prevents a complete review.

`.github/scripts/douwebot_opencode_result.py` unwraps a Markdown code fence that ends the OpenCode answer.
It then validates the JSON object that ends the answer, so prose before the object passes, even prose that holds a `{`.
Text after the object or the closing fence still fails.

If GitHub rejects inline publication with HTTP 422, retry once with the findings in the review body.
Recheck the live head before that retry. Preserve the verdict; body findings still prevent a clean approval.
Cancellation keeps ordinary-label cleanup and comments that the review did not finish, naming no cause and saying per label how to run it again. Report actual review or publisher failures separately.

The `douwebot:review-agent-config` label requests one review only from its first `labeled` event. The workflow checks the sender's current repository permission, the event's immutable head against the live PR head, and that the label is still present before each reviewer starts. API errors, non-`User` senders, reruns, stale heads, and removed labels deny the request. An ordinary `douwebot` event never inherits approval from the label. To retry or approve a new head, a maintainer removes and reapplies the label; do not rerun the old event. The workflow never removes this label automatically because an old run could consume a newer request.

Removing the approval label cancels in-flight work on a best-effort basis; a cancelled Claude Code reviewer stops its session, but cancellation may not stop an OpenCode reviewer that has already started. Both review labels share the per-PR concurrency group, so removing the approval label can also cancel an ordinary review, and reapplying it starts another workflow run that uses that shared slot.

Unrelated label additions and removals use unique concurrency groups so their no-op runs cannot replace queued review requests.

**They are independent.** Neither reads the other's state, and the label suppresses
nothing: `douwebot` is an on-demand deep pass on top of `CI Review`, requested when a
PR warrants a second opinion. Do not reintroduce a gate from one onto the other — the
previous label-as-switch design left a window in which a push got *neither* reviewer.

`eligibility` skips a request made before `CI` has passed on the head. An approval is
checked again when `CI` passes; a label or dispatch must be repeated. Nothing removes the
`final-review` label: to retry a skipped request, remove and reapply it. A head that
already has a `CI Review` is not reviewed again.
An approval or `final-review` label requests a review only on a pull request into the default
branch.

`CI Review` starts on `workflow_run`, `pull_request_review`, `pull_request` (the
`final-review` label) and `workflow_dispatch`. `workflow_run` and `workflow_dispatch`
carry no `github.event.pull_request`, so its `eligibility` job resolves the PR, its
current head and its refs, and every later step —
including the agent's safe outputs — consumes those as explicit values. Anything you add
that needs to know which PR this is must read them from `needs.eligibility.outputs`,
never from `github.event`. For the safe outputs specifically that means frontmatter
`target:` plus `safe-outputs.needs:` — an out-of-scope `needs.*` expression compiles
without error and evaluates to the empty string, silently discarding the review.

The `CI Review` agent job queues in the engine concurrency group that
`shared/engine-zai.md` sets (`queue: max`), so one review runs at a time across all PRs.
`eligibility` and `provider_health` can therefore decide hours before the model starts.
Provider health is checked again at agent start; see [Z.AI provider health](#zai-provider-health). The pre-agent step
`Skip a PR that closed or moved on while queued` writes a `noop` to safe outputs when the
PR has closed or moved to a new head. The engine's gh-aw harness must exit on a pre-written
`noop` before it starts the model. gh-aw's `claude_harness.cjs` does this
(`hasNoopInSafeOutputs`). Any other engine harness, including
`src/pydantic_ai_harness/gh-aw/pydantic.md`, must do the same, or every stale run
spends a full review. The `noop` does not skip the `detection` job, which still runs
one threat-detection pass outside the agent slot. The shim withholds `noop` from the
`CI Review` model, so this step writes the run's only `noop`. Keep `safe-outputs.noop`
enabled for it.

`CI Review` requires a formal review from this run on the reviewed head.
Its completion validator rejects placeholder noops and missing-data signals alone.
After safe outputs, the [host verifier](shared/review-publication.md) checks GitHub for the exact workflow marker, run URL and head.
A missing publication fails the workflow and marks the current PR head with its failure label.
A host-verified closed PR or changed head needs no review and cannot alter the newer head's label.

gh-aw drops its default agent group for a workflow with `pull_request*` triggers, so
`shared/engine-zai.md` sets `engine.concurrency` for every importer: one agent run at a
time per workflow. A workflow cannot override it. gh-aw allows one `engine` across a
workflow and its imports, and strict mode rejects secrets in a workflow's own
`engine.env`.

## What confines `CI Review` to same-repo PRs

Two different gates, guarding two different things. Neither is redundant, and the
distinction is the whole point: **`roles:` gates the actor, `eligibility` gates the
code.**

**`eligibility` is what rejects forks.** It compares the event's head repository
(`workflow_run.head_repository` or `pull_request.head.repo`) to `github.repository`, and
then the resolved PR's `isCrossRepository` — and skips on either. That is the check to look
at when you want to know whether fork code can reach this workflow.

**`roles:` gates who may trigger it, and is not a fork filter.** It compiles to a
`check_membership` step validating `github.actor`: the actor of the triggering CI run
under `workflow_run`, and the reviewer or labeler under an approval or label. It does
exclude external contributors, who have `read`.
But a collaborator with write access can open a PR from their own fork, and that PR
passes `roles:` — so `roles:` alone would leave fork code reaching the checkout. No
workflow reviews a fork PR.

**gh-aw's own `workflow_run` guard is not a fork filter either.** It is emitted whether
or not `roles:` is set, and asserts the *triggering run* belongs to this repository —
true of a fork PR, whose `pull_request` CI run is owned by the base repo. It inspects
`workflow_run.repository`, not `head_repository`. It bounds which runs may start us,
nothing more.

All three matter because `workflow_run` puts the workflow in base-repository context
with full access to repository secrets, and the agent job checks out contributor-authored
code and runs default-branch scripts over it. Weaken any one of them and that checkout starts
accepting code the remaining gates do not cover. gh-aw will not backstop you: the
"Restore agent config folders from base branch" step is `CI Review`'s own. It runs after the
PR-head checkout on every trigger, including `workflow_run`. Under an approval or
label, GitHub runs the PR's own workflow file and withholds secrets from a fork PR.

## A custom job named in `if:` must also appear in the prompt

When a workflow's top-level `if:` references a custom job's output
(`needs.<job>.outputs.<x>`), **that job must also be referenced somewhere in the prompt
body**, even if only inside an HTML comment.

`gh aw compile` copies the top-level `if:` onto the generated `activation` job, but it
only adds jobs referenced by the *prompt* to `activation.needs`. A job named only in the
`if:` therefore resolves to the empty string inside `activation`, so `activation` skips —
and because the compiler makes custom jobs depend on `activation`, the named job and the
agent skip with it. A job skipped by `if:` reports as success, so the whole thing goes
green while never having run.

That is not hypothetical: the former `pydantic-ai-ui-security-review` shipped this way and its
agent never fired once, reporting false-green on every PR (#6766). `pydantic-ai-pr-review`
carries the prompt-body reference and a comment saying why. After changing it, check the
recompiled lock: `activation.needs` must list the job,
and the job itself must **not** have `needs: activation`.

# Privileged pull request workflows run only on same-repository branches

No workflow here triggers on `pull_request_target`. GitHub blocks that event by default in public
repositories from 2026-12-02 (#12961). Do not add it back.

A `pull_request` run for a fork PR holds no secrets and a read-only token. A `pull_request` job
that needs either skips fork PRs with
`github.event.pull_request.head.repo.full_name == github.repository`. To take a fork PR's change, a
maintainer recreates it as a same-repository PR.
A `workflow_run` job, such as `PR Review Gates` or `after-ci.yml`, still wakes on a fork PR's runs
with secrets or a write token. It runs only default-branch code.

A `pull_request` run uses the PR's own copy of the workflow file. Who can change that copy decides
what a same-repository run may trust:

- An author who can push `.github/workflows/` may change it: a user with write access, or an app
  with the `workflows` permission, such as Dependabot. A user with write access can already run any
  workflow with the repository's secrets through a `push` trigger. A run that Dependabot triggers,
  `push` included, gets only the Dependabot secrets; see
  [`trusted:ci-run`](#trustedci-run-activates-an-apps-pull-request) for its pull requests.
- `pydanty[bot]` lacks the `workflows` permission, so it cannot change a workflow file.
- `pydanty[bot]` can push `.github/scripts/`, `.github/actions/` and the root `scripts/`. So every
  privileged job checks out the default branch, or fetches each script from it.

A privileged job holds a secret, a write or `id-token` permission, or has no `permissions:` block
at the job or workflow level. On every event, it runs scripts and local actions only from the
default branch. On a `pull_request` event, a job with only a read-only token and no secret, such as
the test and check jobs of `ci.yml`, runs the PR's own scripts and local actions. That job exists to
test them, and the caches it saves stay in the PR's own scope. A read-only job on `workflow_run` or
`issue_comment` saves its caches to the default branch's scope, which runs on every branch can
restore, so it runs scripts and local actions only from the default branch.

In a privileged job, give every `actions/checkout` step
`ref: ${{ github.event.repository.default_branch }}`, except one that checks out the head as data.
Without `ref:`, the checkout is the PR's merge commit. Never use `github.sha` as the default
branch either: under `pull_request` it is the merge commit.

A PR that changes a privileged job and a script the job runs therefore runs its own copy of the
job with `main`'s script. Expect the script change's first real run to be on `main`.

A run on a pull request event restores a cache from the PR's own `refs/pull/<number>/merge` scope
before `main`'s, and the PR's own `CI` run can write to that scope. So a job that holds secrets
restores no cache on such an event. `setup-douwebot-tools` restores its cache only
when `github.ref` is `refs/heads/main`, and installs its pinned tools otherwise. Give `setup-uv`
`enable-cache: false` in such a job: its default, `auto`, caches on `pull_request`.

A job with a write or `id-token` permission, or with no `permissions:` block at the job or workflow
level, restores no cache on any event. The `stale` job of `stale.yml` is exempt.
`CACHE_INPUTS` in `.github/scripts/workflow_caches.py` lists the actions such a job may use, and the
inputs that turn their caches off.

On a run that ships something, a job on the release path restores no cache, and downloads an
artifact only by `artifact-ids`, with the `|| 'none'` fallback.
`.github/scripts/test_release_path_caches.py` enforces this: `SHIPPING_JOBS` lists the jobs that ship
something, and the same `CACHE_INPUTS` lists the actions a job on the path may use.

A PR into a maintenance branch runs that branch's copies. `v1` has none of these workflows, so its
PRs get no labels, reviews or `.github` guard.

GitHub does not start a `pull_request` run while the PR has a merge conflict. The labels,
`PR Review Checks` and the `.github` guard report nothing until the conflict is resolved.

## `trusted:ci-run` activates an app's pull request

PR Bots' labelling jobs and `PR Review Checks` run on a same-repository PR whose author is a `User`
with `write` or `admin` permission. Any other author gets them only after a `User` with write
access applies `trusted:ci-run`. That includes an app such as `pydanty[bot]`, whose branches can
carry outside text. The label stays valid across pushes; the check reads who applied it last.
Both workflows run default-branch `publish_pr_review_checks.py` for this: `trusted` in PR Bots,
`gate` in `PR Review Checks`. Keep them on that one check, so both trust the same users.

A run that Dependabot triggers gets the Dependabot secrets and a read-only token, not the Actions
secrets these jobs use, and a re-run keeps those privileges. So the labelling jobs and
`PR Review Checks` skip it. After each Dependabot push, a maintainer removes and reapplies
`trusted:ci-run`. Until then the head has no `PR Review Checks` status.

A Dependabot GitHub Actions update is a PR whose author is `dependabot[bot]` and whose head branch
starts with `dependabot/github_actions/`. Neither changes after Dependabot opens the PR. On such a
PR, of the jobs that a specific label or an `@claude` mention starts, only the `Trusted Pull Request`
check, `durable-exec-label` and `CI Review` run. A new job that a label or mention starts skips these
updates by default. `dependabot.yml` gives them the `chore` category. A maintainer adds the size
label that `Gate: clean douwebot approval` names. On an update of size M or larger, that status keeps
failing, and a maintainer's review takes douwebot's place. `CI` and the other `Gate:` statuses still
report on these updates. The match relies on Dependabot's default branch names, so `dependabot.yml`
sets no `pull-request-branch-name`.

The review and report labels check their own sender instead. `douwebot`,
`douwebot:review-agent-config`, `trigger:docs-preview` and `trigger:ci-duration-report` each require
the sender's `write` or `admin` permission. The triage role, below write, can apply labels.

## A douwebot review of a PR that changes `bots.yml` uses that PR's `bots.yml`

`PR Review Gates` accepts a douwebot receipt from any successful `pull_request` run of `bots.yml`
on the head. Only an author who can push `.github/workflows/` can open a same-repository PR that
changes `bots.yml`, so the gate trusts that author's reviewer. A receipt from a
`pull_request_target` run stays valid: only `main`'s copy could start one, and `main` no longer
triggers on that event.

## `PR Guard` sweeps on a schedule

`pr-guard.yml` closes non-maintainer PRs, fork PRs among them. That needs a write token, which a
fork PR's `pull_request` run never gets. So the guard runs every 10 minutes from the default branch
instead. `pr_guard_sweep.py` finds each open PR with an opened, reopened, ready-for-review or edited
event since 5 minutes before the last successful sweep started. It runs `pr_guard.sh` once per PR,
as the user behind the author's latest such event, or else the latest event. Every description edit
counts, not only the latest. A bot that rewrites the description right after the author opens the PR
therefore cannot earn the trusted-actor bypass for the opening. A failed sweep leaves the next sweep
to read the same events again, at most 3 hours back. When no sweep succeeds for longer than that,
the guard never judges the older events. A close lands up to one interval after its event, later
when GitHub delays the schedule.

# Scripts' Python dependencies install from a hash-locked file

To add a package a script needs, add it to `.github/scripts/requirements.in`, recompile
`requirements.txt` with the command in its header, and install it with
`pip install --require-hashes --no-deps -r .github/scripts/requirements.txt`.

# `Protect .github` keeps external changes out of this directory

`protect-github-dir.yml` fails a PR that changes anything under `.github/`, or the root
`SECURITY.md` or `THREAT_MODEL.md`, unless its author is trusted. Everything under `.github/`
executes with repository credentials, so an edit from outside the org is a supply-chain change
rather than an ordinary code review — a maintainer carries legitimate ones forward in their own PR
(#7024 is the case that prompted the guard). The security policy and threat model get the same rule
because they define what counts as a vulnerability and how one is reported.

**`Gate: .github changes by a maintainer` is the merge gate for `.github/`.** `PR Review Gates`
publishes that commit status from default-branch `review_gates.py`. It applies this guard's author
rule and also checks who pushed each change; see
[PR metadata gates enforce the merge bar](#pr-metadata-gates-enforce-the-merge-bar). The
`pydantic-ai-review-gates` app posts it, and the `main` ruleset requires it from that app. The guard
job, `.github Directory Guard`, reports the author verdict early and posts the explanation, but the
PR's own copy runs it.

A required check must also report on every merge group, or the queue waits until the check times
out. The guard therefore runs on `merge_group` and passes there without reading anything: each PR
was judged on its head before it could be enqueued. Keep the job name. GitHub matches required
checks by job name across events. The concurrency group falls back to the merge group's head SHA,
because a merge group has no PR number and a shared group would cancel the other groups.

**The author's resolved repository permission is the only trust signal**, and the two
shortcuts it replaces are both unsound — the same reasoning `bots.yml`'s agent-config
guard spells out:

- **A base-repo head branch does not imply push access.** GitHub Apps push branches
  straight into this repository, so `pydanty[bot]` — which builds those branches out of
  externally-authored issue text — clears any same-repo check. Trusting the head repo
  would hand the guard's whole threat model a bypass.
- **`author_association` misreports** a genuine collaborator as `CONTRIBUTOR` when their
  org membership is private (#6359).

Read `.permission`, never `.role_name`: the latter can be an arbitrary custom role name
that fails a hardcoded match and blocks a real maintainer, while `.permission` maps
`maintain` and custom roles onto their stable base level (#6797, which fixed exactly this
in `bots.yml` and `at-claude.yml`). The endpoint needs only metadata access, which every
token carries and no `permissions:` key can withhold — so `pull-requests: write` alone
reaches it. It fails **closed**: an unreadable permission blocks, because this is a
security boundary, not `pr-guard.yml`'s courtesy gate.

`dependabot[bot]` is allowlisted because it owns the action-pin bumps here (the
`github-actions` ecosystem entry in `dependabot.yml`) and holds no repo permission of its
own. It is the only bot with a bypass: a blanket `*[bot]` glob would hand one to any bot
installed later, and `pydanty[bot]` must not have one for the reason above.

**Do not add a `paths:` filter to its trigger.** A `pull_request` filtered to
`.github/**` does not run at all on the PRs that don't touch it, and a required check
that never runs stays *pending* — blocking every merge. The job runs on every PR and
exits 0 when nothing protected changed. `edited` is in `types:` because it is the only
event fired when a PR's **base branch** changes, and the verdict is a diff against that
base — hence also the `state != open` early exit, since `edited` fires on closed PRs too.

The PR's own copy of the guard runs; see
[Privileged pull request workflows run only on same-repository branches](#privileged-pull-request-workflows-run-only-on-same-repository-branches).
A fork can edit its copy and make the guard pass; the `Gate:` status still judges it. A fork run's
token is read-only, so the guard cannot post its explanation there. On a fork PR whose runs GitHub
holds for approval, `PR Review Gates` does not wake, and the `Gate:` status stays pending.

# PR metadata gates enforce the merge bar

`pr-gates.yml` checks that a PR adding an API compatibility waiver has the `compatibility impact` label.
It runs the PR's copy of `pr_gates.py` with a read-only token. The separate `pr-review-gates.yml`
workflow runs default-branch `review_gates.py`, which posts commit statuses as the
`pydantic-ai-review-gates` app, so it never executes contribution code with a write token. The
workflows have distinct job names because GitHub matches required checks by job name, even across
workflows and event types.

`Gate: .github changes by a maintainer` fails a PR that changes a file under `.github/`, the root
`SECURITY.md` or `THREAT_MODEL.md` (`PROTECTED_ROOT_FILES`), or renames one of them away, unless its
author is a `User` with `write` or `admin` permission, or `dependabot[bot]`.
It also fails when the head still carries such a change from a push by any other account. The
repository activity log names the account behind each push, whether it came from `git push` or the
API; a commit's author and committer name only whoever wrote the commit. A push counts for a file only
when it changed the file and the head still differs from the file before that push. A merge of the
base branch that changes only other files, or a push a later push reverts, does not count. A merge
that combines the base branch's change to a file with the pull request's own change to that file
does count. Once an account that may not change protected files pushes a change to one, the gate
fails while the head's copy of that file differs from its content before that push: to keep the
change, move it to a branch a maintainer pushes, and restoring the file also clears the failure.
The log must trace the branch back to its creation or to a commit on its base, or the
gate fails. It applies at every size.
`Gate: clean douwebot approval` requires a clean douwebot approval for M/L/XL.
The status fails until exactly one size label matches the shared PR Bots calculation; changing a label cannot
lower the computed bar. PR Bots recalculates on open, push and PR edits, including base-branch changes.
PR Bots labels only a trusted pull request; see
[`trusted:ci-run`](#trustedci-run-activates-an-apps-pull-request). On size S the douwebot approval remains a manual policy judgment.

In a merge group, `Gate: .github changes by a maintainer` judges every pull request that the group commit carries,
with the same rule as at admission, against `main`. The run reads the merge queue's entries over GraphQL and matches
the group's `workflow_run.head_sha` to an entry's `headCommit`. The queue builds each group commit on the group commit
of the entry ahead of it, and can merge the whole chain on the last commit's checks. So the run follows each entry's
`baseCommit` to the head of `main`, and judges the pull request of every entry on the way. It also compares the
protected files of each entry's `baseCommit` and `headCommit`: every protected path that differs must be one the pull
request's own diff changes. When one is not, update the branch from `main`, so the pull request's own diff shows the
path and the rule judges it.

For a pull request whose own diff changes a protected path, the run also merges the pull request's current head onto
the entry's `baseCommit`, with `git merge-tree` and the merge base the compare API reports. Every protected path the
pull request's own diff changes must have the same mode and blob in the group commit as in that merge. A path that the
merge base does not have among its protected files, whether the pull request renames, copies or adds it, must instead
match the pull request's head in mode and blob; when it does not, update the pull request from `main` once the earlier
change has merged. A pull request with no protected change in its own diff, or one that has already failed, needs no
merge.

Git runs on contributor-controlled objects only in the `merge-group-verify` job, which has no environment, no
secret and only read permissions. It fetches objects into a bare repository with no checkout, takes no hooks, config,
merge driver or attributes from fetched content, and passes git no token. It writes, for each carried pull request
that changes a protected path, the revisions it merged and the merged protected files to a JSON file. The file goes to
`review-statuses` as an artifact, because it outgrows the 128 KB Linux allows one environment variable. The job's only
output is the artifact's id, and `review-statuses` downloads that artifact of its own run and no other. The artifact
service can list a finished upload late, so after a failed download of a successful verification, the job waits 30 s
and downloads once more; the last download's outcome counts.
`review-statuses` runs no git on those objects. It decides which carried pull requests need a merge from its own read
of their files, recomputes the base, head and merge base through the API, and uses the file's entry only when all three
match. A missing entry, a mismatch, a merge that conflicts or fails, a verification job that failed or was skipped, a
download that did not succeed, even one that left a file, or a file that is missing, unreadable or invalid fails the
gate for a pull request that needs a merge, and only for it.

The gate fails when the queue cannot be read, when no entry matches the group, when the chain does not reach the head
of `main` or runs through an entry that lacks its pull request or base commit, when a carried pull request cannot be
read or is closed without merging, when a protected path differs that the pull request's own diff does not change,
when a path the pull request's own diff changes is not the pull request's head merged onto the entry's base commit
(or, for a path the merge base lacks, not the head itself), when the merge a pull request needs is missing, mismatched
or failed, or when any carried pull request fails the rule. A carried pull request that merged while the run read the
queue counts as judged only when its group commit is in `main`, read fresh: it reached `main` through a merge group
whose gate judged it. Otherwise the gate fails. A run for a group commit that `main` already holds and the queue no
longer lists reports success on all three `Gate:` statuses with the description "Already in `main`; merge-group
evaluation skipped.", because nothing waits on it and the pending statuses would otherwise stay; any other answer from
the comparison fails the gate. No verdict trusts the name of a merge group's branch or of a pull request's branch. The
other two `Gate:` statuses report success on the group commit, because their requirements are enforced before
admission.

A clean douwebot approval is the latest non-dismissed completed verdict on the current head, with no inline or
review-body findings on that head. The one exception is an inline finding that an approval marks optional with the
`Optional:` prefix: it stops blocking once its review thread is resolved. Blocking findings, unresolved optional ones
and review-body findings still block, resolved or not. A clean retry may
supersede an empty incomplete review, but cannot erase earlier findings. PR Bots uses a read-only
reviewer and a trusted publisher that binds the result to its run and head. The gate verifies that
receipt, so `CI Review` cannot stand in for douwebot even though both can use the same bot account.
Maintainer-authorized protected-configuration reviews satisfy the same rule.
A clean OpenCode fallback approval satisfies the same gate as a Claude approval. The review body and receipt identify the engine that served the review: `engine=claude`, `engine=opencode` for OpenCode Go, or `engine=opencode-zai` for OpenCode on the GLM Coding Plan. Reviews from before the Coding Plan replaced DeepInfra carry `engine=opencode-deepinfra`, which the gate still reads.
An `engine=opencode-zai` review from before the Coding Plan moved to `glm-5.4` names `glm-5.3-flash` in its attribution.
The gate and the `prior-findings` job read both attributions; `EARLIER_REVIEW_ATTRIBUTIONS` in `publish_douwebot_review.py` lists the earlier ones.

`Gate: review findings dispositioned` applies at every size and counts findings on every head. Each inline
thread a review bot starts needs a reply from a `User`: the pull request's author or a user with write access.
The reply's first line that starts with one of these forms answers the finding:

- `Fixed in <sha>`: a commit of this pull request.
- `Tracked in #<n>`: another issue or pull request in this repository. Without write access, the replier must cite
  one opened at or after the finding.
- `Declined: <reason>`: counts from a user with write access, and from the author on a douwebot `Optional:` finding.

The `PR Review Gates` run that the status links to lists each unanswered thread, and why each reply in one of these
forms does not count. Rewriting the pull request's history drops earlier commits from it, so post `Fixed in` again
with the new commits.

Resolving a thread does not answer it, except that a thread started before 2026-11-27 02:00 UTC needs no reply
once resolved. `REVIEWER_LOGINS` in `review_gates.py` names the review bots, and receipts tell douwebot,
`PR Review Checks` and `CI Review` apart on `github-actions[bot]`. On a thread from an unregistered bot, or a
`github-actions[bot]` thread without one of those receipts, only a reply from a user with write access counts, and the
`PR Review Gates` run still lists the thread as unregistered. Threads a person starts and
review-body findings are not checked. `CI Review` findings do not wake the gate yet (#13971), so the status
reflects them only from the next wake-up.

`pr-review-gates-events.yml` observes PR opens, pushes, reopening, edits, label changes, reviews
and inline-comment changes with a read-only token, including on forks. GitHub Actions has no
review-thread trigger, so resolving an optional finding's thread updates the status on the next wake-up. A wake-up waits
15 seconds before it completes, and a newer event on the PR cancels it, so a burst of reviews and replies wakes the gates once.
Each evaluation spends the repository's `GITHUB_TOKEN` API budget. Its completion wakes
`PR Review Gates`, which also runs on PR Bots and `PR Review Checks` completion. These
cover writes by `GITHUB_TOKEN`, which cannot trigger the observer. Do not add a `pull_request_target` trigger to `PR Review Gates`:
GitHub blocks that event by default in public repositories (#12961). The publisher binds each
pull request wake-up to an open PR GitHub reports for its exact head SHA and repository. A review or
inline-comment run reports the base repository as its head repository, even for a fork PR, so that
wake-up binds to an open PR at its exact head SHA and branch, from any repository. It ignores
titles and artifacts, and a stale event cannot write statuses to another head. Fork
observers may need contributor approval. A completed `PR Review Checks` run on one of `main`'s merge
groups, whatever its conclusion, reports the merge group's statuses on that run's head SHA.

The `Gate: …` commit statuses carry the review verdict. The publisher job succeeds after publishing
those statuses, including a failing verdict for an unmet requirement. The job fails on publisher errors.
Publication is serialized per PR or merge group and marks the `Gate:` statuses pending before setup. API errors or
incomplete data fail closed. After the requirements are met, a new evaluation replaces the previous
failure through GitHub's latest-per-context commit statuses. Rerun an existing current-head,
default-branch `PR Review Gates` run to recover from an API failure or delayed observer; do not add
branch-selectable dispatch to this privileged workflow. Do not rerun a run whose `Resolve review gate target` job
was skipped. That run woke on a cancelled run or a skipped `PR Review Checks` run, outside merge groups, and its rerun
skips again.

The publisher job posts every `Gate:` status with a token from the `pydantic-ai-review-gates` app,
which holds only the commit statuses permission. Its key, `REVIEW_GATES_APP_PRIVATE_KEY`, and
`REVIEW_GATES_APP_CLIENT_ID` live in the `review-gates` environment. That environment admits only
`main`, the branch of the job's `workflow_run` runs, and no other job uses it. The job sets
`deployment: false`, so its runs create no deployment records; a custom deployment protection rule on
the environment would fail the job.
Every read uses `GITHUB_TOKEN`, which holds no statuses permission. A run that cannot create the app
token therefore writes no status, and the head keeps its earlier `Gate:` statuses until a run
creates the token.

Commit statuses belong to the head commit, so open PRs at one head share them. When another open PR
has the same head, every `Gate:` status on that head fails. Close the other PRs, or push a new commit
to one of them. A PR left alone on the old head keeps its failed statuses until its own
`PR Review Gates` run for that head is rerun.

Workflows and scripts remain owned in `.github/CODEOWNERS`.

# `PR Review Checks` reviews every same-repository pull request head

`pr-review-checks.yml` runs default-branch code on `pull_request` and publishes one
`PR Review Checks` commit status on the PR head. A fork PR gets no review and no status. The
status carries the verdict, not a job conclusion.
Name no job `PR Review Checks`, because a check run with that name also matches the required context.
The status blocks merge only while the `main` ruleset lists `PR Review Checks` as a required check.

- `gate` reads the author's repository permission. An app, or an author without `write` or `admin`,
  gets a failing "Awaiting maintainer" status until a `User` with write access applies
  `trusted:ci-run`. The label stays valid across pushes; the gate checks who applied it last.
- `detect` runs `pr_review_checks.py` on the head's `git diff`, read as data, and starts one review
  job per selected check. It diffs against the base branch's tip, which it fetches once and hands to
  every review job. The PR files API, which lists the review context's files, compares against that
  tip, and the event's `pull_request.base.sha` can lag a base commit the head already merged. A check selects the files under its trigger paths, and can also select a
  file whose changed lines match its diff tokens. A check's joint paths select it without making it
  the file's owner. The `general` check reviews every changed source, workflow and configuration
  file that no selected check owns by path. The `tests-and-dependencies`
  check owns tests, cassettes, dependency manifests and lockfiles, and holds them to the
  repository's testing and dependency rules rather than the security rubric. The `general` check
  also reviews `THREAT_MODEL.md`, every `AGENTS.md` and `CLAUDE.md`, every file under an
  `agent_docs/`, `.agents/`, `.claude/` or `.opencode/` directory, and a file renamed from one, even
  when another check owns them. These are the instruction layer the review job strips from the
  head. A change only to the documentation `is_content` lists selects no security check and passes, but still gets the `area-labeler`. Files
  under `.github/` always get a review, a generated `*.lock.yml` included: Actions runs the lock,
  and nothing checks that it matches its `.md` source.
- Each review job runs OpenCode with `opencode-go/deepseek-v4.1-flash`, its [Coding Plan fallback](#opencode-falls-back-from-opencode-go-to-the-glm-coding-plan), or the chain [`PR_REVIEW_MODEL_CHAIN`](#pr_review_model_chain-replaces-the-pr-review-checks-chain) names, and only read, grep and glob,
  or a Mistral link of that chain on Mistral's Vibe CLI with only `read_file`, in the douwebot layout: the head is
  confined to `pr-head/` and its agent instruction files are deleted. The prompt lists and diffs only its check's files; the read tools reach both checkouts
  and the gathered PR context, so the model can trace callers. The job validates the model's answer
  against its schema. As in douwebot, the job unwraps a Markdown code fence that ends the answer, then
  validates the JSON object that ends the answer, so prose before the object passes; text after the
  object or the fence still fails. On a link other than the last, an answer that fails the schema first gets one
  [correction turn](#opencode-falls-back-from-opencode-go-to-the-glm-coding-plan) in its own session. A rejected
  answer reruns the review on the next link of its chain, from scratch; on the last link it fails the review. The
  check's `max_steps` and
  `max_minutes` end a review as `INCOMPLETE`; the defaults are permissive starting values, to be
  tuned down from recorded runs. Token totals are recorded and never capped. With `LOGFIRE_TOKEN`
  set, OpenCode exports its own spans and logs over OTLP, and the runner exports one span per review
  on every outcome, a failed, rejected or cancelled review included. The span names the provider,
  model and plan of the review's last OpenCode run, such as `the Coding Plan`, and how many runs the
  review took. When the review's run completes or reaches its time budget, the span adds its steps,
  tokens, its input, output and cache-read tokens, and its duration. A validated answer adds the
  outcome, the number of findings, and how many findings the review dropped as outside its files or
  changed lines. A review that
  raised has the outcome `FAILED`, the exception's class name, and an error status. The class is `AnswerInvalid` for
  an answer that failed the schema, and `AnswerRejected` for any other rejected answer. When the last
  run's process failed, the span adds the type, status and provider code of its stream's last
  `error` event, and whether the stream holds a `step_finish`. As each OpenCode run of the review
  ends, a run the chain moved past included, it exports a child
  [`OpenCode run` span](#opencode-falls-back-from-opencode-go-to-the-glm-coding-plan) with the same
  failure fields, a Go limit's window and retry-after, and its own steps and tokens. When Actions
  cancels a job, it sends SIGINT to the step's entry process and SIGTERM 7.5 s later, then kills
  the process tree 2.5 s after that; see
  [workflow cancellation](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-cancellation).
  The review step `exec`s the runner, so the runner is that process. The first signal raises
  `KeyboardInterrupt` in it and the runner ignores the rest, so a cancelled review exports its run
  span and then its review span in those 10 s. The run span's export waits up to 5 s and the
  review span's up to 30 s, so a Logfire that answers slowly can still lose the review span.
  OpenCode's own spans carry no prompt or completion text
  and no token counts. A vulnerability that already exists on the default branch goes only to the
  private triage Slack webhook, escaped and quoted in a code block because the model wrote it. Result
  artifacts are public, so they carry no private report. A
  review job also leaves out a finding on a file outside its check or on a line the pull request did
  not add or remove, and its result keeps only how many it dropped of each severity.
- `publish` validates every finding against its check's files, and drops a finding on a line outside
  GitHub's patch for its file, unless GitHub returned no patch for that file, such as a diff too
  large to show. The review body carries every finding on such a file. The job log counts every
  dropped finding. A dropped `critical` or `high` finding marks its check `INCOMPLETE`. A dropped
  `medium` finding leaves the verdict unchanged.
  When there are findings, it posts one `COMMENT` review with each check's usage and the receipt
  `<!-- pr-review-checks run=… head=… -->`, which douwebot's clean approval gate does not count as a
  douwebot finding. Each finding carries a hidden key built from its check, path, side, line text,
  severity and body. A file without a patch has no line text, so its key uses the line number. The
  review leaves out a finding whose key an earlier run already posted, inline or in a review body,
  and says how many it left out; the status still counts it. The job summary always carries
  the usage table. A `critical` or `high` finding,
  an `INCOMPLETE` check, or a check without a result fails the status. `medium` findings do not.
  The artifact service can list a finalized upload seconds late, so when every review job
  succeeded and a result is still missing, `publish` waits 30 s and downloads the results once more.
- The `area-labeler` check runs on every head with a changed file, content-only changes included, and
  claims the review areas the pull request touches. `review_areas.py` is the one table of the 14 areas, with
  their ids, scopes, doc paths and path floors, and the gate later reads the same table. The model answers
  `areas` as `{area, evidence}` pairs and is told to include an area when unsure. Its findings and private
  report are discarded in the review job. `publish` accepts only an id that equals a table id, adds
  `area-review:<id>` for each, and adds each area the changed paths, or a renamed file's previous path, put in
  the path floor. It only adds: no code path removes an `area-review:*` label, a label already present is left
  alone, and a label that a `User` with write access removed is not added again, because that removal is a
  maintainer's decision. Each new label and its evidence line go in the review comment, which the new label
  alone is enough to post. A labeler run that failed (no result) leaves only the floor labels. An INCOMPLETE
  run's claims still count, since over-claiming is preferred and a maintainer's removal is the waiver. The
  labeler never fails the status or the publish: a label API error is logged, and a review that only adds labels
  is posted on a best-effort basis. Model text is untrusted data, so evidence is length-limited, flattened to
  one line and stripped of mentions, tags, code spans and links; a floor path is shown in a code span. A
  label `publish` adds that does not exist yet is created by GitHub with a default color, so a maintainer
  creates the 14 labels first to give them one.
- A `User` with write access applies `pr-review-checks:accepted` to pass the current head despite its
  findings. Every event that reviews the head again, a push included, removes the label; apply it
  again after that review.
- Drafts are reviewed like any other pull request. A merge group gets success without a `PR Review Checks` review.

To add a check, add a `SpecialistCheck` entry in `pr_review_checks.py` and its prompt
fragment in `.github/pr-review-checks/prompts/`. The workflow needs no change. A PR runs its own
copy of this workflow but the default branch's scripts, so it cannot test its own change to them.

# `Category Classify` falls back to OpenCode on a Claude usage limit

`category-classify` in `bots.yml` asks Claude Code for the PR's category, and `category-apply` applies it.
When the Claude subscription rejects a five-hour or seven-day window, `category-classify-opencode` reruns the
classification with OpenCode and its [Coding Plan fallback](#opencode-falls-back-from-opencode-go-to-the-glm-coding-plan).
`category-classify` detects that rejection with douwebot's step, `Detect Claude subscription limit`, which runs
`.github/scripts/douwebot_usage_limit.py`. Every other Claude failure fails `category-classify`, a revoked or expired
credential included. On such a failure, the script's job-log error names each of `api_error_status`, `api_error` and
`terminal_reason` that the execution file's last `result` message sets to a non-null value. When `api_error_status` or
`api_error` is set, the turn ended on an API error, and the error also names `api_error_type` and the error text in
`result`. On any other turn, `result` holds text Claude wrote, and the script never prints it. When the message sets
none of the three, the error says no API-error fields were recorded and names whichever of `is_error` and `num_turns`
the message sets. When the execution file is missing or unreadable, the error says so instead.

- `category-classify-opencode` runs on a fresh runner, so nothing the Claude run wrote reaches it.
- Its `Prefetch PR context` step saves the output of the `gh` commands the Claude prompt names: `gh pr view`,
  `gh pr diff --name-only`, and the full `gh pr diff` when a `pyproject.toml` changed.
- OpenCode runs in that context directory with read, grep and glob only, and without a GitHub token. It receives
  the Claude prompt, through the `category-prompt` YAML anchor, plus `TOOL_GUIDANCE` from
  `.github/scripts/category_classify_opencode.py`, which names each prefetched file. Edit the classification rules
  in the Claude step's prompt only.
- The answer must end with one JSON object whose only field is an allowed `category`. Prose before the object passes,
  and so does a Markdown code fence that wraps the object and ends the answer, as in `PR Review Checks`. Any other
  answer fails the job, and no label is applied. `category-apply` applies the category from whichever job set it.

# OpenCode falls back from OpenCode Go to the GLM Coding Plan

douwebot's OpenCode fallback, `Category Classify`'s OpenCode fallback and OpenCode threat detection start every
OpenCode run on `opencode-go/deepseek-v4.1-flash` with `OPENCODE_API_KEY`, a Console key for the Go workspace. A
`PR Review Checks` review starts on the same model unless
[`PR_REVIEW_MODEL_CHAIN`](#pr_review_model_chain-replaces-the-pr-review-checks-chain) replaces its chain.
`run_with_fallback` in `.github/scripts/douwebot_opencode_run.py` hands a refused run down this chain:

1. `opencode-go/deepseek-v4.1-flash` with `OPENCODE_API_KEY`.
2. `zai-coding-plan/glm-5.4` on the Z.AI Coding Plan, with `ZAI_API_KEY`.

OpenCode 2.2.5's bundled catalog lacks `glm-5.4`, so each Coding Plan run's config declares the model with its
`MODEL_DECLARATIONS` entry. The entry sets the 1,000,000-token context and 131,072-token output limit that
[models.dev](https://models.dev/api.json) lists, and Z.AI's low reasoning effort (`reasoning_effort: "low"`).

A run moves to the next link when OpenCode exited non-zero and one of these holds:

- The provider refused the run before its first step: the event stream has no `step_finish` event, and its last
  `error` event has a type the refusing provider hands over. That is `provider.go-limit` or `provider.quota` from Go,
  and `provider.quota` or `provider.rate-limit` from the Coding Plan. OpenCode 2.2.5 retries a rate
  limit within the run before it writes `provider.rate-limit`, and does not retry the other types; see `isRetryable`
  in [`provider-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/ai/src/provider-error.ts) and
  `toSessionError` in
  [`to-session-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/session/to-session-error.ts).
- The provider answered 410 Gone before the run's first step, which OpenCode 2.2.5 types
  `provider.invalid-request`. OpenCode Go answered this way for `hy4-flash-free` once it stopped serving it
  on 2026-11-30, so retrying that link could not serve. A 410 of any other type is handled like any other error
  of that type.
- The OpenCode Zen free link, which runs with no key, refused the run before its first step with `provider.auth`. Zen
  answers 403 `RegionError` for a model it does not serve in the runner's country, and OpenCode 2.2.5 types any 401 or
  403 `provider.auth`. No key of the link's own is at fault, so the next link takes the run. A keyed link's
  `provider.auth` still fails the run: it means a wrong or missing key.
- The Coding Plan rate-limited the run after it took steps: the stream has a `step_finish` event, and its last
  `error` event is a `provider.rate-limit`. The job log says that model rate-limited the run after it took steps, and
  names the link that restarts it.

`PR Review Checks` hands a review on in two more cases, which no other caller does:

- An OpenCode Go or Mistral link failed the run with `provider.transport`, `provider.internal`,
  `provider.invalid-output` or `provider.quota`, before or after the run took steps. OpenCode 2.2.5 retries a failed
  step up to 10 times when `isRetryable` in
  [`provider-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/ai/src/provider-error.ts) accepts
  its error; see [`step.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/session/runner/step.ts)
  and [`model-retry.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/model-retry.ts). So such an
  error in the stream either outlasted those retries or was one OpenCode does not retry, and another provider can still
  serve the review. A quota spent mid-review, such as Mistral's Vibe budget, is not the next link's quota, so the next
  link can still serve.
  The job log says that model failed the run with that type, and names the link that restarts it.
- A link other than the last served an answer the review rejects. The job log names the reason and the link that
  restarts the review. The last link's rejected answer fails the review.
  - Before a link hands such a review on, an answer that fails the schema (`AnswerInvalid`) gets one correction turn.
    `run_with_fallback` continues the run's session with `opencode run --session`, or a Vibe run's with `vibe --resume`,
    in the same environment and stream. The turn's message names only the rejection reason, and asks for the same review as only the JSON
    object.
  - The turn runs with what is left of the run's step budget: its config's `steps`, or Vibe's `--max-turns`, is the
    budget minus the steps the run took, because OpenCode 2.2.5 and Vibe 3.2.0 count each new message's steps from 1.
    It also gets only the rest of the time budget.
  - The answer the turn returns is validated again. A valid one serves the review on that link. A rejected one hands
    the review on. So does a turn whose OpenCode process exits non-zero: the job log and the run's span name its
    error as for any failed run. A turn that reaches the time or step budget ends the review `INCOMPLETE`, as a first
    run does.
  - The turn's steps and tokens count toward its run's. Any other rejection, such as a stream that did not stop
    normally, hands the review on without a turn. The job log says the turn started.

The next link runs the whole run again from scratch, as its own `Attempt`. Each link runs a run at most once. Outside
`PR Review Checks`, no caller passes `restart_errors`, so Go hands a run on only before its first step, and a
`provider.quota` after a step fails the job. The Coding Plan, the last link there, never restarts a run. The chain
leaves out a link without its key.

OpenCode 2.2.5 types any HTTP 402, and a Z.AI HTTP 429 whose message names a plan, quota or balance limit,
`provider.quota`. Those 429s include the 5-hour, weekly and monthly windows (`1308`, `1310`, `1316` to `1321`), an
expired plan (`1309`), a plan without the model (`1311`) and an empty balance (`1113`). OpenCode types every other 429
`provider.rate-limit` and retries it within the run, such as `1302` request-rate limits and `1305` overload; see
`classify` in [`provider-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/ai/src/provider-error.ts).
A configured chain's next link takes a run the Coding Plan refused either way, or rate-limited after steps.

Every other failure fails the job, including a rejected key, a provider outage, a time-budget stop, a timeout and an
invalid answer that no case above hands on, and a refusal or rate limit on the last link. A fallback run, a restart
included, gets only the rest of the time budget. OpenCode 2.2.5 reads the Coding Plan key from `ZHIPU_API_KEY` only, so
each Z.AI run sets that variable to the key `ZAI_API_KEY` holds. Each run's config allows only its provider and pins
the `title`,
`compaction` and `summary` agents to its model. Its environment holds no provider key but that account's. The job log names the
model and the plan that served the run. When a run's process fails, the job log names that run's model, its plan, and the
`type` and `status` of its stream's last `error` event. It also names the provider's `error.code` from that event's
response body, such as Z.AI's `1302` request-rate limit or `1305` overload, both of which OpenCode types
`provider.rate-limit`. A body without an `error` object gives its top-level `code` instead. A Vibe run's failure is named
from Vibe's own records instead; see [`PR_REVIEW_MODEL_CHAIN`](#pr_review_model_chain-replaces-the-pr-review-checks-chain).
For a `provider.go-limit`, it also names the OpenCode Go usage window that refused the run,
from the response body's `metadata.limitName`, such as `5 hour`, `weekly` or `monthly`, and the event's `retryAfterMs`,
which OpenCode sets from the response's `Retry-After`; see `goLimit` and `providerError` in
[`to-session-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/session/to-session-error.ts).
It prints a type only when the type is shaped like OpenCode's own, such as `provider.auth`. It prints a code only when
the code is one to six digits, a window name only when it is shaped like one, and a retry-after only when it is an
integer. It never prints the error message or the rest of the response body, which can repeat the provider's response
and, for a Go limit, names the Go workspace. When douwebot, `PR Review Checks` or threat detection rejects a run's
stream or answer, the job log names the reason: a fixed message from `final_text` in
`.github/scripts/douwebot_opencode_result.py`, the sorted validation error types, or the exception's class name. A
`json_invalid` type adds the JSON parser's message, such as `trailing characters at line 40 column 1`, only when it is
shaped like fixed text and a line and column. It never prints model text, because the answer can hold a private
report. A Z.AI run sends Z.AI the same content a Go run sends Go. Start any new CI OpenCode run through
`run_with_fallback`.

With `LOGFIRE_TOKEN` set, `run_with_fallback` makes each run export OpenCode's spans and logs to Logfire over OTLP.
douwebot's OpenCode fallback, `Category Classify`'s OpenCode fallback and `PR Review Checks` set the token. Each
run's resource attributes name the repository, `github.run_id`, `github.run_attempt` and `github.job`, then the
caller's attributes. They end with the run's plan as `opencode_fallback.plan`, and its place in the chain, counting
from 1, as `opencode_fallback.attempt`. OpenCode's own spans carry no model or plan attribute, so only
`opencode_fallback.plan` names a run's plan there. A restart is its own attempt. The `PR Review Checks` review span
adds `pr_review_checks.restarted` when the review's chain moved past a run that took a step or served a rejected
answer.

As each run ends, `run_with_fallback` also exports an `OpenCode run` span for it, under the service
`opencode-fallback`, so a later run's failure cannot drop it. Each span carries its run's resource attributes above,
`opencode_fallback.provider`, and the run's model as `opencode_fallback.model`. The model tells apart links on one
provider that run different models, such as two OpenCode Go links of a configured chain. Each span also counts the
`step_finish` events in the run's stream and the tokens they report,
every kind summed as in `pr_review_checks.tokens`, as `opencode_fallback.steps` and `opencode_fallback.tokens`, a failed
or handed-over run's included. A run that did not serve has an error status. A run whose answer `PR Review Checks`
rejected before it handed the review on adds `opencode_fallback.rejected`. A run that took a correction turn adds
`opencode_fallback.correction_turn`. A served run with it served the turn's answer, unless the review span's outcome is
`INCOMPLETE` because the turn reached the time or step budget. When the run's process failed, the span
adds the error type, status, provider code, Go usage window and retry-after the job log names, as
`opencode_fallback.error_type`, `opencode_fallback.error_status`, `opencode_fallback.error_code`,
`opencode_fallback.limit_name` and `opencode_fallback.retry_after_ms`, and whether the stream holds a `step_finish`, as
`opencode_fallback.step_finish`. Outside the job log, these spans are the only record of how a run the chain moved past
failed. A `PR Review Checks` review's run spans are children of its review span; every other chain's runs share a trace
of their own.

Threat detection does not set the token. Its `gh-aw.detector.result` span records each detection's usage and outcome,
and the provider and plan of its last run, which the detector step writes as its `provider` and `plan` outputs.

The Coding Plan runs draw on the same account as the gh-aw agent workflows and Pydanty; see
[Shared Z.AI account limits](#shared-zai-account-limits). `PR Review Checks` starts several reviews per pull request
in parallel, so one Go limit can move all of them onto the Coding Plan at once.

## `PR_REVIEW_MODEL_CHAIN` replaces the `PR Review Checks` chain

`PR Review Checks` reads the repository Actions variable `PR_REVIEW_MODEL_CHAIN`. When the variable holds a valid
chain, each review runs that chain instead of the chain above. No other caller reads the variable. When the variable
is unset, empty or invalid, or names no secret that is set, the review runs the chain above. An invalid value, or one
that names no secret that is set, adds a job-log warning that never repeats the value.

Edit the variable under **Settings → Secrets and variables → Actions → Variables**. The next review uses the new
value without a pull request. A user with write access can edit it. Never put a key in the variable: the public job
log prints the review step's environment, and
[variables render unmasked](https://docs.github.com/en/actions/concepts/workflows-and-actions/variables).

The value is a JSON list of entries, tried in order. Each entry holds exactly two fields:

- `model`: an OpenCode `provider/model` id, such as `opencode-go/hy4-flash-free`.
- `secret`: the name of the repository secret the link runs with, or `null` for a provider that serves without a key.

`CHAIN_LINKS` in `.github/scripts/douwebot_opencode_run.py` pairs each provider with the secrets it accepts. An entry
outside this table makes the whole value invalid:

| Provider | `secret` | Plan the job log names |
|---|---|---|
| `opencode-go`, OpenCode Go | `OPENCODE_API_KEY` | `OpenCode Go` |
| `opencode-go`, a second OpenCode Go subscription | `OPENCODE_API_KEY_2` | `OpenCode Go 2` |
| `zai-coding-plan`, the GLM Coding Plan | `ZAI_API_KEY` | `the Coding Plan` |
| `opencode`, OpenCode Zen | `null` | `the OpenCode Zen free tier` |
| `mistral`, Mistral's API through Mistral's Vibe CLI | `MISTRAL_API_KEY` | `Mistral Vibe` |
| `mistral`, a second Mistral subscription | `MISTRAL_API_KEY_2` | `Mistral Vibe 2` |

The review step passes each secret by a fixed `secrets.<NAME>` expression, never by `secrets[...]`. The runner hands
an entry's key only to the provider the table pairs it with. So the variable cannot send a key to another provider,
and cannot reach any other secret. Nothing in a pull request reaches the variable: the review step runs default-branch
code, and only users with write access set repository variables. To add a provider or a secret, open a pull request
that adds its `Provider` to `CHAIN_LINKS`, its row to the table above, and its secret to the review step's `env`.

An entry changes only its link's model. Each link keeps its provider's hand-over errors and restart rules from above,
the `PR Review Checks` cases included:

- A link whose secret is empty is left out.
- Consecutive entries on one model rotate by the run number plus the check's place in the `detect` matrix, so they
  take turns being tried first.
- The config of each configured link's run declares the link's model, so OpenCode 2.2.5 runs a model its bundled
  catalog lacks, such as `hy4-flash-free`. The declaration is the model's `MODEL_DECLARATIONS` entry, or empty for a
  model without one. An empty declaration leaves a model the catalog has unchanged.
- Without a key, OpenCode 2.2.5 sends Zen the key `public` and runs only Zen's free models. A keyless link to a paid
  Zen model, such as `opencode/gemini-3.1-pro`, fails with `provider.no-route` and fails the review. Zen's free usage
  is limited. Zen reports a spent allowance as `FreeUsageLimitError`, which OpenCode 2.2.5 types `provider.free-limit`.
  Zen hands a run on after `provider.auth`, `provider.free-limit`, `provider.quota` or `provider.rate-limit` before the run's first
  step, and restarts a run only after the review rejects its answer.
- A Zen run sends Zen the same content a Go run sends Go. Zen offers free models
  for a limited time. Before you add one, check its data retention on
  [Zen's model list](https://opencode.ai/v2/docs/console/models/).
- A Mistral link runs Mistral's Vibe CLI instead of OpenCode, with the key of the Mistral Pro subscription its
  entry's `secret` names. Its entry's `model` is `mistral/` and the Mistral model id, which the run's Vibe config
  declares. Mistral bills usage through Vibe to the subscription's Vibe allowance, and the same key's usage through any
  other client, a raw API call or OpenCode included, to its API allowance; see
  [Mistral's billing](https://docs.mistral.ai/admin/billing-usage/subscriptions). A spent API allowance answers 402
  `2303`, a spent Vibe allowance 402 `2304`; see Mistral's
  [error codes](https://docs.mistral.ai/resources/error-glossary). When the variable names a `mistral/` model,
  `setup-douwebot-tools` installs the Vibe that its `vibe-requirements.txt` pins. DeepSeek V4.1 Flash on Mistral reasons
  only when a request sets `reasoning_effort` ([Thinking](../../docs/capabilities/thinking.md#mistral)), so the run's
  Vibe config gives `deepseek-v4-1-flash-1017` `thinking = "high"`, which Vibe sends as `reasoning_effort: "high"`.
  - Vibe runs headless with only `read_file`, which reads a file or lists a directory. Vibe 3.2.0 has no grep or glob
    tool: it searches through `bash`, which the run never gets. The review prompt names each CLI's own tools (`TOOLS`
    in `.github/scripts/run_pr_review_check.py`). Vibe still lists its other builtins to the model, but
    headless Vibe denies every call to them, and every read outside the working directory, because nobody can approve
    one. Never run it with `--auto-approve`, `--trust` or `--add-dir`.
  - `CONFIG` in `.github/scripts/mistral_vibe.py` turns off telemetry, update checks, the remote model catalog,
    connectors, MCP servers, subagents and background processes, and keeps git and `AGENTS.md` out of the prompt.
    Without `--trust`, Vibe loads no config, hooks or skills from the checkout. Vibe still fetches the managed
    config of the key's Mistral organization, which outranks both the local config and `--enabled-tools`. Never set
    tools, tool approvals, MCP servers or connectors in that managed config: every Mistral review would get them.
  - One Vibe turn is one model call, so `--max-turns` is the step budget. A run at that limit exits 3 without an
    answer, and the review ends `INCOMPLETE`. At the time budget the runner stops Vibe with SIGTERM, after which Vibe
    still exports its usage. A correction turn continues the session with `--resume`.
  - The job log and the `OpenCode run` span give a failed Vibe run the error type OpenCode 2.2.5 gives the same HTTP
    status: `provider.quota` for a 402, `provider.rate-limit` for a 429, `provider.internal` for a 5xx, and
    `provider.transport` for a failure without a response. They read the status and Mistral's code from the failed call
    Vibe's session journal records. Vibe retries a 408, 409, 425, 429, 500, 502, 503, 504, 520 or 529, or a transport
    failure, for up to 5 minutes before it gives up, and never retries a 402. The job log leaves out Vibe's own stderr,
    which repeats the provider's response body. A Mistral link hands a run on after `provider.quota` or
    `provider.rate-limit` before the run's first step, and restarts it after a `provider.rate-limit` once it took steps,
    as the Coding Plan does. It also restarts a run after the `PR Review Checks` failures that restart a Go link. Vibe
    exports no telemetry of its own; the runner's spans record its runs.
  - Mistral's per-minute token limit does not count cached prompt tokens. A Mistral run sends Mistral the same content
    a Go run sends Go. Before a chain names a Mistral link, turn model training off in the key's Mistral org, in both
    its Vibe toggle (Admin panel → Manage → Vibe → Privacy) and its API toggle (Admin panel → Privacy), which are
    [separate](https://help.mistral.ai/en/articles/455207).

This value runs the chain above, then falls back to Hy4 Flash on Go, then to Hy4 Flash on Zen's free tier:

```json
[
  {"model": "opencode-go/deepseek-v4.1-flash", "secret": "OPENCODE_API_KEY"},
  {"model": "zai-coding-plan/glm-5.4", "secret": "ZAI_API_KEY"},
  {"model": "opencode-go/hy4-flash-free", "secret": "OPENCODE_API_KEY"},
  {"model": "opencode/hy4-flash-free", "secret": null}
]
```

# A copy of the repository picks the `CI` Linux runner

The `CI_LINUX_RUNNER` repository variable sets the runner label of `check` and of every Linux job
it depends on, including the jobs of `pax-web.yml`, except `harness-bubblewrap-integration` and
`harness-kubernetes-integration`. It also sets the label of the `latest-versions-canary.yml` jobs
that `ci.yml` runs on tags. Those two reusable workflows read it wherever they run, so it also
moves the build that `pax-bleeding.yml` publishes and the scheduled canary of
`latest-versions-canary-nightly.yml`. A fork or other copy sets it when GitHub's standard runners
are too small or unavailable for those jobs. Leave it unset in pydantic/pydantic-ai: unset, each
job runs on its fallback label, `ubuntu-24.04` for `test-all-extras` and `ubuntu-latest` for the
rest.

- Set it to one static label. Each job's `runs-on` reads the value as that job's only label.
- Choose a runner that matches GitHub's Ubuntu 24.04 image. `test-all-extras` starts the
  image's PostgreSQL 16, `test-durable-exec` and `test-fastmcp-3` start its `postgresql` service
  for the embedded Hatchet engine, and several harness integration jobs start Docker containers.
- GitHub passes no configuration variables to a run for a pull request from a fork. Those runs
  use the fallback labels.
- The Linux leg of `test-pax-clipboard` reads the variable. Its macOS and Windows legs stay on
  GitHub's runners.

The release and docs-deploy jobs run only in pydantic/pydantic-ai, so a tag pushed to a copy
starts none of them.

# Only `main` saves uv caches

The repository's Actions cache storage holds 40 GB. GitHub evicts the least recently used caches
past that limit, and a merge group restores only its own caches and `main`'s (#15958). So only a
run on `main` saves a uv cache, and the cache set `main` saves must fit in that limit.

Give a new uv cache key only to an environment that no job caches yet. A job that installs another
job's environment, or all but a few packages of it, restores that job's key with
`save-cache: false`. Only the job whose environment holds the others' saves the shared key, because
the first save fixes the key's contents. `test-all-extras` saves the `all-extras` key at each
Python, about 3 GB each below Python 3.14, and `quality`, `docs-only`, `test-examples` and
`test-harness-browser-use` restore it.

# `PRIORITY_SLA_POST` turns on the scheduled priority SLA comments

`priority-sla.yml` comments on each open P1 or P2 issue that sat past its window.
`issue_pr_attention_monitor.py` → `priority_sla` holds the rules that decide which issues are due.

- A scheduled run posts only when the `PRIORITY_SLA_POST` repository variable is `true`.
- Unset or any other value makes a scheduled run a dry run. Its summary lists the comments it
  would post, and it posts nothing.
- A manual run ignores the variable. It posts only when its `dry_run` input is off.

Edit the variable under **Settings → Secrets and variables → Actions → Variables**. The next
scheduled run reads the new value without a pull request.

# Code owners review dependency, CI config and durable runtime changes

`.github/CODEOWNERS` owns three scopes:

- **Dependency and build config**, owned by `@DouweM`, `@adtyavrdhn`, `@mpfaffenberger` and
  `@dsfaccini`: every `pyproject.toml` and `uv.lock`, `.pre-commit-config.yaml` and `Makefile`.
- **Everything under `.github/`**, owned by `@dsfaccini` only: workflows, actions, scripts and the
  rest of the directory. `CODEOWNERS` itself is the exception: `@DouweM` and `@adtyavrdhn` own it
  too, so the durable runtime owners see every ownership change.
- **The durable runtime and its deep harness integrations**, owned by `@DouweM` and `@adtyavrdhn`
  only: the runtime under `pydantic_ai_slim/pydantic_ai/durable_exec/`, every harness durable
  engine (a `BaseDurabilityCapability` subclass), the harness's shared durable helper, and the
  `SubAgents` code that runs a delegated agent run inside a durable unit. Other capabilities that
  use `@durable_operation` or check for durable execution stay outside this scope. `CODEOWNERS`
  lists the exact paths.

GitHub requests a review from the owners of each path a PR changes. That request is not a merge
gate. The `main` ruleset has no `pull_request` rule, so it does not require code-owner review, and
the ruleset is meant to stay that way. Do not describe an owner's approval as required for a merge.

GitHub reads `CODEOWNERS` from the PR's base branch, so a PR that edits it requests review from the
current owners.

# Agentic workflows (`gh-aw`)

The `pydantic-ai-*` workflows in this directory are [agentic workflows](https://github.com/githubnext/gh-aw) authored as human-editable `<name>.md` sources (frontmatter + prompt) that **compile** to a generated `<name>.lock.yml`. GitHub Actions runs the `.lock.yml`, never the `.md`.

Compile with [gh-aw v1.3.1](https://github.com/github/gh-aw/releases/tag/v1.3.1), which ships AWF v0.29.14.
It is the first release that skips `Parse agent logs for step summary` when the engine step was skipped
([gh-aw#78623](https://github.com/github/gh-aw/pull/78623)). A step that fails before the engine then stays the
run's only failed step, instead of sitting behind a protected-capture error.
The review failure reporter needs v1.2.1 or newer to read trusted pre-agent eligibility outputs
after detection errors ([gh-aw#74939](https://github.com/github/gh-aw/pull/74939)).
v1.3.1 grants `id-token: write` to every lock's `activation` and `conclusion` jobs, for gh-aw's admission steps
([gh-aw#78818](https://github.com/github/gh-aw/pull/78818)). The grant does not depend on configuration.
gh-aw emits admission steps only when `aw.json` sets `"admission": true` or a source sets `on.admission`.
Neither is set here, so no step in these locks mints a token.
`shared/engine-zai.md` sets `max-ai-credits: -1`; AWF accepts that value only from v0.29.1.
`shared/engine-zai.md` imports the public Pydantic AI engine at a commit and pins runtime 0.79.0, that commit's
`lock_version`. Keep each workflow's root engine block model-only; the shared import owns identity and credentials.
The engine definition's `Preinstall Pydantic AI coder agent` step installs the runtime from the `requirements.txt` the
imported commit names by blob id and sha256, with `pip install --require-hashes --no-deps`, wheels only. It is the agent
job's first package install. The lock also holds the packages of the workflow policy that `stage-gh-aw-agent.sh` stages,
and `ripgrep`, whose `rg` binary `install-sandbox-tools.sh` exposes in the sandbox. Neither script installs anything itself.
The step installs the lock when its `GH_AW_ENGINE_VERSION`, which gh-aw sets from `engine.version`, is unset or equals
`lock_version`. `engine-runtime-lock` accepts only the equal value, so set `engine.version`. With any other version, the
step takes the override path that [`docs/harness/gh-aw.md`](../../docs/harness/gh-aw.md#the-workflow-file) documents.
To change the runtime, import a later commit of `src/pydantic_ai_harness/gh-aw/pydantic.md`, set `engine.version` to
its `lock_version`, and recompile. The release run recompiles the definition's lock with `--upgrade` for each final
release, so moving the import to a later commit also moves the rest of the closure. No Dependabot entry names the
lock's directory.
The `quality` job of `ci.yml` installs the imported commit's lock and imports the workflow policy on it, so it fails when
the lock leaves out a package the policy needs.
Each workflow reads its model from the `GH_AW_ZAI_MODEL` repository variable.
Keep `GH_AW_MODEL` on `glm-5.3-flash`, so a lock from before #14254 cannot reach `glm-5.4`.
On an approval, `CI Review` runs the PR's merge ref, which keeps its old lock while the PR conflicts with `main`.
A lock from before #14254 reads `GH_AW_MODEL` and has neither GLM-5.4's pricing nor its low effort.
A later lock that reads `GH_AW_MODEL` runs `glm-5.3-flash` at low effort.
`build_model` in `pydantic_ai_gh_aw_shim/cli.py` sends Z.AI's low effort, `output_config.effort: "low"`, on every request
unless `ANTHROPIC_BASE_URL` is unset or names `api.anthropic.com`.
Z.AI's Anthropic-compatible endpoint maps any enabled `thinking`, a token budget included, to its default `max` effort
([Z.AI](https://docs.z.ai/devpack/latest-model)).
`shared/engine-zai.md` sets the overload fallback, `PYDANTIC_AI_OVERLOAD_FALLBACK_MODEL`, to `glm-5.3-flash`.
When Z.AI refuses a request to the configured model as overloaded, with HTTP 529 `overloaded_error` or code `1305`,
`workflow_model` in `pydantic_ai_gh_aw_shim/agent.py`
sends that request to the fallback, on the same client and at the same low effort.
Z.AI's Anthropic endpoint sends `1305` as HTTP 529 `overloaded_error`, which the SDK retries before the fallback.
A `1305` sent as HTTP 429, as Z.AI's code table lists it, falls back only after the shim's 429 retries:
up to `RATE_LIMIT_RETRY_SECS` (10 minutes), less inside the run's time reserve.
Each later request tries the configured model first.
Each fallback writes an `is overloaded` line to the job log, and the request's `chat` span names the model that served it.
Every other error fails the run as before, an overloaded fallback included.
While `GH_AW_ZAI_MODEL` names the fallback model, runs have no fallback.
Price the fallback in `shared/engine-zai.md`: `ai-credits-accounting` and `compiled-runner-contract` pin its model and price.
`stage-gh-aw-agent.sh` configures the existing request limits in an isolated Pax
settings store. It also outputs the staged shim's source digest, which `shared/engine-zai.md`
passes to the engine as `LOGFIRE_SERVICE_VERSION`. Workflow `engine.args` is ignored by this compiler's public-engine path.
`shared/engine-zai.md` also sets the agent job to GitHub's 360-minute maximum and detection to 20 minutes;
gh-aw would otherwise cap them at 60 and 10.
The public engine ignores `tools:` allowlists, and gh-aw rejects `bash: []` or a command list for it.
`NO_SHELL_WORKFLOWS` in `pydantic_ai_gh_aw_shim/agent.py` withholds the shell by workflow name; mark each
such source with a comment naming that set. Every other workflow gets an unrestricted shell.

- **Never hand-edit a `*.lock.yml`.** It is generated — the header says so. Manual edits are silently overwritten on the next recompile, and until then the running workflow diverges from its source.
- **After editing a workflow `*.md` source, recompile and commit the regenerated `*.lock.yml` in the same change** — a `*.md` edit without its recompiled lock is incomplete, and source and lock drift apart:

  ```
  gh aw compile --action-mode action --action-tag v1.3.1
  ```

- **Recompilation is required for anything the lock bakes in:** a source's frontmatter (`on:` triggers, `permissions`, `tools`, `safe-outputs`, jobs, path/`detect` filters) and its `imports:` shared fragments (`shared/*.md`) are inlined into the lock at compile time.
- **Exception — runtime-resolved prompts need no recompile.** Agent prompts under `shared/prompts/` are fetched at run time (via the `fetch-dynamic-prompt` action / a Logfire-managed variable), not baked into the lock, so editing one takes effect on the next run without recompiling.

gh-aw labels the issues it opens itself `agentic-workflows`, such as the `[aw] Detection Runs` tracker.
Its issue cleanup operation closes only issues with that label.
gh-aw reads that name from `issue_label` in [`.github/workflows/aw.json`](https://github.com/github/gh-aw/blob/v1.3.1/pkg/workflow/repo_config.go). This repository's `aw.json` does not set it, so the name stays `agentic-workflows`.
`aw.json` leaves the `activity_report` and `forecast_report` jobs out of `agentics-maintenance.yml`, because both restore caches.
gh-aw v1.3.1 still lists their operations, `activity_report` and `forecast`. Dispatching either one runs nothing.
The repository's own automation, such as the provider-health controller, uses `area:agentic-workflows`.

## The agent job's setup steps run before a PR checkout

The agent job runs every setup step before a step that checks out a PR:

- `shared/checkout.md` and `pydantic-ai-stale-issues-finder.md` set `checkout.pull-request: false`,
  which drops gh-aw's `Checkout PR branch` step. A sweep stays on the branch it started on, even
  when a dispatch's `aw_context` names a PR.
- `CI Review` starts on the default branch on every event, and runs that branch's
  `.github/scripts`. Its pre-agent step `Check out the PR head` is its only checkout of the PR.
  `Restore agent config folders from base branch` follows it and stands in for the gh-aw step of
  that name, which compiles only with gh-aw's own PR checkout.
- Put no setup action, package manager, version manager or workspace script after a step that
  checks out a PR. The `agent-setup-checkout` check of the [policy guard](#policy-guard) enforces it.

## OpenCode threat detection

gh-aw runs threat detection only on its Copilot, Claude and Codex engines.
`shared/engine-zai.md` sets `safe-outputs.threat-detection.engine: false` and runs our own detector as detection post-steps.
`.github/scripts/gh_aw_opencode_detect.py` runs OpenCode with `opencode-go/deepseek-v4.1-flash` and its [Coding Plan fallback](#opencode-falls-back-from-opencode-go-to-the-glm-coding-plan).
The post-steps check the script out from the default branch and install OpenCode with `setup-douwebot-tools`.

- Keep the detector step's id `detection_agentic_execution`. gh-aw's conclusion step reads that step's outcome.
- The detector sends the prompt gh-aw renders to `GH_AW_PROMPT`. It checks the agent's outputs, never the PR under review.
- OpenCode runs with douwebot's read-only lockdown in `/tmp/gh-aw/threat-detection`. It cannot read the repository workspace.
- A valid verdict writes `detection_result.json` without reasons and `detection_result_full.json` with them.
- An invalid verdict writes `THREAT_DETECTION_STATUS: reason=invalid_report_exhausted` to `detection.log`, which concludes as `parse_error`.
  An OpenCode failure is retried `GH_AW_HARNESS_MAX_RETRIES` times. A Coding Plan fallback runs inside its attempt and does not count as a retry.
  After the last retry fails, the detector writes `reason=engine_error`, which concludes as `agent_failure`.
  An invalid verdict is not retried.
  A run that reaches the script's deadline, two minutes before the step's 15, writes `reason=engine_timeout`, which concludes as `agent_failure`, and stops.
  Warn mode turns each of these three into a `warning` and a comment on the `[aw] Detection Runs` tracker.
- Keep gh-aw's `threat-detect` install: its conclusion step runs `threat-detect conclude`.
  gh-aw v1.3.1 also installs AWF, its container images and the Copilot CLI in the detection job. The detector uses none of them.

## Weekly agent instructions audit

`pydantic-ai-weekly-ce-audit.md` audits tracked context engineering (CE) Markdown weekly and on manual dispatch, proposing at most one focused trimming PR or a noop.
An existing workflow PR stops primary inference; threat detection remains enabled.

`.github/scripts/weekly_ce_audit.py` inventories committed objects, resolves tracked aliases, and rejects incomplete reported coverage or edits outside existing canonical instruction Markdown.
Workflow sources, imports, distributed package instructions and the packaged gh-aw definition remain report-only.
Keep candidate edits in a separate worktree and the reviewer checkout at the immutable policy base.

A fresh read-only Task must assess the actual diff, template exemption and scope of cited maintainer agreement.
Typos, broken links and small documentation improvements may omit an issue; nontrivial changes need an existing aligned issue assigned to the workflow actor, or noop.
For non-exempt proposals, host validation checks frozen issue identity, open state, assignment, cited maintainer authority and closing reference.
It also checks staged evidence and binds the review to the candidate, task and PR metadata; semantic classification belongs to the mandatory reviewer.
The agent job records the approved proposal in its `weekly-ce-audit` artifact.
The publication job publishes a pull request only when the ingested request equals that approved proposal.
Local Task evidence is an execution check, not attestation against a compromised coordinator.

The separate PR publication job uses the existing Docs app and retains protected-file review.
The validator's regressions live in `.github/scripts/test_weekly_ce_audit.py`; use the compilation rules above when changing the workflow source.

## Shared Z.AI account limits

Treat Pydanty, these workflows and the [OpenCode fallback](#opencode-falls-back-from-opencode-go-to-the-glm-coding-plan)
as consumers of one Z.AI account. The GitHub `ZAI_API_KEY` and Pydanty's production credential use that account.
Correlate overlapping workflow and Pydanty requests when investigating rate-limit failures.
Include delegates and SDK retries in the request timeline.

Record the endpoint, model, HTTP status, provider `error.code`, and any `Retry-After` or quota reset time.
For abnormal streaming termination without an error code, record `finish_reason`.
Use [Z.AI's error codes](https://docs.z.ai/api-reference/api-code) to distinguish
`1302` request rate limits, `1305` temporary overload, and quota exhaustion such as `1308` or `1310`.
HTTP 429 alone does not identify the failure.

Check the [Coding Plan usage policy](https://docs.z.ai/devpack/usage-policy) for concurrency.
Check the [usage credit allowance](https://docs.z.ai/devpack/overview#usage-credit-allowance) for 5-hour and weekly quotas.
Concurrency changes with plan tier and resource availability.
Read account-specific values from the [rate-limit console](https://z.ai/manage-apikey/rate-limits).
Do not infer an account limit from Pydanty's observed concurrency or the provider's project-count recommendations.
A healthy usage-quota check does not establish spare request concurrency.

## Z.AI provider health

Every Z.AI-backed workflow must import `shared/provider-health.md` and include
`needs.provider_health.outputs.ready == 'true'` in its top-level gate. Keep its
existing eligibility and security conditions. Reference
`${{ needs.provider_health.outputs.ready }}` in the prompt body so gh-aw hoists
the custom job before activation; after compilation, verify `activation.needs`
includes `provider_health` and that `provider_health` does not depend on `activation`.
If a workflow has a local engine config, forward the same workflow, event, and
stable task-key values that `shared/engine-zai.md` forwards.

The provider-health job checks out the default branch and runs outside the agent
container. It writes a decision summary and the `provider-health` artifact for every
decision. A blocked gate must skip inference without emitting a passing review or other
fabricated agent result. The non-model provider-health monitor owns incident issue
creation and recovery. Do not enable gh-aw's generic failure-as-issue reporting or its
failed-job reporting (`report-failed-jobs`) for these workflows.

Every decision, the gate's and the agent-start recheck's, also exports one
`Z.AI provider health decision` span over OTLP/HTTP JSON:

- The controller reads the OTLP endpoint, `Authorization` header, service name and resource
  attributes that `shared/otel-logfire.md` compiles into each lock's workflow-level `env:`.
  Add no Logfire secret to these jobs or steps.
- Without the token, as on fork pull request events, it sends nothing. A failed export prints a
  warning and never changes the decision or the exit code.
- It sends with redirects disabled, as the Z.AI quota check does.
- `github.job` is `provider_health` for the gate and `agent` for the recheck. The recheck joins
  gh-aw's agent-job trace. The gate runs before gh-aw starts that trace, so its span starts its own;
  join the two by the `github.run_id` resource attribute.
- The span carries `provider_health.ready` and `.reason`, and repeats them with the artifact's quota
  fields as `provider_health.primary.ready`, `.reason` and `.quota.*`. These names are kept so
  existing Logfire queries keep matching.
- `PR Review Checks` gives the controller to the `telemetry` check as a joint path, so the
  `general` check still reviews it.

The runner's `Workflow finished` log adds `failure_kind` and `http_status` from the failure the
record receives, and `zai_error_code` from a model HTTP error's body.

`shared/engine-zai.md` gives the engine `ZAI_API_KEY`. The AWF api-proxy receives it, and
`awf --exclude-env` keeps it out of the agent container. Keep the recheck's step id
`agent_start_health`: the steps after it read its outputs.

The agent job waits for its engine concurrency slot after `provider_health` decides,
sometimes for hours. Incidents and quota exhaustion from that wait must still stop
inference. `shared/provider-health.md` therefore reruns the same check as the agent job's
first pre-agent step, before any workspace script runs:

- It fetches the controller from the default branch through the contents API. Do not run a
  workspace copy: the workspace can hold the branch a run is dispatched on.
- It forwards the same environment as the `provider_health` job.
- It replaces the `provider-health` artifact, so the monitor reconciles the decision the run
  acted on. When that upload fails, the record and the monitor read the gate's decision instead. The monitor never
  reads a failure of these steps as a setup failure. A recheck
  that errors opens no incident, like an error in the `provider_health` job.
- A blocked decision fails the agent job before the engine step. Do not write a `noop`
  instead: `detection` runs on any agent output and would still spend a detection pass.

A blocked recheck concludes the run as `failure`. For **CI Review**, `flag_failed_review`
then labels the PR `ci-review-failed`. Keep `ZAI_API_KEY` in the
`provider_health` job, these host steps, the `record` step of the `provider_health_record` job
below, and the OpenCode threat detection step. gh-aw allows no secret in the agent job's post-steps. The agent container gets no Z.AI
credential beyond the engine's own.

The monitor reads a run's terminal result from a record a host job writes, not from the
agent's own output. After the agent job, including a failed one, `shared/provider-health.md`
runs the `provider_health_record` job. It checks out the default-branch controller, reads the
engine's terminal `session.result` from this run's `agent` artifact, and adds `run-result.json`
to the `provider-health` artifact. gh-aw's parser wrote that `agent-session.jsonl` on the agent
host from the engine's verified recording. The record keeps the failure kind the runner
reported. It marks a provider-scope kind confirmed only when the job's own Z.ai check observes
the same condition: the credential rejected with HTTP 401 or 403, or the plan's quota exhausted.
That check uses `ZAI_API_KEY`. The record accepts `--health-artifact` without reading it, because older locks pass it.
gh-aw runs the job only after threat detection passes cleanly, and detection skips the model
when the agent left no output or patch. A failed record does not fail the run. Without a valid
record (the run predates the job, detection did not pass, or the record failed), the monitor
reads the `agent` artifact, which never confirms a provider failure.

The monitor serializes only incident work. Its `triage` job runs for each allowlisted
completion without a concurrency group and stops before it reads incidents. The `monitor`
job runs the completions `triage` hands over, plus scheduled and manual recovery, in one
job-level group with `queue: max`. Both jobs download the same artifacts with identical
steps; change them together. Keep the group on the job: a workflow-level group queues
every completion, and GitHub cancels new runs once 100 are pending, which drops
reconciliations and delays the hourly recovery. A job skipped by `if:` takes no queue
slot. GitHub does not document this. In CI Review's job-level `gh-aw-claude-CI Review`
group, the `agent` job of [run 39817346813](https://github.com/pydantic/pydantic-ai/actions/runs/39817346813),
skipped by its `if:`, resolved at once, while the queued `agent` job of
[run 39813059269](https://github.com/pydantic/pydantic-ai/actions/runs/39813059269) waited
71 minutes before it started. Scheduled recovery stays in the group because it can open
the same provider incident as a completion.

Older compiled workflows that pass `MINIMAX_API_KEY` without a `ZAI_API_KEY`
environment entry are intentionally blocked without an operational incident.
They fetch this controller from the default branch, so the skip applies even
before their branch receives the provider migration. Update the branch from
`main` to restore agent runs. An empty or missing Z.ai credential in current
configuration blocks the run; the provider-incident rules below say which runs open an incident for it.

The controller keeps one assigned operational incident for a matching failure
scope and marks it with both `area:agentic-workflows` and `pydanty:meta`. Leave both labels
in place: `pydanty:meta` keeps the automatic `@claude` issue/comment workflow from
starting on controller metadata. Do not create a second issue for the same open
provider, workflow, or task incident.

A provider incident, marker key `zai`, blocks every Z.AI workflow. An incident with any other provider key, such as
`minimax` or `zai:backup`, blocks nothing, and no recovery closes it; close it by hand. Open one only on provider-wide
evidence:
exhausted or unverifiable quota, rejected credentials, or a 429 whose Z.AI code is a
documented account or plan limit (runner kind `plan_limit`). A rejected credential or plan
limit from the agent run needs the host record's confirmation; unconfirmed, it opens a
workflow or task incident like other typed failures. Keep these outcomes local to their run:

- Any other 429 that outlasts the runner's retry window (runner kind `rate_limit`), such as
  `1302` request-rate limits and `1305` overload. A healthy quota check cannot show spare
  concurrency, so such an incident has no recovery signal. An exhausted plan still blocks
  the next run at its quota check.
- A 403 `max_cache_misses_exceeded` from AWF's API proxy (runner kind `cache_miss_limit`).
  `awf` starts the proxy with each run's containers and removes it when the run ends, so
  its count of consecutive cache misses spans one run's root agent and sub-agents, and the
  next run starts a fresh count. Z.AI never saw the refused request, so the host record
  runs no Z.ai check for it.
- A gate on a `pull_request`, `pull_request_review` or `pull_request_review_comment` event
  that ran without `ZAI_API_KEY` (diagnostic `missing_api_key`). GitHub withholds the Actions
  secrets from these events on fork pull requests and when Dependabot triggers them. Gates on
  other events, and the scheduled check, still open an incident for a missing key.

Before the gate passes or incident reuse creates an issue, re-read a list that returned no
readable incident. During a GitHub Issues degradation the labeled list returned HTTP 200 with
no readable incident of any age or scope. Each read writes its pages' HTTP status, issue and
unreadable counts, request IDs, and the incident numbers it saw to the job log and step summary.

The trusted health check calls `GET https://api.z.ai/api/monitor/usage/quota/limit`
with the raw key of the account it checks in the `Authorization` header. Recognize
`TOKENS_LIMIT` and `CREDIT_LIMIT` rows. Both quota windows must be valid:
unit `3` / number `5` is the 5-hour window, and unit `6` / number `1` is the weekly window.
`percentage` is the percentage used, so remaining quota is `100 - percentage`; `nextResetTime` is
epoch milliseconds. An omitted reset or explicit `null` is valid only when `percentage` is `0`;
a missing or null reset is invalid when quota has been consumed. A missing
or malformed required window makes health unknown and keeps agent workflows
gated. No quota-resource repository variable is needed.

Unknown quota results may include one of these fixed diagnostic categories:
`missing_api_key`, `invalid_request`, `http_error`, `timeout`, `tls_error`, `network_error`,
`invalid_encoding`, `invalid_json`, `invalid_response`, `invalid_response_code`,
`unsuccessful_response`, `invalid_limits`, `invalid_limit_row`,
`invalid_window_unit`, `invalid_window_number`, `duplicate_window`,
`invalid_percentage`, `invalid_reset_time`, or `missing_windows`. The artifact may
also include a numeric HTTP status. These values contain no provider response text,
request headers, URL, credential, or exception message. Version 1 artifacts without
diagnostic fields remain valid. Diagnostics explain the unknown result; they do not
change gate or recovery policy. Only `missing_api_key` changes incident creation, and only
on the pull request events listed above.

For manual provider recovery, run **Agent Provider Health** with `workflow_dispatch`
and enter the incident's number as `recover_issue`. The controller finds that one
open, marked incident whose provider key is `zai`.
It never closes another incident in the same run. A fresh health check must pass before the controller closes the
named incident. The hourly scheduled run closes Z.ai plan-limit, quota-exhaustion, and unknown-quota incidents after a
fresh healthy check, once the recorded reset time has passed or, when none was recorded, once the incident is an hour
old. Keep the hour: closes within minutes of opening were followed by a new
incident within minutes.
Credential and configuration incidents need operator attention rather than automatic recovery.

For a workflow-scoped incident, dispatch the affected workflow from the repository's
default branch and set `recovery_issue` to its incident number. This lets one fresh
manual run bypass that matching workflow blocker; it does not close the incident.

Task incidents block only the exact task key in their marker. Manual task keys include
the run ID, so a fresh dispatch has a new identity and can run with healthy quota
without `recovery_issue`. This input never closes an incident.

For **CI Review**, provide `aw_context` as JSON with `item_type` set to
`pull_request` and `item_number` set to the PR number. Verify the fresh run executed
the agent and model.

For workflow incidents, and task incidents the hourly run does not retire, inspect the
affected host stage and output, link that evidence to the incident, and close it manually.
A green run that skips the model or affected stage is not proof.

The hourly scheduled run retires a task incident that can no longer block a run.
That is the case when the pull request is merged or closed, when its head moved off the SHA in
the key, or when the manual dispatch run in the key has concluded. The run comments the state
it read once, then closes the incident. A retired incident records no recovery. Do not
describe a retired task as a same-target recovery. Close a task incident manually when its
key names neither a pull request head nor a manual dispatch run, such as a scheduled run's key.

The health controller never enables a disabled agent workflow. After a fresh healthy
provider-health check, an operator may deliberately enable a disabled workflow.

## Policy guard

`.github/scripts/agentic_workflow_guard.py` statically checks these workflows in CI. Every check encodes a defect that actually reached `main` and burned model budget before anyone noticed (see #6766) — a failure here is a real bug, not a style nit:

| Check | Rejects | Why it matters |
|---|---|---|
| `dangling-needs` | any `if:`, `outputs:`, `env:`, `with:` or `run:` referencing `needs.<job>` where `<job>` isn't a dependency of that job (outside `if:`, only inside `${{ }}` — elsewhere the text is literal) | The expression evaluates to empty rather than failing. In `if:` that skips the job or step — and **a job skipped by `if:` reports success**, so the required check stays green while the agent never runs. In `outputs:`/`env:`/`with:`/`run:` nothing skips at all: the step runs with an empty value, so a wrong action call or shell variable goes through looking healthy. This is the mechanical enforcement of ["A custom job named in `if:` must also appear in the prompt"](#a-custom-job-named-in-if-must-also-appear-in-the-prompt) — it reads the recompiled lock, so it catches the missing prompt reference whatever the cause. |
| `provider-health-*` | a Z.AI source missing the shared gate, generic failure-as-issue or failed-job reporting left enabled, a compiled activation graph that cannot see `provider_health`, an agent job that does not rerun the default-branch check with the gate's environment, the Z.AI key and the step id `agent_start_health`, and stop before its engine step when blocked, a workflow without the host job that records the agent job's terminal result, a monitor that accepts unlisted workflows or itself, or a monitor that queues completions `triage` did not hand over | A missing dependency can spend inference budget during a provider incident or make the recovery monitor loop on its own completions. A queue of every completion overflowed at 100 pending runs, dropped reconciliations, and delayed scheduled recovery ([run 39816847357](https://github.com/pydantic/pydantic-ai/actions/runs/39816847357)). |
| `provider-engine-config` | a shared threat-detection engine other than `false`, or a workflow-local engine override, whose endpoint or credential differs from the shared primary engine, or an empty shared primary endpoint or credential | Engine overrides drift when the provider endpoint or secret changes, which can send requests to the wrong provider or make them fail authentication. |
| `assigned-alert-metadata-gate` | the `@claude` issue and comment entry points lack an exclusion for `pydanty:meta` issues | Operational incidents may mention `@claude`; assigning or commenting on the alert must not start an agent on controller metadata. |
| `at-claude-maintainer-threads` | an `at-claude` job in `at-claude.yml` whose `if:` does not require `write` or `admin` permission from the thread author, or whose `claude-code-action` step does not take `include_comments_by_actor` from `get-pr-info`, or whose `if:` does not skip an empty author list | `at-claude` ran on any same-repo thread a maintainer mentioned `@claude` on, and the action built Claude's context from every comment on it. The action reads an empty `include_comments_by_actor` as every commenter. |
| `at-claude-setup-checkout` | an `actions/checkout` step in `at-claude.yml` without `ref: ${{ github.event.repository.default_branch }}`, or with `repository` or `github-server-url` | The setup steps then run the default branch's `Makefile` and local action on every event, as [Privileged pull request workflows run only on same-repository branches](#privileged-pull-request-workflows-run-only-on-same-repository-branches) requires. `claude-code-action` checks out the pull request itself, after them. |
| `safe-output-job-max` | a `safe-outputs.jobs.*` entry with no `max:` | The default is 1; extra items land in an `errors` array nothing reads. Set it explicitly even when 1 is right. |
| `prompt-path-outside-workspace` | prompt text pointing at `/tmp/gh-aw/...` | Outside the agent's file-tool root — `Read` rejects it and the agent burns turns rediscovering the file. Stage context under `$GITHUB_WORKSPACE`. |
| `timeout-declared` | a source with no `timeout-minutes:` | An unbounded agent can spend a full run and be killed with nothing to show. |
| `job-timeout-env-missing` / `job-timeout-env-mismatch` | a source whose `env.PYDANTIC_AI_JOB_TIMEOUT_MINUTES` is absent, or set to something other than its `timeout-minutes` | The shim derives the agent's own wall-clock budget from that variable, because gh-aw's `GH_AW_TIMEOUT_MINUTES` is set only on the failure-handler step and never reaches the agent container. Drift means the agent either stops early and wastes the time it was granted, or overruns and is killed with nothing emitted. Every new workflow trips this until it declares the pair. |
| `job-timeout-too-short` | `timeout-minutes:` at or below the shim's teardown headroom (2) | The shim reserves that headroom for container teardown and artifact upload, so it falls back to 30 minutes rather than granting a non-positive budget — the agent then runs far past the point Actions kills the job. |
| `compiler-version-drift` | locks built by different gh-aw versions | Catches a partial `gh aw compile`. |
| `compiled-runner-contract` | missing public Pax execution, runtime pin, workflow policy, Z.ai credential exclusion, the engine's `ZAI_API_KEY`, a `PAI_MODEL` that does not read `vars.GH_AW_ZAI_MODEL`, or an overload fallback other than the priced `glm-5.3-flash` | The compiled job must install the pinned runtime and preserve the workflow policy and proxy boundary. A new lock must not read `GH_AW_MODEL`, which [stays on the model older locks are priced for](#agentic-workflows-gh-aw). Without an overlay entry, AWF priced `glm-5.3-flash` at `default-ai-credits-pricing`, GLM-5.3's rates ([run 45253041224](https://github.com/pydantic/pydantic-ai/actions/runs/45253041224)). |
| `awf-binary-version` | an installer pin differing from the bundled version or generated schema URL | The compiler installs AWF directly. Its binary must match the configuration schema. |
| `ai-credits-accounting` | an AWF provider overlay with unverified prices or per-million values in per-token fields | GLM accounting uses verified Z.ai API rates. Z.ai published no GLM-5.4 API price as of 2026-11-23, so GLM-5.4 uses GLM-5.3's. GLM-5.3-Flash, the overload fallback, uses its own. Provider overlays use USD per token; default pricing uses USD per million. AWF retains its fixed 10,000-credit cap independently of configurable budgets. |
| `daily-aic-guardrail` | a lock that compiles gh-aw's daily AI-credits guardrail step, matched by the script it runs (`check_daily_aic_workflow_guardrail.cjs`) | On every activation the guardrail lists the artifacts of each run from the past 24h to total their AI credits: about 700 REST calls per CI Review activation in [run 39522281523](https://github.com/pydantic/pydantic-ai/actions/runs/39522281523). That spend exhausted the repo's `GITHUB_TOKEN` rate limit. AI credits do not measure the Z.AI Coding Plan quota; provider health gates that quota. Disable the guardrail with `max-daily-ai-credits: -1` in each source's own frontmatter. gh-aw removes the guardrail only for that value. A `-1` in an import such as `shared/engine-zai.md` only drops `GH_AW_MAX_DAILY_AI_CREDITS`: the scan step compiles but skips, and the conclusion job's `if: always()` cache restore, write, save and `aic-usage-cache` upload still run whenever the conclusion job runs. |
| `engine-runtime-lock` | an agent job whose first package install is not the hash-locked runtime install of the engine definition `shared/engine-zai.md` imports, a step before it that the guard cannot tokenize, or a `GH_AW_ENGINE_VERSION`, from that step's own environment or else the job's, other than the step's `lock_version`. A pip, `python -m pip`, `uv pip`, `uv tool` or pipx install counts when `shell_commands` reads it as a command, with flags in any position | Each run installs the packages one lock pins. With another `engine.version`, the definition installs the runtime by name and its dependencies resolve at run time. |
| `engine-sys-path-order` | a compiled engine wrapper (`AGENT_MODULE`) with a `sys.path.insert(0, ...)` statement, or a lock with no engine wrapper | The wrapper comes from the engine revision `shared/engine-zai.md` imports. #10347 imported one from before #12818, so every lock put the checkout ahead of installed packages on `sys.path` (#12815). |
| `agent-setup-checkout` | an agent job that, after a step that puts PR content in the workspace and before the engine step, runs a setup action, a package manager, a version manager, an install script, a workspace script, or Python other than with `-I` or `-P` followed by `-c`, `-m` or a script under `$RUNNER_TEMP` or `/tmp` | See [The agent job's setup steps run before a PR checkout](#the-agent-jobs-setup-steps-run-before-a-pr-checkout). An `actions/checkout` step puts PR content in the workspace unless its `ref` is the default branch, or is unset or `github.ref`, `github.sha` or `job.workflow_sha` on an event other than `pull_request*` and `merge_group`. |
| `logfire-import` / `logfire-compiled` / `logfire-network` | a Z.AI source missing `shared/otel-logfire.md`, a lock missing the compiled OTLP settings, or a compiled firewall missing any of the six Logfire ingest hosts | Three Z.AI workflows reached `main` without trace export (#19). The import and compiled settings enable export; the firewall must allow the ingest hosts or it silently blocks traces. |
| `lock-not-regenerated` | a changed `*.md` (or `shared/*.md` import) without its recompiled lock | Enforces the rule above. Checks that source and lock changed *together*, not that the lock was actually recompiled — `gh aw compile` is still on you. |

Run it locally before pushing:

```
uv run python .github/scripts/agentic_workflow_guard.py check --base-ref origin/main
```

Pass both the script project and changed file paths to Pyright, e.g. `uv run pyright -p .github/scripts .github/scripts/agent_provider_health.py`. The root Pyright project skips dot directories, even when a file is named explicitly.

When adding a check, pair it with a regression test in `test_agentic_workflow_guard.py` built from the configuration that actually broke — the existing cases are reconstructed from the parent commit of the PR that fixed each one.
