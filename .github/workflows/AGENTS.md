# Naming

Check names are what humans and agents refer to when they talk about CI, so they are
descriptive rather than generic. `douwebot` performs the maintainer-voice standards review,
driven by the repo's `AGENTS.md` and `agent_docs/*.md`:

| Name | Where | Runs when |
|------|-------|-----------|
| `douwebot` | `bots.yml` | only when a `User` with `write` or `admin` permission applies the **`douwebot` label** to a same-repository PR. Claude Opus 5.5 reviews. A rejected Claude subscription window reruns the review with `refuseless/deepseek-v4.1-flash-fast` and its [OpenCode Go fallback](#opencode-falls-back-from-refuseless-to-opencode-go). Deletes the label when it finishes. A trusted publisher posts structured findings as one formal `APPROVE`, `REQUEST_CHANGES`, or incomplete `COMMENT` review. |
| `douwebot:review-agent-config` | `bots.yml` | one explicit review request for one PR head; the labeling sender must be a `User` with current `write` or `admin` permission. The label is not standing approval. |

`douwebot` treats every finding as blocking unless its comment starts with `Optional:`. Repository-rule violations in `AGENTS.md` or `agent_docs/*.md` are blocking and cannot be marked `Optional:`. It returns `REQUEST_CHANGES` while any blocking finding remains outstanding, including unaddressed findings from earlier review rounds, without duplicating comments. It returns `APPROVE` after a complete review with no outstanding blocking findings; optional findings may remain, always inline, so that resolving their threads settles them. The prompt keeps an approval's discussion empty: discussion has no thread, so nothing would settle a point made there. Incomplete coverage returns `INCOMPLETE`, which the publisher records as `COMMENT`. A host-verified closed PR or moved head needs no publication and ends successfully. A new review cannot clear douwebot findings already on a head, so a later request for that head skips the review and comments with a link to the review that left them, unless a maintainer dismissed that review and it left no inline findings; an approval's optional findings stop blocking once their threads are resolved; a head with a clean approval, an incomplete review or a failed run is reviewed again, an incomplete one to complete its coverage even when its findings already block the head. The reviewer assesses choices against issue guidance and repository standards; a missing issue link or separate human sign-off alone does not block review. Both review labels use the OpenCode fallback. It has read, grep and glob tools, but no live GitHub or Git commands. It uses the prefetched review context and returns `INCOMPLETE` if missing information prevents a complete review.

`.github/scripts/douwebot_opencode_result.py` unwraps a Markdown code fence that ends the OpenCode answer.
It then validates the JSON object that ends the answer, so prose before the object passes, even prose that holds a `{`.
Text after the object or the closing fence still fails.

The review jobs hand the result to the publisher as an artifact, never a job output: GitHub drops a job output
whose value contains any secret's value, even by coincidence, and the publisher then got an empty result.
The publisher fails with a message naming the cause when the artifact is missing or empty.
Before uploading, both review jobs run the default branch's `douwebot_secret_guard.py` on the result, with each
secret the job can see passed as a `GUARD_*` variable, because an artifact and a PR review are not scrubbed.

If GitHub rejects inline publication with HTTP 422, retry once with the findings in the review body.
Recheck the live head before that retry. Preserve the verdict; body findings still prevent a clean approval.
Cancellation keeps ordinary-label cleanup and comments that the review did not finish, naming no cause and saying per label how to run it again. Report actual review or publisher failures separately.

The `douwebot:review-agent-config` label requests one review only from its first `labeled` event. The workflow checks the sender's current repository permission, the event's immutable head against the live PR head, and that the label is still present before each reviewer starts. API errors, non-`User` senders, reruns, stale heads, and removed labels deny the request. An ordinary `douwebot` event never inherits approval from the label. To retry or approve a new head, a maintainer removes and reapplies the label; do not rerun the old event. The workflow never removes this label automatically because an old run could consume a newer request.

Removing the approval label cancels in-flight work on a best-effort basis; a cancelled Claude Code reviewer stops its session, but cancellation may not stop an OpenCode reviewer that has already started. Both review labels share the per-PR concurrency group, so removing the approval label can also cancel an ordinary review, and reapplying it starts another workflow run that uses that shared slot.

Unrelated label additions and removals use unique concurrency groups so their no-op runs cannot replace queued review requests.

`shared/engine-refuseless.md` sets `engine.concurrency` for every importer: one agent run at a
time per workflow. A workflow cannot override it. gh-aw allows one `engine` across a
workflow and its imports, and strict mode rejects secrets in a workflow's own
`engine.env`.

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
agent never fired once, reporting false-green on every PR (#6766). After changing such a gate,
check the recompiled lock: `activation.needs` must list the job, and the job itself must
**not** have `needs: activation`.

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
  with the `workflows` permission, such as Dependabot. That author can already run any workflow
  with the repository's secrets through a `push` trigger.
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
restores no cache on such an event. `setup-douwebot-tools` caches nothing. A job that caches its tools
restores them with its own `actions/cache/restore` step, only when `github.ref` is `refs/heads/main`, and
passes `cache-hit` to the action; a job on a pull request event installs the pinned tools every run.
Give `setup-uv` `enable-cache: false` in such a job: its default, `auto`, caches on `pull_request`.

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

A run that Dependabot starts gets Dependabot's secrets, not the Actions secrets these jobs use, so
the labelling jobs and `PR Review Checks` skip it. After each Dependabot push, a maintainer removes
and reapplies `trusted:ci-run`. Until then the head has no `PR Review Checks` status.

The review and report labels check their own sender instead. `douwebot`,
`douwebot:review-agent-config`, `trigger:docs-preview`, `trigger:ci-duration-report` and
`trigger:latest-versions` each require the sender's `write` or `admin` permission. The triage role,
below write, can apply labels. `latest-versions-canary-pr.yml` handles `trigger:latest-versions` with
`contents: read` only, so it leaves the label on the PR.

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

# `actions.lock` pins every action a workflow runs

`.github/workflows/actions.lock` is the workflow lockfile that `gh actions-lock` writes. It lists the
action refs each workflow uses, and the remote actions that its `$/` local actions use. The refs that a remote
action itself uses sit under `dependencies`. GitHub checks an onboarded workflow against `actions.lock`
at job start, and `actions-lockfile.yml` runs `gh actions-lock --verify` on a pull request or merge group
that changes `.github/`. That job is not a required check.

Not to be confused with `.github/aw/actions-lock.json`, gh-aw's own pin store, a separate file that
`gh aw compile` writes.

- Write it with `gh actions-lock --no-narrow`, and no flag for local actions. Without `--no-narrow` the
  tool rewrites each SHA pin to a tag, and the next `gh aw compile` restores the SHAs.
- Change an action or its pin in any workflow, or add or remove a workflow, and run
  `gh actions-lock --no-narrow` in the same change. A new workflow ships its lockfile entry.
- Recompile gh-aw with `gh aw compile --action-mode action --action-tag v1.3.1 --actions-lock`: that one
  step refreshes the lockfile too.
- Keep the SHA pins in the workflow files. The lockfile adds to them.
- `gh actions-lock` runs only through `gh` with the extension at `v0.5.1`, the version
  `actions-lockfile.yml` installs.
- A local action called with `./` runs shell steps only: see [`./` or `$/` for a local action](#-or--for-a-local-action).
- A Dependabot bump of an action pin changes the workflow files and not `actions.lock`, and `actions lockfile` is not
  a required check. Before merging one, a maintainer runs `gh actions-lock --no-narrow` on its branch and pushes the
  lockfile. Nobody has observed Dependabot updating `actions.lock` here. On the first bump after this file
  merges, check whether the PR carries the lockfile change, and drop this bullet when it does.

# `./` or `$/` for a local action

The workflow lockfile tool follows `$/` into a local action and locks the remote actions it uses, but cannot
follow `./`. A `./` action therefore runs shell steps only: a remote `uses:` inside it stays outside the lockfile.

`$/` resolves to the commit of the running workflow, which is the pull request's merge commit on a
pull request event. `workflow_dispatch` runs any ref. So choose by the job's privilege, as
[Privileged pull request workflows run only on same-repository branches](#privileged-pull-request-workflows-run-only-on-same-repository-branches)
defines it:

- **A job with a read-only token and no secret** calls `$/.github/actions/<name>`. It already runs the
  pull request's copy. `ci.yml`, `pax-web.yml`, `pax-web-bundle.yml` and `live-service-images-daily.yml`
  call `setup-uv` and `build-pax-web-ui` this way.
- **A privileged job** checks out the default branch and calls `./.github/actions/<name>` for a
  shell-only action (any job may call one with `./`): `setup-douwebot-tools`, `fetch-dynamic-prompt` and `install-subprocess-isolation-deps`.
  When it needs a remote action, it calls that action itself: the disabled `harness-localstack-integration` job
  calls `astral-sh/setup-uv`. Never call `$/` from such a job, and never add a `uses:` of a remote action
  to a shell-only action or an `if: false` step that restates one.

A privileged job that runs on `schedule` or `workflow_dispatch` only may check out the workflow's own commit
(`job.workflow_sha`, or no `ref`) instead of the default branch. A manual run then uses the ref it was started
on, which only a user with write access can pick; `test_write_permission_caches.py` allows it.

Nothing tests that a job with a read-only token and no secret calls `$/`.

zizmor's `self-repository` audit, which asks for `$/` everywhere, is off in `.github/zizmor.yml`.

# Every hand-written `setup-uv` call pins uv's version

Pin every hand-written `astral-sh/setup-uv` call with `version: "0.13.7"`, the same value in each, so a uv released
that day cannot break CI (0.14.0 fails `uv run --script` on a script with no lockfile under `UV_FROZEN=1`). gh-aw's compiled
`*.lock.yml` files install uv through gh-aw, set no `UV_FROZEN`, and stay as generated.
`.github/actions/setup-uv/action.yml` holds the grep that finds every pin.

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

`Gate: dependency cooldown exemption approved` guards the cooldown that `[tool.uv] exclude-newer` sets. It holds every
dependency to releases of a minimum age, and `[tool.uv.exclude-newer-package]` exempts single packages from that
window. An exemption lets a release that is hours old into the lock, and from there into a published package's floor.

- **Triggers.** The gate compares what uv applies at the merge base and at the head, and needs the approval for
  any of these. Edge cases (renames, moves between directories, non-UTF-8 text, durations no `timedelta` holds) are in
  the docstrings and tests of `cooldown_exemption`.
  - **A widened cutoff.** The gate parses the cutoffs uv applies in every directory with a changed `pyproject.toml` or
    `uv.toml`, the `[options]` table of every changed `uv.lock` and of `.github/scripts/pydantic-ai-runner.lock`, and
    the inline `[tool.uv]` metadata of every changed script in `COOLDOWN_SCRIPTS`. A frozen install reads the lock
    alone, so a lock whose `[options]` grew an exemption lifts the cooldown without touching the other files. It
    triggers on a new `exclude-newer-package` entry, an entry whose cutoff moves later or to `false`, and the global
    cutoff moving later, to `false` or being removed. The cutoffs of a `[[tool.uv.index]]` entry (its own and its
    `exclude-newer-package`) and of the `pip` table (`[tool.uv.pip]`, or `[pip]` in a `uv.toml`) count the same way.
    Removing or tightening an exemption does not trigger it. A bare date counts as its latest possible instant on the
    new side and its earliest on the old one, because uv reads it in the machine's time zone.
  - **A cutoff the gate cannot order.** It counts as later. That includes every spelling uv rejects (a capitalized or
    misordered unit, a leading space, an ISO week date) and every value of a type uv rejects (a number, a list, a
    table), because uv then ignores the whole `[tool.uv]` table. A changed file that does not parse fails this gate
    only, and the job.
  - **Where uv looks.** uv takes `uv.toml` over `pyproject.toml`, skips a `pyproject.toml` with no `[tool.uv]` and reads
    the nearest parent directory's file, so a nested project that gains a `[tool.uv]` table of its own stops
    inheriting the parent's cutoffs; the gate compares what each directory inherits. A workspace member keeps no
    cutoffs of its own: uv starts at the workspace root, so a member resolves to the root (`members` and `exclude`
    globs without `**`; a glob it cannot read leaves the directory judging its own file). A script's inline
    `[tool.uv]` overrides the root's cutoffs key by key for `uv run --script`, so the gate compares the root's cutoffs
    with the inline ones laid over them.
  - **A source outside the registry.** A new or changed `[tool.uv.sources]` entry (in a `pyproject.toml` or a script's
    inline block) that takes its package from `git`, a `url` or a `path` outside the repository skips the registry's
    cooldown, so it triggers like an exemption. A workspace, index or in-repository path source does not.
  - **Text tripwire.** Every other file under `.github/` (workflows, composite actions, scripts, prompts) and the root
    `Makefile`, which CI runs, is matched as text, not parsed: a diff that adds, changes or removes a line mentioning
    `exclude-newer` or `exclude_newer` (the `--exclude-newer*` flags, the `UV_EXCLUDE_NEWER*` variables), `no-config`
    or `no_config` (`--no-config`, `UV_NO_CONFIG`) or `config-file` or `config_file` (`--config-file`,
    `UV_CONFIG_FILE`), in any case, triggers the approval, a comment edit included. The last two make uv ignore the
    files that hold the cutoffs. A rewrite that drops the cutoffs, such as the one in `latest-versions-canary.yml`, is
    caught the same way. For every changed file whose diff has no such line the gate also compares the matching lines,
    each with the less indented lines above it (its job and step), at the merge base and at the head, so a line that a
    diff leaves as context but moves to another step counts. That costs two reads a file, so it compares at most
    `MAX_TEXT_COMPARES` files: a pull request with more changed files than that under `.github/` or at the `Makefile`
    needs the approval, unread. An added or removed file whose diff GitHub sent is not compared and uses none of
    that budget: its diff holds every line, so it decides alone. A symbolic link is the exception: its diff holds only
    its target, so it is compared. A renamed file that holds a matching line counts as changed.
  - **Pushes and renames.** The pusher walk reads each file at the path it had at that push, from the renames that git
    reports between the push and the head, so a push before a later rename keeps its pusher excluded. A rename git
    does not detect (a heavily edited file) is not followed. A commit that git cannot compare with the head (a force
    push dropped it, or 100 files or more changed since, as after a merge of the base branch) has no known paths, so a
    push to or from it counts as a change to the keys: its pusher is excluded and the approval must postdate it.
- **Passes.** Without a trigger, at once. With one, only when a `User` with `write` or `admin` permission has an
  `APPROVED` review on the current head (the review's `commit_id` is the head) that no later review of theirs
  requested changes on or dismissed. The review must also postdate the newest push that changed a widened key, because
  GitHub can move a review's `commit_id` to a later head. The approver is neither the author nor any account that
  pushed a change to one of the widened keys that the head still carries: the walk of
  `Gate: .github changes by a maintainer` (`head_pushers`), run over each widened key and recording every account. The
  log must trace the branch back to its base, or the gate fails.
- **Limits.** A hand-edited version pin that leaves `[options]` alone is not an exemption and is not read. The
  lockfile's per-index cutoffs, if it records any, are not read. A changed cooldown file that is a symbolic link at
  the merge base or the head fails this gate only, and the job, because uv reads its target; the gate finds one in the
  listing of the file's directory, and does not check whether a parent directory is a link. The scripts that CI runs
  with `uv run --script` are listed in `COOLDOWN_SCRIPTS`, and a test fails when a tracked file with inline script
  metadata is missing from it: add a new script there in the PR that adds it. A `[tool.uv]` table that uv
  rejects (an unknown key, a bad value) lifts the cutoffs, and the gate does not validate uv's schema. In a
  `pyproject.toml` the lock comparison catches it: the lock then needs a relock, `uv lock --check` and the
  `uv sync --locked` of `test-pax-web` fail until one drops `exclude-newer-span` from `[options]`, and that edit
  of `uv.lock` triggers. In a `uv.toml` or a script block uv stops with an error. A member of a workspace changed
  into or out of the workspace by an edit to the root's `members` is not re-judged. The pusher
  walk compares each push's changed paths (one compare read, trusted only when the push's `before` is an ancestor of
  its `after`) and reads a cutoff file only when a push touched one, so a long branch costs a comparison per push. A
  push that merges the base branch and keeps a value the base has since narrowed is not attributed to its pusher,
  because the walk counts a push only when the key's value on the branch differs before and after it; the author is
  still excluded, so two accounts are still needed. Each file is read once per commit, and the gate fails when it must
  read more than 200 files or 64 MiB of them, or more than 50 changed files set a cutoff, so a pull request cannot
  spend the repository's API budget at will. A retry of the evaluation reads again. In a merge group it is judged
  live, on the pull request's current base and head, and fails for a pull request that no longer targets `main`. The
  text rule is a tripwire for the direct spellings above and no more. It does not see `uvx` or `uv tool` (too common in
  CI to match), a value set by indirection (`UV_EXCLUDE_NEWER: ${{ env.WINDOW }}` with `WINDOW` changed elsewhere), a
  change to a line that decides whether an unchanged matched line runs (a step's `if:`, the workflow's triggers),
  other spellings that make uv ignore its configuration, a script or lockfile that is not yet in `COOLDOWN_SCRIPTS` or
  `RUNNER_LOCK` (main's copy of the lists decides, so adding one in the same pull request does not judge it there), or
  a file outside `.github/` and the `Makefile`. It skips `review_gates.py`, `test_pr_gates.py` and this file
  (`GATE_FILES`), which name the settings throughout, so an edit to the gate would otherwise trigger itself; those
  files are guarded only by the `Gate: .github changes by a maintainer` one-maintainer rule, like every gate here.
  Main judges every pull request with main's copy of the gate, so a change to the gate takes effect only after it
  merges.
- **Rollout.** The `main` ruleset requires this context, posted by the `pydantic-ai-review-gates` app.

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
longer lists reports success on every `Gate:` status with the description "Already in `main`; merge-group
evaluation skipped.", because nothing waits on it and the pending statuses would otherwise stay; any other answer from
the comparison fails the gate. No verdict trusts the name of a merge group's branch or of a pull request's branch.

The other `Gate:` statuses are judged live too, for each carried pull request that is still open, because a status from
admission can be stale by the time the pull request enters the queue: a wake-up cancelled by a newer event never
re-evaluates it, and a status belongs to the head, not to the base it was judged against, so a pull request retargeted
after admission keeps the verdict it earned against its old base. As at admission, the run reads each pull request's
reviews, review comments and resolved threads, and re-reads them with the pull request after evaluating, retrying up to
three times and failing the gates it judges when they keep changing. It applies the admission rules to the pull
request's current head and base: the size label checks and the clean douwebot approval below, the compliance lock, the
finding dispositions, and the cooldown exemptions. A lookup that fails fails the status. `Gate: review findings
dispositioned` is not a required check, so its merge-group status only reports. A carried pull request that merged or
closed adds nothing to these statuses.

A clean douwebot approval is the latest non-dismissed completed verdict on the current head, with no inline or
review-body findings on that head. The one exception is an inline finding that an approval marks optional with the
`Optional:` prefix: it stops blocking once its review thread is resolved. Blocking findings, unresolved optional ones
and review-body findings still block, resolved or not. A clean retry may
supersede an empty incomplete review, but cannot erase earlier findings. A maintainer can set aside a review's
body findings by dismissing that review. Dismissal doesn't set aside its inline findings: they still block, and a
dismissed approval's `Optional:` findings no longer stop blocking when resolved, because the review is no longer an
approval. The head still needs a clean approval of its own. PR Bots uses a read-only
reviewer and a trusted publisher that binds the result to its run and head. The gate verifies that
receipt, so `CI Review` cannot stand in for douwebot even though both can use the same bot account.
Maintainer-authorized protected-configuration reviews satisfy the same rule.
A clean OpenCode fallback approval satisfies the same gate as a Claude approval. The review body and receipt identify the engine that served the review: `engine=claude`, `engine=opencode` for OpenCode Go, or `engine=opencode-refuseless` for OpenCode on Refuseless. Older reviews carry `engine=opencode-zai`, from the GLM Coding Plan, or `engine=opencode-deepinfra`, from before the Coding Plan replaced DeepInfra. The gate still reads both.
An `engine=opencode-zai` review from before the Coding Plan moved to `glm-5.4` names `glm-5.3-flash` in its attribution.
The gate and the `prior-findings` job read both attributions; `EARLIER_REVIEW_ATTRIBUTIONS` in `publish_douwebot_review.py` lists the earlier ones.

`Gate: compliance lock` fails a PR that adds, changes, deletes or renames a file in `LOCKED_PATHS` of
`.github/scripts/compliance_lock.py`, which lists the module itself, until a maintainer other than its author approves
its head in a review. The approval counts when GitHub records it on the current head, from a `User` with write access,
and after GitHub last received that head: after the newest push of it to the PR's branch in the repository activity
log, and after any force push. The time check exists because GitHub can move an earlier review's `commit_id` to the
head on a later push. It's the newest push, since a branch can leave a commit and later return to it by a
fast-forward, which records no force push. The activity log is GitHub's own record, which deleting workflow runs
doesn't change; commit dates aren't read. A push after the approval needs a new approval, and a head the log shows
no push of fails closed. The gate runs default-branch code like the others, so a PR can't loosen it for itself.
The two people are the PR's author and the approver; who pushed to the branch doesn't count. A maintainer's agents
open and push PRs as that maintainer, so another maintainer approves those, and a maintainer's approval counts on a PR
someone else opened even after their agents pushed to it. The verdict itself is `verdict` in `compliance_lock.py`, so
changing it needs the same approval; `review_gates.py` only reads the reviews, pushes and changed files it needs.
The `pydantic-ai-review-gates` app posts the status, and the `main` ruleset requires it from that app. In a merge
group the gate judges each carried pull request that is still open again, so an approval dismissed or withdrawn after
admission fails the group.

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
`PR Review Checks` and retired gh-aw reviewers (`GH_AW_REVIEWERS`, including `CI Review`) apart on
`github-actions[bot]`. On a thread from an unregistered bot, or a `github-actions[bot]` thread without one
of those receipts, only a reply from a user with write access counts, and the `PR Review Gates` run still
lists the thread as unregistered. Threads a person starts and review-body findings are not checked.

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
Publication is serialized per PR or merge group and marks the `Gate:` statuses pending before setup. A status POST
retries twice on a transient failure (an empty reply, a 5xx, a dropped connection or a timeout), and a final
step that runs on failure or cancellation sets any gate this run left pending to `error`, so a failed run never
leaves a gate pending. API errors or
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
- Each review job runs OpenCode with `refuseless/deepseek-v4.1-flash-fast`, its [OpenCode Go fallback](#opencode-falls-back-from-refuseless-to-opencode-go), or the chain [`PR_REVIEW_MODEL_CHAIN`](#pr_review_model_chain-replaces-the-pr-review-checks-chain) names, and only read, grep and glob,
  or a Mistral link of that chain on Mistral's Vibe CLI with only `read_file`, in the douwebot layout: the head is
  confined to `pr-head/` and its agent instruction files are deleted. The prompt lists and diffs only its check's files; the read tools reach both checkouts
  and the gathered PR context, so the model can trace callers. The job validates the model's answer
  against its schema. As in douwebot, the job unwraps a Markdown code fence that ends the answer, then
  validates the JSON object that ends the answer, so prose before the object passes; text after the
  object or the fence still fails. On a link other than the last, an answer that fails the schema first gets one
  [correction turn](#opencode-falls-back-from-refuseless-to-opencode-go) in its own session. A rejected
  answer reruns the review on the next link of its chain, from scratch; on the last link it fails the review. The
  check's `max_steps` and
  `max_minutes` end a review as `INCOMPLETE`; the defaults are permissive starting values, to be
  tuned down from recorded runs. Token totals are recorded and never capped. With `LOGFIRE_TOKEN`
  set, OpenCode exports its own spans and logs over OTLP, and the runner exports one span per review
  on every outcome, a failed, rejected or cancelled review included. The span names the provider,
  model and plan of the review's last OpenCode run, such as `Refuseless`, and how many runs the
  review took. When the review's run completes or reaches its time budget, the span adds its steps,
  tokens, its input, output and cache-read tokens, and its duration. A validated answer adds the
  outcome, the number of findings, and how many findings the review dropped as outside its files or
  changed lines. A review that
  raised has the outcome `FAILED`, the exception's class name, and an error status. The class is `AnswerInvalid` for
  an answer that failed the schema, and `AnswerRejected` for any other rejected answer. When the last
  run's process failed, the span adds the type, status and provider code of its stream's last
  `error` event, and whether the stream holds a `step_finish`. As each OpenCode run of the review
  ends, a run the chain moved past included, it exports a child
  [`OpenCode run` span](#opencode-falls-back-from-refuseless-to-opencode-go) with the same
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
  not add or remove, and its result keeps only how many it dropped of each severity. The
  `tests-and-dependencies` review job also leaves out, uncounted, a finding that claims a syntax
  error in a changed `with pytest.raises(..., match=f'...')` line by quoting it as `mat'...'`, when
  that line in the head has no such text and the file compiles.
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
  claims the review areas the change materially affects, judged against each area's scope and doc.
  `review_areas.py` is the one table of the 14 areas, with their ids, scopes, doc paths and path floors, and
  the gate later reads the same table. The model answers `areas` as `{area, evidence}` pairs and is told to
  leave an area out when unsure. Its findings and private report are discarded in the review job. `publish`
  accepts only an id that equals a table id and adds `area-review:<id>` for each. A changed path adds no label:
  the path floor in the table is not read by `publish`. It only adds: no code path removes an `area-review:*`
  label, a label already present is left alone, and a label that a `User` with write access removed is not
  added again, because that removal is a maintainer's decision. Each new label and its evidence line, the
  reason the area is affected, go in the review comment, which the new label alone is enough to post. A
  labeler run that failed (no result) adds no label. An INCOMPLETE run's claims still count, and a
  maintainer's removal is the waiver. The labeler never fails the status or the publish: a label API error is
  logged, and a review that only adds labels is posted on a best-effort basis. Model text is untrusted data,
  so evidence is length-limited, flattened to one line and stripped of mentions, tags, code spans and links.
  A label `publish` adds that does not exist yet is created by GitHub with a default color, so a maintainer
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
classification with OpenCode on Refuseless and its [OpenCode Go fallback](#opencode-falls-back-from-refuseless-to-opencode-go).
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

# OpenCode falls back from Refuseless to OpenCode Go

douwebot's OpenCode fallback and `Category Classify`'s OpenCode fallback start every
OpenCode run on `refuseless/deepseek-v4.1-flash-fast` with `REFUSELESS_API_KEY`.
`PR Review Checks`, `Community Demand`, `Feature Digest`, and OpenCode threat detection start on the same model unless
[`PR_REVIEW_MODEL_CHAIN`](#pr_review_model_chain-replaces-the-pr-review-checks-chain) replaces their chain.
Every one of them requires `OPENCODE_API_KEY`, a Console key for the Go workspace.
`run_with_fallback` in `.github/scripts/douwebot_opencode_run.py` hands a refused run down this chain:

1. `refuseless/deepseek-v4.1-flash-fast` on Refuseless, with `REFUSELESS_API_KEY`.
2. `opencode-go/deepseek-v4.1-flash` with `OPENCODE_API_KEY`.

A run moves to the next link when OpenCode exited non-zero and one of these holds:

- The provider refused the run before its first step: the event stream has no `step_finish` event, and its last
  `error` event has a type the refusing provider hands over. That is `provider.go-limit` or `provider.quota` from Go,
  and `provider.quota`, `provider.rate-limit`, `provider.transport`, `provider.internal` or `provider.auth` from
  Refuseless, so the next link also takes a run Refuseless cannot serve. OpenCode 2.2.5 retries within
  the run before it writes `provider.rate-limit`, `provider.internal` or, as it did for a refused connection,
  `provider.transport`, so a Refuseless outage reaches the next link only after those retries. It does not
  retry `provider.go-limit`, `provider.quota` or `provider.auth`; see `isRetryable`
  in [`provider-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/ai/src/provider-error.ts) and
  `toSessionError` in
  [`to-session-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/session/to-session-error.ts).
- The provider answered 410 Gone before the run's first step, which OpenCode 2.2.5 types
  `provider.invalid-request`. OpenCode Go answered this way for `hy4-flash-free` once it stopped serving it
  on 2026-11-30, so retrying that link could not serve. A 410 of any other type is handled like any other error
  of that type.
- The OpenCode Zen free link, which runs with no key, refused the run before its first step with `provider.auth`. Zen
  answers 403 `RegionError` for a model it does not serve in the runner's country, and OpenCode 2.2.5 types any 401 or
  403 `provider.auth`. No key of the link's own is at fault, so the next link takes the run. A Refuseless link hands
  its `provider.auth` over too, and the job log adds a warning annotation that names the plan, never the key,
  so a rejected `REFUSELESS_API_KEY` shows in the run summary. The keyless Zen link adds none. A Go or Mistral link's `provider.auth` still fails the run: it means a wrong or
  missing key.
- A Mistral or Refuseless link rate-limited the run after it took steps: the stream has a `step_finish` event, and its last
  `error` event is a `provider.rate-limit`. The job log says that model rate-limited the run after it took steps, and
  names the link that restarts it.
- A Refuseless link answered 400 or 404, which OpenCode 2.2.5 types `provider.invalid-request`, before or after the run
  took steps. Refuseless's [docs](https://docs.refuseless.com/guides/errors.md) name one 400, `bad_request`, and the job log does not
  hold its body, so the cause of a 400 is unknown. They name 404 `model_not_found` for a model id Refuseless no longer
  serves. The next link can still serve, so the job log says that model refused the run with that status, and names
  the link that restarts it. A Go, Mistral or Zen link handles a 400 or 404 like any other error of its type.

`PR Review Checks`, `Community Demand`, `Feature Digest`, and threat detection (`gh_aw_opencode_detect.py`) also pass
`restart_errors`:

- An OpenCode Go, Mistral or Refuseless link failed the run with `provider.transport`, `provider.internal`,
  `provider.invalid-output` or `provider.quota`, before or after the run took steps. OpenCode 2.2.5 retries a failed
  step up to 10 times when `isRetryable` in
  [`provider-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/ai/src/provider-error.ts) accepts
  its error; see [`step.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/session/runner/step.ts)
  and [`model-retry.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/core/src/model-retry.ts). So such an
  error in the stream either outlasted those retries or was one OpenCode does not retry, and another provider can still
  serve the run. A quota spent mid-run, such as Mistral's Vibe budget, is not the next link's quota, so the next
  link can still serve.
  The job log says that model failed the run with that type, and names the link that restarts it.

`PR Review Checks`, `Community Demand`, and `Feature Digest` also validate each link's answer and hand a run on when:

- A link other than the last served an answer the caller rejects. The job log names the reason and the link that
  restarts the run. The last link's rejected answer fails the run.
  - Before a link hands such a run on, an answer that fails the schema (`AnswerInvalid`) gets one correction turn,
    provided step budget remains (`steps - first_steps > 0`).
    `run_with_fallback` continues the run's session with `opencode run --session`, or a Vibe run's with `vibe --resume`,
    in the same environment and stream. The turn's message names only the rejection reason, and asks for the same answer as only the JSON
    object.
  - The turn runs with what is left of the run's step budget: its config's `steps`, or Vibe's `--max-turns`, is the
    budget minus the steps the run took, because OpenCode 2.2.5 and Vibe 3.2.0 count each new message's steps from 1.
    It also gets only the rest of the time budget.
  - The answer the turn returns is validated again. A valid one serves the run on that link. A rejected one hands
    the run on. So does a turn whose OpenCode process exits non-zero: the job log and the run's span name its
    error as for any failed run. A turn that reaches the time or step budget ends `PR Review Checks` as `INCOMPLETE`,
    as a first run does; `Community Demand` and `Feature Digest` fail the job at the time budget (and hand off on a
    rejected answer at the step budget).
  - The turn's steps and tokens count toward its run's. Any other rejection, such as a stream that did not stop
    normally, hands the run on without a turn. The job log says the turn started.

The next link runs the whole run again from scratch, as its own `Attempt`. Each link runs a run at most once.
`douwebot` and `Category Classify` pass no `restart_errors`, so on their chain Refuseless hands a run on before its
first step, or restarts it after a `provider.rate-limit` or a 400 or 404, and a `provider.quota` after a step fails the job. Go,
the last link there, never restarts a run. The chain leaves out a link without its key.

OpenCode 2.2.5 types any HTTP 402, and a 429 whose message names a quota, balance, usage or budget limit,
`provider.quota`. It types any other 429 `provider.rate-limit` and retries it within the run; see `classify` in [`provider-error.ts`](https://github.com/anomalyco/opencode/blob/v2.2.5/packages/ai/src/provider-error.ts).

Every other failure fails the job, including a time-budget stop, a timeout, a refusal or rate limit on the last link,
and a rejected key, a provider outage or an invalid answer that no case above hands on. A fallback run, a restart
included, gets only the rest of the time budget. Each run's config allows only its provider and pins
the `title`,
`compaction` and `summary` agents to its model. Its environment holds no provider key but that account's. The job log names the
model and the plan that served the run. When a run's process fails, the job log names that run's model, its plan, and the
`type` and `status` of its stream's last `error` event. It also names the provider's `error.code` from that event's
response body, such as Mistral's `1300` rate limit. A body without an `error` object gives its top-level `code` instead. A Vibe run's failure is named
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
report. Start any new CI OpenCode run through
`run_with_fallback`.

With `LOGFIRE_TOKEN` set, `run_with_fallback` makes each run export OpenCode's spans and logs to Logfire over OTLP.
douwebot's OpenCode fallback, `Category Classify`'s OpenCode fallback, `PR Review Checks`, `Community Demand`,
`Feature Digest`, and threat detection set the token. Each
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
every kind summed as in `pr_review_checks.tokens`, as `opencode_fallback.steps` and `opencode_fallback.tokens`,
plus per-kind `opencode_fallback.input_tokens`, `output_tokens`, `cache_read_tokens` and `reasoning_tokens`, a failed
or handed-over run's included. A run that did not serve has an error status. A run whose answer the caller
rejected before it handed the run on adds `opencode_fallback.rejected`. A run that took a correction turn adds
`opencode_fallback.correction_turn`. A served run with it served the turn's answer, unless the review span's outcome is
`INCOMPLETE` because the turn reached the time or step budget. When the run's process failed, the span
adds the error type, status, provider code, Go usage window and retry-after the job log names, as
`opencode_fallback.error_type`, `opencode_fallback.error_status`, `opencode_fallback.error_code`,
`opencode_fallback.limit_name` and `opencode_fallback.retry_after_ms`, and whether the stream holds a `step_finish`, as
`opencode_fallback.step_finish`. Outside the job log, these spans are the only record of how a run the chain moved past
failed. `PR Review Checks`, `Community Demand` and `Feature Digest` run spans are children of their parent span; every
other chain's runs share a trace of their own.

Threat detection's `gh-aw.detector.result` span also records each detection's aggregated usage (across OpenCode and
Vibe attempts via `gh-aw-opencode-detector-usage.json`, falling back to OpenCode streams) and outcome, plus the
provider and plan of its last run, which the detector step writes as its `provider` and `plan` outputs.

## `PR_REVIEW_MODEL_CHAIN` replaces the `PR Review Checks` chain

`PR Review Checks`, `Community Demand` (`community-demand.yml`), `Feature Digest` (`feature-digest.yml`), and gh-aw
threat detection (`gh_aw_opencode_detect.py`) read the repository Actions variable `PR_REVIEW_MODEL_CHAIN`. When the
variable holds a valid chain, each runs that chain instead of the default chain above. douwebot and `Category Classify`
still use the default chain. When the variable is unset, empty or invalid, or names no secret that is set, the caller
runs the default chain above. An invalid value, or one that names no secret that is set, adds a job-log warning that
never repeats the value.

Edit the variable under **Settings → Secrets and variables → Actions → Variables**. The next review uses the new
value without a pull request. A user with write access can edit it. Never put a key in the variable: the public job
log prints the review step's environment, and
[variables render unmasked](https://docs.github.com/en/actions/concepts/workflows-and-actions/variables).

The value is a JSON list of entries, tried in order. Each entry holds exactly two fields:

- `model`: an OpenCode `provider/model` id, such as `opencode-go/hy4-flash-free`.
- `secret`: the name of the repository secret the link runs with, or `null` for a provider that serves without a key.

`CHAIN_LINKS` in `.github/scripts/douwebot_opencode_run.py` pairs each provider with the secrets it accepts. An entry
outside this table makes the whole value invalid, and the caller runs the default chain above, which starts with
Refuseless. The retired `zai-coding-plan` provider (`ZAI_API_KEY`) is one such entry: rewrite a value that names it.

| Provider | `secret` | Plan the job log names |
|---|---|---|
| `opencode-go`, OpenCode Go | `OPENCODE_API_KEY` | `OpenCode Go` |
| `opencode-go`, a second OpenCode Go subscription | `OPENCODE_API_KEY_2` | `OpenCode Go 2` |
| `opencode`, OpenCode Zen | `null` | `the OpenCode Zen free tier` |
| `mistral`, Mistral's API through Mistral's Vibe CLI | `MISTRAL_API_KEY` | `Mistral Vibe` |
| `mistral`, a second Mistral subscription | `MISTRAL_API_KEY_2` | `Mistral Vibe 2` |
| `refuseless`, Refuseless's OpenAI-compatible API | `REFUSELESS_API_KEY` | `Refuseless` |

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
  catalog lacks, such as `hy4-flash-free`. The declaration is empty, which leaves a model the catalog has unchanged.
- Without a key, OpenCode 2.2.5 sends Zen the key `public` and runs only Zen's free models. A keyless link to a paid
  Zen model, such as `opencode/gemini-3.1-pro`, fails with `provider.no-route` and fails the review. Zen's free usage
  is limited. Zen reports a spent allowance as `FreeUsageLimitError`, which OpenCode 2.2.5 types `provider.free-limit`.
  Zen hands a run on after `provider.auth`, `provider.free-limit`, `provider.quota` or `provider.rate-limit` before the run's first
  step, and restarts a run only after the review rejects its answer.
- A Zen run sends Zen the same content a Go run sends Go. Zen offers free models
  for a limited time. Before you add one, check its data retention on
  [Zen's model list](https://opencode.ai/v2/docs/console/models/).
- A Refuseless link's run config also declares the provider: its package, endpoint and key variable
  (`PROVIDER_DECLARATIONS`), so the run does not depend on the catalog OpenCode 2.2.5 fetches while it runs. It hands a
  run on after `provider.quota`, its [402 codes](https://docs.refuseless.com/guides/errors.md), or
  `provider.rate-limit`, its 429 codes, before the run's first step, and after `provider.transport`,
  `provider.internal` or `provider.auth` there, so an outage or a rejected key does not fail the run. It restarts it after a `provider.rate-limit` once
  it took steps, and after a 400 or 404 `provider.invalid-request`, before or after steps. It also restarts a run after the `PR Review Checks` failures that restart a Go link, a quota spent
  mid-run included. Its string error codes do not print in the job log. A Refuseless run sends Refuseless the same content a Go run
  sends Go, and Refuseless's [docs](https://docs.refuseless.com) say nothing about data retention or training.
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
    tool: it searches through `bash`, which the run never gets. The prompt names each CLI's own tools (`TOOLS`
    in `.github/scripts/douwebot_opencode_run.py`). Vibe still lists its other builtins to the model, but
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
    as a Refuseless link does. It also restarts a run after the `PR Review Checks` failures that restart a Go link. Vibe
    exports no telemetry of its own; the runner's spans record its runs.
  - Mistral's per-minute token limit does not count cached prompt tokens. A Mistral run sends Mistral the same content
    a Go run sends Go. Before a chain names a Mistral link, turn model training off in the key's Mistral org, in both
    its Vibe toggle (Admin panel → Manage → Vibe → Privacy) and its API toggle (Admin panel → Privacy), which are
    [separate](https://help.mistral.ai/en/articles/455207).

This value runs DeepSeek on Go, then on Refuseless, then falls back to Hy4 Flash on Go, then to Hy4 Flash on Zen's free
tier:

```json
[
  {"model": "opencode-go/deepseek-v4.1-flash", "secret": "OPENCODE_API_KEY"},
  {"model": "refuseless/deepseek-v4.1-flash-fast", "secret": "REFUSELESS_API_KEY"},
  {"model": "opencode-go/hy4-flash-free", "secret": "OPENCODE_API_KEY"},
  {"model": "opencode/hy4-flash-free", "secret": null}
]
```

# A copy of the repository picks the `CI` Linux runner

The `CI_LINUX_RUNNER` repository variable sets the runner label of `check` and of every Linux job
it depends on, including the jobs of `pax-web.yml`, except `harness-bubblewrap-integration` and
`harness-kubernetes-integration`. It also sets the label of the `latest-versions-canary.yml` jobs
that `latest-versions-canary-tag.yml` runs on tags. Those two reusable workflows read it wherever
they run, so it also moves the build that `pax-bleeding.yml` publishes, the scheduled canary of
`latest-versions-canary-nightly.yml`, and the PR canary of `latest-versions-canary-pr.yml`. The
`import-examples` job of `examples-nightly.yml` reads it too. A fork or other copy sets it when GitHub's standard runners
are too small or unavailable for those jobs. Leave it unset in pydantic/pydantic-ai: unset, each
job runs on its fallback label: `ubuntu-24.04` for `test-all-extras` and the jobs that restore its
`all-extras` uv cache (see below), and `ubuntu-latest` for the rest.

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

# A `main` push reuses the merge group's test results

The merge queue runs the whole `ci.yml` matrix on the commit that then lands on `main`. On the `push`, `classify`
outputs `reuse`, so only the jobs that feed later runs run, and `check` allows the other jobs to skip. `quality` is
one of them: `pyright_trend.py` reads its Pyright step's timing from `main` runs. `workflow-checks` is another: its
policy check fetches gh-aw's current compatibility file. A run on `main` is still what saves
the uv caches and the test-durations baseline, so the whole matrix runs when no merge-group run succeeded on the
commit, when the push changes a file that keys those caches, on the first push of each six hours, and when a lookup
fails.

A new job that must run on every `main` push leaves `needs.classify.outputs.reuse` out of its `if:`. Any other test
job checks it and goes into the `reuse` list of `check`'s `allowed-skips`, which
`.github/scripts/test_ci_matrix.py` checks.

# Only `main` saves uv caches

The repository's Actions cache storage holds 40 GB. GitHub evicts the least recently used caches
past that limit, and a merge group restores only its own caches and `main`'s (#15958). So only a
run on `main` saves a uv cache, and the cache set `main` saves must fit in that limit.

Give a new uv cache key only to an environment that no job caches yet. A job that installs another
job's environment, or all but a few packages of it, restores that job's key with
`save-cache: false`. Only the job whose environment holds the others' saves the shared key, because
the first save fixes the key's contents. `test-all-extras` saves the `all-extras` key at each
Python, and `quality`, `workflow-checks`, `docs-only`,
`test-examples` and `test-harness-browser-use` restore it. So does `examples-nightly.yml`.

setup-uv puts the runner's OS in the key, so a job that restores another job's key must run on that
job's image: on another one it never finds the key and downloads the whole environment again. For
`all-extras`, that download can outlast `test-examples`'s 10-minute limit.
`test_ci_matrix.py` checks that every job of `ci.yml` and `examples-nightly.yml` using the `all-extras` key shares `test-all-extras`'s
`runs-on`, so moving `test-all-extras` to another image moves them all.

# `PRIORITY_SLA_POST` turns on the scheduled priority SLA comments

`priority-sla.yml` comments on each open P1 or P2 issue that sat past its window.
`issue_pr_attention_monitor.py` → `priority_sla` holds the rules that decide which issues are due.

- A scheduled run posts only when the `PRIORITY_SLA_POST` repository variable is `true`.
- Unset or any other value makes a scheduled run a dry run. Its summary lists the comments it
  would post, and it posts nothing.
- A manual run ignores the variable. It posts only when its `dry_run` input is off.

Edit the variable under **Settings → Secrets and variables → Actions → Variables**. The next
scheduled run reads the new value without a pull request.

# Code owners review dependency, CI config and agent instruction changes

`.github/CODEOWNERS` owns four scopes:

- **Dependency and build config**, owned by `@DouweM`, `@adtyavrdhn`, `@mpfaffenberger` and
  `@dsfaccini`: every `pyproject.toml` and `uv.lock`, `.pre-commit-config.yaml` and `Makefile`.
- **Everything under `.github/`**, owned by `@dsfaccini` only: workflows, actions, scripts and the
  rest of the directory, with three exceptions. `@DouweM` and `@adtyavrdhn` also own `CODEOWNERS`
  itself, so the lead maintainers see every ownership change. `scripts/compliance_lock.py` is
  another: its owners are listed below. `api-compatibility-waivers/` has no
  owner, so a PR that adds a waiver requests no review for it.
- **Agent instructions and config**, owned by `@dsfaccini`: every `CLAUDE.md` and `AGENTS.md`,
  everything under an `agent_docs/` directory at any depth, and everything under the root
  `.agents/`, `.claude/`, `.gemini/` and `.macroscope/`. The skills a package ships in its own
  `.agents/` directory stay outside this scope. These lines follow the other scopes, so every such
  file requests `@dsfaccini`.
- **The compliance-locked files** that `.github/scripts/compliance_lock.py` lists, owned by all four maintainers;
  `Gate: compliance lock` gates them. Their lines come after the agent-instruction lines and before
  `/.github/CODEOWNERS`, because the last matching pattern wins: `/.github/scripts/compliance_lock.py` has to
  follow `/.github/` to get these owners.

Code areas, such as the durable runtime and its harness engines, are not listed here. Ownership
of code areas is moving to per-area review, where each area a PR materially affects gets an `area-review:<id>`
label and that area's owner reviews it. The `area-labeler` check in `PR Review Checks` adds those
labels from `.github/scripts/review_areas.py`. No area has an owner or a gate there yet, so nothing
requests these reviews automatically.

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
v1.3.1 grants `id-token: write` to every lock's `activation` and `conclusion` jobs, for gh-aw's admission steps
([gh-aw#78818](https://github.com/github/gh-aw/pull/78818)). The grant does not depend on configuration.
gh-aw emits admission steps only when `aw.json` sets `"admission": true` or a source sets `on.admission`.
Neither is set here, so no step in these locks mints a token.
`shared/engine-refuseless.md` sets `max-ai-credits: -1`; AWF accepts that value only from v0.29.1.
`shared/engine-refuseless.md` imports the public Pydantic AI engine at a commit and pins runtime 0.79.0, that commit's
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
The `workflow-checks` job of `ci.yml` installs the imported commit's lock and imports the workflow policy on it, so it fails when
the lock leaves out a package the policy needs.
Each workflow targets Refuseless (`https://api.refuseless.com/v1`, secret `REFUSELESS_API_KEY`) via `OPENAI_BASE_URL`
and `OPENAI_API_KEY` injected by the AWF api-proxy, with model expression
`openai/${{ vars.GH_AW_REFUSELESS_MODEL || 'deepseek-v4.1-flash-fast' }}`.
`workflow_model` in `pydantic_ai_gh_aw_shim/agent.py` and `build_model` in `pydantic_ai_gh_aw_shim/cli.py` resolve
`openai-chat:deepseek-*` on `OpenAIChatModel` with `DeepSeekProvider(openai_client=...)` (so DeepSeek V4 thinking and
`reasoning_content` round-tripping apply automatically on the pinned runtime) and other `openai-chat:` models with
`OpenAICompatibleProvider('openai-compatible', openai_client=...)`.
`stage-gh-aw-agent.sh` configures the existing request limits in an isolated Pax
settings store. It also outputs the staged shim's source digest, which `shared/engine-refuseless.md`
passes to the engine as `LOGFIRE_SERVICE_VERSION`. Workflow `engine.args` is ignored by this compiler's public-engine path.
`shared/engine-refuseless.md` also sets the agent job to GitHub's 360-minute maximum and detection to 20 minutes;
gh-aw would otherwise cap them at 60 and 10.
The public engine ignores `tools:` allowlists, and gh-aw rejects `bash: []` or a command list for it.
`NO_SHELL_WORKFLOWS` in `pydantic_ai_gh_aw_shim/agent.py` withholds the shell by workflow name; mark each
such source with a comment naming that set. Every other workflow gets an unrestricted shell.

- **Never hand-edit a `*.lock.yml`.** It is generated — the header says so. Manual edits are silently overwritten on the next recompile, and until then the running workflow diverges from its source.
- **After editing a workflow `*.md` source, recompile and commit the regenerated `*.lock.yml` in the same change** — a `*.md` edit without its recompiled lock is incomplete, and source and lock drift apart:

  ```
  gh aw compile --action-mode action --action-tag v1.3.1 --actions-lock
  ```

  `--actions-lock` also runs `gh actions-lock --no-narrow`, so the compile refreshes
  [`actions.lock`](#actionslock-pins-every-action-a-workflow-runs).

- **Recompilation is required for anything the lock bakes in:** a source's frontmatter (`on:` triggers, `permissions`, `tools`, `safe-outputs`, jobs, path/`detect` filters) and its `imports:` shared fragments (`shared/*.md`) are inlined into the lock at compile time.
- **Exception — runtime-resolved prompts need no recompile.** Agent prompts under `shared/prompts/` are fetched at run time (via the `fetch-dynamic-prompt` action / a Logfire-managed variable), not baked into the lock, so editing one takes effect on the next run without recompiling.

gh-aw labels the issues it opens itself `agentic-workflows`, such as the `[aw] Detection Runs` tracker.
Its issue cleanup operation closes only issues with that label.
gh-aw reads that name from `issue_label` in [`.github/workflows/aw.json`](https://github.com/github/gh-aw/blob/v1.3.1/pkg/workflow/repo_config.go). This repository's `aw.json` does not set it, so the name stays `agentic-workflows`.
`aw.json` leaves the `activity_report` and `forecast_report` jobs out of `agentics-maintenance.yml`, because both restore caches.
gh-aw v1.3.1 still lists their operations, `activity_report` and `forecast`. Dispatching either one runs nothing.
The repository's own automation uses `area:agentic-workflows`.

## The agent job's setup steps run before a PR checkout

The agent job runs every setup step before a step that checks out a PR:

- `shared/checkout.md` and `pydantic-ai-stale-issues-finder.md` set `checkout.pull-request: false`,
  which drops gh-aw's `Checkout PR branch` step. A sweep stays on the branch it started on, even
  when a dispatch's `aw_context` names a PR.
- Put no setup action, package manager, version manager or workspace script after a step that
  checks out a PR. The `agent-setup-checkout` check of the [policy guard](#policy-guard) enforces it.

## OpenCode threat detection

gh-aw runs threat detection only on its Copilot, Claude and Codex engines.
`shared/engine-refuseless.md` sets `safe-outputs.threat-detection.engine: false` and runs our own detector as detection post-steps.
`.github/scripts/gh_aw_opencode_detect.py` runs the chain [`PR_REVIEW_MODEL_CHAIN`](#pr_review_model_chain-replaces-the-pr-review-checks-chain) names (or, when unset, the default chain).
The post-steps check the script out from the default branch and install OpenCode (and Vibe when the chain names a `mistral/` link) with `setup-douwebot-tools`, after restoring its cache with their own `actions/cache/restore` step.

- Keep the detector step's id `detection_agentic_execution`. gh-aw's conclusion step reads that step's outcome.
- The detector sends the prompt gh-aw renders to `GH_AW_PROMPT`. It checks the agent's outputs, never the PR under review.
- OpenCode runs with douwebot's read-only lockdown in `/tmp/gh-aw/threat-detection`. It cannot read the repository workspace.
- A valid verdict writes `detection_result.json` without reasons and `detection_result_full.json` with them.
- An invalid verdict writes `THREAT_DETECTION_STATUS: reason=invalid_report_exhausted` to `detection.log`, which concludes as `parse_error`.
  An OpenCode failure is retried `GH_AW_HARNESS_MAX_RETRIES` times. A fallback run runs inside its attempt and does not count as a retry.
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

## Policy guard

`.github/scripts/agentic_workflow_guard.py` statically checks these workflows in CI. Every check encodes a defect that actually reached `main` and burned model budget before anyone noticed (see #6766) — a failure here is a real bug, not a style nit:

| Check | Rejects | Why it matters |
|---|---|---|
| `dangling-needs` | any `if:`, `outputs:`, `env:`, `with:` or `run:` referencing `needs.<job>` where `<job>` isn't a dependency of that job (outside `if:`, only inside `${{ }}` — elsewhere the text is literal) | The expression evaluates to empty rather than failing. In `if:` that skips the job or step — and **a job skipped by `if:` reports success**, so the required check stays green while the agent never runs. In `outputs:`/`env:`/`with:`/`run:` nothing skips at all: the step runs with an empty value, so a wrong action call or shell variable goes through looking healthy. This is the mechanical enforcement of ["A custom job named in `if:` must also appear in the prompt"](#a-custom-job-named-in-if-must-also-appear-in-the-prompt) — it reads the recompiled lock, so it catches the missing prompt reference whatever the cause. |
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
| `compiled-runner-contract` | missing public Pax execution, runtime pin, workflow policy, `OPENAI_API_KEY` exclusion, the engine's `REFUSELESS_API_KEY`, isolation from repository `CODEX_API_KEY`/`OPENAI_API_KEY` secrets, the compile-time `OPENAI_BASE_URL` / `--openai-api-base-path /v1`, or a `PAI_MODEL` that does not read `vars.GH_AW_REFUSELESS_MODEL` with the `deepseek-v4.1-flash-fast` default | The compiled job must install the pinned runtime and preserve the workflow policy, Refuseless proxy routing, and credential exclusion boundary. |
| `awf-binary-version` | an installer pin differing from the bundled version or generated schema URL | The compiler installs AWF directly. Its binary must match the configuration schema. |
| `ai-credits-accounting` | an AWF provider overlay with unverified prices or per-million values in per-token fields | Refuseless DeepSeek V4.1 Flash accounting uses Refuseless's promotional rates verified 2026-12-10 via [models.dev](https://github.com/anomalyco/models.dev/blob/dev/providers/refuseless/models/deepseek-v4.1-flash-fast.toml) (`$0.01` input / `$0.002` cache read / `$0.08` output per 1M tokens). Provider overlays use USD per token; default pricing uses USD per million. AWF retains its fixed 10,000-credit cap independently of configurable budgets. |
| `daily-aic-guardrail` | a lock that compiles gh-aw's daily AI-credits guardrail step, matched by the script it runs (`check_daily_aic_workflow_guardrail.cjs`) | On every activation the guardrail lists the artifacts of each run from the past 24h to total their AI credits: about 700 REST calls per CI Review activation in [run 39522281523](https://github.com/pydantic/pydantic-ai/actions/runs/39522281523). That spend exhausted the repo's `GITHUB_TOKEN` rate limit. Disable the guardrail with `max-daily-ai-credits: -1` in each source's own frontmatter. gh-aw removes the guardrail only for that value. A `-1` in an import such as `shared/engine-refuseless.md` only drops `GH_AW_MAX_DAILY_AI_CREDITS`: the scan step compiles but skips, and the conclusion job's `if: always()` cache restore, write, save and `aic-usage-cache` upload still run whenever the conclusion job runs. |
| `engine-runtime-lock` | an agent job whose first package install is not the hash-locked runtime install of the engine definition `shared/engine-refuseless.md` imports, a step before it that the guard cannot tokenize, or a `GH_AW_ENGINE_VERSION`, from that step's own environment or else the job's, other than the step's `lock_version`. A pip, `python -m pip`, `uv pip`, `uv tool` or pipx install counts when `shell_commands` reads it as a command, with flags in any position | Each run installs the packages one lock pins. With another `engine.version`, the definition installs the runtime by name and its dependencies resolve at run time. |
| `engine-sys-path-order` | a compiled engine wrapper (`AGENT_MODULE`) with a `sys.path.insert(0, ...)` statement, or a lock with no engine wrapper | The wrapper comes from the engine revision `shared/engine-refuseless.md` imports. #10347 imported one from before #12818, so every lock put the checkout ahead of installed packages on `sys.path` (#12815). |
| `agent-setup-checkout` | an agent job that, after a step that puts PR content in the workspace and before the engine step, runs a setup action, a package manager, a version manager, an install script, a workspace script, or Python other than with `-I` or `-P` followed by `-c`, `-m` or a script under `$RUNNER_TEMP` or `/tmp` | See [The agent job's setup steps run before a PR checkout](#the-agent-jobs-setup-steps-run-before-a-pr-checkout). An `actions/checkout` step puts PR content in the workspace unless its `ref` is the default branch, or is unset or `github.ref`, `github.sha` or `job.workflow_sha` on an event other than `pull_request*` and `merge_group`. |
| `logfire-import` / `logfire-compiled` / `logfire-network` | a Refuseless workflow source missing `shared/otel-logfire.md`, a lock missing the compiled OTLP settings, or a compiled firewall missing any of the six Logfire ingest hosts | Three agentic workflows reached `main` without trace export (#19). The import and compiled settings enable export; the firewall must allow the ingest hosts or it silently blocks traces. |
| `lock-not-regenerated` | a changed `*.md` (or `shared/*.md` import) without its recompiled lock | Enforces the rule above. Checks that source and lock changed *together*, not that the lock was actually recompiled — `gh aw compile` is still on you. |

Run it locally before pushing:

```
uv run python .github/scripts/agentic_workflow_guard.py check --base-ref origin/main
```

Pass both the script project and changed file paths to Pyright, e.g. `uv run pyright -p .github/scripts .github/scripts/agentic_workflow_guard.py`. The root Pyright project skips dot directories, even when a file is named explicitly.

When adding a check, pair it with a regression test in `test_agentic_workflow_guard.py` built from the configuration that actually broke — the existing cases are reconstructed from the parent commit of the PR that fixed each one.
