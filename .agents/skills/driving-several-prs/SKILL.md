---
name: driving-several-prs
description: Repo policy for a manager agent that drives several pydantic-ai PRs at once, each through its own PR agent session. Covers the delegated second-opinion pick, review depth, which comments to weigh, the fold, split and stop rules, the PR agent's lifecycle, and target claims. Load it at the start of a session that drives more than one PR through PR agents, and when a manager starts you as a PR agent. Skip it when you drive a single PR yourself; pushing-commits-to-the-repo covers that.
---

# Driving several PRs

A manager drives several PRs at once. It hands each PR to a PR agent: a separate agent session, in
that PR's own worktree, that drives the one PR through `pushing-commits-to-the-repo`. The
maintainer is the human maintainer who assigns the manager its PRs and delegates the calls this
skill names.

This skill holds only the repo policy for that split. Your setup's own instructions say how you
start, message and watch PR agents. A hold that the maintainer or your setup's instructions set
wins over every rule here.

Pydantic team members: also read `open-source-process/2026-12-04 team PR process.md` in the
pydantic-ai-notes checkout.

Each topic below has one owner. Cite the owner in a dispatch; do not copy its text.

| Topic | Owner |
|---|---|
| merge bar, "Who merges", merge-queue removals, the second-opinion menu, the push loop | [`pushing-commits-to-the-repo`](../pushing-commits-to-the-repo/SKILL.md) |
| issue brief, decisions log, handoffs and their lanes | [`branch-context`](../branch-context/SKILL.md) |
| starting work from an issue | [`initialize-worktree`](../initialize-worktree/SKILL.md) |
| taking over an existing PR | [`adopt-pr`](../adopt-pr/SKILL.md) |
| out-of-scope findings and maintainer routing | [`file-followup-issue`](../file-followup-issue/SKILL.md) |
| scope, reproduce-and-confirm, and narrowest-fix rules | root [`AGENTS.md`](../../../AGENTS.md) → "Requirements of all contributions" |

## Reference files

| File | Read when |
|---|---|
| [decisions.md](decisions.md) | you triage a finding, decide what joins a PR, or decide whether a call goes to the maintainer |
| [pr-agent.md](pr-agent.md) | you start or re-task a PR agent, or a manager started you as one |
| [claims.md](claims.md) | before you choose a target, start a worktree for it, or tear one down |

## The second-opinion pick

`pushing-commits-to-the-repo` → "When the loop completes — choose an additional review surface"
gives this choice to the PR's owner. When the maintainer delegated it to you, report the PR's size
label, files changed and rubric rung, then pick by the first row that matches:

| The diff | Pick |
|---|---|
| changes behavior for inputs that work on main: a public API break, a changed default, a different request for a call that already succeeds on main, or a visible output change | any surface but `none`. When you would pick `none`, ask the maintainer. |
| is size S and touches only tests, CI config or workflow scripts | `none` |
| touches a shared production path, an error class users see, provider response handling, or a trust boundary | `pydanty:review-lite` |
| anything else | the selection rule in that section |

Additive public API is not a public API break. A wire fix that touches only requests that fail on
main is not a different request. Skip the pick wherever that section skips the choice.

Apply a `pydanty:*` label only after douwebot approved the head. A second-opinion run is closed
once its findings are triaged: rerun nothing, except a pydanty pass that ended with no verdict, as
"Triggering a hosted surface" says.

## Review depth

This rule sizes a review the maintainer requests on a PR. A review the push loop prompts follows
`pushing-commits-to-the-repo`.

- A PR a bot authored, or a human-authored PR that only bots approved: a full `/review-branch` run
  where your environment provides it, otherwise a `local` review, whatever the size.
  `reviewDecision` counts bot approvals, so read the author of each approving review.
- A small human-authored PR, or a trivial change of your own: an inline read of the diff plus triage
  of the bot threads.
- An obviously trivial S PR, as the merge bar's trivial-S exception defines it, with no comments:
  no review.

## Comments to weigh

Weigh comments from CodeRabbit, Macroscope, `github-actions[bot]` and Devin, from accounts whose
`author_association` is `OWNER`, `MEMBER`, `COLLABORATOR` or `CONTRIBUTOR`, and from the PR author.
Ignore an account whose `author_association` is `NONE` unless it is a known bot. Devin runs on
demand only: name a PR that would benefit to the maintainer, and do not trigger Devin yourself.
