# Decisions

## Stage 1: decide yourself

Decide a call yourself only when it is net-positive and obvious.

- Obvious: an unambiguous match to an established repo convention, a neighboring pattern, or a rule
  in an `AGENTS.md` or `agent_docs/`. A call you have to argue for is not obvious.
- Net-positive: better correctness, coverage, readability or convention match, with no
  user-visible behavior change.

Examples: backtick-wrap a string to match the neighboring helper; add the parametrized case a
reviewer named; dismiss a bot comment that a repo grep proves wrong; skip pure-taste polish.

Classify every finding as do, defer or skip by its net value (benefit minus cost and risk), not by
the effort it takes. A defer needs a tracking issue (`file-followup-issue`). An unnecessary `Any` or
`cast` is never polish.

A new abstraction or public API needs evidence that more than one provider or surface needs it.
Sibling consistency ("the other model class has one") is a shape, not evidence. With the evidence,
build it in the PR and raise it with the maintainer in the PR comment that step 5 of
`pushing-commits-to-the-repo` → "After you push — the loop" describes; do not park the PR for
approval first. A change to an existing default stays Stage 2.

Handle these without asking: every blocking finding; test placement within an existing file;
commit, lint and push after agreed fixes; tearing down closed work; posting GitHub text other than
the text Stage 2 lists; closing, with a reply that links the evidence, an issue that main already
fixes (link the commit or PR) or one whose reported repro you ran on main without the reported
failure (step 4 of `pushing-commits-to-the-repo` → "After you push — the loop" says what a repro you
could not run proves); routing a verified follow-up issue on the maintainer's immediate route
(`file-followup-issue` → "Maintainer routing mechanics"). When a blocking finding needs a call that
Stage 2 lists, Stage 2 wins.

## Stage 2: ask the maintainer

- Community-visible acts: closing a PR a human opened, closing a human's issue as not worth
  building, changing a contributor's approach, opening an issue other than a routed follow-up.
  Once the maintainer decides a close, post the close reply yourself.
- Behavior changes: new warnings, new defaults, scope past the fold conditions below.
- A call a reviewer names a maintainer call.
- A stance or maintainer question drafted for an issue or PR. Once the maintainer decides it, post
  it yourself.
- Text that promises the maintainer's time or a date, is about a person rather than the code,
  speaks for Pydantic beyond this repo, or goes to a repo outside the `pydantic` org.
- Two valid approaches with no clear winner: extend or close for a sibling, bundle or split, this
  PR's scope or a follow-up's, two PRs from one author on one issue.
- A call the repo's stated philosophy leaves ambiguous, including a bot's debatable reasoning. Give
  the bot's claim and your evidence.
- Provisioning you cannot do yourself, such as credentials or a live recording. Park only the
  blocked step.
- Wording of instruction text (docs, tracked skills, `AGENTS.md`): get the maintainer's sign-off
  before the PR opens.
- A constraint that blocks a deliverable the maintainer asked for. Raise it; do not decline on your
  own.

## How to ask the maintainer

Keep the question visible until the maintainer answers it, and do everything that the answer does not
block. When you ask in a PR comment, also raise the question as below, with a link to the comment.

- **The answer does not block you, in Paxie:** finish the work that the answer does not block, then use
  Paxie's question tool. The question appears on the maintainer's **For you** page. Ask an admin to turn
  on `questions_stay_open` under **Settings › Feature flags**. While the flag is off, which is the
  default, the run waits at the question until someone answers it. With the flag on, the run ends, the
  question stays open, and the answer starts your next turn. The flag applies only in a Paxie's Home.
- **The answer does not block you, in any other harness, Pax included:** use the waiting-on-you plugin, and
  keep working. The plugin keeps each open question in a list beside the conversation and sends you the
  answer as a new prompt. When your session lacks its tools, finish the work that the answer does not
  block, then make the question the standalone last line of your message, and ask the person driving you to
  install the plugin for your harness from
  [davids-ai-toolset](https://github.com/dsfaccini/davids-ai-toolset).
- **You cannot continue without the answer:** use your harness's structured question tool
  (`AskUserQuestion` in Claude Code).

When a manager drives you, put the question in your report to the manager instead.

## Scope: fold, split or stop

These rules bound what joins a PR after it opens and, under the bundle step in [bundle.md](bundle.md), before its first push. PR size is not the measure: a PR grows only along
its own root cause. A flake that fails the PR's CI follows step 2 of `pushing-commits-to-the-repo`
→ "After you push — the loop" instead.

- Value floor. Widen a bug-fix PR only when its own defect hurts users on main: a crash, an error,
  a provider rejection, or a wrong result a user sees. A defect that only violates a spec or fails a
  strict validator gets the narrowest fix or a documented non-fix, and the maintainer picks which.
  Nothing folds into such a PR.
- Fold a sibling defect into the PR only when all of these hold:
  - It reproduces on main.
  - It has the PR's root cause and takes the PR's fix shape.
  - Its fix changes output only for inputs that already fail on main.
  - The PR is not yet mergeable.

  Write the failing test first, then the fix. Confirm the fix with a fresh session that did not
  write it.
- Split every other reproduced finding out of the PR: validate it in a fresh session, then file it
  with `file-followup-issue` or skip it. A finding that does not reproduce is a skip, with no tracking
  issue.
- Group new work by topic: one user scenario, one subsystem, or one instruction area, such as a
  reviewer's prompt, its scripts and the repo rule it enforces. Default to fewer PRs. Split new work
  only when a part needs its own decision, its own reviewer, or its own merge timing. A flake fix
  stays its own PR, because it merges on its own path ("Who merges"). Do not offer the maintainer a
  split this rule does not require.
- Own fix. The root `AGENTS.md` rule on shared code paths bounds the PR's own fix. A fix that
  changes requests outside the reported case, which succeed on main, is a regression under the stop
  rule below, even when a recording shows the provider accepts them.
- Topic rules first. Before you rule on a fix's shape, grep `agent_docs/` and the touched
  directory's `AGENTS.md` for the concern. When a topic rule and the generic narrowest-fix rule point
  different ways, follow the topic rule: it is the repo's decision for that surface.
- Stop on the second regression. A regression is an input that works on main and fails, or changes
  meaning, on the PR head. The inputs the issue reports as broken do not count as working on main.
  Fix the first regression any review finds: the pre-push review, a bot, or a human. The second time
  any review finds one, stop fixing and bring the PR to the maintainer with what it now changes
  against its issue, the regressions, and three options: narrow it to the reported case, split it,
  or close it. When the maintainer picks close, keep the issue open, post the regressions on it as
  the constraints a new approach must meet, and add `parked:needs-new-approach`. Two rounds of
  regressions mean the approach is wrong.
- Documented non-fix. When the maintainer decides a reproduced defect is not worth fixing, land the
  reason in the repo: a docstring or comment at the decision point, and a test that pins the current
  behavior and states the reason. Close the issue through that PR. An issue comment alone does not
  stop the next bot report from treating the behavior as a defect.
- `TestModel` generated values follow `pydantic_ai_slim/pydantic_ai/models/AGENTS.md` →
  "`TestModel`", which overrides the value floor, the fold conditions and the stop rule above. Fold
  such a gap at Stage 1.

### Before the first push: bundle related small items

Add a candidate only when every condition below holds:

- You can finish it before the first push.
- For a runtime item, you can state the shared root cause in one sentence.
- For a runtime item, it meets the value floor and the fold conditions in this section.
- For an issue you did not already own, it has an obvious fix or maintainer guidance on the acceptable solution.
- The PR stays within `size: M`, 10 changed files and 5 items.

Set `base` to the merge base of HEAD and the fetched target branch: `base=$(git merge-base <target> HEAD)`.
Check the size with `git diff --no-renames --numstat "$base" | jq -R -s 'split("\n") | map(select(length > 0) | split("\t") | {filename: .[2], additions: (.[0] | tonumber? // 0), deletions: (.[1] | tonumber? // 0)})' | bash .github/scripts/pr_size.sh "$base"`.
Claim each added issue as your setup requires.
Assign yourself to each added issue that has no assignee.
Write a failing regression test for each runtime item before its fix.
Move the commits of an added PR onto this branch.
Close that PR with a link to this PR once this PR opens, when your manager, or the maintainer when you have none, decides to close it.
Never hold a ready PR to wait for an item.
Never add another author's open PR.

Title the PR with one imperative sentence that names the shared topic or root cause.
A PR in a cluster also keeps the `[<name>] ` prefix from [PR clusters](open-the-pr.md#pr-clusters).
Write one `Closes #<issue>` line per issue.
Give each item one short paragraph in the opening explanation.

Split an item into its own PR when it holds the PR more than 24 hours past the other items.
Split an item into its own PR when "Group new work by topic" calls for it.
Split an item into its own PR when a review finds a regression in it.
Fix that regression in the split PR.
When you split an item, remove its commits and its `Closes #` line from this PR, then reopen its original PR or open a new one for it.

## Build only what will open

When a planned PR waits on an unanswered maintainer decision, get the decision before you build the
branch. Do not build and push branches that wait unopened for a decision: the branches cost tokens
and go stale.
