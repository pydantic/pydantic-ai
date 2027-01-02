## When you open the PR

### Carry maintainer ownership onto the PR

For [immediate maintainer work](../file-followup-issue/SKILL.md#maintainer-routing-mechanics), assign the PR to the same human maintainer.
Use `gh pr create --assignee <maintainer-login>` or `gh pr edit <number> --add-assignee <maintainer-login>`.
Recover the owner from existing context or the linked issue's maintainer assignee and `pydanty:skip` label.

When the instructions you run under turn bundling on, read [bundle.md](bundle.md) before the first push.

### Write the title and body

Follow the title and template rules in the root `AGENTS.md`.

Put every closing issue reference at the start of the body, immediately after any required
attribution line. These references are the first non-attribution content; use one `Closes #<issue>`
line per issue the PR will close. Follow them with the opening explanation that the PR template
defines. Put related but non-closing issues in the opening explanation instead.

A delta that states or implies a security rule is confirmed before it ships: list each such
sentence in the body under a `Security claims` heading, and ask the author to confirm them or to
have a verifier they choose, other than the run that wrote them, confirm them. A non-interactive
run has nobody to ask, so it lists them under that heading and says in its handback that they are
unconfirmed, rather than skipping the list or stalling on a question. This holds for every PR, the
prose-only documentation path included, which is where such sentences are usually
written. The heading and its list do not count toward the body limit below.

Keep visible body content within 40 lines. Exclude template lines and collapsed `<details>`
contents from the count. For a feature or behavior change, use this order:

1. **Opening explanation** — Keep it to a few sentences. Link the issue.
2. **New public surface** — List each new maintained symbol, settings key, and telemetry name
   (span, attribute or event). Write `none` when there is none. List new model ids under their own
   item, **Models added**, right after this one.
3. **User-visible behavior** — Show the smallest before-and-after example. Replace it with a
   call-path diff when the changed call chain explains the behavior; do not include both.
4. **Verification** — Link the exact proving tests from the PR's Files changed tab so links survive
   later pushes. Put a minimal runnable playground in `<details>` only when it helps reviewers
   reproduce the behavior.
5. **What changes for existing users** — State the effect in one sentence. `Nothing` is valid.
   When the PR changes what a model request or a tool call sends, or what a tool result stores, also say
   what happens to a durable run that is in flight across the upgrade. Check each engine in the list that
   starts "Where each engine stands" in `pydantic_ai_slim/pydantic_ai/durable_exec/AGENTS.md` → "Building a
   new durable execution engine", and start with Hatchet and Prefect, which also compare recorded inputs.
   Mark each statement that you read in the code and did not run.

Use one collapsed `<details>` section per goal only when the PR has multiple independent goals.
For a trivial PR, use the issue link, the opening explanation, and the test plan.

#### User-visible call-path diff

Use one fenced `diff` tree from the public entry point to the changed observable result.

- Format each node as `path/file.py :: Class.method()` or `path/file.py :: function()`.
- Indent each callee beneath its caller with `└─`. Preserve enough unchanged nodes to show each edge.
- Collapse irrelevant intermediate calls as `… unchanged machinery …`.
- Include arguments only when they explain the change.
- Include results only on relevant leaves.
- Keep the shared caller prefix unmarked. Mark only diverging nodes, relevant arguments, or results.
- Target 12 content lines inside the fence. Never exceed 20; collapse secondary branches instead.

### Publish PR decisions

When `.claude/skills/branch-context/pr-decisions.md` has at least one entry, include them near the
end of the body, before the checklist. Skip the section entirely when the log is empty or absent —
`/initialize-worktree` and `/adopt-pr` own creating it, not this step:

```markdown
<details>
<summary>PR decisions</summary>

<dated decision entries>
</details>
```

Do not copy the decisions template's instructions into the PR body.
Wrap every closing keyword inside a copied entry in backticks (`close`, `fix` or `resolve` in any form, followed by an issue reference). A bare closing keyword in the body closes that issue when the PR merges.
The section is public. Leave out confidential or privileged reasoning. Keep session ids: a later agent uses them to find the session that made the decision.

### Keep labels current with the title and body

For prose-only documentation, handle title, body, and labels directly. Otherwise, assign updates to the final metadata check's session.
Reconcile labels whenever the title or body changes.

Run `.agents/skills/pushing-commits-to-the-repo/label-catalog`. Read the printed file directly for prose-only documentation; otherwise give it to that session.
The checked-in catalog supplies clones and worktrees without label-read requests.
Run the helper with `--refresh` after creating, renaming, or updating repository labels.
Commit refreshed catalog changes.
The helper uses at most two requests and verifies completeness before replacing the catalog.
Never fetch labels individually or pass raw label API responses.

Keep the category label aligned with the PR's purpose: `bug`, `bug:unreleased`, `feature`, `docs`, `chore` or `dependency`. A refactor also carries `refactor`, alongside `chore`.
A bug fix takes `bug:unreleased` in place of `bug` when no release shipped the defect. Remove `bug` if the PR carries it.
Release notes leave `bug:unreleased` PRs out, because no user saw the bug.
To check, find the commit that introduced the defect and the PR that merged it.
A `v1` backport PR names that PR in its body.
`gh pr list -R pydantic/pydantic-ai --base v1 --state merged --search '<number> in:body' --json mergeCommit` prints each backport's commit.
Fetch the tags of `pydantic/pydantic-ai`, then run `git tag --contains <sha> --list 'v[0-9]*'` on the introducing commit and each backport commit.
Ignore pre-release tags such as `v2.0.0b7`.
When every output is then empty, no release shipped the defect.
When you cannot identify the introducing commit, use `bug`.
A PR labelled `test-suite` or `github-actions` takes `chore`, never `bug` or `bug:unreleased`.
`.github/workflows/package-label.yml` fails such a PR when it lacks `chore` or carries `bug`.
Add existing topic labels for every subject materially covered by the final title, body, and diff.
Choose the `area:` and `provider:` topic labels this way:

- Apply one or two `area:` labels when the change touches a subsystem in the catalog. The repo's own agentic workflows and bots take `area:agentic-workflows`; other repository infrastructure (CI, tests, routine dependency updates, contributor docs and skills) takes none.
  A change to a package's extras or version constraints takes `area:packaging`.
  Choose the subsystem whose code changes, not the API a reporter called.
  A Harness capability built on a core concept takes that concept's area.
  An engine label (`area:temporal`, `area:dbos`, `area:prefect`, `area:absurd` or `area:pgtask`) also takes `area:durable-exec`, which does not count toward the two.
  A change labelled `pkg:evals`, `pkg:graph`, `pkg:pax` or `pkg:clai` takes no `area:` label: its package label is its segment. The exception is `area:clai2-web-ui`, for a `pkg:pax` change to its web UI.
  `clai web` and `Agent.to_web()` live in `pydantic_ai_slim/pydantic_ai/` (`_cli/web.py`, `ui/_web/`), so a change to them is `pkg:core` and takes `area:web-chat-ui`.
- Apply zero to two `provider:` labels, only when the behavior depends on a vendor endpoint. Leave them off when the change reproduces with `TestModel`.
- Label a provider adapter's request or response mapping `area:models`. Label any other adapter change with the area of the feature it implements, such as `area:thinking` or `area:streaming`.
- For an OpenAI-compatible vendor, apply `provider:<vendor>` when the catalog has one.
  Add `provider:openai-compatible` when the change lands in the shared OpenAI classes, and apply it alone for a vendor without its own label or a custom `base_url`.
  Never apply `provider:openai` to a compatible vendor.

Ignore incidental references, checklist text, and verification boilerplate when choosing topics.
Remove topic labels only when the final scope no longer supports those labels.
Preserve size, priority, review, and automation labels. Do not create or rename labels unless the user requests that change or approves a cluster name under [PR clusters](#pr-clusters).
Apply label additions and removals in a batch with the title/body update. Verify the resulting metadata.

Apply exactly one package label: `pkg:core`, `pkg:harness`, `pkg:pax`, `pkg:evals`, `pkg:graph` or `pkg:clai`.
Use the catalog descriptions to choose. Tests and docs count toward the package they cover.
Use `pkg:core` for repository infrastructure. For changes spanning packages, choose the package whose users the change serves.

Labelling needs triage permission on the repo (Pydantic team members and their agents). If it
fails, quote the actual error rather than concluding you lack permission. Size labels are
applied automatically — don't set them.

#### PR clusters

Your PR is in a cluster when it shares a theme with at least two other open PRs.
Merged PRs do not count. A PR in a cluster keeps its label and prefix after the other PRs merge.
Never delete a `cluster:` label, even after its work stream ends. Deleting it strips the label from every merged PR and erases the record.
Bug fixes count when they share the theme, such as caching bugs or privilege-escalation bugs.
Unrelated bug fixes do not form a cluster.

Label every PR in a cluster `cluster:<name>`, and start its title with `[<name>] `.
Name the cluster with one lowercase word, or two lowercase words joined by a hyphen: `cache`, `voice-authority`.
Never apply the label without the prefix, or the prefix without the label.
If creating or applying the label fails, apply neither. Tell the person driving you the cluster name and the error.
After the prefix, the title follows the root `AGENTS.md` convention.

A `cluster:` label marks a time-bound work stream. It adds to the PR's topic labels and never replaces them.
It is not an `area:` label. An `area:` label such as `area:ui-adapters` marks a permanent subsystem.

Detect clusters yourself. The people driving agents rarely name them, and a subagent does not know your sibling PRs.
You usually notice a cluster because you started after another agent's work on the same theme, or because you coordinate with sibling PRs.
When your PR is in a cluster:

1. If another PR in the cluster carries a `cluster:` label, apply that label and its prefix to your PR, and stop.
2. Otherwise, propose a cluster name to the person driving you. Do not hold the PR for the answer.
3. Once that person approves the name, create the label with a one-line description of the theme.
4. Apply the label and the prefix to your PR.
5. Tell the agents driving the other PRs in the cluster to apply both to their PRs.
   If you cannot reach one, tell the person driving you which PRs still lack them.

David (`dsfaccini`) asked for this convention. The prefix makes a cluster easy to spot in PR lists.
Release notes list PR titles, and a prefix catches the eye more than title text does.
Release-note readers then notice what the team is focusing on.
Raise objections to the convention with David instead of dropping the prefix.
