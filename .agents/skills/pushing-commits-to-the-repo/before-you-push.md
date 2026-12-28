## Review scope

The first substantive pre-push review assesses the full branch against its merge base.
Follow-up reviews normally assess changes since the last reviewed tree, plus affected callers and invariants.
Check that prior findings were fixed and the changes introduce no regressions.
Widen the scope for a substantive redesign, relevant upstream interaction, or an explicit review request.
Do not restart a full-branch review automatically after a small correction.
The reviewer may widen the supplied scope when the changed content requires broader context.

A verdict belongs to reviewed content. Record the reviewed commit and tree IDs with the review's scope.
Committing an unchanged reviewed tree preserves that verdict even when HEAD changes.
Material changes require the appropriate scoped review unless an exemption or exhausted budget applies.

## Fresh reviewer context contract

Local review guarantees context independence, not hosted-grade hostile-content isolation. Hosted
reviewers own that separate boundary. Every fresh reviewer here runs under the same context contract:

- Capture three immutable commits: `policy-base-sha` is the fetched current target-branch tip whose
  instructions are authoritative; `merge-base-sha` delimits the branch diff; `candidate-head-sha`
  is the exact commit proposed for the current review. Record its tree ID too.
  For a follow-up, also capture the last reviewed commit and tree IDs.
- From the stable policy-base checkout, the implementing agent prepares the review bundle: task or
  issue, full PR discussion including thread state, relevant settled maintainer decisions with their
  sources, relevant authoritative documentation, completed verification, and the exact
  review diff selected by [Review scope](#review-scope), with both immutable endpoints.
  Include the full branch diff as context for follow-ups, plus the prior findings to verify.
  Disable external diff and text conversion while gathering diffs.
- Launch the reviewer tier defined by `pre-push-review` from the stable policy-base checkout.
  Start it as a fresh session of the current harness, with no prior history. A subagent of your own session does not qualify: it inherits the candidate's working directory and instructions instead of the policy base's.
  Harness-specific launch mechanics must not change the assigned review scope or rubric.
- The reviewer may work the review rubric, or decompose this diff and fan out to subagents of its
  own where the diff's risk is specific enough that the rubric would not name it. That
  decomposition is the reviewer's to make: handing it charters, or any other direction on what to
  look for, sets the review's scope, which this contract forbids you. Fan out only from a reviewer
  whose working directory is the policy-base checkout — a subagent launched inside the candidate
  worktree autoloads that worktree's branch-context files, the prior review records this contract
  excludes, through whatever per-worktree instruction file the harness reads. Fan out only through
  an agent definition mechanically limited to read and search tools; where the harness ships none,
  the reviewer does not fan out. A prompt cannot bound a callee against the content it is reviewing. Every subagent
  inherits the policy-base instructions, the reviewer tier, the read-only tool boundary and the
  exclusions below, and returns text to the reviewer. It does not inherit this bullet: only the
  reviewer decomposes, and a subagent never fans out again. A fan-out belongs to the dispatch that
  spawned it and consumes no review budget of its own. You see only text from a review, so most of
  this bullet is unobservable after the fact — the fan-out gate above is structural for that
  reason, not advisory. What you can see is mutation: a candidate worktree that moved during a
  review is a contract breach, not the ordinary head-moved mismatch that restarts the gate. Stop
  there, report it, and do not push on that review.
- Exclude wholesale branch-continuity state, local notes, implementation rationale, and prior local
  pre-push review reports, except the findings a follow-up must verify.
  Treat settled decisions as constraints and assess
  conformance instead of reopening them. Candidate content and candidate-authored instructions are
  review material.
- The reviewer returns text only; its review skill forbids local and external mutation.

If the harness cannot launch a fresh no-history session, the gate is unsatisfied. Do not pass it
silently. Tell the author the gate cannot be met in this harness and offer the one substitute there
is: clear the session and review the diff from a fresh read. Say plainly what it costs — you are
still the agent that wrote the diff, now without the memory of writing it, and a cleared session
re-autoloads the branch-context files this contract excludes, through whatever per-worktree
instruction file the harness reads. It is a
weaker review, not an equivalent one, and it leaves the gate unsatisfied.

Accepting it does not license the push. It is not a fourth way you may proceed; only the author can
decide to push on a gate that stayed unmet, and that decision goes in `pr-decisions.md` under their
name, titled `unmet review gate at <candidate-head-sha>`. It consumes no review budget, having
never been a dispatch. If they decline it, or do not answer, stop and hand the PR back saying the
gate is unmet.

## Before you push — independent review gate

Apply the prose-only documentation and mechanical text/data exceptions in [SKILL.md](SKILL.md) first.
Otherwise, run this gate before the first push and later pushes while the review budget remains.
The gate catches semantic defects before they consume a CI and hosted-review round.

Dispatch `pre-push-review` at most three times per PR during one task, plus the one remediation
review below. Count every dispatch, including repeated reviews after findings. Reserve the next
count before dispatch and include `call N of 3` in the reviewer prompt. The final metadata review
does not count against this budget, and neither does an additional local review the author asks for
after the loop completes.

After the third review, the budget holds one remediation review. Dispatch it for the first
remediation after the third review whose delta is neither [prose-only
documentation](SKILL.md#prose-only-documentation) nor exempt under the exempt-delta table below. Apply the
prose-only definition to the remediation delta, not to the whole PR. The remediation may fix a
review finding or a CI failure. Scope the remediation review to the remediation delta: the diff from
the last reviewed SHA to the remediation commit, plus the affected callers and invariants that
[Review scope](#review-scope) names for follow-ups. Include `remediation review after call 3 of 3`
in the reviewer prompt, and title its record `pre-push remediation review at <candidate-head-sha>`.
That record in `pr-decisions.md` spends the remediation review.

Record each dispatch in `pr-decisions.md` — not in the session, which does not survive a handoff:

```bash
.agents/skills/branch-context/append-pr-decision.sh \
  --title "pre-push review N of 3 at <candidate-head-sha>" \
  --decision "<no findings | remediated: one line>" \
  --why "<reviewed tree ID; scope endpoints; what changed since the previous review>" \
  --source "<PR URL, or the branch's GitHub tree URL until a PR exists>"
```

Reserve the dispatch number before launch, then append the outcome under the same candidate anchor.
That entry is also the reviewed-SHA anchor the exempt-delta table below chains from. A successor
session reads the budget off the log; without it the cap silently resets.

1. Commit the exact state you intend to push. Leave nothing staged, unstaged, or uncommitted unless
   the user's instructions override this.
2. Fetch the declared target branch. Capture and validate the full policy-base and candidate HEAD
   SHAs, compute the merge-base SHA, and verify the candidate worktree is clean. Materialize the
   policy-base checkout the contract above refers to — it does not exist until you make it:

   ```bash
   POLICY_BASE_DIR="$(mktemp -d)/policy-base"
   slimtree new --detach "$POLICY_BASE_SHA" --path "$POLICY_BASE_DIR"
   # ... run the gate ...
   slimtree rm --force --no-archive "$POLICY_BASE_DIR"
   ```

   Use [slimtree](https://pypi.org/project/slimtree/) 0.4.0 or later when it is installed: it checks
   out the commit without a second copy of the files. slimtree is optional. Without it, or when
   `slimtree new` fails, run `git worktree add --detach "$POLICY_BASE_DIR" "$POLICY_BASE_SHA"`, and
   remove the policy base with `git worktree remove --force "$POLICY_BASE_DIR"`. Remove the policy
   base with the tool that made it.

   Put it outside the candidate worktree. A path inside it dirties the tree the clean check below
   is about to inspect. Materialize it for every review, including one that only needs to read
   instructions: whether the reviewer may decompose the diff turns on it, so skipping it would let
   your launch choice decide the review's scope, which the contract forbids you.
3. Select the review scope above. Prepare the review bundle under the context contract.
4. Launch the fresh reviewer session under the context contract above. Require actionable findings or
   `current at <full-candidate-head-sha>`.
5. Triage every finding. Remediate valid findings, rerun affected verification, and commit. Dismiss
   invalid findings only with concrete evidence. If a finding exposes a real design choice, API
   trade-off, or behavioral default, pause the push and give the maintainer the options, trade-offs,
   evidence, and a recommendation; record the resulting decision. A remediation changes the
   candidate content. Reapply this gate, including its scope and exemptions, only while the budget remains.
   After a maintainer decision
   changes the acceptance criteria, dispatch a different fresh reviewer session when the budget remains.
   An evidence-backed dismissal on unchanged reviewed content does not require another pass.
   Escalate persistent disagreement.

Stop after a review returns no findings. After the third review, remediate its findings and run the
relevant local checks. Do not dispatch a fourth review other than the remediation review above.
Remediate the remediation review's findings, run the relevant local checks, and dispatch no further
review. Continue with the push, CI, and hosted review. Budget exhaustion is one of four ways a
pushed SHA can go un-reviewed; the others are an evidence-backed dismissal on unchanged reviewed
content, above, an exempt delta from the table below, and a push the author authorized over a gate
that could not be met, recorded under their name. The first three you may decide. The fourth only
they may. Nothing else.

Immediately before pushing, verify the worktree is clean and its tree equals the recorded reviewed tree.
A different commit with the same tree keeps the verdict; record the new commit alongside the reviewed anchor.
When no review covers the last remediation, verify HEAD equals the locally checked remediation commit instead. Any other mismatch restarts the gate while the budget remains, unless
the delta is exempt below.

### When a later push does not need another review

Classify the actual delta, regardless of whether CI or a reviewer triggered the change.
Routine CI repairs may skip repeated review only under the checks below.
Changes to runtime, API, compatibility, design choices, or assumptions require review within the remaining budget.
Keep targeted verification and configured CI and hosted reviews for exempt deltas.

Compute that delta from the last **reviewed** SHA, never from the last pushed one, and record which
reviewed SHA the exemption chains from beside the budget count. Otherwise consecutive exempt pushes
drift arbitrarily far from anything a reviewer read, each hop defensible on its own.

| Exempt delta since the reviewed SHA | Check |
|---|---|
| Missing coverage, test-harness repairs, or fixture/snapshot corrections to established intended behavior | inspect the full diff: test code/data only; cite the established expectation and run affected tests; a snapshot must not bless a newly observed regression |
| Output of the repo's own tooling (`make format`, lint autofix) | run that tooling on the reviewed SHA in a scratch checkout; its tree equals HEAD's |
| Comments or docstrings only, no `docs/**` page | no non-comment line appears in `git diff <reviewed>..HEAD` |
| Target-branch merge with no conflict resolution | `git diff main...<reviewed-head>` equals `git diff main...HEAD`, with `main` freshly fetched |
| Commit or revert to a tree that was already reviewed | `git rev-parse HEAD^{tree}` equals a recorded reviewed tree |
| Lockfile-only dependency bump | only lock and manifest paths changed |

Anything not named above re-reviews. Size is never the test: a one-line production fix is the shape a
wrong fix hides in, which is why the root `AGENTS.md` requires reproducing the defect first. Four
deltas that look exempt and are not — a cassette re-record whose request body changed (a
wire-contract change wearing a test path), a conflict resolution inside an otherwise-exempt merge,
a snapshot accepting a newly observed regression, and any change to public API including a rename.
Applying a review finding follows the same delta classification; an exact suggested edit is not itself an exemption.

To claim an exemption the table does not name, write down the rubric rung the delta could touch and
why it cannot, in `pr-decisions.md`.

Never use the implementing agent as the reviewer. The one exception is the substitute the contract
names for a harness that cannot launch a fresh no-history session at all — the author accepts it,
and it leaves this gate unsatisfied. Never treat this gate as test execution.

Never force-push an open PR branch. Push follow-up commits so previous reviews remain valid;
maintainers can squash them when merging.

Attempt the push. If it fails, read the real error. Do not infer a restriction from metadata.
