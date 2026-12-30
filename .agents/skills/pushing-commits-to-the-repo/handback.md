## Before handing the PR back

For prose-only documentation, check the title, body, and labels directly against this skill, root `AGENTS.md`, and the PR template.
Correct metadata directly, then hand the PR diff to a maintainer after the merge bar and comment triage are complete.
Skip the numbered steps below.

For other diffs, run this final metadata check after CI, any required hosted review, and comments have settled.
Any author-selected additional review must also have settled.

1. Capture the current title, body, and labels. Start a fresh session under the context contract in [before-you-push.md](before-you-push.md).
   The metadata session has not worked on the PR and never decomposes the diff.
   Run the session on the light tier from [Model tiers](SKILL.md#model-tiers).
   Set effort from the PR's complexity. The check compares text
   against written rules.
2. Give it the PR URL, linked issue, current `base...HEAD` diff, final test status, captured metadata, complete catalog, and the local dated PR decisions.
   Exclude prior local review reports; permit the decisions log only to check its public mirror.
3. Ask it to check only the title, body, and labels against this skill, the root `AGENTS.md`, and the PR template.
4. Require either `current` or exact corrections: title or body text changes and label additions/removals.
   - Require each correction to cite the rule it enforces.
   - Require each correction to quote the title, body text, or label that breaks the rule. When the rule requires a
     missing element, require the correction to name that element instead.
5. Verify each correction. Keep a correction only when a rule in this skill, the root `AGENTS.md`, or the PR template
   says what the correction claims and the current title, body, or labels break that rule. When that rule is not the
   one the correction cites, cite it on the kept correction. When you find a violation that no correction names,
   verify it the same way and add it as a kept correction.
6. Edit the title, body, and labels once. Use the kept corrections, and write your own changes where they fall short.
   The edit is done when all three hold:
   - The edited title, body, and labels follow every rule a kept correction cites.
   - The edited title, body, and labels break no rule that the current ones follow.
   - The edit applies no metadata-session text that no kept correction covers.

   Committed changes restart the post-push loop; GitHub metadata-only changes do not.
7. Verify the live title, body, and labels match the checked metadata.
   After metadata corrections, wait for the corresponding edited-event checks and triage feedback.
   Require workflow-defined accepted terminal outcomes; earlier checks on the same HEAD do not cover the edit.
   Hand the PR back after these gates settle.

## After handback — watch until merge or close

Keep watching the PR after you hand it back, until it merges or closes, unless the instructions you run under hand the watch to another session, as below.
Poll the PR's state, timeline, comments and reviews every 30 minutes.
The merge queue can remove the PR after handback, and new reviews can still land.
Handle a merge-queue removal as [Merge-queue removals](merge-bar.md#merge-queue-removals) requires, then keep watching.
Triage each new comment or review through step 4 of [After you push — the loop](after-you-push.md#after-you-push--the-loop).
A push changes the head, so restart that loop on the new head.

When the instructions you run under hand the PR's watch to another session at the merge bar, do not watch it yourself.
Record a handoff in `branch-context`, report the PR at the bar, and end your session.
The session that takes over keeps this section's watch and resumes the PR from `branch-context` when an event needs work on it.

This section exempts a non-interactive run that exits when it hands back.
A pydanty run and a hosted review workflow are examples.
If an interactive session ends before the PR merges or closes and no session took over its watch, its last report states that nothing watches the PR.
