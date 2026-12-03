# Design Principles

> The maintainers' design judgment for Pydantic AI, the Harness and Pax, for deciding whether a change should exist, what shape its API takes, where it belongs, and when to ask a maintainer instead of deciding

**When to check**: Before proposing or reviewing a new feature, a new public API, a change to a default, or a design choice with more than one reasonable option. Read the PR as a whole first; this is not a line-by-line checklist (the other topic guides cover that).

Cite principles by ID ("per CORE-5") in proposals and reviews.

## Always apply

1. **Reuse before adding, and fix the gap instead of designing around it.** Before adding API, show that existing primitives can't do it. When something is missing (run context in a helper, a general mechanism), fix that instead of adding a flag or a workaround (CORE-1, CORE-4).
2. **General primitives, not one-offs.** Fix the class of problem, not the instance. The exception is a bug report: fix it narrowly and file an issue for the class (CORE-2, CORE-3).
3. **Abstractions come from friction in the layer above** (Pax on the Harness on Pydantic AI). Build the concrete thing in the upper layer first, then extract the primitive once it repeats or gets awkward (CORE-6).
4. **Never break code that used to work.** Follow [API Design: compatibility impacts](../api-design.md#compatibility-impacts). A default changes in a minor release only with a strong case and a weighed trade-off.
5. **Clean, type-safe, minimal public API.** Precise names, first-class typed fields, nothing exported without a reason. "Minimal" applies to new surface; it never justifies removing what works.
6. **The model's picture of the conversation comes first.** Never misrepresent user, tool or system content. Prefer the rendering that keeps the model's understanding of what happened correct, for example appending changed instructions instead of rewriting history. Judge this on current frontier models, not on older ones (CORE-8).
7. **Facts describe; consumers decide.** An explicitly set fact (`read_only`, `long_running`) may drive behavior; a missing fact implies nothing. A property never names the feature that consumes it.
8. **Follow the standard and the provider's documented pattern before inventing**: OTel conventions, MCP, provider-documented features. Where an established peer tool has a convention, follow it.
9. **Per-model tuning is the user's choice.** Facts about a model go on its profile. Behavior that costs tokens or changes what is sent ships as a documented opt-in capability until measurements show it helps everywhere.
10. **Core owns primitives, the Harness owns policy, Pax stays small.** If a third party couldn't build a Harness capability on public core APIs, add the missing core primitive. Anything another application built on the Harness would want belongs in the Harness, not in Pax.
11. **Authority follows provenance, end to end.** Content gets the authority of where it came from (a file, an MCP server, a configured location). Authority may be capped or lowered, never raised. A design that would raise authority is wrong, not a trade-off.
12. **Every promise is enforced.** Each documented guarantee has a check or test that keeps it true, and each fix ships the test that would have caught it.

## Core API

- **CORE-1 Reuse an existing primitive before adding API.** Applies to any new class, method, flag, part or hook.
- **CORE-2 One general primitive instead of several workarounds.** When special cases pile up, propose the general rule first.
- **CORE-3 Bug fixes stay narrow.** A PR that fixes a bug doesn't also add a hook or a setting; file that separately.
- **CORE-4 Go all the way.** Migrate our own code to the new primitive and deprecate the old path. A stopgap is fine when the proper fix is tracked, as long as the stopgap adds no surface the proper fix would have to break.
- **CORE-5 Consistency across siblings.** A new field or behavior reaches every tool kind, run entry point, output mode and durable integration, or the PR says why not.
- **CORE-6 New abstractions emerge from use.** A helper becomes public only when it holds non-trivial logic used in two or more places.
- **CORE-7 Prefer an explicit API to a warning.** Warnings get missed. A warning-only fix for a foot-gun is not enough; make the intent explicit in the API.
- **CORE-8 Keep the model's world model correct.** Whether history is appended or rewritten shapes what the model believes happened. Per-profile switches are fine for rendering details that don't change meaning, not for anything that does.
- **CORE-9 Trace the interactions before committing a design**: compaction, UI round trips, durable execution, forks, realtime, fallback models and code mode.
- **CORE-10 Evidence before design.** Check provider docs, peer implementations and earlier experiments. Don't re-propose an alternative that was already tested and rejected without saying what changed.
- **CORE-11 Cache prefix stability is a constraint.** Proven reliability beats token cost.
- **CORE-13 Bridge tools are one family.** Code Mode and the MCP tool bridge are both a single tool that calls many tools. They share how deferred calls, parallelism, hooks, spans, advertising tools to the model, and toolset changes work. Check every fix, bug or vulnerability in one against the other, and prefer sharing the mechanism.
- **CORE-14 Send reasoning back as fully as the destination allows.** Replay summarized reasoning when that's all there is, use the assistant thinking tags when there's no summary or no dedicated field, and send encrypted reasoning whenever the destination accepts it. Whether encrypted data may move between providers is decided by the portability field, not case by case.
- **CORE-15 Recommend app-side conversation storage for UI apps.** The app stores the conversation (for example with `ConversationStore`) and the frontend sends only the new message, rather than the frontend sending the whole history on every request. Both are supported; design for the first.
- **CORE-12 Cost reports what was billed.** Work the provider billed for still shows in cost, even when it was rejected or discarded.

## Harness, Pax and durable execution

- **HARNESS-1 The Harness moves more freely before V1.** After V1 its public capability API follows the core compatibility rules; defaults and policies can still evolve.
- **HARNESS-2 Capabilities are the reusable unit.** Capabilities that run a model accept a full agent, keep state in per-run instances, and assume no implicit default folders.
- **PAX-1 Keep Pax small and reuse what exists.** No Pax-only capabilities.
- **PAX-2 Trust levels must change behavior.** "Untrusted" has to mean something visible, such as starting in ask or read-only mode.
- **DUR-1 Durable replay is deterministic and complete across engines.** Measure inside the durable unit and carry the value; mark volatile fields `compare=False`. Compatibility may give way where keeping it would make replay wrong.

## Security

- **SEC-1 Hardening is not a boundary.** [THREAT_MODEL.md](../../THREAT_MODEL.md) defines the security boundaries. Message voice, authority framing and prompt hygiene are hardening: they make the model less likely to be misled, but nothing relies on them for security. Call something a boundary only once our code enforces it whatever the model does.
- **SEC-2 Never point untrusted input at something as if it were safe** when the safety isn't enforced.
- **SEC-3 Feature behavior goes in the docs, not the threat model.** THREAT_MODEL.md changes rarely. A change that adds responsibility goes to a maintainer (see below).

## Ask a maintainer instead of deciding

Agents and contributors decide routine choices per these principles and say which principle they used. These always go to a maintainer, with the options and a recommendation:

- trust, authority or message-voice design;
- a new core concept or a new public API shape;
- changing a default;
- security severity or classification, including whether something is a vulnerability or a bug;
- changes to THREAT_MODEL.md that add responsibility;
- a batch of special cases that needs one general rule first;
- a claim broader than what was measured.
