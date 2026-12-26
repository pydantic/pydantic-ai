# Message History: Capability State

> State that changes during a conversation and that the model should see: how it gets into history without rewriting it, and with the authority of whoever it came from.

**When to read**: Before writing a capability or application code that shows the model a value that changes (a UI's state, an open document, a plan, a budget, a file's current contents), and before reviewing anything touching `StatePart`, `get_state()`, `@agent.state`, `@capability.state` or the folds in `_instructions.py`.

This is generated, model-visible state: a function computes it from the run context at request time (looking something up, reading a cache, reading `deps`) and the model is shown the result. It is not a capability's own stored state. A capability's private per-run working state is a different thing (#16791), never sent to the model; `get_state()` may read it and return what the model should see. Don't conflate the two in reviews or APIs.

Capability state is part of the capability framework, but how it reaches the model is a message-history question: it's the cache prefix, voice and authority problem in its most common form. The capabilities framework owns the hook's signature; storage owns persistence; this page owns how state is recorded and rendered.

## The problem it solves

A value that changes mid-conversation reaches the model today in one of three ways, and each breaks a rule:

- **Re-sent in full every turn**: costs tokens on every request, and the model has to tell which copy is current.
- **Replaced in place**: rewrites history, which moves the cached prefix and shows the model a record that doesn't match what it saw before.
- **Written into the instructions** from `deps`: gives data the operator's voice, which is an injection when the value comes from a user or a client.

And a copy that isn't updated is worse than none: the model follows the stale copy (#15190, where an edited nested `AGENTS.md` kept its old text in history).

## What's on `main` today

There is no general primitive yet. These are the special cases it will unify, all built on the same idea (a keyed fold over the post-compaction window, appending changes):

- **Instructions** (`_instructions.py`): `InstructionDeltaPart` changes in an instruction window, folded by `InstructionValues`. Instructions are state with a fixed key space, operator authority and a prefix baseline.
- **Loaded deferred capabilities**: `LoadedInstructionValues`, keyed `capability:<id>`, outliving instruction windows until a compaction.
- **Instructions below `'operator'`** (`LoweredInstructions`, #14457): stated in history as framed data at the capability's authority, never in the prefix.
- **Harness snapshots**: `Memory` (#10903, recorded once per changed run), the `Planning` plan in tool results (#11521), `RepoContext` re-sending a changed nested file as a new `ContextFilePart` at the tail (#15190, since moved to a `ContextFileState` statement of keyed state), `ResetCompaction`'s `CurrentStatePart`.

## What's coming: `StatePart` (pending #15553, #15797)

- #15553 extracts the instruction fold into a shared state engine (`_state.py`), with no wire change.
- #15797 adds `StatePart`, a core `CapabilityPart` kind: one stream per `(kind, key)`, the latest statement in effect, `withdrawn=True` (with empty `content`) to withdraw. Every statement stores the full value; a change is stored as a JSON Patch (JSON values) or a unified diff (text), with the `base_hash` of the statement it's against, and only when shorter. A `StatePart` subclass can override `render_change(previous)` for a change in its own plain-text format (the `custom` format on the wire; `None` sends the full value), held to the same shorter-than-full rule. `AbstractCapability.get_state(ctx)` is the primary API, called before each model request; `@agent.state(authority=...)` and `@capability.state(authority=...)` (both also taking `key=`, `render=` and `on_change=`) are the conveniences; the capability they build is private (`ContextState` in `capabilities/_context_state.py`), so there's one public way to state a function's value. `get_state` may return an awaitable (`async def`); `Capability.get_state(ctx)` returns what its `@capability.state` functions state (an awaitable when any is async), so an override that calls `super().get_state(ctx)` relays them.

The design discussion is #13759 (keyed state the model sees) and #13110 (state a capability keeps to continue, not rendered).

## Rules

These hold today for the special cases above, and are the contract #15797 implements. Until #15797 merges, don't flag code for not using `StatePart`; do flag code that breaks the rules with what exists.

- **Values go in state, not in instructions.** A value the code reads at run time (a user's name, a UI's state, a file's contents) is state even when it doesn't change, and never goes into `instructions` or `get_instructions`. Instructions are the operator's own words. Source: #15797 (decided on #13759).
- **Who it came from is declared, not defaulted.** The conveniences take `authority` as a required argument: `'user'` for anything the user wrote or controls, `'none'` for what a server or tool reported, `'operator'` only for state the operator's code decides. A capability's `get_state()` values take the capability's authority as a ceiling; a per-key `StatePart` may lower it, never raise it. Source: #15797.
- **Only the stating capability, or one with at least its authority, supersedes a statement.** Statements are keyed by `(kind, key)`, so another capability can state a key one already states. A statement or withdrawal that would replace the latest live statement of its key is dropped silently when another capability made that one with more authority. A part with no `capability_id` is the application's own (every part a capability enqueues is stamped with its id), so it may replace any statement. Within one request, the later of two capabilities stating a key wins unless it has less authority. Decided on #16641.
- **Append, never replace.** A change is a new statement after the current request's user text, not an edit of the earlier one; nothing about state ever enters the instruction prefix. An unchanged value (by its rendered text and authority) adds nothing.
- **A change is sent only against what the model has.** A diff or patch goes out only when the statement it's against is the one the model last received (by `base_hash`), otherwise the full value; the full value comes back every 8 changes in a row. Measured: patches were read correctly in nearly all requests across ten models, but a cheaper model misread long runs of index-shifting patches (#15797).
- **Restate after a compaction.** Every live key the model can no longer see (after a compaction, or a history processor that dropped its statement) is stated again in full.
- **Voice follows authority.** At `'operator'`, state takes the same route as an instruction change: a `SystemPromptPart` that `prepare_messages` sends as a native mid-conversation system message where the profile has `supports_inline_system_prompts`, and as a `<system>` block in the user turn otherwise (Douwe's ruling on #15797). Below `'operator'`, it's framed data on the user channel behind a note naming its author, never in the application's voice.
- **Client-held history gets full values.** `sanitize_messages` drops every `CapabilityPart` a client sends back, so a conversation whose history lives in the client gets the full value on every request; changes need history kept on the server (or signed history, #8954).
- **Durable**: a state function runs in workflow code and re-runs on replay, so it must be deterministic: read `deps` or a durable operation, no clock, randomness or direct I/O.

## Open questions (need the expert or Douwe)

- Conversation-scoped capability state (state that outlives a run but isn't shown to the model): a history record vs a field on a conversation object. Not designed yet; don't accept an ad-hoc version.
- Whether privacy hooks (`before_model_request`, `ProcessHistory`) should see state before it's recorded, or producers redact in `get_state()`.
- Migrating the special cases above to `StatePart` is one capability per PR, each with a wire-stability check.
