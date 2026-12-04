---
description: "Where the text a model reads comes from, how far Pydantic AI frames it as trusted (operator, user or none authority), and how a capability's authority is set and lowered."
---

# Provenance and authority

Everything the model reads was written by someone: your application, the user, a tool, a file, another model, a capability. Pydantic AI keeps track of who, and uses it to decide how each piece of text reaches the model: in the application's voice, in the user's turn, or, for text a capability sends, as data with a note saying who wrote it. This page defines the words the rest of the documentation uses for that.

!!! warning "Best-effort framing, not a security boundary"
    Authority tells the model where text came from, and frames it accordingly. Models follow the framing well, but it's a hint to the model, not an enforced limit on what it does with the text: it doesn't replace [tool approval](deferred-tools.md), a [sandbox](workspace.md), or keeping secrets and tools with effects you can't undo out of reach of content you didn't write.

## Where model-visible text comes from

Every piece of text the model reads records who wrote it, its *source*:

- A message part's type says who wrote it: a [`UserPromptPart`][pydantic_ai.messages.UserPromptPart] is the user's, a [`ToolReturnPart`][pydantic_ai.messages.ToolReturnPart] a tool's, a [`SystemPromptPart`][pydantic_ai.messages.SystemPromptPart] your application's.
- A [capability part](capabilities/custom.md#capability-parts) carries its source explicitly: one of [`OperatorSource`][pydantic_ai.messages.OperatorSource] (your code or configuration), [`UserSource`][pydantic_ai.messages.UserSource], [`ModelSource`][pydantic_ai.messages.ModelSource] (a judge, a sub-agent or a summarizer), [`ToolResultSource`][pydantic_ai.messages.ToolResultSource], [`WorkspaceSource`][pydantic_ai.messages.WorkspaceSource] (a file read from a [workspace](workspace.md)) or [`CapabilitySource`][pydantic_ai.messages.CapabilitySource] (text lowered to a capability's ceiling). [Where the content came from](capabilities/custom.md#where-the-content-came-from) describes each.

"Source" means a part's author, and only that. Text a model wrote, such as a judge's verdict or a summary, has a `ModelSource`, which is always `'none'`: the model read things nobody on your side vouched for, so its output can't speak for you or the user.

## Authority levels

A piece of text has an *authority*, an [`Authority`][pydantic_ai.messages.Authority] of `'operator'`, `'user'` or `'none'`, from most to least. A capability part's authority is the lowest of three: its source's authority, the authority its kind asks for (`'operator'` for an instruction, `'none'` for data), and the ceiling of the capability that sent it. So only an instruction part from an operator-level source speaks in the application's voice; a data part your own code sends, with an `OperatorSource`, is still framed data.

| Authority | Who wrote it | How it reaches the model |
|---|---|---|
| `'operator'` | Your code and configuration, and fixed text in framework or capability code | An instruction part, in the application's voice: the [instructions](agent.md#instructions), or a [mid-conversation system message](message-history.md#mid-conversation-system-prompts) |
| `'user'` | The user: their prompts and answers | In the user's turn, labelled as attached on the user's behalf when a capability sent it |
| `'none'` | A model, a tool, a server, or a file nobody on your side wrote | A capability part at `'none'` is framed data in a tag on the user channel, with a note naming who wrote it and saying it isn't the user's or the application's |

Only capability parts carry a source and a ceiling. A tool's result reaches the model in the tool role as returned, and a model's own earlier replies stay in the assistant role; the only thing added to either is a [lookalike](#lookalikes) note when the text contains something written to look like the application's instructions. How each level is sent for a capability part is fixed by the framework. Only your own code raises an authority, such as a workspace's `path_authority=` naming a folder you wrote, or an [`OperatorSource`][pydantic_ai.messages.OperatorSource] you construct; nothing the model or a server says can.

Four words describe the same thing from different sides, so the documentation keeps them apart:

| Axis | Word | Means |
|---|---|---|
| Who is speaking | **authority** | How far the model should trust the text, by who wrote it. This is the word in the API |
| How that authority is spoken | **voice** | The rendering picked for a level: the application's voice, the user's turn, or framed data. A word for the docs, never for an API |
| Where it lands on the wire | **role** | The provider message role a part ends up in: system, developer, user, tool or assistant |
| What it is | **instructions** | Standing guidance for the model, set with `instructions=`. "System prompt" names only the APIs that carry that name, such as `system_prompt=` and `SystemPromptPart`, or a provider's own term |

## How a capability's authority is set

A capability caps the authority of everything it sends mid-conversation, and of its own instructions, with its [`authority`][pydantic_ai.capabilities.AbstractCapability] attribute, `'operator'` by default. It only ever lowers. [`with_authority()`][pydantic_ai.capabilities.AbstractCapability.with_authority] returns a copy lowered for one instance, such as an MCP server or a plugin you didn't write. For example, a plugin's `Capability(id='plugin', instructions=...)` passed as `plugin.with_authority('none')` never enters the agent's instructions: the model gets its instructions as framed data. [Instructions below operator authority](capabilities/custom.md#lowered-instructions) has a runnable example.

The ceiling doesn't cover a capability's tool names and descriptions or its tools' return values, so review those separately. The details:

- [Where the content came from](capabilities/custom.md#where-the-content-came-from) lists each source and its authority, and what a capability's ceiling does to a part.
- [Instructions below operator authority](capabilities/custom.md#lowered-instructions) covers how a lowered capability's instructions are sent.
- [Lowering an untrusted server](capabilities/mcp.md#lowering-an-untrusted-server) applies it to an MCP server.
- [Marking who wrote the files](workspace-custom.md#workspace-authority) sets a workspace's authority, and [by path](workspace-custom.md#path-authority), which capabilities that read files, such as [`RepoContext`](harness/repo-context.md), [`Skills`](harness/skills.md) and [`SubAgents`](harness/subagents.md), take as the level of each file.

## How mid-conversation instructions render

An instruction that becomes true partway through a conversation stays where it was added, rather than joining the instructions at the front, so the cached prefix stays valid. How it reaches the model depends on the model's API:

- Where the API accepts a system message inside the conversation, it's sent as one, in the application's voice.
- Everywhere else it's a `<system>`-tagged user message at the same position. Once the conversation has such a block or a note to explain, the system prompt starts with a short announcement of what the tag means, so the model can tell the application's blocks from text that merely looks like one ([When the announcement is sent](message-history.md#when-the-announcement-is-sent)).

Pydantic AI renders text below `'operator'` authority in neither form, unless you build a `SystemPromptPart` out of untrusted content yourself: that renders in the application's voice whoever wrote it (see [Not a place for untrusted content](message-history.md#mid-conversation-system-prompts)). [Mid-conversation system prompts](message-history.md#mid-conversation-system-prompts) has the details, and [What each rendering gives up](message-history.md#what-each-rendering-gives-up) the trade-offs between them.

## Lookalikes

Text written by the user, a tool, a file or a model is kept in the history exactly as written, never rewritten to make room for the framework's own tags. Instead, when a request is sent, text that resembles one of the application's voice tags, such as a `<system>` tag in a tool result, gets a short note next to it, in the application's voice, saying who wrote the text and that it isn't instructions. [Framework frames and content fidelity](message-history.md#framework-frames-and-content-fidelity) lists the tags and what gets a note.

## An example across the agent and human boundary

An agent's permission check refuses one of its actions. The agent asks a coordinating agent, which has broader permissions, to do it instead. The coordinator refuses, because acting on a peer's request would route around the refusal, and asks the human. The human approves in the first agent's own session, where the check applies to them. Only one piece of that is enforced. A message from a peer, such as one delivered by [Peers](harness/peers.md), is a capability part with no authority: it reaches the coordinator as framed data, never as the user speaking, which makes the coordinator less likely to act on it, but framing is best-effort and a peer message can still steer an agent into any tool that doesn't require approval. What stops the action is [tool approval](deferred-tools.md) on the coordinator's own tools with side effects, as on the first agent's: either way, the human decides.

## Design decisions and rejected alternatives

The framing on this page came out of measuring how models treat it. These are the decisions behind it, with the alternatives that were measured or considered and turned down, so a change to them starts from what's already known:

- **A marker identifies the application's blocks; the note is what tells a copy apart.** On the models whose profile sets [`needs_sealed_system_blocks`][pydantic_ai.profiles.ModelProfile.needs_sealed_system_blocks], the application's `<system>` blocks carry a fixed, public `verified` attribute. It tells the model which form the application's blocks take, and proves nothing: text that copies it gets a [note](#lookalikes) like any other lookalike. A secret or per-conversation marker value was considered and rejected. Once the note was added, a fixed value did as well against copies, and a per-conversation value would make the instructions differ per conversation, so conversations would no longer share a cached prefix, and would have to be stored and carried through every history round trip.
- **Changes are appended, and history already sent is never rewritten.** A mid-conversation instruction stays where it was added, and nothing the framework sends edits, moves or re-renders a message an earlier request already sent. Rejected: moving a change into the instructions or to the front of the prompt to make it stick, and placing an already-sent change somewhere else in later requests. Both change the model's picture of what happened and the cached prefix, and in measurements models followed a rewritten rule less reliably once they continued from their own earlier replies. Your own dynamic instructions rewrite by default; [`on_change='append'`](agent.md#appending-instruction-changes) appends their changes instead.
- **Framing is hardening, not a boundary.** Authority, voice, the lookalike notes and the handling of [special tokens in content](message-history.md#special-tokens-in-content) make a model more likely to treat text as what it is, on the models measured. They are best effort, and the documentation doesn't describe them as a security boundary or a guarantee. A model that follows framed text anyway is a hardening gap to close, and the limits that matter belong outside the model, as the warning at the top of this page says.
- **Per-model costs are measured and documented, not worked around by default.** Each model's rendering is picked from its [profile](models/overview.md#models-and-providers), which for the models measured reflects those measurements. Where no rendering does well on everything for a model, Pydantic AI picks the one that loses least and lists what it gives up in [What each rendering gives up](message-history.md#what-each-rendering-gives-up). Extra steering on top, such as restating a changed instruction on later requests, isn't added by default, since every agent would pay for it; where it helps, it's opt-in, as with [`SystemReminders`](harness/system-reminders.md).

## Related

- [Capability parts](message-history.md#capability-parts) shows how a part is kept in the history and rendered on the way to the model.
- [Trust model for client-submitted messages](ui/overview.md#trust-model-for-client-submitted-messages) covers the history a frontend sends back, and [Trust boundary for client-supplied history](message-history.md#trust-boundary-for-client-supplied-history) the same for your own storage.
