# Message History: Known Failure Classes and Guardrail Tests

> The ways this area has broken before, with the bugs that showed each, and the tests that now guard against them. Read it to know what to look for in a review, and which test a fix should extend.

## Failure classes

Each class lists bugs that showed it (fixed unless marked open) and the guard. A new bug in a class should extend that guard, not add a one-off test.

### 1. The cached prefix moves

A request doesn't repeat the previous one's cache-relevant blocks byte for byte. Nothing errors; the cache is missed, and on thinking-binding Anthropic models the request is rejected.

- Serialization that depends on how history was stored: spaced vs compact tool-call args (#10410), a string-form tool return quoted live and unquoted after reload (#10488).
- Content recorded again on every request: `Memory` snapshots (#10903), the `Planning` reminder (#11521), an unchanged reminder (#13618), `ClearToolResults` past its threshold (#10390), `ResetCompaction` after every response (#14959, open).
- A rewrite-mode instruction changing beside an append-mode one (#14371); `openai_previous_response_id` chaining after the history changed (#11331, #10509, #10656, #12575).
- **Guard**: the cassette prefix check (`moves_cache_prefix` in `tests/cassette_utils.py`), the `FunctionModel` / `TestModel` prefix check (`tests/function_model_prefix.py`, wired in `tests/conftest.py`), `tests/test_history_append_only.py` and `tests/harness/test_history_append_only.py` over every shipped capability, `tests/test_cache_prefix_stability.py`, `tests/test_cache_prefix_invariant.py`.

### 2. The live run and the reloaded history send different bytes

A history that went through JSON, a UI client, a store or a durable engine renders differently from the live one, so a resumed run misses the cache and the model sees something else.

- A tuple tool return with a file was base64 text live and a file part after reload (#15647); a tuple without a file still differs (#16039, open). Mappings came back as non-mappings (#12381). Instruction ids were lost through Temporal (#14511); `canonical_system` through UI streams (#13134).
- A rejected streamed response loads merged into the accepted answer (#15936, open).
- **Guard**: `tests/test_cache_prefix_invariant.py` (UI and JSON round trips), `tests/history_invariants.py` with `tests/test_history_invariants.py`, the Hypothesis properties in `tests/test_history_properties.py`, `tests/ui_roundtrip/` with its pinned `known_gaps/`, `tests/models/test_multimodal_tool_returns.py`.

### 3. Lower-authority text gets a higher voice

Text from a user, tool, file, model or client reaches the model in the operator's voice. This is the class that is a prompt-injection bug, not a quality bug.

- Framework content in the wrong part: a compaction summary as a system prompt (#10573), task output in a `SystemPromptPart` (#10550), receipts as user text (#14597), lowered capability instructions still in system voice (#14457), workspace files below operator in instructions (#11837).
- Frames that content could close or imitate: a `</system>` in a name ending its block (#10547), unescaped `<system>` on fallback models (#11506), `<context>` lookalikes (#12050), model-written pins (#13630), a forgeable summarizer transcript (#10544, #11583), a tool result forging a `user:` line for judges (#16109, fixed by #16111).
- Untrusted history honored: client `instructions` (#10897), framework metadata (#11089), `TextContent.metadata` (#10943).
- Open, tracked: MCP server instructions and tool descriptions at operator authority (#13117, #14985, #15983), hooks of a lowered capability (#14444), sub-agent task text (#14465), stored authority trusted on load (#15979), pins and summaries in the user voice (#14969, #14968).
- **Guard**: `tests/test_capability_parts.py` (including `test_effective_authority_has_an_arm_for_every_request_part_kind`), `tests/test_system_voice_sink.py` (nothing below `'operator'` becomes a system message), `tests/test_lowered_instructions.py`, `tests/test_framing.py`, `tests/test_framework_frames.py`, `tests/models/test_context_lookalike_note.py`, `tests/test_sanitize_messages.py`, `tests/harness/_judge_forgery.py` (used by the `ToolCallJudge` and `ApprovalReviewer` tests). The conformance suite that checks every capability's provenance and authority is #14489 (open), with its role-site allowlist and request-sink checks *(pending #14489)*.

### 4. A standing instruction is lost or duplicated

- The system prompt dropped by a compaction when the first request has no user prompt (#15941, fixed by #15945), by `ReinjectSystemPrompt` (#10389), by server-mode UI handling (#13798).
- `scope='request'` lost on re-evaluation (#15884); an empty append window not ended (#10766); one receipt and system prompt multiplied by repeated summaries (#9716).
- An adapter that copies every request's recorded `instructions` into one prompt (`MCPSamplingModel`, #8768, fixed by #20728).
- **Guard**: `tests/test_instruction_updates.py`, `tests/test_instruction_ids.py`, `tests/test_dynamic_system_prompt_changes.py`, `tests/models/test_request_scoped_system_prompts.py`, `tests/models/test_mcp_sampling.py`, and `tests/harness/compaction/test_standing_system_prompt.py`.

### 5. A stale copy is followed

The history holds an old copy of something that changed, and nothing says it changed.

- An edited nested `AGENTS.md` kept its old text (#15190); a held background summary treated as stale and dropped (#15580).
- **Guard**: `tests/harness/repo_context/test_repo_context.py::TestNestedTraversal`; the general fix is keyed state ([capability-state.md](capability-state.md)).

### 6. Compaction breaks the history

- The current request dropped (#9715, #9719); a reused `tool_call_id` bound to the wrong call (#14452); an empty or whitespace summary committed (#11368, #9748); a summary that grew the history (#11649); a failed summary killing the run (#12655); capability loads and tool discoveries lost (#11394, #11773, #12270; #15330 open for history processors).
- **Guard**: `tests/test_capability_compaction.py`, `tests/test_compact_history.py`, `tests/harness/compaction/`. See [compaction.md](compaction.md).

### 7. Run boundaries are misplaced

`new_messages()` or `result.conversation` doesn't start where the run's own messages do, so a store saves too much or too little.

- A capability trimming history mid-run (#13211); resumed runs and `ReinjectSystemPrompt(replace_existing=True)` (#15205 and #15232, fixed by #15963 and #15966; #15328 and #15965, open).
- **Guard**: `tests/test_conversation_store.py`.

## Guardrail tests by mechanism

| Mechanism | Tests |
|---|---|
| Cache prefix on recorded cassettes | `check_cache_prefix_stability` in `tests/cassette_utils.py`; a test that moves it on purpose uses `@pytest.mark.moves_cache_prefix(reason=...)` |
| Cache prefix without cassettes | `tests/function_model_prefix.py` via `tests/conftest.py`; shared reasons live in `tests/function_model_prefix.py` |
| Append-only per capability | `tests/append_only.py`, `tests/test_history_append_only.py` (`tests/capability_cases.py`), `tests/harness/test_history_append_only.py` (cases from `tests/harness/capability_cases.py`; its `KNOWN` and `ALLOWED` tables list the known and allowed prefix moves) |
| History shape | `tests/history_invariants.py`, `tests/test_history_invariants.py`, `tests/history_strategies.py`, `tests/test_history_properties.py`, `tests/test_transcript_repair.py`, `tests/test_sanitize_messages.py`, `tests/test_parts_manager.py` |
| Voice and authority | `tests/test_capability_parts.py`, `tests/typed_capability_parts.py`, `tests/test_system_voice_sink.py`, `tests/test_lowered_instructions.py`, `tests/test_system_prompt_part_metadata.py` |
| Frames and notes | `tests/test_framing.py` (also fails on hand-built tag literals), `tests/test_framework_frames.py`, `tests/test_special_tokens.py`, `tests/models/test_system_voice_fallback.py`, `tests/models/test_context_lookalike_note.py` |
| Instructions | `tests/test_instruction_updates.py`, `tests/test_instruction_ids.py`, `tests/test_dynamic_system_prompt_changes.py`, `tests/test_loaded_capability_instructions.py`, `tests/models/test_request_scoped_system_prompts.py` |
| Replay to another system | `tests/test_canonical_system.py`, `tests/test_canonical_system_live.py`, `tests/test_server_state.py` |
| Caching and cache health | `tests/test_cache_setting.py`, `tests/models/test_openai_prompt_cache.py`, `tests/test_instrumentation_cache_health.py`, `tests/harness/warn_on_cache_busts/` |
| Compaction | see [compaction.md](compaction.md#tests) |
| Capability conformance | `tests/capability_cases.py` (every shipped capability gets a case); the provenance and authority rules for every case are #14489 *(pending)* |
| `ToolOutputLimits` | `tests/harness/tool_output_limits/` |
