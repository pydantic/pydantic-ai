# Resolve MiniMax-M4 thinking on the first-party API

With OpenAICompatibleProvider pointed at MiniMax, selecting `thinking='low'` with the published model ID `MiniMax-M4` currently sends no effort. The server then uses its default, `max`. This makes a request that asks for less reasoning run with the highest effort. Both Chat Completions and Responses are affected.

Apply the existing MiniMax family profile to M4. For the bare M4 ID on the international and Chinese MiniMax API hosts, configure the supported efforts in OpenAICompatibleProvider. Keep the existing profile override precedence. A custom endpoint can define its own effort support, and a vendor-prefixed M4 ID can inherit the model's always-on thinking trait.

Exercise both APIs with the five supported levels, an omitted setting, and the framework's mappings for `False` and `minimal`. Check the serialized request to distinguish an explicit `max` from an omitted effort. Include an unrelated host as a control.

This follows the OpenAI-compatible approach discussed in [#5966](https://github.com/pydantic/pydantic-ai/issues/5966#issuecomment-6994836750). MiniMax documents the [Chat Completions settings](https://platform.minimax.io/docs/api-reference/text-openai-api) and the [Responses request](https://platform.minimax.io/docs/api-reference/responses-create).
