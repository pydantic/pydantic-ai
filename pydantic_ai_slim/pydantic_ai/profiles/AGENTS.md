# profiles/ Guidelines

Profiles describe model-family capability facts and schema/request quirks.

When you review a pull request that changes this directory, apply "This check" in [Provider Adapters](../../../agent_docs/provider-adapters.md).

- Put intrinsic model-family facts here: structured-output support/defaults, native tool support, thinking support, JSON schema transformation, return-schema support, prompted-output templates, and model-family quirks.
- Do not put provider client/auth behavior here; that belongs in providers or model adapters.
- Prefer explicit capability fields over scattered `isinstance` or provider-name checks.
- Put a fact about one provider's API in that provider's `Provider.model_profile()`, never in a family profile function that other providers inherit. Precedent: `providers/anthropic.py::AnthropicProvider.model_profile` sets `supports_inline_system_prompts`, because the Bedrock Converse API and OpenAI-compatible gateways share `anthropic_model_profile()`.
- A fact that depends on the SDK client class belongs in the model's `_instance_profile_defaults()`, or in its `profile` property when the client can't send the feature at all, not here: `Provider.model_profile()` sees only the model name. See "Gate a capability on a profile flag" in [Provider Adapters](../../../agent_docs/provider-adapters.md).
- Express a difference between model families on one API as a `Literal`-valued field, such as `bedrock_thinking_variant`, so the adapter never checks a model-name prefix.
- Express the media a tool result accepts as the MIME types it accepts, as `google_supported_mime_types_in_tool_returns` does, so an adapter can decide per file.
- When a feature only applies to some models, model the support fact clearly and fail or degrade in the layer that owns the user-facing behavior.
- Keep profile merging and user overrides in mind; avoid assuming a complete concrete profile object when sparse profile data is allowed.

## A flag is a provider fact

- The line that sets a flag for a model family is where a provider fact is decided. Put the comment that names the requirement and links its source on that line, and pin the flag's effect with a test, as "Provider facts live next to the code that decides them" in [Provider Adapters](../../../agent_docs/provider-adapters.md) says (https://github.com/pydantic/pydantic-ai/pull/16816).
- A snapshot in `tests/profiles/test_resolution_matrix.py` pins the value you committed. It does not show the provider accepts the value. Pin a new or flipped flag with a test that sends a request built from it and asserts the field it sets, through `request_capture` or a body matcher. Record it as a cassette where a key exists, so the recording also shows the provider accepts it.
- Set a flag from evidence about the route it applies to. A flag verified on one host is unverified on another host that serves the same family. When the evidence covers some routes only, name the routes checked in the comment (https://github.com/pydantic/pydantic-ai/pull/12419).

## How a profile resolves

`Model.profile` in `models/__init__.py` layers a profile. Read its docstring before you add a layer or a key.

- Merge profiles with `merge_profile`. It translates deprecated key spellings in each input, which a dict spread does not.
- Read a key with `profile.get(key, default)` or through a `DEFAULT_PROFILE` entry. A `ModelProfile` is a sparse `TypedDict`: a user's `profile=` and a provider's profile both leave keys out.
- A profile's `supported_native_tools` and file-input flags are narrowed to what the model class implements after every other layer. A family profile that claims more than an adapter renders changes nothing for that adapter.
- A profile's `tool_deferral_mode` and `tool_addition_mode` take effect only on a model class that declares the mode. See [`models/AGENTS.md`](../models/AGENTS.md).
- A family function matches any model id, so removing an id from a model-name `Literal` changes autocomplete, type checking against the alias and "did you mean" suggestions, not the profile the id resolves to. Never remove a profile branch because its id left a literal (https://github.com/pydantic/pydantic-ai/pull/12817).
- Name a family function `<family>_model_profile` and give it the one parameter `model_name: str`. The gateways moved onto the shared map call it through `_family.py::vendor_family_model_profile` with the lowercased name after the vendor prefix, so match case-insensitively and without a vendor prefix (https://github.com/pydantic/pydantic-ai/pull/12743).
- A family profile a gateway inherits must hold only what every host of that family accepts. Put a setting only the family's own API takes in that API's provider, as `ZaiProvider.model_profile` does for `zai_supports_tool_stream`, or in a family function only that provider calls, as `_family.py` routes gateways to `_glm_5_3_schema_profile` and `meta_model_profile` instead of `zai_model_profile` and `muse_model_profile`.

## Tests that guard this directory

- `tests/profiles/test_resolution_matrix.py`: the profile each provider's `model_profile()` returns per model, as inline snapshots, with strict `xfail`s that name the issue for a route that still diverges. Regenerate with `--inline-snapshot=fix` and review every changed flag.
- `tests/models/test_file_format_support.py::test_profile_agrees_with_probe`: file-input flags against recorded provider behavior.
- `tests/models/test_deprecated_model_warning.py`: `ModelProfile.deprecation` produces `DeprecatedModelWarning` once per request.
- `tests/test_thinking.py::test_every_effort_level_resolves`: every `ThinkingEffort` level resolves through each mapping listed in `EFFORT_MAPPINGS` (Anthropic, Mistral, Cohere). Add a new mapping there.
