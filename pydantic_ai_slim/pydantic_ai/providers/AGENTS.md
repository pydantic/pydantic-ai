# providers/ Guidelines

Providers own API clients, authentication, base URLs, HTTP lifecycle, and provider-level model/profile inference.

When you review a pull request that changes this directory, apply "This check" in [Provider Adapters](../../../agent_docs/provider-adapters.md).

- Put provider API behavior in providers or concrete model adapters, not graph/tool/output code.
- Use provider/model profiles as the source of truth for capability facts that vary by provider or model family.
- Keep provider-specific settings typed and provider-prefixed so users can discover which API owns each field.
- Verify provider facts against upstream docs or SDK types before adding compatibility branches.
- Preserve normalized core behavior while retaining provider-specific metadata in structured metadata/provider-details fields.

## Identity

- Keep a built-in provider's `name` unchanged. Stored history keys on it: each `ModelResponse`, and each part that carries provider data, records it as `provider_name`, and replay decides by it (https://github.com/pydantic/pydantic-ai/pull/5336). Give a new provider a `name` of lowercase letters, digits and hyphens.
- Return a fixed `canonical_system` from a built-in provider whose adapter replays signed or encrypted data, so a subclass that only changes `name` keeps exchanging signed and encrypted history data with the provider it extends. `OpenAIProvider` is the exception: a subclass with its own `name` is treated as another service. List another system in `compatible_systems` only when this provider's API verifies that system's data. The listing is one-way (https://github.com/pydantic/pydantic-ai/pull/11504).
- Override `shares_server_state_with` only when two URLs reach the same stored state, such as a proxy alias. Never read credentials to decide it (https://github.com/pydantic/pydantic-ai/pull/11774).
- Set `_canonical_system_follows_client` when one `name` covers two systems chosen by the client, as `google` does for the Gemini API and Google Cloud. Responses then always record their canonical system.
- Set `_pricing_provider` when a route's responses are priced as another provider than `name`. Only the OpenAI Chat and Responses models stamp it on responses, so a route on another model class needs that class to stamp `_pricing_provider_stamp` too. Do not change `name` for pricing: replay keys on it (https://github.com/pydantic/pydantic-ai/pull/15018).

## Profiles a provider returns

- `Provider.model_profile()` is a static method that sees only the model name. Put a fact about this provider's API there. Put a fact that depends on the SDK client class in the model class, as "Gate a capability on a profile flag" in [Provider Adapters](../../../agent_docs/provider-adapters.md) says.
- Override `_configured_model_profile` for a profile that depends on how the instance was created: a profile passed in, as `OpenAICompatibleProvider` takes, or the endpoint, as `AzureProvider` reads to enable `cache` on the v1 API.
- Resolve a `vendor/model` id in a new or migrated route through `profiles/_family.py::vendor_family_model_profile`, passing the provider's own vendor names as `overrides`. Routes that still keep their own map are migrating under https://github.com/pydantic/pydantic-ai/issues/12101; do not add another.
- The Pydantic AI Gateway, like a corporate proxy, reaches the canonical API through the provider's normal SDK client with another base URL. Do not narrow a capability for it by host, except under the host-default rule in [`models/AGENTS.md`](../models/AGENTS.md).

## Clients and credentials

- A provider closes only the HTTP client it created. It replaces that client when the client is closed or was last used on an event loop that no longer runs, and never while the provider is entered. Never replace or close a client the user passed in (https://github.com/pydantic/pydantic-ai/pull/10377).
- Shield the exit path from cancellation, as `Provider.__aexit__` does, so an exit inside a cancelled scope still closes the client (https://github.com/pydantic/pydantic-ai/pull/15651).
- A new provider raises `missing_api_key_error(...)` for missing credentials, so the message carries the keyless test-model hint. Several older providers still raise a bare `UserError` (https://github.com/pydantic/pydantic-ai/pull/6342).
- Send a credential only to the service it was issued for. The `OAuthCredentialsProvider` subclasses attach their token only to HTTPS requests whose host and port match the `base_url` origin (`_oauth_provider.py::OAuthCredentialsAuth`). Keep that check when you add a request path, a redirect or a retry to one of them.
- Constructor parameters are also the agent spec surface: `from_spec` derives the spec schema from them. After you change a provider's `__init__` signature, regenerate `agent/_spec_providers.py` with `scripts/generate_spec_providers.py`. `tests/test_spec_providers.py` fails on a stale table.

## Generated and hand-maintained tables

- `_model_deprecations.py` is edited by hand from the providers' deprecation pages. Follow the rules in its module docstring and `.agents/skills/add-new-model/SKILL.md`. Never write an entry from memory (https://github.com/pydantic/pydantic-ai/pull/14038).
- `_openrouter_input_modalities.py` is generated by `scripts/update_openrouter_input_modalities.py`. Do not edit it by hand.
- An SDK extra in `pydantic_ai_slim/pyproject.toml` is capped below the next major version that is not tested yet (`sentence-transformers` is uncapped). Raise a cap only with a test run on the new major (https://github.com/pydantic/pydantic-ai/pull/13316). Raise a floor only with the reason in the comment beside it, as "Dependency floors" in [`tests/AGENTS.md`](../../../tests/AGENTS.md) says.

## Tests that guard this directory

- `tests/providers/test_provider_names.py`: `infer_provider` and `infer_provider_class` resolve the prefixes listed in `test_infer_provider_params`, and the removed Google prefixes raise. Add a row for a new prefix.
- `tests/profiles/test_resolution_matrix.py`: the profile each provider returns for a model, as an inline snapshot. A changed flag shows as a snapshot diff. The snapshot does not prove the flag true of the API.
- `tests/providers/test_gateway_catalog.py`: every `gateway/` id answers a live request. It runs weekly in `.github/workflows/gateway-model-health.yml`, not on pull requests.
- `tests/test_canonical_system.py`: which signed and encrypted data each adapter sends back, by canonical system.
