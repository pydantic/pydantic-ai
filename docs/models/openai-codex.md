---
description: "Use your ChatGPT or Codex subscription with Pydantic AI instead of a pay-per-token API key, logging in through the same OAuth flow as the Codex CLI."
---

# OpenAI Codex

Use your [ChatGPT/Codex subscription](https://chatgpt.com/codex) with Pydantic AI instead of a pay-per-token API key. The `openai-codex` provider logs in with the same OAuth flow as the official [Codex CLI](https://developers.openai.com/codex/cli/); for API keys, use the [`openai` provider](openai.md) instead, and to let the users of your app use their own ChatGPT plan, use [Sign in with ChatGPT](openai-chatgpt.md). Your use of the Codex backend is governed by your agreement with OpenAI; check the applicable [usage policies](https://openai.com/policies/) for your subscription.

## Install

To use the Codex provider, you need to either install `pydantic-ai`, or install `pydantic-ai-slim` with the `openai` optional group:

```bash
pip/uv-add "pydantic-ai-slim[openai]"
```

## Usage

Run `codex login` once with the [Codex CLI](https://developers.openai.com/codex/cli/), then use the `openai-codex:` prefix:

```python
from pydantic_ai import Agent

agent = Agent('openai-codex:gpt-5.6-luna')
...
```

This resolves to [`OpenAICodexModel`][pydantic_ai.models.openai_codex.OpenAICodexModel] backed by [`OpenAICodexProvider`][pydantic_ai.providers.openai_codex.OpenAICodexProvider], which reads the CLI's credentials from `~/.codex/auth.json` (or `$CODEX_HOME/auth.json`). The file is never written to; refreshed tokens live in memory for the rest of the process.

## Logging in without the Codex CLI

If you don't want to depend on the Codex CLI, [`OpenAICodexOAuthFlow`][pydantic_ai.providers.openai_codex.OpenAICodexOAuthFlow] runs the same browser login. The Codex client pins its redirect URI to `http://localhost:1455/auth/callback`, so [`exchange_code_from_callback()`][pydantic_ai.providers.openai_codex.OpenAICodexOAuthFlow.exchange_code_from_callback] listens on that port until the browser redirects there, then exchanges the code for credentials:

```python {title="codex_login.py" test="skip - opens a browser and requires user login"}
import webbrowser

from pydantic_ai import Agent
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.providers.openai_codex import OpenAICodexOAuthFlow, OpenAICodexProvider


async def main():
    flow = OpenAICodexOAuthFlow()
    webbrowser.open(flow.authorization_url())
    credentials = await flow.exchange_code_from_callback()

    provider = OpenAICodexProvider(credentials=credentials)
    agent = Agent(OpenAICodexModel('gpt-5.6-luna', provider=provider))
    result = await agent.run('Where does "hello world" come from?')
    print(result.output)
```

Passing `credentials` keeps them in memory only, so the next process has to log in again. To log in once, persist them as described below.

### On a machine without a browser

On a server, in a container or over SSH, there's no browser to open and no localhost for it to redirect to. [`OpenAICodexDeviceOAuthFlow`][pydantic_ai.providers.openai_codex.OpenAICodexDeviceOAuthFlow] runs the Codex device-code login instead: [`start()`][pydantic_ai.providers.openai_codex.OpenAICodexDeviceOAuthFlow.start] returns a one-time code to enter at `https://auth.openai.com/codex/device`, on any device, and [`wait_for_authorization()`][pydantic_ai.providers.openai_codex.OpenAICodexDeviceOAuthFlow.wait_for_authorization] waits until it's approved, then returns the credentials. The code expires after about 15 minutes.

```python {title="codex_device_login.py" test="skip - requires a user to approve the code"}
from pydantic_ai import Agent
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.providers.openai_codex import OpenAICodexDeviceOAuthFlow, OpenAICodexProvider


async def main():
    flow = OpenAICodexDeviceOAuthFlow()
    authorization = await flow.start()
    print(f'Open {authorization.verification_uri} and enter the code {authorization.user_code}')
    credentials = await flow.wait_for_authorization()

    provider = OpenAICodexProvider(credentials=credentials)
    agent = Agent(OpenAICodexModel('gpt-5.6-luna', provider=provider))
    result = await agent.run('Where does "hello world" come from?')
    print(result.output)
```

Only enter a code you requested yourself: anyone who gets you to approve their code gets access to your account.

## Persisting credentials

The provider refreshes expired tokens automatically, and refresh tokens are single-use, so the stored copy has to keep up. Give the provider an [`OpenAICodexCredentialSource`][pydantic_ai.providers.openai_codex.OpenAICodexCredentialSource] and it calls `load()` on first use and `save()` after every refresh. Run the login flow only when the store is empty:

```python {title="codex_persist.py" test="skip - opens a browser and requires user login"}
import json
import webbrowser
from dataclasses import asdict
from pathlib import Path

from pydantic_ai import Agent
from pydantic_ai.models.openai_codex import OpenAICodexModel
from pydantic_ai.providers.openai_codex import (
    OpenAICodexCredentials,
    OpenAICodexCredentialSource,
    OpenAICodexOAuthFlow,
    OpenAICodexProvider,
)


class FileCredentialSource(OpenAICodexCredentialSource):
    def __init__(self, path: Path):
        self.path = path

    async def load(self) -> OpenAICodexCredentials:
        return OpenAICodexCredentials(**json.loads(self.path.read_text()))

    async def save(self, credentials: OpenAICodexCredentials) -> None:
        self.path.write_text(json.dumps(asdict(credentials)))


async def main():
    source = FileCredentialSource(Path('codex-credentials.json'))
    if not source.path.exists():
        flow = OpenAICodexOAuthFlow()
        webbrowser.open(flow.authorization_url())
        await source.save(await flow.exchange_code_from_callback())

    provider = OpenAICodexProvider(credential_source=source)
    agent = Agent(OpenAICodexModel('gpt-5.6-luna', provider=provider))
    result = await agent.run('Where does "hello world" come from?')
    print(result.output)
```

!!! tip "Protect the credentials file"
    The file holds a refresh token that grants access to your subscription, so treat it like any other secret: keep it wherever your app keeps secrets (not in `~/.codex`, which belongs to the Codex CLI), and restrict it to the current user, for example with `self.path.chmod(0o600)` after writing.

If `save()` raises, the refreshed credentials stay live in memory and a [`CredentialsPersistenceError`][pydantic_ai.providers.openai_codex.CredentialsPersistenceError] is raised. A rejected refresh raises [`CredentialsRefreshError`][pydantic_ai.providers.openai_codex.CredentialsRefreshError]; when its message says the grant was rejected, the user has to sign in again. Both subclass [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], so a [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] treats an unusable login like any other provider failure.

## Tracing without exposing credentials

[Logfire instrumentation](../logfire.md#using-logfire) can trace agent runs without capturing OAuth credentials. Leave HTTP body capture disabled unless you need it: `logfire.instrument_httpx(capture_all=True)` captures authorization codes and token responses, which require additional scrubbing patterns.

If you enable full HTTP capture, configure scrubbing before starting the OAuth flow:

```python {title="codex_tracing.py"}
import logfire

logfire.configure(
    scrubbing=logfire.ScrubbingOptions(
        extra_patterns=[
            'access_token',
            'refresh_token',
            'id_token',
            'code_verifier',
            '^code$',
            'chatgpt-account-id',
            '^account_id$',
            'safety_identifier',
        ]
    ),
)
logfire.instrument_pydantic_ai()
logfire.instrument_httpx(capture_all=True)
```

The additional patterns redact the OAuth credentials and account identifiers; Logfire's default patterns already redact the authorization header.

## Prompt caching

To mirror the official Codex client's prompt-cache affinity, [`OpenAICodexModel`][pydantic_ai.models.openai_codex.OpenAICodexModel] sends the `session-id`, `thread-id`, and `x-client-request-id` headers and the `prompt_cache_key` request field. All four are derived from the [`conversation_id`](../message-history.md) of the message history, so runs continuing the same conversation reuse a stable identity. An explicit `openai_prompt_cache_key` model setting or explicitly supplied `extra_headers` always win over the derived values. This does not guarantee a cache hit.

The Codex backend caches prompts implicitly and rejects the explicit prompt caching fields of the OpenAI API, so the unified [`cache`][pydantic_ai.settings.ModelSettings.cache] setting, [`CachePoint`][pydantic_ai.messages.CachePoint]s, and `openai_cache_instructions` have no effect.

## Speed

The Codex CLI's [Fast and Ultrafast speeds](https://developers.openai.com/codex/speed) are service tiers, which you select with [`openai_service_tier`][pydantic_ai.models.openai.OpenAIResponsesModelSettings.openai_service_tier]. The CLI's `/fast` sends `'priority'`, `/ultrafast` sends `'ultrafast'`, and Standard sends no tier. Faster speeds use more of your plan's usage. Ultrafast is only offered on some models, and whether you can use a speed depends on your plan.

```python {title="codex_speed.py" test="skip - requires a ChatGPT sign-in"}
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIResponsesModelSettings

agent = Agent(
    'openai-codex:gpt-6-astra',
    model_settings=OpenAIResponsesModelSettings(openai_service_tier='ultrafast'),
)
```

## Continuing on the OpenAI API

The Codex backend and the OpenAI API accept each other's encrypted reasoning and compaction items, so a conversation can move between [`OpenAICodexModel`][pydantic_ai.models.openai_codex.OpenAICodexModel] and an [`OpenAIResponsesModel`][pydantic_ai.models.openai.OpenAIResponsesModel] on the OpenAI API, in either direction, without losing them: both have the `openai` [canonical system](../message-history.md#sending-history-to-another-provider). After a compaction, the other model continues from the compaction item rather than from the full earlier history. Response and item IDs stay with the provider that issued them. The OpenAI API ignores reasoning encrypted for another organization, which a ChatGPT plan's usually is, without failing the request.

## Limitations

- The Codex backend is streaming-only; for non-streaming runs the library transparently drains a stream, so `agent.run_sync()` and friends work as usual.
- Unsupported generic settings (`max_tokens`, `temperature`, and `top_p`) are dropped before sending. The Codex profile leaves explicit `openai_top_logprobs`, `openai_truncation`, `openai_user`, and `openai_safety_identifier` settings to the standard OpenAI handling, so backend incompatibilities surface as errors: the backend rejects `user` and `safety_identifier` with a 400 `Unsupported parameter` error. The usual reasoning-related restrictions on log probabilities still apply.
- The backend requires `store=false`, so every request is sent with it and an explicit `openai_store=True` is silently overridden: responses are never persisted server-side. Consequently, resuming a suspended run raises [`UserError`][pydantic_ai.exceptions.UserError], since there is no stored response to continue from.
- `count_tokens()` raises a [`UserError`][pydantic_ai.exceptions.UserError] that is also a `NotImplementedError`, like a model without token counting: the input-tokens endpoint is not served under subscription auth.
