"""Egress assurance: every call site that opens an outbound connection is classified.

The egress boundary is the run's `ctx.network`, whose proxy `Egress` sets: a capability or framework component that
connects some other way bypasses it. This module reads `pydantic_ai`, `pydantic_ai_harness` and `pydantic_ai_pax` for
the calls in `GUARDED` and fails on a call site that `CLASSIFIED` doesn't list, or on an entry whose site no longer
makes one.

A site is the function, class body or module body that makes the call, so a new call in another function of a file
already listed fails too. A guarded callable handed to `run_sync`, `run_in_executor`, `asyncio.to_thread` or
`functools.partial` counts as called where it is handed over. A call on an object the scan can't name, such as a client
the caller supplies, is outside it.

Entries whose reason starts with `Direct today:` are paths a model can start that `Egress` neither routes nor refuses.
The HTTP client sites `safe_download` relies on being reviewed are among the sites classified here, one entry each.

Not a VCR test: it reads the repository's source and makes no request.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest

REPO_ROOT = Path(__file__).parent.parent

_HTTPX_CONVENIENCE_CALLS = ('get', 'post', 'put', 'patch', 'delete', 'head', 'options', 'request', 'stream')

GUARDED_HTTP_CLIENTS = frozenset(
    {
        'httpx2.AsyncClient',
        'httpx2.Client',
        'httpx2.AsyncHTTPTransport',
        'httpx2.HTTPTransport',
        *(f'httpx2.{fn}' for fn in _HTTPX_CONVENIENCE_CALLS),
        'httpx.AsyncClient',
        'httpx.Client',
        'httpx.AsyncHTTPTransport',
        'httpx.HTTPTransport',
        *(f'httpx.{fn}' for fn in _HTTPX_CONVENIENCE_CALLS),
        'httpcore2.AsyncConnectionPool',
        'httpcore2.ConnectionPool',
        'httpcore2.AsyncHTTPProxy',
        'httpcore2.HTTPProxy',
        'httpcore2.AsyncSOCKSProxy',
        'httpcore2.SOCKSProxy',
        'urllib.request.urlopen',
        'urllib.request.urlretrieve',
        'aiohttp.ClientSession',
        'pydantic_ai._http.create_async_httpx2_client',
        'pydantic_ai.models.create_async_httpx2_client',
        'pydantic_ai.models.create_async_http_client',
        'pydantic_ai.models.cached_async_http_client',
    }
)
"""Calls that open an outbound HTTP connection, build an HTTP client, or construct a transport that does."""


def parse(path: Path) -> ast.Module:
    """The module at `path`, parsed; nothing keeps the tree, so a scan of every source file stays small."""
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def resolve_relative_module(package_parts: tuple[str, ...], level: int, module: str | None) -> str:
    """Resolve a `from ..sub import name` target against `package_parts`."""
    anchor = package_parts[: len(package_parts) - level + 1]
    return '.'.join([*anchor, *(module.split('.') if module else [])])


def imported_names(tree: ast.Module, package_parts: tuple[str, ...]) -> tuple[dict[str, str], dict[str, str]]:
    """Map every bound name to the dotted path it stands for, including relative `from ._http import ...` imports."""
    modules: dict[str, str] = {}
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                # `import urllib.request` binds `urllib`, while `import x as y` binds `y` to the whole path.
                target = alias.name if alias.asname else alias.name.split('.')[0]
                modules[alias.asname or target] = target
        elif isinstance(node, ast.ImportFrom):
            base = (
                resolve_relative_module(package_parts, node.level, node.module) if node.level else (node.module or '')
            )
            for alias in node.names:
                names[alias.asname or alias.name] = f'{base}.{alias.name}'
    return modules, names


def dotted(node: ast.AST, modules: dict[str, str], names: dict[str, str]) -> str | None:
    """The dotted path a call's target names, following the module's imports, or `None` when it isn't a name."""
    attributes: list[str] = []
    while isinstance(node, ast.Attribute):
        attributes.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    root = names.get(node.id) or modules.get(node.id, node.id)
    return '.'.join([root, *reversed(attributes)])


SOURCE_ROOTS = {
    'pydantic_ai': REPO_ROOT / 'pydantic_ai_slim' / 'pydantic_ai',
    'pydantic_ai_harness': REPO_ROOT / 'src' / 'pydantic_ai_harness' / 'pydantic_ai_harness',
    'pydantic_ai_pax': REPO_ROOT / 'src' / 'pydantic_ai_pax' / 'pydantic_ai_pax',
}

GUARDED = GUARDED_HTTP_CLIENTS | frozenset(
    {
        # WebSockets and raw sockets.
        'websockets.connect',
        'websockets.asyncio.client.connect',
        'pydantic_ai.realtime._websocket.RealtimeConnect',
        'asyncio.open_connection',
        'socket.create_connection',
        'socket.socket',
        # Processes, which make their own connections.
        'asyncio.create_subprocess_exec',
        'asyncio.create_subprocess_shell',
        'subprocess.Popen',
        'subprocess.run',
        'subprocess.check_output',
        'anyio.open_process',
        'anyio.run_process',
        'jupyter_client.manager.AsyncKernelManager',
        # Model, embedding and tokenizer SDKs.
        'anthropic.AsyncAnthropic',
        'boto3.Session',
        'cohere.AsyncClient',
        'cohere.AsyncClientV2',
        'google.genai.client.Client',
        'groq.AsyncGroq',
        'huggingface_hub.AsyncInferenceClient',
        'mistralai.client.Mistral',
        'openai.AsyncAzureOpenAI',
        'openai.AsyncBedrockOpenAI',
        'openai.AsyncOpenAI',
        'sentence_transformers.SentenceTransformer',
        'tiktoken.encoding_for_model',
        'tiktoken.get_encoding',
        'typesafe_sdk.AsyncTypeSafeClient',
        'voyageai.client_async.AsyncClient',
        'xai_sdk.AsyncClient',
        # Search SDKs.
        'ddgs.ddgs.DDGS',
        'duckduckgo_search.DDGS',
        'exa_py.AsyncExa',
        'tavily.AsyncTavilyClient',
        'youdotcom.You',
        # MCP clients and transports.
        'fastmcp.Client',
        'fastmcp.client.Client',
        'fastmcp.client.transports.SSETransport',
        'fastmcp.client.transports.StdioTransport',
        'fastmcp.client.transports.StreamableHttpTransport',
        'mcp.shared._httpx_utils.create_mcp_http_client',
        # Pax's re-exports of the FastMCP client and transports, and its own stdio transport.
        'pydantic_ai_pax.mcp.client.Client',
        'pydantic_ai_pax.mcp.client.PathStdioTransport',
        'pydantic_ai_pax.mcp.client.SSETransport',
        'pydantic_ai_pax.mcp.client.StreamableHttpTransport',
        # Sandbox SDKs.
        'boxd.AsyncBoxd',
        'boxlite.Boxlite.default',
        'daytona.AsyncDaytona',
        'e2b.E2B',
        'k8s_agent_sandbox.async_sandbox_client.AsyncSandboxClient',
        'modal.App.lookup.aio',
        'modal.Sandbox.create.aio',
        'modal.Sandbox.from_id.aio',
        'modal.Sandbox.from_name.aio',
        'opensandbox.Sandbox.connect',
        'opensandbox.Sandbox.create',
        'opensandbox.manager.SandboxManager.create',
        'pydantic_monty.AsyncMontyRemote',
        'render.RenderAsync',
        'smol.AsyncMachine',
        'smol.Machine.connect',
        'sprites.AsyncSpritesClient',
        # Browsers.
        'browser_use.browser.BrowserSession',
        'playwright.async_api.async_playwright',
        # Telemetry and stores.
        'logfire.configure',
        'pymongo.AsyncMongoClient',
    }
)
"""Calls that open an outbound connection, build a client or transport that does, or start a process."""

OFFLOADING_CALLS = frozenset(
    {'anyio.to_thread.run_sync', 'asyncio.to_thread', 'functools.partial', 'pydantic_ai._utils.run_in_executor'}
)
"""Calls whose positional arguments are callables they run, so a guarded one among them counts as called."""

Kind = Literal['routed', 'refused', 'application', 'operator', 'workload']


@dataclass(frozen=True)
class Site:
    """How a call site's connections relate to `Egress`.

    - `routed`: takes its client or transport from the run's network, so `Egress` routes it.
    - `refused`: raises `UserError` under `Egress`.
    - `application`: traffic the application's own code configures, such as a model provider or an MCP server.
    - `operator`: framework or operator infrastructure, such as the update check, telemetry or a store.
    - `workload`: a process or sandbox that makes its own connections.
    """

    kind: Kind
    reason: str


_PROVIDER = Site('application', 'Model provider SDK client, configured by the application through the provider.')
_REALTIME = Site('application', 'Realtime session connection to the provider endpoint the application configures.')
_SANDBOX = Site('workload', 'Sandbox SDK client that creates or drives a sandbox, whose commands connect from there.')
_LOCAL_GIT = Site('operator', 'Runs `git` on a local checkout for Pax.')
_DIRECT_SEARCH = Site(
    'application', "Direct today: a search tool's SDK client sends the model's queries to its vendor."
)

CLASSIFIED: dict[str, Site] = {
    'pydantic_ai/_egress.py::create_proxied_client': Site(
        'routed', "Builds `safe_download`'s client on a transport that reaches only the run's `Egress` proxy."
    ),
    'pydantic_ai/_http.py::create_async_httpx2_client': Site(
        'application', 'The shared `httpx2` client factory; each site that calls it is classified on its own.'
    ),
    'pydantic_ai/_ssrf.py::safe_download': Site(
        'routed', "Reads the proxy from the current run's network and builds a direct client only when there is none."
    ),
    'pydantic_ai/_version_check.py::_check_for_updates': Site(
        'operator', 'The update check fetches a fixed endpoint, not a URL from a model or client.'
    ),
    'pydantic_ai/common_tools/duckduckgo.py::duckduckgo_search_tool': _DIRECT_SEARCH,
    'pydantic_ai/common_tools/exa.py::ExaToolset.__init__': _DIRECT_SEARCH,
    'pydantic_ai/common_tools/exa.py::exa_answer_tool': _DIRECT_SEARCH,
    'pydantic_ai/common_tools/exa.py::exa_find_similar_tool': _DIRECT_SEARCH,
    'pydantic_ai/common_tools/exa.py::exa_get_contents_tool': _DIRECT_SEARCH,
    'pydantic_ai/common_tools/exa.py::exa_search_tool': _DIRECT_SEARCH,
    'pydantic_ai/common_tools/tavily.py::tavily_search_tool': _DIRECT_SEARCH,
    'pydantic_ai/durable_exec/temporal/_logfire.py::_get_logfire': Site(
        'operator', "Configures Logfire for the Temporal plugin's telemetry."
    ),
    'pydantic_ai/embeddings/openai.py::OpenAIEmbeddingModel.count_tokens': Site(
        'operator', "Loads tiktoken's encoding for the model, which tiktoken downloads from its fixed URL on first use."
    ),
    'pydantic_ai/embeddings/sentence_transformers.py::SentenceTransformerEmbeddingModel._get_model': Site(
        'application', 'Loads the embedding model the application names, which may download it from Hugging Face.'
    ),
    'pydantic_ai/mcp.py::MCPToolset._build_client': Site(
        'application',
        "Direct today: `MCPToolset`'s FastMCP client reaches the server from code or a `load_mcp_toolsets` file.",
    ),
    'pydantic_ai/mcp.py::_build_transport': Site(
        'application',
        "Direct today: builds `MCPToolset`'s HTTP transport for a server URL from code or a `load_mcp_toolsets` file.",
    ),
    'pydantic_ai/mcp.py::load_mcp_toolsets': Site(
        'workload', 'Starts the stdio MCP servers a config file names, as processes that make their own connections.'
    ),
    'pydantic_ai/models/__init__.py::create_async_http_client': Site(
        'application', 'The legacy `httpx` client factory for model provider SDKs that still take one.'
    ),
    'pydantic_ai/providers/_cloudflare_openai.py::CloudflareOpenAIProvider.client': _PROVIDER,
    'pydantic_ai/providers/_github_copilot_oauth.py::GitHubCopilotOAuthFlow._post': Site(
        'application', 'Requests GitHub device-flow tokens for the GitHub Copilot provider.'
    ),
    'pydantic_ai/providers/_oauth_provider.py::OAuthCredentialsProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/_oauth_provider.py::OAuthCredentialsProvider._create_http_client': _PROVIDER,
    'pydantic_ai/providers/_oauth_provider.py::post_token_request': Site(
        'application', "Posts an OAuth token request, on the provider's client or an ephemeral one."
    ),
    'pydantic_ai/providers/_openai_compatible.py::_OpenAISDKProvider._create_openai_client': _PROVIDER,
    'pydantic_ai/providers/_openai_compatible.py::_OpenAISDKProvider._get_http_client': _PROVIDER,
    'pydantic_ai/providers/anthropic.py::AnthropicProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/azure.py::AzureProvider._create_client': _PROVIDER,
    'pydantic_ai/providers/bedrock.py::BedrockProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/bedrock_mantle.py::BedrockMantleProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/cloudflare.py::CloudflareProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/cohere.py::CohereProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/elevenlabs.py::ElevenLabsProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/gateway.py::gateway_provider.build_anthropic_provider': _PROVIDER,
    'pydantic_ai/providers/github.py::GitHubProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/google.py::GoogleProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/google.py::GoogleProvider._client_for_api_version': _PROVIDER,
    'pydantic_ai/providers/google.py::_create_google_httpx2_client': _PROVIDER,
    'pydantic_ai/providers/google_cloud.py::GoogleCloudProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/groq.py::GroqProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/huggingface.py::HuggingFaceProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/mistral.py::MistralProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/openai_codex.py::OpenAICodexDeviceOAuthFlow._post': Site(
        'application', 'Requests device-code OAuth tokens for the OpenAI Codex provider.'
    ),
    'pydantic_ai/providers/system_one.py::SystemOneProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/typesafe.py::TypeSafeProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/voyageai.py::VoyageAIProvider.__init__': _PROVIDER,
    'pydantic_ai/providers/xai.py::_LazyAsyncClient.get_client': _PROVIDER,
    'pydantic_ai/realtime/_openai_protocol.py::connect_openai_protocol.dial': _REALTIME,
    'pydantic_ai/realtime/elevenlabs_agents.py::ElevenLabsAgentsRealtimeModel.connect': _REALTIME,
    'pydantic_ai/realtime/openai.py::OpenAIRealtimeModel.connect_webrtc.dial': _REALTIME,
    'pydantic_ai/realtime/openai_live.py::OpenAILiveModel.connect.open_session': _REALTIME,
    'pydantic_ai/realtime/openai_live.py::OpenAILiveModel.connect_webrtc.attach': _REALTIME,
    'pydantic_ai/realtime/openai_live.py::_context_tokens_over_cap': Site(
        'operator', "Loads tiktoken's encoding, which tiktoken downloads from its fixed URL on first use."
    ),
    'pydantic_ai/realtime/openai_live.py::replay_input_items': Site(
        'operator', "Loads tiktoken's encoding, which tiktoken downloads from its fixed URL on first use."
    ),
    'pydantic_ai/retries.py::AsyncHTTPX2TenacityTransport.__init__': Site(
        'application', 'Retrying transport the caller builds and passes to a client it configures.'
    ),
    'pydantic_ai/retries.py::AsyncTenacityTransport.__init__': Site(
        'application', 'Retrying transport the caller builds and passes to a client it configures.'
    ),
    'pydantic_ai/retries.py::HTTPX2TenacityTransport.__init__': Site(
        'application', 'Retrying transport the caller builds and passes to a client it configures.'
    ),
    'pydantic_ai/retries.py::TenacityTransport.__init__': Site(
        'application', 'Retrying transport the caller builds and passes to a client it configures.'
    ),
    'pydantic_ai/ui/_web/app.py::_get_cached_or_fetch': Site(
        'operator', 'The web UI fetches its own static assets from a fixed URL and caches them.'
    ),
    'pydantic_ai/workspaces/local.py::LocalWorkspaceBackend._spawn': Site(
        'workload', "Starts the local workspace's commands, such as `Shell`'s, as host processes."
    ),
    'pydantic_ai/workspaces/windows.py::WindowsWorkspaceBackend._spawn': Site(
        'workload', "Starts the Windows workspace's commands, such as `Shell`'s, as host processes."
    ),
    'pydantic_ai_harness/_browser_proxy.py::dial_first': Site(
        'refused', 'Part of `PlaywrightBrowser` and `CDPBrowser`, which raise `UserError` under `Egress`.'
    ),
    'pydantic_ai_harness/_json_api.py::JsonApiClient._request': Site(
        'application',
        "Direct today: `FirecrawlSearch` and `KeenableSearch` send the model's queries and page URLs to their API.",
    ),
    'pydantic_ai_harness/_monty_exec.py::build_remote_pool': Site(
        'workload', "Dials Code Mode's remote Monty pool at the URL the application configures; the code runs there."
    ),
    'pydantic_ai_harness/_smolvm_cli.py::_cli': Site(
        'workload', 'Runs the `smolvm` CLI that manages a local VM sandbox.'
    ),
    'pydantic_ai_harness/boxd_sandbox/_backend.py::_new_client': _SANDBOX,
    'pydantic_ai_harness/boxlite_sandbox/_backend.py::runtime': _SANDBOX,
    'pydantic_ai_harness/browser_use/_toolset.py::BrowserUseToolset._build_session': Site(
        'refused', 'Part of `BrowserUse`, which raises `UserError` under `Egress`.'
    ),
    'pydantic_ai_harness/cdp_browser/_client.py::connect_devtools': Site(
        'refused', 'Part of `CDPBrowser`, which raises `UserError` under `Egress`.'
    ),
    'pydantic_ai_harness/cdp_browser/_client.py::start_process': Site(
        'refused', 'Part of `CDPBrowser`, which raises `UserError` under `Egress`.'
    ),
    'pydantic_ai_harness/conversation_store/_mongo.py::MongoConversationStore.__init__': Site(
        'operator', 'Connects the conversation store to the MongoDB URL the application configures.'
    ),
    'pydantic_ai_harness/daytona_sandbox/_backend.py::_new_client': _SANDBOX,
    'pydantic_ai_harness/exa/_toolset.py::DefaultExa.__init__': _DIRECT_SEARCH,
    'pydantic_ai_harness/exa/_toolset.py::DefaultExa.exa': _DIRECT_SEARCH,
    'pydantic_ai_harness/ipython_code_mode/_kernel.py::_kernel_manager': Site(
        'workload', "Starts the IPython kernel process that runs the model's code."
    ),
    'pydantic_ai_harness/kubernetes_sandbox/_backend.py::KubernetesSandboxBackend._acquire': _SANDBOX,
    'pydantic_ai_harness/kubernetes_sandbox/_backend.py::destroy_sandbox': _SANDBOX,
    'pydantic_ai_harness/localstack/_container.py::LocalStackContainer._run_docker.run': Site(
        'operator', 'Runs `docker` to start the LocalStack container.'
    ),
    'pydantic_ai_harness/localstack/_container.py::LocalStackContainer._wait_until_ready': Site(
        'operator', 'Polls the LocalStack container this process started on loopback.'
    ),
    'pydantic_ai_harness/localstack/_toolset.py::LocalStackToolset._run': Site(
        'workload', 'Runs the AWS CLI command a tool call gives against the LocalStack endpoint.'
    ),
    'pydantic_ai_harness/localstack/_toolset.py::LocalStackToolset.localstack_health': Site(
        'operator', 'Reads the health endpoint of the LocalStack the toolset targets.'
    ),
    'pydantic_ai_harness/media/_mongo.py::MongoMediaStore.__init__': Site(
        'operator', 'Connects the media store to the MongoDB URL the application configures.'
    ),
    'pydantic_ai_harness/media/_s3.py::S3MediaStore._request': Site(
        'operator', 'Talks to the S3 endpoint the media store was configured with.'
    ),
    'pydantic_ai_harness/modal_sandbox/_backend.py::ModalSandboxBackend._attach': _SANDBOX,
    'pydantic_ai_harness/modal_sandbox/_backend.py::ModalSandboxBackend._create': _SANDBOX,
    'pydantic_ai_harness/modal_sandbox/_backend.py::ModalSandboxBackend._recover_create': _SANDBOX,
    'pydantic_ai_harness/modal_sandbox/_backend.py::terminate_sandbox': _SANDBOX,
    'pydantic_ai_harness/opensandbox_sandbox/_backend.py::OpenSandboxBackend._attach': _SANDBOX,
    'pydantic_ai_harness/opensandbox_sandbox/_backend.py::OpenSandboxBackend._create.create': _SANDBOX,
    'pydantic_ai_harness/opensandbox_sandbox/_backend.py::OpenSandboxBackend._find_created': _SANDBOX,
    'pydantic_ai_harness/opensandbox_sandbox/_backend.py::destroy_sandbox': _SANDBOX,
    'pydantic_ai_harness/playwright/_toolset.py::PlaywrightBrowserSession.__aenter__': Site(
        'refused', 'Part of `PlaywrightBrowser`, which raises `UserError` under `Egress`.'
    ),
    'pydantic_ai_harness/playwright/_toolset.py::_auto_install_chromium': Site(
        'refused', 'Part of `PlaywrightBrowser`, which raises `UserError` under `Egress`.'
    ),
    'pydantic_ai_harness/pydantic_ai_docs/_toolset.py::PydanticAIDocsToolset._fetch_remote': Site(
        'application',
        'Direct today: `PydanticAIDocs` fetches the docs file a tool call names from their published URL.',
    ),
    'pydantic_ai_harness/render_sandbox/_command_runner.py::_identity': Site(
        'workload',
        "Part of the supervisor that runs commands inside a Render sandbox; it reads a process's start time.",
    ),
    'pydantic_ai_harness/render_sandbox/_command_runner.py::_spawn': Site(
        'workload', 'Part of the supervisor that runs commands inside a Render sandbox; it starts the command.'
    ),
    'pydantic_ai_harness/render_sandbox/_commands.py::open_client': _SANDBOX,
    'pydantic_ai_harness/smol_sandbox/_backend.py::SmolSandboxBackend._acquire': _SANDBOX,
    'pydantic_ai_harness/smol_sandbox/_backend.py::SmolSandboxBackend.get_sandbox': _SANDBOX,
    'pydantic_ai_harness/smol_sandbox/_capability.py::_delete': _SANDBOX,
    'pydantic_ai_harness/sprites_sandbox/_backend.py::_new_client': _SANDBOX,
    'pydantic_ai_harness/step_persistence/_mongo.py::MongoStepStore.__init__': Site(
        'operator', 'Connects the step store to the MongoDB URL the application configures.'
    ),
    'pydantic_ai_harness/step_persistence/conversations.py::process_running': Site(
        'operator', 'Runs `tasklist` on Windows to check whether a local process is still running.'
    ),
    'pydantic_ai_harness/youdotcom/_toolset.py::default_client': _DIRECT_SEARCH,
    'pydantic_ai_pax/builtin_plugins/aoe.py::run_command': Site(
        'operator', 'Runs the `aoe` CLI to rename the Agent of Empires session.'
    ),
    'pydantic_ai_pax/builtin_plugins/browser.py::_chromium_installed': Site(
        'operator', 'Starts the Playwright driver to read where Chromium is installed, without launching a browser.'
    ),
    'pydantic_ai_pax/builtin_plugins/herdr_client.py::HerdrClient._request': Site(
        'operator', 'Sends a request to herdr over its local Unix socket.'
    ),
    'pydantic_ai_pax/builtin_plugins/hooks.py::_run': Site(
        'workload', 'Runs the hook commands the user configures for Pax.'
    ),
    'pydantic_ai_pax/builtin_plugins/logfire.py::LogfirePlugin.__init__': Site(
        'operator', "Configures Logfire for Pax's telemetry."
    ),
    'pydantic_ai_pax/builtin_plugins/logfire_mcp.py::_oauth_client': Site(
        'application', 'Connects to the Logfire MCP server the plugin configures, with the stored sign-in.'
    ),
    'pydantic_ai_pax/builtin_plugins/logfire_session.py::git_email': _LOCAL_GIT,
    'pydantic_ai_pax/builtin_plugins/logfire_setup.py::Setup': Site(
        'operator', 'Signs in to Logfire and picks the project that Pax sends telemetry to.'
    ),
    'pydantic_ai_pax/builtin_plugins/notifications.py::notify': Site('operator', 'Runs the local desktop notifier.'),
    'pydantic_ai_pax/builtin_plugins/posthog.py::client': Site(
        'application', 'Connects to the PostHog MCP server the plugin configures, with the saved key.'
    ),
    'pydantic_ai_pax/builtin_plugins/sandbox/providers/boxd.py::BoxdProvider._client': _SANDBOX,
    'pydantic_ai_pax/builtin_plugins/sandbox/providers/daytona.py::DaytonaProvider._client': _SANDBOX,
    'pydantic_ai_pax/builtin_plugins/sandbox/providers/e2b.py::E2BProvider._client': _SANDBOX,
    'pydantic_ai_pax/builtin_plugins/sandbox/providers/render.py::RenderProvider._client': _SANDBOX,
    'pydantic_ai_pax/builtin_plugins/sandbox/providers/sprites.py::SpritesProvider._client': _SANDBOX,
    'pydantic_ai_pax/builtin_plugins/sandbox/seed.py::_git': _LOCAL_GIT,
    'pydantic_ai_pax/builtin_plugins/sandbox/seed.py::_present': _LOCAL_GIT,
    'pydantic_ai_pax/builtin_plugins/web/client.py::WebClient.__init__': Site(
        'operator', 'Client of a Pax web UI at the address the user gives.'
    ),
    'pydantic_ai_pax/builtin_plugins/web/client.py::WebClient.messages': Site(
        'operator', 'Client of a Pax web UI at the address the user gives.'
    ),
    'pydantic_ai_pax/builtin_plugins/web/files.py::_git_files': _LOCAL_GIT,
    'pydantic_ai_pax/builtin_plugins/web/framing.py::fetch_headers': Site(
        'operator',
        'Reads the headers of a side panel page a Pax plugin declares, to decide whether the web UI frames it.',
    ),
    'pydantic_ai_pax/builtin_plugins/web/server.py::WebServer.serve': Site(
        'operator', "Binds the Pax web UI's listening socket."
    ),
    'pydantic_ai_pax/cli/self_update.py::_run_uv': Site('operator', 'Runs `uv` to update Pax.'),
    'pydantic_ai_pax/cli/self_update.py::_start_detached': Site(
        'operator', 'Starts the Pax update in a new console on Windows.'
    ),
    'pydantic_ai_pax/cli/self_update.py::_tool_dir': Site('operator', 'Asks `uv` where its tools are installed.'),
    'pydantic_ai_pax/cli/self_update.py::checked_latest': Site(
        'operator', 'Looks up the newest Pax release through the version check or PyPI.'
    ),
    'pydantic_ai_pax/cli/self_update.py::latest': Site(
        'operator', 'Looks up the newest Pax release on PyPI or the bleeding-edge manifest.'
    ),
    'pydantic_ai_pax/cli/shell_passthrough.py::_wait_in_terminal': Site(
        'workload', 'Runs the shell command the user types into Pax.'
    ),
    'pydantic_ai_pax/gh_cli.py::gh_token': Site('application', "Reads the GitHub token from the `gh` CLI's login."),
    'pydantic_ai_pax/gh_cli.py::gh_user': Site('application', "Asks GitHub for the `gh` CLI login's user name."),
    'pydantic_ai_pax/gh_cli.py::start_login': Site('application', "Starts the `gh` CLI's browser sign-in."),
    'pydantic_ai_pax/logfire_oauth.py::_http': Site('application', "The client of Logfire MCP's device-flow sign-in."),
    'pydantic_ai_pax/mcp/client.py::http_client': Site(
        'application', "The HTTP client factory for Pax's MCP servers; each transport that uses it is classified."
    ),
    'pydantic_ai_pax/mcp/runtime.py::MCPServers._build': Site(
        'application',
        'Direct today: connects the MCP servers from Pax settings, project files included, or starts their stdio process.',
    ),
    'pydantic_ai_pax/mcp/tokens.py::OAuthSignIn._transport': Site(
        'application', 'OAuth sign-in to an MCP server from Pax settings, run by `/mcp auth`.'
    ),
    'pydantic_ai_pax/mcp/tokens.py::OAuthSignIn.client': Site(
        'application', 'Connects to an MCP server from Pax settings with its stored OAuth sign-in.'
    ),
    'pydantic_ai_pax/mcp/tokens.py::OAuthSignIn.sign_in': Site(
        'application', 'OAuth sign-in to an MCP server from Pax settings, run by `/mcp auth`.'
    ),
    'pydantic_ai_pax/models/compatible.py::discover': Site(
        'operator', 'Lists the models an OpenAI- or Anthropic-compatible endpoint the user adds serves.'
    ),
    'pydantic_ai_pax/models/github_copilot.py::discover': Site('operator', 'Lists the GitHub Copilot models.'),
    'pydantic_ai_pax/models/openrouter.py::discover': Site('operator', 'Lists the OpenRouter models.'),
    'pydantic_ai_pax/models/usage.py::copilot_usage': Site('operator', "Reads the GitHub Copilot plan's quotas."),
    'pydantic_ai_pax/openrouter_auth.py::OpenRouterAuth.exchange': Site(
        'application', "Exchanges OpenRouter's sign-in code for a key."
    ),
    'pydantic_ai_pax/pkce.py::_request_tokens': Site('application', 'Requests OAuth tokens for a PKCE sign-in.'),
    'pydantic_ai_pax/pkce.py::_until_listening': Site(
        'application', "Probes a PKCE sign-in's callback server on loopback until it answers."
    ),
    'pydantic_ai_pax/pkce.py::_until_released': Site(
        'application', "Waits until a cancelled PKCE sign-in's loopback callback server stops listening."
    ),
    'pydantic_ai_pax/plugins/git.py::clone_repository': Site(
        'operator', 'Runs `git clone` for a plugin repository the user installs.'
    ),
    'pydantic_ai_pax/runtime/git_actions.py::_run': Site(
        'operator', 'Runs `git` for the `/commit`, `/push` and `/pr` commands in the session directory.'
    ),
    'pydantic_ai_pax/runtime/git_diff.py::run_git': _LOCAL_GIT,
    'pydantic_ai_pax/runtime/git_diff.py::run_git_bounded': _LOCAL_GIT,
    'pydantic_ai_pax/runtime/live_registry.py::LiveRegistry.serving': Site(
        'operator', "Serves Pax's live session registry on a local Unix socket."
    ),
    'pydantic_ai_pax/runtime/processes.py::kill_process_tree': Site(
        'operator', 'Runs `taskkill` on Windows to stop a process tree Pax started.'
    ),
    'pydantic_ai_pax/runtime/project_identity.py::_git_path': _LOCAL_GIT,
    'pydantic_ai_pax/runtime/project_identity.py::project_identity': _LOCAL_GIT,
    'pydantic_ai_pax/runtime/project_identity.py::worktree_roots': _LOCAL_GIT,
    'pydantic_ai_pax/runtime/session.py::_submodule_paths': _LOCAL_GIT,
    'pydantic_ai_pax/runtime/worktrees.py::_git': _LOCAL_GIT,
    'pydantic_ai_pax/runtime/worktrees.py::_remove_with_command': Site(
        'operator', 'Runs the worktree removal command the user confirms.'
    ),
    'pydantic_ai_pax/ui/browser.py::_open': Site('operator', "Opens a URL in the user's browser."),
    'pydantic_ai_pax/ui/menus/text_editor.py::launch_editor': Site('operator', "Runs the user's text editor."),
    'pydantic_ai_pax/ui/prompt/image_input.py::windows_clipboard_images': Site(
        'operator', 'Runs PowerShell to read images from the Windows clipboard.'
    ),
    'pydantic_ai_pax/ui/prompt/text_clipboard.py::run_copy': Site('operator', 'Runs the local clipboard command.'),
}


class _SiteCalls(ast.NodeVisitor):
    """Collect the guarded calls of one module, keyed by the qualified name of the scope that makes them."""

    def __init__(self, modules: dict[str, str], names: dict[str, str]) -> None:
        self.modules = modules
        self.names = names
        self.scope: list[str] = []
        self.calls: dict[str, set[str]] = {}

    def _visit_scope(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_scope

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func.value if isinstance(node.func, ast.Subscript) else node.func
        targets = [dotted(func, self.modules, self.names)]
        if targets[0] in OFFLOADING_CALLS:
            targets.extend(dotted(arg, self.modules, self.names) for arg in node.args)
        guarded = {target for target in targets if target in GUARDED}
        if guarded:
            self.calls.setdefault('.'.join(self.scope) or '<module>', set()).update(guarded)
        self.generic_visit(node)


def guarded_calls(tree: ast.Module, package_parts: tuple[str, ...]) -> dict[str, set[str]]:
    """The guarded names each scope of `tree` calls, keyed by its qualified name, or `<module>` for module code."""
    visitor = _SiteCalls(*imported_names(tree, package_parts))
    visitor.visit(tree)
    return visitor.calls


def outbound_sites() -> Mapping[str, frozenset[str]]:
    """The guarded names every call site in the source trees calls, keyed as `CLASSIFIED` is."""
    sites: dict[str, frozenset[str]] = {}
    for package, root in SOURCE_ROOTS.items():
        for path in sorted(root.rglob('*.py')):
            rel = path.relative_to(root)
            for scope, called in guarded_calls(parse(path), (package, *rel.parent.parts)).items():
                sites[f'{package}/{rel.as_posix()}::{scope}'] = frozenset(called)
    return sites


@pytest.fixture(scope='module')
def sites() -> Mapping[str, frozenset[str]]:
    """Scanned once per module, as fixture setup, so the per-test budget counts only the comparisons."""
    return outbound_sites()


def test_every_outbound_site_is_classified(sites: Mapping[str, frozenset[str]]) -> None:
    """A call site that opens a connection or starts a process says how it relates to `Egress`."""
    unclassified = {key: sorted(called) for key, called in sites.items() if key not in CLASSIFIED}
    assert not unclassified, (
        f'{unclassified} open an outbound connection or start a process without a classification. Route a download '
        "of a URL a model or client gives through `safe_download`, take the client from the run's network, raise "
        '`UserError` under `Egress`, or add the site to `CLASSIFIED` with why.'
    )


def test_no_classification_is_stale(sites: Mapping[str, frozenset[str]]) -> None:
    """Every `CLASSIFIED` entry still names a site that makes a guarded call."""
    stale = sorted(CLASSIFIED.keys() - sites.keys())
    assert not stale, f'{stale} no longer make a guarded call; remove their `CLASSIFIED` entries.'


def test_scan_resolves_imports_scopes_and_offloaded_calls(tmp_path: Path) -> None:
    """Relative and aliased imports, nested scopes, subscripted and offloaded calls resolve to guarded names."""
    sample = tmp_path / 'sample.py'
    sample.write_text(
        'import asyncio as aio\n'
        'import anyio.to_thread\n'
        'from functools import partial\n'
        'from pymongo import AsyncMongoClient\n'
        'from websockets.asyncio.client import connect as ws_connect\n'
        'from .._websocket import RealtimeConnect\n'
        'import socket\n'
        'socket.create_connection(("example.com", 443))\n'
        'class Store:\n'
        '    def __init__(self, url):\n'
        '        self.client = AsyncMongoClient[dict](url)\n'
        'async def dial(url):\n'
        '    async def inner():\n'
        '        return await ws_connect(url)\n'
        '    await aio.create_subprocess_exec("ls")\n'
        '    return RealtimeConnect(url), inner\n'
        'async def offload(name):\n'
        '    import daytona\n'
        '    import tiktoken\n'
        '    await anyio.to_thread.run_sync(daytona.AsyncDaytona)\n'
        '    return partial(tiktoken.get_encoding, name)\n',
        encoding='utf-8',
    )
    assert guarded_calls(parse(sample), ('pydantic_ai', 'realtime', 'sub')) == {
        '<module>': {'socket.create_connection'},
        'Store.__init__': {'pymongo.AsyncMongoClient'},
        'dial.inner': {'websockets.asyncio.client.connect'},
        'dial': {'asyncio.create_subprocess_exec', 'pydantic_ai.realtime._websocket.RealtimeConnect'},
        'offload': {'daytona.AsyncDaytona', 'tiktoken.get_encoding'},
    }


def test_scan_resolves_the_http_client_factory_through_package_imports(tmp_path: Path) -> None:
    """`from .. import _http`, `from . import _http` and a module convenience call such as `httpx2.get` resolve too."""
    samples = {
        'parent.py': ('from .. import _http\n_http.create_async_httpx2_client()\n', ('pydantic_ai', 'tools')),
        'sibling.py': ('from . import _http\n_http.create_async_httpx2_client()\n', ('pydantic_ai',)),
        'direct.py': (
            'import httpx2\nfrom .._http import create_async_httpx2_client\n'
            "create_async_httpx2_client()\nhttpx2.get('https://example.com')\n",
            ('pydantic_ai', 'tools'),
        ),
    }
    found: dict[str, dict[str, set[str]]] = {}
    for name, (source, package_parts) in samples.items():
        path = tmp_path / name
        path.write_text(source, encoding='utf-8')
        found[name] = guarded_calls(parse(path), package_parts)
    factory = 'pydantic_ai._http.create_async_httpx2_client'
    assert found == {
        'parent.py': {'<module>': {factory}},
        'sibling.py': {'<module>': {factory}},
        'direct.py': {'<module>': {factory, 'httpx2.get'}},
    }
