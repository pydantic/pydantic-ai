---
description: "Add ready-made tools to a Pydantic AI agent, such as DuckDuckGo and Tavily web search and web fetch, implemented in Pydantic AI and runnable with any model."
---

# Common Tools

Pydantic AI ships with common tools that extend your agent's capabilities.

## DuckDuckGo Search Tool

The DuckDuckGo search tool allows you to search the web for information. It is built on top of the
[DuckDuckGo API](https://github.com/deedy5/ddgs).

### Installation

To use [`duckduckgo_search_tool`][pydantic_ai.common_tools.duckduckgo.duckduckgo_search_tool], you need to install
[`pydantic-ai-slim`](install.md#slim-install) with the `duckduckgo` optional group:

```bash
pip/uv-add "pydantic-ai-slim[duckduckgo]"
```

### Usage

Here's an example of how you can use the DuckDuckGo search tool with an agent:

```py {title="duckduckgo_search.py"}
from pydantic_ai import Agent
from pydantic_ai.common_tools.duckduckgo import duckduckgo_search_tool

agent = Agent(
    '{{ openai:medium }}',
    tools=[duckduckgo_search_tool()],
    instructions='Search DuckDuckGo for the given query and return the results.',
)

result = agent.run_sync(
    'Can you list the top five highest-grossing animated films of 2025?'
)
print(result.output)
"""
I looked into several sources on animated box‐office performance in 2025, and while detailed
rankings can shift as more money is tallied, multiple independent reports have already
highlighted a couple of record‐breaking shows. For example:

• Ne Zha 2 – News outlets (Variety, Wikipedia's "List of animated feature films of 2025", and others)
    have reported that this Chinese title not only became the highest‑grossing animated film of 2025
    but also broke records as the highest‑grossing non‑English animated film ever. One article noted
    its run exceeded US$1.7 billion.
• Inside Out 2 – According to data shared on Statista and in industry news, this Pixar sequel has been
    on pace to set new records (with some sources even noting it as the highest‑grossing animated film
    ever, as of January 2025).

Beyond those two, some entertainment trade sites (for example, a Just Jared article titled
"Top 10 Highest-Earning Animated Films at the Box Office Revealed") have begun listing a broader
top‑10. Although full consolidated figures can sometimes differ by source and are updated daily during
a box‑office run, many of the industry trackers have begun to single out five films as the biggest
earners so far in 2025.

Unfortunately, although multiple articles discuss the "top animated films" of 2025, there isn't yet a
single, universally accepted list with final numbers that names the complete top five. (Box‑office
rankings, especially mid‑year, can be fluid as films continue to add to their totals.)

Based on what several sources note so far, the two undisputed leaders are:
1. Ne Zha 2
2. Inside Out 2

The remaining top spots (3–5) are reported by some outlets in their "Top‑10 Animated Films"
lists for 2025 but the titles and order can vary depending on the source and the exact cut‑off
date of the data. For the most up‑to‑date and detailed ranking (including the 3rd, 4th, and 5th
highest‑grossing films), I recommend checking resources like:
• Wikipedia's "List of animated feature films of 2025" page
• Box‑office tracking sites (such as Box Office Mojo or The Numbers)
• Trade articles like the one on Just Jared

To summarize with what is clear from the current reporting:
1. Ne Zha 2
2. Inside Out 2
3–5. Other animated films (yet to be definitively finalized across all reporting outlets)

If you're looking for a final, consensus list of the top five, it may be best to wait until
the 2025 year‑end box‑office tallies are in or to consult a regularly updated entertainment industry source.

Would you like help finding a current source or additional details on where to look for the complete updated list?
"""
```

## Web Fetch Tool

The web fetch tool allows your agent to fetch the content of web pages and convert them to markdown.
It uses [SSRF protection](https://owasp.org/www-community/attacks/Server_Side_Request_Forgery) to prevent server-side request forgery attacks.
The private addresses it refuses are described under [Blocked addresses](input.md#blocked-addresses); `allow_local_urls=True` allows them, except cloud metadata addresses, which stay blocked.

### Installation

To use [`web_fetch_tool`][pydantic_ai.common_tools.web_fetch.web_fetch_tool], you need to install
[`pydantic-ai-slim`](install.md#slim-install) with the `web-fetch` optional group:

```bash
pip/uv-add "pydantic-ai-slim[web-fetch]"
```

### Usage

Here's an example of how you can use the web fetch tool with an agent:

```py {title="web_fetch.py"}
from pydantic_ai import Agent
from pydantic_ai.common_tools.web_fetch import web_fetch_tool

agent = Agent(
    '{{ openai:medium }}',
    tools=[web_fetch_tool()],
    instructions='Fetch web pages and summarize their content.',
)

result = agent.run_sync('What is on https://ai.pydantic.dev?')
print(result.output)
#> Pydantic AI is a Python agent framework for building AI applications.
```

!!! tip "Automatic fallback via WebFetch capability"
    You don't need to use [`web_fetch_tool`][pydantic_ai.common_tools.web_fetch.web_fetch_tool] directly — the
    [`WebFetch`][pydantic_ai.capabilities.WebFetch] capability automatically uses it
    as a local fallback when the model doesn't support native URL fetching.

By default the tool caps returned text at 50,000 characters (`max_content_length`) and caps the
downloaded response body at 50 MiB (`max_download_bytes`). Pass `None` for either to disable that limit.
Unusually complex HTML may still exceed the tool's separate conversion limit; the tool then asks the model to try something else.
HTML is converted to markdown in a worker thread, at most four pages at a time per event loop; further HTML responses wait for a free slot.
JSON is indented in a worker thread, only as far as the returned text needs. With `max_content_length=None`, a JSON response whose indented form would pass 20 million characters is returned as fetched.

!!! warning "Credentials in `headers`"
    Headers configured via `web_fetch_tool(headers=...)` are sent to whatever URL the model requests,
    since the model chooses the URL. If you configure a credential like `Authorization`, use
    `allowed_domains` to restrict which hosts can receive it, and keep in mind that domain filters
    match the hostname only: the model can still direct the credential to plain `http://` or to a
    non-standard port on an allowed host. On redirects, configured sensitive headers
    (`Authorization`, `Cookie`, `Proxy-Authorization`) are only forwarded when the redirect stays
    on the same origin (scheme, host, and port) or upgrades from `http` to `https` on the same host
    on the default ports; they are stripped on any other redirect.

### Signing each request

Some sites ask automated clients to sign their requests. [Web Bot Auth](https://datatracker.ietf.org/doc/draft-ietf-webbotauth-httpsig-protocol/), for example, has the client sign each request's host with an [HTTP message signature](https://www.rfc-editor.org/rfc/rfc9421), which the site checks against the client's published key. A signature like that has to be computed for each request, including each redirect, so it can't go in `headers`.

Pass a function as `per_request_headers` instead. The tool calls it before each request it sends, redirects included, with an [`OutgoingRequest`][pydantic_ai.models.OutgoingRequest] whose URL names the request's host, and adds the headers it returns to that request only. The function can be sync or async.

This one signs each request with Web Bot Auth, using an Ed25519 key whose public half you serve in a key directory. Install `cryptography`, and set `WEB_BOT_AUTH_PRIVATE_KEY` to the key's hex-encoded private bytes and `WEB_BOT_AUTH_KEY_ID` to its JWK thumbprint:

```py {title="web_bot_auth.py" test="skip - needs a private key and a hosted key directory"}
import base64
import os
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from pydantic_ai import Agent
from pydantic_ai.common_tools.web_fetch import web_fetch_tool
from pydantic_ai.models import OutgoingRequest

key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(os.environ['WEB_BOT_AUTH_PRIVATE_KEY']))
KEY_ID = os.environ['WEB_BOT_AUTH_KEY_ID']  # the public key's JWK thumbprint
SIGNATURE_AGENT = '"https://bot.example/.well-known/http-message-signatures-directory"'


def sign_web_bot_auth(request: OutgoingRequest) -> dict[str, str]:
    created = int(time.time())
    params = (
        '("@authority" "signature-agent";key="sig1")'
        f';created={created};expires={created + 60};keyid="{KEY_ID}";alg="ed25519";tag="web-bot-auth"'
    )
    signature_base = (
        f'"@authority": {request.headers["Host"]}\n'
        f'"signature-agent";key="sig1": {SIGNATURE_AGENT}\n'
        f'"@signature-params": {params}'
    )
    signature = base64.b64encode(key.sign(signature_base.encode())).decode()
    return {
        'Signature-Agent': f'sig1={SIGNATURE_AGENT}',
        'Signature-Input': f'sig1={params}',
        'Signature': f'sig1=:{signature}:',
    }


agent = Agent('{{ openai:medium }}', tools=[web_fetch_tool(per_request_headers=sign_web_bot_auth)])
```

The request's `Host` header is its host as the signature's `@authority` needs it: lowercase, with a non-default port and without the default one. The example sends `Signature-Agent` in the dictionary form the current draft requires. [Cloudflare's verifier](https://developers.cloudflare.com/bots/reference/bot-verification/web-bot-auth/#signature-agent-header) documents the earlier string form instead: send `Signature-Agent` as the quoted URL alone, and cover it as `"signature-agent"` without `;key="sig1"`, in both `Signature-Input` and the signature base.

The function can't set `Host`, which the tool always sets to the host the URL names, so returning one raises a `UserError`. That includes `request.headers | {...}`, which copies the request's `Host` into the result: return only the headers to add. From the first redirect that leaves the origin on, other than an `http` to `https` upgrade on the same host and default ports, the `Authorization`, `Cookie` and `Proxy-Authorization` headers it returns are dropped, as they are from `headers`. Any other header it returns goes to whatever host the request names, so check `request.url` before adding a credential to it. A `ValueError` or httpx error the function raises reaches the model as a retry that carries its message, in which the value in an `Illegal header value` or `Invalid header value` error from the HTTP client is replaced with `[redacted]`; any other exception, a returned `Host` or a return value that isn't a mapping included, ends the run.

To use the tool with the [`WebFetch`][pydantic_ai.capabilities.WebFetch] capability, pass it as `local=` and set `native=False`, since a provider's native fetch doesn't call the function. Pass any `allowed_domains` and `blocked_domains` to `web_fetch_tool` itself.

## Tavily Search Tool

!!! info
    Tavily is a paid service, but they have free credits to explore their product.

    You need to [sign up for an account](https://app.tavily.com/home) and get an API key to use the Tavily search tool.

The Tavily search tool allows you to search the web for information. It is built on top of the [Tavily API](https://tavily.com/).

### Installation

To use [`tavily_search_tool`][pydantic_ai.common_tools.tavily.tavily_search_tool], you need to install
[`pydantic-ai-slim`](install.md#slim-install) with the `tavily` optional group:

```bash
pip/uv-add "pydantic-ai-slim[tavily]"
```

### Usage

Here's an example of how you can use the Tavily search tool with an agent:

```py {title="tavily_search.py"}
import os

from pydantic_ai import Agent
from pydantic_ai.common_tools.tavily import tavily_search_tool

api_key = os.getenv('TAVILY_API_KEY')
assert api_key is not None

agent = Agent(
    '{{ openai:medium }}',
    tools=[tavily_search_tool(api_key)],
    instructions='Search Tavily for the given query and return the results.',
)

result = agent.run_sync('Tell me the top news in the GenAI world, give me links.')
print(result.output)
"""
Here are some of the top recent news articles related to GenAI:

1. How CLEAR users can improve risk analysis with GenAI – Thomson Reuters
   Read more: https://legal.thomsonreuters.com/blog/how-clear-users-can-improve-risk-analysis-with-genai/
   (This article discusses how CLEAR's new GenAI-powered tool streamlines risk analysis by quickly summarizing key information from various public data sources.)

2. TELUS Digital Survey Reveals Enterprise Employees Are Entering Sensitive Data Into AI Assistants More Than You Think – FT.com
   Read more: https://markets.ft.com/data/announce/detail?dockey=600-202502260645BIZWIRE_USPRX____20250226_BW490609-1
   (This news piece highlights findings from a TELUS Digital survey showing that many enterprise employees use public GenAI tools and sometimes even enter sensitive data.)

3. The Essential Guide to Generative AI – Virtualization Review
   Read more: https://virtualizationreview.com/Whitepapers/2025/02/SNOWFLAKE-The-Essential-Guide-to-Generative-AI.aspx
   (This guide provides insights into how GenAI is revolutionizing enterprise strategies and productivity, with input from industry leaders.)

Feel free to click on the links to dive deeper into each story!
"""
```

### Configuring Parameters

The `tavily_search_tool` factory accepts optional parameters that control search behavior. `max_results` is always developer-controlled and never appears in the LLM tool schema. Other parameters, when provided, are fixed for all searches and hidden from the LLM's tool schema. Parameters left unset remain available for the LLM to set per-call.

For example, you can lock in `max_results` and `include_domains` at tool creation time while still letting the LLM control `exclude_domains`:

```py {title="tavily_domain_filtering.py"}
import os

from pydantic_ai import Agent
from pydantic_ai.common_tools.tavily import tavily_search_tool

api_key = os.getenv('TAVILY_API_KEY')
assert api_key is not None

agent = Agent(
    '{{ openai:medium }}',
    tools=[tavily_search_tool(api_key, max_results=5, include_domains=['arxiv.org'])],
    instructions='Search for information and return the results.',
)

result = agent.run_sync(
    'Find recent papers about transformer architectures'
)
print(result.output)
"""
Here are some recent papers about transformer architectures from arxiv.org:

1. "Attention Is All You Need" - The foundational paper on the Transformer model.
2. "FlashAttention: Fast and Memory-Efficient Exact Attention" - Proposes an IO-aware attention algorithm.
"""
```

## SerpApi Search Tool

The SerpApi search tool returns organic web results via the [SerpApi Search API](https://serpapi.com/search-api).

### Usage

No extra installation is required. [Get a SerpApi API key](https://serpapi.com/users/sign_up) and set the `SERPAPI_API_KEY`
environment variable or pass `api_key` to [`serpapi_search_tool`][pydantic_ai.common_tools.serpapi.serpapi_search_tool].

```py {title="serpapi_search.py" test="skip - requires a SerpApi API key"}
from pydantic_ai import Agent
from pydantic_ai.common_tools.serpapi import serpapi_search_tool

agent = Agent(
    '{{ openai:medium }}',
    tools=[serpapi_search_tool()],
    instructions='Search the web and cite links from the results.',
)

result = agent.run_sync('Where can I find the Pydantic AI documentation?')
print(result.output)
```

The tool defaults to Google and returns up to five results. Use `engine` to select another SerpApi web search engine
that returns organic results, or `max_results` to change the limit. The model supplies only the search query.

## Exa Search Tool

!!! warning "Deprecated"
    The Exa common tools (`exa_search_tool`, `exa_find_similar_tool`, `exa_get_contents_tool`, `exa_answer_tool`, and `ExaToolset`) are deprecated and will be removed in v3.

    Use the [`ExaSearch`](https://pydantic.dev/docs/ai/harness/exa-search/) capability from the Pydantic AI Harness instead, which bundles web search, full-page retrieval, deep search, and an `ExaAgent` capability for long-running research:

    ```bash
    pip/uv-add "pydantic-ai-harness[exa]"
    ```

    ```py {title="exa_search.py"}
    from pydantic_ai_harness.exa import ExaSearch

    from pydantic_ai import Agent

    agent = Agent('{{ openai:medium }}', capabilities=[ExaSearch()])

    result = agent.run_sync('What are the latest developments in quantum computing?')
    print(result.output)
    #> Recent work focuses on error-corrected logical qubits.
    ```
