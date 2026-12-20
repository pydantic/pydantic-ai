"""Usage, Responses finish reasons, status and refusals, input transformations, logprobs and compaction items."""

from __future__ import annotations as _annotations

from typing import Any, Literal

from openai.types import chat, responses
from openai.types.chat import ChatCompletionChunk, chat_completion_token_logprob
from openai.types.completion_usage import CompletionUsage
from openai.types.responses import ResponseCompactionItem
from openai.types.responses.response import InputTransformation
from openai.types.responses.response_status import ResponseStatus

from ... import usage
from ..._gateway_cost import parse_cost
from ..._instrumentation import add_input_transformations_event
from ..._utils import is_str_dict as _is_str_dict
from ...messages import STANDING_PROMPT_PLANTED_KEY, CompactionPart, FinishReason, ModelResponseState

RESPONSES_FINISH_REASON_MAP: dict[
    Literal['max_output_tokens', 'max_messages', 'content_filter', 'steered', 'reasoning_deadline_exceeded']
    | ResponseStatus,
    FinishReason,
] = {
    'max_output_tokens': 'length',
    # A persistent reasoning turn ran out of time: https://developers.openai.com/api/docs/guides/persistent-reasoning
    'reasoning_deadline_exceeded': 'length',
    'content_filter': 'content_filter',
    'completed': 'stop',
    'cancelled': 'error',
    'failed': 'error',
}


def report_input_transformations(transformations: list[InputTransformation]) -> list[dict[str, object]]:
    """Report the reasoning items OpenAI withheld on the current span, and return them for `provider_details`.

    On newer models, the Responses API drops a replayed reasoning item whose earlier conversation changed
    (in testing, also one from another model) and lists it in `input_transformations`. Nothing else in
    the response says the model answered without that reasoning. `provider_details` keeps it inspectable
    after the run; the span event surfaces it in the trace, on the model request that lost it.
    """
    reported: list[dict[str, object]] = [transformation.model_dump(mode='json') for transformation in transformations]
    add_input_transformations_event('openai', reported)
    return reported


def response_status_to_state(status: ResponseStatus | None, *, background: bool) -> ModelResponseState:
    """Map a Responses API status to a `ModelResponseState`.

    Only genuine background jobs (`response.background`) suspend on a pending status: they can be
    resumed server-side via `retrieve(..., starting_after=...)`. A foreground stream also emits
    `in_progress`/`queued` statuses while it runs, but it isn't resumable, so a pending status there
    means the response is merely `'incomplete'` (still streaming, or ended without a terminal event) —
    marking it `'suspended'` would send the continuation loop off to `retrieve` a non-background job.
    """
    if status in ('queued', 'in_progress'):
        return 'suspended' if background else 'incomplete'
    return 'complete'


def response_refusal(response: responses.Response) -> str | None:
    """The text of the last refusal in a Responses API response's output messages, if any."""
    refusals = [
        content.refusal
        for item in response.output
        if isinstance(item, responses.ResponseOutputMessage) and item.type == 'message'
        for content in item.content
        if isinstance(content, responses.ResponseOutputRefusal)
    ]
    return refusals[-1] if refusals else None


# Convert logprobs to a serializable format
def map_logprobs(
    logprobs: list[chat_completion_token_logprob.ChatCompletionTokenLogprob]
    | list[responses.response_output_text.Logprob]
    | list[responses.response_text_done_event.Logprob],
) -> list[dict[str, Any]]:
    # The SDK's `output_text.done` logprob types don't declare the `bytes` the API sends, but keep it as an extra field.
    return [
        {
            'token': lp.token,
            'bytes': getattr(lp, 'bytes', None),
            'logprob': lp.logprob,
            'top_logprobs': [
                {
                    'token': tlp.token,
                    'bytes': getattr(tlp, 'bytes', None),
                    'logprob': tlp.logprob,
                }
                for tlp in (lp.top_logprobs or [])
            ],
        }
        for lp in logprobs
    ]


def map_compaction_item(
    item: ResponseCompactionItem, system: str, *, standing_prompt_planted: bool = False
) -> CompactionPart:
    """Convert an OpenAI `ResponseCompactionItem` to a `CompactionPart`.

    `standing_prompt_planted` stamps the part as minted by our own `responses.compact` call,
    whose input window explicitly plants the standing prompt — the provenance that lets the trim
    rely on the compaction item's retention instead of re-sending the standing prompt (see
    `_trim_messages_before_compaction`). Compaction items arriving in ordinary responses are left
    unstamped: their window may itself have relied on an earlier item's retention, and retention
    is only reliable for a single hop.
    """
    provider_details = item.model_dump()
    if standing_prompt_planted:
        provider_details[STANDING_PROMPT_PLANTED_KEY] = True
    return CompactionPart(
        content=None,
        id=item.id,
        encrypted_content=item.encrypted_content,
        provider_name=system,
        provider_details=provider_details,
    )


def billed_web_searches(
    response: chat.ChatCompletion | ChatCompletionChunk | responses.Response | responses.CompactedResponse,
) -> int:
    """Return the number of billed native web searches in a Responses API response.

    OpenAI bills native web search per search action (see
    <https://developers.openai.com/api/docs/guides/tools-web-search>) but doesn't report the count in `usage`.
    Newer responses carry it as `tool_usage.web_search.num_requests`, an extra field on older SDKs and a typed one on
    newer SDKs, so it's read through `model_dump`. Older responses don't carry it, so fall back to counting `search`
    actions. Reasoning models also emit `open_page` and `find_in_page` actions, which aren't billed as searches, and
    OpenAI can return a `web_search_call` item without any action, which isn't counted either. A streamed
    `in_progress` or `queued` snapshot returns 0: its searches are counted again from the terminal event's response.
    """
    if not isinstance(response, responses.Response) or response.status in ('in_progress', 'queued'):
        return 0
    match response.model_dump(include={'tool_usage'}).get('tool_usage'):
        case {'web_search': {'num_requests': int() as num_requests}}:
            return num_requests
        case _:
            return sum(
                1
                for item in response.output
                if isinstance(item, responses.ResponseFunctionWebSearch)
                and (action := item.action)
                and action.type == 'search'
            )


def unmeasured_usage(web_search_requests: int) -> usage.RequestUsage:
    """The usage of a response that reported none, with the web searches it billed."""
    if web_search_requests:
        return usage.RequestUsage(
            unmeasured_requests=1,
            web_searches=web_search_requests,
            details={'web_search_requests': web_search_requests},
        )
    return usage.RequestUsage(unmeasured_requests=1)


def map_usage(
    response: chat.ChatCompletion | ChatCompletionChunk | responses.Response | responses.CompactedResponse,
    provider: str,
    provider_url: str,
    model: str,
    *,
    bills_web_searches: bool = True,
    reports_cost: bool = False,
) -> usage.RequestUsage:
    """Map a response's usage.

    `bills_web_searches=False` is for an endpoint that bills none of the native web searches in its response.
    `reports_cost=True` lifts the response's flat `usage.cost` (e.g. LiteLLM's) into `RequestUsage.cost`.
    """
    response_usage = response.usage
    web_search_requests = billed_web_searches(response) if bills_web_searches else 0
    if response_usage is None:
        return unmeasured_usage(web_search_requests)

    usage_data = response_usage.model_dump(exclude_none=True)
    details = {
        k: v
        for k, v in usage_data.items()
        if k not in {'prompt_tokens', 'completion_tokens', 'input_tokens', 'output_tokens', 'total_tokens'}
        if not (reports_cost and k == 'cost')
        if isinstance(v, int) and not isinstance(v, bool)
    }
    response_data = dict(model=model, usage=usage_data)
    if isinstance(response_usage, responses.ResponseUsage):
        api_flavor = 'responses'
        input_tokens_details = usage_data.get('input_tokens_details')
        details.update(responses_usage_details(response_usage, web_search_requests))
    else:
        api_flavor = 'chat'
        input_tokens_details = usage_data.get('prompt_tokens_details')

        if response_usage.completion_tokens_details is not None:
            details.update(response_usage.completion_tokens_details.model_dump(exclude_none=True))

    request_usage = usage.RequestUsage.extract(
        response_data,
        provider=provider,
        provider_url=provider_url,
        provider_fallback='openai',
        api_flavor=api_flavor,
        details=details,
    )
    if reports_cost:
        _lift_reported_cost(request_usage, response_usage)
    # genai-prices prices `web_searches` straight off the usage object (its OpenAI extractors have no mapping
    # for it since the count never appears in the wire `usage`), so lift the count found above.
    # It isn't a declared field, so it's set the way `RequestUsage.__init__` sets extra units.
    if web_search_requests:
        setattr(request_usage, 'web_searches', web_search_requests)
    # genai-prices maps OpenAI's nested `cache_write_tokens` on the `openai` extractors as of
    # https://github.com/pydantic/genai-prices/pull/463 (in 0.1.4), but not every OpenAI-compatible
    # provider's extractor does — Azure's still omits it — so lift it manually here.
    # TODO: Remove this block once those remaining extractors map it. Check `prices/providers/azure.yml`.
    if _is_str_dict(input_tokens_details):
        cache_write_tokens = input_tokens_details.get('cache_write_tokens')
        if isinstance(cache_write_tokens, int):
            request_usage.cache_write_tokens = cache_write_tokens
    return request_usage


def _lift_reported_cost(request_usage: usage.RequestUsage, response_usage: object) -> None:
    """Use the provider's flat `usage.cost` when it parses, as LiteLLM reports it in its final streaming chunk."""
    if (cost := parse_cost(getattr(response_usage, 'cost', None))) is not None:
        request_usage.cost = cost


def add_reasoning_tokens_omitted_from_completion_tokens(
    request_usage: usage.RequestUsage, response_usage: CompletionUsage | None
) -> None:
    """Count the reasoning tokens a Chat Completions `usage` reports only in `total_tokens` as output.

    For a model whose profile sets `openai_chat_completion_tokens_omit_reasoning`. The gap between `total_tokens` and
    `prompt_tokens + completion_tokens` becomes output and reasoning tokens, as `completion_tokens_details` would
    report them. Usage that carries `completion_tokens_details`, or has no positive gap, is left as reported.
    """
    match response_usage:
        case CompletionUsage(
            prompt_tokens=int() as prompt_tokens,
            completion_tokens=int() as completion_tokens,
            total_tokens=int() as total_tokens,
            completion_tokens_details=None,
        ) if total_tokens > prompt_tokens + completion_tokens:
            reasoning_tokens = total_tokens - prompt_tokens - completion_tokens
        case _:
            return
    request_usage.output_tokens += reasoning_tokens
    request_usage.output_reasoning_tokens += reasoning_tokens
    request_usage.details['reasoning_tokens'] = reasoning_tokens


def responses_usage_details(response_usage: responses.ResponseUsage, web_search_requests: int) -> dict[str, int]:
    """The usage details only the Responses API reports: reasoning tokens, and the web searches billed."""
    details: dict[str, int] = {}
    if getattr(response_usage, 'output_tokens_details', None) is not None:
        details['reasoning_tokens'] = getattr(response_usage.output_tokens_details, 'reasoning_tokens', 0)
    else:
        details['reasoning_tokens'] = 0

    if web_search_requests:
        details['web_search_requests'] = web_search_requests
    return details
