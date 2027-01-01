from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic_ai._agent_graph import _agent_graph_sleep  # pyright: ignore[reportPrivateUsage]
from pydantic_ai._fallback import (
    SPEC_FALLBACK_ERRORS,
    TRANSIENT_MODEL_ERRORS,
    FallbackChain,
    FallbackOn,
    FallbackPredicates,
    SpecFallbackError,
    jittered_backoff,
    spec_exception_types,
    spec_list,
)
from pydantic_ai._unsupported_settings import raise_warnings as raise_unsupported_setting_warnings
from pydantic_ai._utils import replace_no_init
from pydantic_ai.exceptions import (
    ContentFilterError,
    ModelAPIError,
    ModelEmptyResponseError,
    ModelHTTPError,
    OutputTokenLimitExceeded,
    RetryModelRequest,
    UsageLimitExceeded,
    UserError,
)
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import KnownModelName, Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.batch import BatchRequest, EncodedBatchRequest
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext

from .abstract import AbstractCapability, AgentModel, CapabilityOrdering

if TYPE_CHECKING:
    from pydantic_ai.agent.abstract import AbstractAgent
    from pydantic_ai.models import ModelRequestContext

__all__ = ('ModelFallback',)

_STREAMED_JUDGING_PATCH = 'pydantic_ai:model_fallback_judges_streamed_responses'
"""Patch ID marking durable histories in which `ModelFallback`'s response handlers judge a streamed response.

A streamed response they reject is followed by another attempt in a durable unit that a history recorded while
`ModelFallback` accepted streamed responses as is doesn't have, so a run recorded before replays without it.
"""


def _is_transient(error: BaseException) -> bool:
    """Whether `error` is one that waiting may fix, as `RetryOnModelErrors` treats it by default."""
    return isinstance(error, TRANSIENT_MODEL_ERRORS) and not (
        # The provider said retrying won't help, as `RetryOnModelErrors` heeds too.
        isinstance(error, ModelHTTPError) and error.provider_retry_hint is False
    )


@dataclass(init=False)
class ModelFallback(AbstractCapability[AgentDepsT]):
    """Attempt other models when the one serving a request fails or returns a rejected response.

    The chain is the model selected for the step followed by this capability's models, so it
    composes with an agent-level model and with
    [`SelectModel`][pydantic_ai.capabilities.SelectModel] rather than replacing them:

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import ModelFallback

    # Try gpt-6.1-sol, then Fable 5.1.
    agent = Agent('openai:gpt-6.1-sol', capabilities=[ModelFallback('anthropic:claude-fable-5-1')])

    # No agent model: the first candidate is used for the first attempt.
    agent = Agent(capabilities=[ModelFallback('openai:gpt-6.1-sol', 'anthropic:claude-fable-5-1')])
    ```

    A model already attempted this step is skipped, so listing the agent's own model as the first
    candidate is harmless rather than a wasted duplicate attempt.

    Each attempt re-runs
    [`prepare_model_request`][pydantic_ai.capabilities.AbstractCapability.prepare_model_request] for
    the candidate about to serve it, so the model's own message preparation and token counting, and
    any preparation a capability does there, are redone per model instead of inherited. (The built-in
    compaction capabilities still run once per step, in `before_model_request`.) The instructions and
    model settings, including capabilities'
    [`get_instructions`][pydantic_ai.capabilities.AbstractCapability.get_instructions] and
    [`get_model_settings`][pydantic_ai.capabilities.AbstractCapability.get_model_settings], are resolved
    again for each model after the first, with that model as `ctx.model`, and history records the ones
    the model that answered was sent. The request step itself is not repeated: `before_model_request`
    and `wrap_model_request` run once, and the model never sees a retry prompt.

    With `sticky=True`, a conversation that fell back stays on the model that answered, in later
    steps and later runs continuing its message history, so the provider's prompt cache keeps
    being hit and the failing model isn't asked first every step.

    With `passes` above 1, a request every model failed goes through the whole chain again, from its first model,
    after a backoff, so a brief outage of every candidate at once doesn't fail the run:

    ```python
    from pydantic_ai import Agent
    from pydantic_ai.capabilities import ModelFallback

    agent = Agent('openai:gpt-6.1-sol', capabilities=[ModelFallback('anthropic:claude-fable-5-1', passes=3)])
    ```

    Prefer this over [`FallbackModel`][pydantic_ai.models.fallback.FallbackModel] inside an agent.
    `FallbackModel` remains the way to get the same behavior from a bare
    [`Model`][pydantic_ai.models.Model], outside an agent run.
    """

    models: list[Model | KnownModelName | str]
    """The models to attempt, in order, after the one selected for the step."""

    sticky: bool
    """Whether a conversation stays on the model that last answered it after falling back."""

    passes: int
    """How many times a request goes through the whole chain before the agent gives up, the first time included."""

    initial_delay: float
    """Seconds to wait before the second pass through the chain; doubled for each pass after it."""

    max_delay: float
    """The longest wait before a pass through the chain, in seconds. A model whose `retry_after` is longer isn't waited for."""

    _predicates: FallbackPredicates = field(repr=False)
    _supplies_model: bool = field(repr=False)
    _default_model: Model | KnownModelName | str | None = field(repr=False)
    """The model a step uses when nothing selects one, as of the run's start: the agent's own, or this capability's first."""

    # Per-step state, reset whenever a new request step starts. Lives on the `for_run` copy so
    # concurrent runs of the same agent don't share a cursor.
    _step: int | None = field(repr=False)
    _remaining: list[Model | KnownModelName | str] = field(repr=False)
    """The candidates left to move on to, in order."""
    _attempted_models: list[Model] = field(repr=False)
    _attempted_ids: set[str] = field(repr=False)
    _chain: FallbackChain = field(repr=False)
    """This step's way down the chain. Its attempt log stays empty: the agent records the attempts."""
    _pin_checked: bool = field(repr=False)
    _moved: bool = field(repr=False)
    """Whether the next attempt is at a candidate this capability moved the request to."""
    _pass: int = field(repr=False)
    """Which pass through the chain the current attempt is in, counting from 1."""
    _pass_chain: list[Model | KnownModelName | str] = field(repr=False)
    """The chain as the first pass started it, which every later pass starts over from."""
    _pass_errors: int = field(repr=False)
    """How many of the chain's errors earlier passes raised, so the current pass's are the ones after them."""
    _pass_wait: float | None = field(repr=False)
    """The wait before the pass about to start, made when its first attempt is prepared."""

    def __init__(
        self,
        *models: Model | KnownModelName | str,
        fallback_on: FallbackOn = (
            ModelAPIError,
            ModelEmptyResponseError,
            ContentFilterError,
            OutputTokenLimitExceeded,
        ),
        sticky: bool = False,
        passes: int = 1,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
    ):
        """Initialize the fallback capability.

        Args:
            models: The models to attempt after the one selected for the request step. When the
                agent has no model of its own, the first of these is used for the first attempt.
            fallback_on: Conditions that trigger fallback to the next model. Defaults to
                `(ModelAPIError, ModelEmptyResponseError, ContentFilterError, OutputTokenLimitExceeded)`: any API
                error, any empty response the provider ended with an error, meaning one with `finish_reason='error'`
                and no text or tool call, any refusal, meaning a response with `finish_reason='content_filter'`, with
                or without partial text, and any response the output token limit cut off, meaning one with
                `finish_reason='length'`.
                [`ContentFilterError`][pydantic_ai.exceptions.ContentFilterError] and
                [`OutputTokenLimitExceeded`][pydantic_ai.exceptions.OutputTokenLimitExceeded] are only raised after a
                response is accepted, so in `fallback_on` they stand for that response, and
                [`ModelEmptyResponseError`][pydantic_ai.exceptions.ModelEmptyResponseError] also stands for an empty
                `finish_reason='error'` response, which the agent would otherwise send the retry prompt, or, when the
                output type allows `None`, accept as `None`. Leave `ContentFilterError` out to accept refusals
                instead: an empty one ends the run with
                `ContentFilterError`, and one with text is the output. Leave `OutputTokenLimitExceeded` out to accept
                cut-off responses, as when `max_tokens` is a deliberate cap: cut-off text is then the output. Naming
                [`UnsupportedSettingWarning`][pydantic_ai.exceptions.UnsupportedSettingWarning] moves on from a model
                that would ignore a setting the request relies on, like `stop_sequences`, before anything is sent,
                instead of sending the request without it. Accepts:

                - A tuple of exception types: `(ModelRateLimitError, ModelUnavailableError)`
                - An exception handler (sync or async): `lambda exc: isinstance(exc, MyError)`
                - A response handler (sync or async): `def check(r: ModelResponse) -> bool`
                - A sequence mixing all of the above: `[ModelAPIError, exc_handler, response_handler]`

                Handler type is auto-detected by inspecting type hints on the first parameter.
                If the first parameter is hinted as `ModelResponse`, it's a response handler.
                Otherwise (including untyped handlers and lambdas), it's an exception handler.

                Response handlers judge a streamed response once the consumer has read it to the end, and
                the next model's response streams after the rejected one. A stream the consumer stopped
                reading or cancelled before it ended, or that [`run_stream()`][pydantic_ai.agent.AbstractAgent.run_stream]
                is streaming, is accepted as is, with a `UserWarning`. A stream that fails to open, or whose provider
                reports an error before its first event, still falls back. A streamed refusal or cut-off
                response is accepted, as is an empty `finish_reason='error'` one: only response handlers judge a
                streamed response.
            sticky: Whether a conversation that fell back keeps using the candidate that answered,
                instead of starting each request step from the model selected for it. The agent records
                the model that answered as the response's `model_id`, and the attempts that failed before
                it as `failed_attempts`, so this also holds for a later run continuing that history. Only a
                fallback makes the conversation sticky: an answer from a candidate chosen for its run doesn't,
                whether it came on the first attempt or after attempts of `kind='retry'`, like those
                `RetryOnModelErrors` makes. It only replaces the agent's default model: a model passed to
                `run(model=...)` or `override(model=...)`, or selected by another capability, such as
                `SelectModel`, is still attempted first. If the sticky candidate fails, the chain moves on
                to the models after it, then the step's own model and the models before it.
            passes: How many times a request goes through the whole chain, the first time included. When every model
                in the chain failed, and at least one with an error waiting may fix, one in
                [`TRANSIENT_MODEL_ERRORS`][pydantic_ai.capabilities.TRANSIENT_MODEL_ERRORS], the next pass starts
                over from the model the first pass started with, after a wait, and tries every model again. A pass
                that failed only on other errors, like an authentication error or a refusal, would fail the same way
                again, so it isn't followed by another. The default `1` gives up after one pass. Once the last pass
                fails, the agent raises what a single pass would, such as a
                [`FallbackExceptionGroup`][pydantic_ai.exceptions.FallbackExceptionGroup], holding the errors of
                every pass and listing all their attempts. The agent attempts a request at most 100 times across all
                its models and passes, after which it raises a `UserError` rather than the last error.
            initial_delay: Seconds to wait before the second pass. The wait doubles for each pass after it, up to
                `max_delay`, and a random part of up to half of it is taken off, as
                [`RetryOnModelErrors`][pydantic_ai.capabilities.RetryOnModelErrors] does between attempts. When a model
                in the pass that failed asked to wait longer in its error's
                [`retry_after`][pydantic_ai.exceptions.ModelAPIError.retry_after], the shortest such wait is used
                instead, so the model that recovers first is tried again as soon as it can. When a model in that pass
                failed without a `retry_after`, the backoff alone is waited, as it may have recovered by then. A
                `retry_after` above `max_delay` is left out, as that model can't recover in time, and no pass is started
                when every model that may recover asked for more than `max_delay`, or when the wait would end after the
                run's [deadline][pydantic_ai.tools.RunContext.deadline]. The wait goes through the agent's sleep, which
                a durable execution engine replaces with a durable timer.
            max_delay: The longest wait before a pass, in seconds. As for `RetryOnModelErrors`, a model whose
                `retry_after` is longer isn't waited for.
        """
        super().__init__()
        if not models:
            raise UserError('`ModelFallback` requires at least one model to fall back to.')
        if passes < 1:
            raise UserError(f'`ModelFallback` `passes` must be at least 1, got {passes!r}.')
        if initial_delay < 0 or max_delay < 0:
            raise UserError('`ModelFallback` `initial_delay` and `max_delay` must not be negative.')
        self.models = list(models)
        self.sticky = sticky
        self.passes = passes
        self.initial_delay = initial_delay
        self.max_delay = max_delay
        self._predicates = FallbackPredicates.parse(
            fallback_on,
            owner='ModelFallback',
            default='(ModelAPIError, ModelEmptyResponseError, ContentFilterError, OutputTokenLimitExceeded)',
            judges_settings=True,
        )
        self._supplies_model = False
        self._default_model = None
        self._step = None
        self._remaining = list(self.models)
        self._attempted_models = []
        self._attempted_ids = set()
        self._chain = self._new_chain()
        self._pin_checked = False
        self._moved = False
        self._pass = 1
        self._pass_chain = []
        self._pass_errors = 0
        self._pass_wait = None

    def get_ordering(self) -> CapabilityOrdering:
        # Innermost so a rejected attempt is judged before any other capability's
        # `after_model_request` sees it: the chain there runs innermost-first and a raise
        # short-circuits it, so outer hooks — instrumentation included — only ever observe the
        # response that was finally accepted.
        return CapabilityOrdering(position='innermost')

    def for_agent(self, agent: AbstractAgent[AgentDepsT, Any]) -> ModelFallback[AgentDepsT]:
        """Decide whether this capability also has to supply the agent's model.

        A capability's model contribution outranks the agent's own default, so contributing
        unconditionally would silently redirect `Agent(model, capabilities=[ModelFallback(...)])` to the
        first fallback candidate instead of falling back *to* it. Only step in when the agent has no
        model of its own — a run-level `model=` or `override(model=)` outranks a contribution
        anyway, so those keep working either way.
        """
        return replace_no_init(self, _supplies_model=agent.model is None)

    def get_wrapper_model(self, model: Model) -> Model | None:
        """With `UnsupportedSettingWarning` in `fallback_on`, have each attempt's model raise the warning it would emit."""
        if not self._predicates.unsupported_setting:
            return None
        return _JudgingSettingsModel(model)

    def get_model(self) -> AgentModel[AgentDepsT] | None:
        if not self._supplies_model:
            return None
        # Returned unresolved so `resolve_model_id` capabilities get their say, exactly as they
        # would for a model passed to `Agent`.
        return self.models[0]

    def _model_is_default(self) -> bool:
        # A stand-in for the agent's missing model: another capability's selection, such as
        # `SelectModel`'s, outranks it rather than being overridden by it.
        return True

    async def for_run(self, ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT]:
        """Return a fresh copy so each run tracks its own chain position."""
        # The agent's model as the run sees it: since this capability was attached, the agent may have inferred it
        # from a name, or it may have been reassigned.
        agent_model = ctx.agent.model if ctx.agent is not None else None
        return replace_no_init(
            self,
            _default_model=self.models[0] if agent_model is None else agent_model,
            _step=None,
            _remaining=list(self.models),
            _attempted_models=[],
            _attempted_ids=set(),
            _chain=self._new_chain(),
            _pin_checked=False,
            _moved=False,
            _pass=1,
            _pass_chain=[],
            _pass_errors=0,
            _pass_wait=None,
        )

    async def prepare_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        """Note the model about to be attempted, routing the step to the candidate the conversation is pinned to.

        That's the candidate that started a suspended response being resumed, or, with `sticky`, the one
        that last answered. Every attempt is noted here, whichever capability asked for it, so a model
        that was already attempted this step is never picked again.
        """
        # Keyed on `run_step` rather than `request_context.attempt`, so the chain still starts over for a new step
        # when another capability asked for its first extra attempt.
        if self._step != ctx.run_step:
            self._step = ctx.run_step
            self._remaining = list(self.models)
            self._attempted_models = []
            self._attempted_ids = set()
            self._chain = self._new_chain()
            self._pin_checked = False
            self._moved = False
            self._pass = 1
            self._pass_chain = []
            self._pass_errors = 0
            self._pass_wait = None
        # Read by a `RetryOnModelErrors`' `prepare_model_request`, which runs after this one, so the first attempt of a
        # new pass gets a fresh budget even at the model the last pass ended on.
        request_context._new_fallback_pass = self._pass_wait is not None  # pyright: ignore[reportPrivateUsage]
        if self._pass_wait is not None:
            # Waited here rather than in the hook that started the pass, so the agent has already recorded the last
            # attempt of the pass before as ending when its model failed. The next attempt is timed from after this
            # hook, and a `RetryOnModelErrors`' `request_timeout` from its own `prepare_model_request`, which runs
            # after this one. Through the agent graph's sleep, which a durable execution engine replaces with its own
            # durable timer.
            delay, self._pass_wait = self._pass_wait, None
            await _agent_graph_sleep(delay)
        if not self._pin_checked:
            self._pin_checked = True
            if (pinned := self._pinned_candidate(request_context)) is not None:
                self._remaining, candidate = pinned
                if candidate is not None:
                    # Send the step to the pinned candidate instead, before anything is sent.
                    self._moved = True
                    raise RetryModelRequest(candidate)
        moved, self._moved = self._moved, False
        if moved and self._already_attempted(request_context.model):
            # A candidate given as a string, which the agent resolved only now, turned out to be a model already
            # attempted this step, like the step's own model under an alias.
            raise self._advance(ctx)
        if not self._pass_chain:
            # Where a later pass starts over: this first attempt's model, by the ID it was selected by if it has one,
            # so the agent resolves it the same way again, then the candidates the first pass would move on to.
            self._pass_chain = [request_context.model_id or request_context.model, *self._remaining]
        self._attempted_models.append(request_context.model)
        if request_context.model_id is not None:
            self._attempted_ids.add(request_context.model_id)
        return request_context

    async def on_model_request_error(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        error: Exception,
    ) -> ModelResponse:
        if isinstance(error, UsageLimitExceeded):
            # The run's own limit stopped the request, which no other model would change, whatever `fallback_on` says.
            raise error
        if not await self._chain.falls_back(error):
            raise error
        raise self._advance(ctx)

    async def after_model_request(
        self,
        ctx: RunContext[AgentDepsT],
        *,
        request_context: ModelRequestContext,
        response: ModelResponse,
    ) -> ModelResponse:
        if request_context.streaming and not request_context._stream_reattemptable:  # pyright: ignore[reportPrivateUsage]
            # The consumer stopped reading the stream, cancelled it before it ended, or reads it with `run_stream()`,
            # so no other attempt can be streamed to it.
            self._chain.warn_if_streamed_responses_unjudged()
            return response
        # A streamed response is judged once the consumer has read it, and the next model's response streams after it.
        if not await self._chain.falls_back(response, streamed=request_context.streaming):
            # A suspended response's continuation, in this run or a later one that resumes it, goes back to the
            # model that started the provider-side job, which the agent records as the response's `model_id`.
            return response
        # Imported when asked: the module loads `durable_exec`, which the benchmark classifier doesn't track.
        from pydantic_ai.durable_exec._patches import replay_patched

        if request_context.streaming and not await replay_patched(ctx, _STREAMED_JUDGING_PATCH):
            # A durable run recorded while streamed responses were accepted as is replays that way.
            self._chain.rejected_responses.pop()
            self._chain.warn_if_streamed_responses_unjudged()
            return response
        # The core records a rejected response's tokens and cost before the next attempt, so a
        # rejected generation is still paid for in `RunUsage` even though it never enters history,
        # and records the attempt on the response that answers, as `FallbackModel` does.
        raise self._advance(ctx)

    def _new_chain(self) -> FallbackChain:
        return FallbackChain(self._predicates, owner='ModelFallback')

    def _pinned_candidate(
        self, request_context: ModelRequestContext
    ) -> tuple[list[Model | KnownModelName | str], Model | str | None] | None:
        """Where in the chain this step is pinned, if the conversation is pinned to one of this capability's models.

        Returns the candidates to move on to should the pinned one fail, and the candidate to move the request to, or
        `None` when the step's model already is the pinned one.
        """
        messages = request_context.messages
        step_id = _pin_id(request_context.model_id or request_context.model)
        if messages and isinstance(last := messages[-1], ModelResponse) and last.state == 'suspended':
            # A resumed suspended response started by one of this capability's models. Should its continuation fail,
            # the chain moves on from that model, like it would have when the job was started, instead of starting
            # over with a model that would just start another. That holds whether or not the step's model already is
            # that model. A response started by a model outside the chain continues on the step's model.
            if (index := self._index_of(last.model_id)) is None:
                return None
            # Otherwise the step would continue a provider-side job on a model other than the one that started it.
            return self.models[index + 1 :], None if last.model_id == step_id else self.models[index]
        if not (self.sticky and self._is_default_model(request_context)):
            return None
        sticky_id = _fallen_back_to(messages)
        # A conversation the step's own model answered last, or a model that's no longer a candidate, starts as usual.
        if sticky_id is None or sticky_id == step_id or (index := self._index_of(sticky_id)) is None:
            return None
        # Should the sticky candidate fail, the chain goes on from there and comes back around to the step's model, so
        # sticking to a candidate never leaves a model untried that the chain would otherwise have attempted.
        return [*self.models[index + 1 :], request_context.model, *self.models[:index]], self.models[index]

    def _index_of(self, model_id: str | None) -> int | None:
        """The index among `models` of the candidate a response's `model_id` identifies, if any."""
        return next((index for index, candidate in enumerate(self.models) if _pin_id(candidate) == model_id), None)

    def _is_default_model(self, request_context: ModelRequestContext) -> bool:
        """Whether the step's model is the one used when nothing selects one, which `sticky` may replace."""
        default = self._default_model
        if isinstance(default, Model):
            return _is_or_wraps(request_context.model, default)
        return default is not None and request_context.model_id == default

    def _advance(self, ctx: RunContext[AgentDepsT]) -> RetryModelRequest:
        """Return the exception that moves to the next untried candidate, or the next pass, or the aggregated failure."""
        while self._remaining:
            candidate = self._remaining.pop(0)
            if not self._already_attempted(candidate):
                self._moved = True
                return RetryModelRequest(candidate)
        if self._pass < self.passes and self._waiting_may_help() and (delay := self._pass_delay(ctx)) is not None:
            # Waited before the pass's first attempt (see `prepare_model_request`), once the agent recorded this one.
            self._pass_wait = delay
            self._pass += 1
            self._pass_errors = len(self._chain.exceptions)
            first, *self._remaining = self._pass_chain
            self._attempted_models = []
            self._attempted_ids = set()
            self._moved = True
            return RetryModelRequest(first)
        # The attempts are the agent's to list, as it made them: it records each failed one, and
        # lists them on this group once it ends the request.
        self._chain.exhausted()

    def _waiting_may_help(self) -> bool:
        """Whether a model in the pass that failed raised an error that waiting may fix, so another pass may succeed.

        A pass that failed only on errors like an authentication error, a refusal or a rejected response would fail
        the same way again.
        """
        return any(_is_transient(error) for error in self._chain.exceptions[self._pass_errors :])

    def _pass_delay(self, ctx: RunContext[AgentDepsT]) -> float | None:
        """How long to wait before the next pass, or `None` if no model can recover in time.

        A `retry_after` above `max_delay` is left out, as `RetryOnModelErrors` doesn't retry such an error either: that
        model can't recover in time, but another one in the pass may. The pass waits for the shortest of the rest, so
        the model that recovers first is tried again as soon as it can, and for no less than the backoff. A transient
        error without a `retry_after` may have recovered by the end of the backoff, so then the backoff alone is waited.
        When every transient error asked for more than `max_delay`, or the run would time out first, there is no next
        pass.
        """
        retry_afters: list[float | None] = [
            error.retry_after if isinstance(error, ModelAPIError) else None
            for error in self._chain.exceptions[self._pass_errors :]
            if _is_transient(error)
        ]
        in_time = [retry_after for retry_after in retry_afters if retry_after is None or retry_after <= self.max_delay]
        if not in_time:
            return None
        delay = jittered_backoff(
            ctx, self._pass, initial_delay=self.initial_delay, max_delay=self.max_delay, key=f'pass:{self._pass}'
        )
        given = [retry_after for retry_after in in_time if retry_after is not None]
        if given and len(given) == len(in_time):
            delay = max(delay, min(given))
        if (remaining := ctx.remaining_time()) is not None and delay >= remaining:
            return None
        return delay

    def _already_attempted(self, candidate: Model | KnownModelName | str) -> bool:
        if isinstance(candidate, Model):
            # The attempted model may be wrapped by now, e.g. by a durable-execution capability.
            return any(_is_or_wraps(attempted, candidate) for attempted in self._attempted_models)
        return candidate in self._attempted_ids

    @classmethod
    def from_spec(
        cls,
        models: KnownModelName | str | Sequence[KnownModelName | str],
        *,
        fallback_on: SpecFallbackError | Sequence[SpecFallbackError] = (
            'ModelAPIError',
            'ModelEmptyResponseError',
            'ContentFilterError',
            'OutputTokenLimitExceeded',
        ),
        sticky: bool = False,
        passes: int = 1,
        initial_delay: float = 1.0,
        max_delay: float = 30.0,
    ) -> ModelFallback[Any]:
        """Build from an agent spec, which names the models and the exceptions to fall back on.

        Model names are kept as given and resolved when the agent attempts them, as a model name passed to
        `ModelFallback(...)` is, so a [`ResolveModelId`][pydantic_ai.capabilities.ResolveModelId] capability's
        aliases work in a spec too. `fallback_on` takes the names of exception classes in
        [`pydantic_ai.exceptions`][pydantic_ai.exceptions] that subclass
        [`ModelAPIError`][pydantic_ai.exceptions.ModelAPIError], `ContentFilterError`, `OutputTokenLimitExceeded`
        or `UnsupportedSettingWarning`; exception and response handlers can only be passed to `ModelFallback(...)`
        directly.

        YAML form:

            capabilities:
              - ModelFallback: [anthropic:claude-opus-5-5, openai:gpt-6.1-sol]
              - ModelFallback:
                  models: [anthropic:claude-opus-5-5]
                  fallback_on: [ModelRateLimitError, ModelUnavailableError]
                  sticky: true
                  passes: 3
        """
        # Spec arguments reach here unvalidated: the annotations above are what the published spec schema
        # advertises, not something that rejects other values on the way in.
        given_models = spec_list(models, owner='ModelFallback', param='models')
        model_names = [model for model in given_models if isinstance(model, str)]
        if len(model_names) != len(given_models):
            invalid = [model for model in given_models if not isinstance(model, str)]
            raise UserError(f'`ModelFallback` in an agent spec takes model names, got {invalid!r}.')
        error_types = spec_exception_types(
            fallback_on, SPEC_FALLBACK_ERRORS, owner='ModelFallback', param='fallback_on'
        )
        return cls(
            *model_names,
            fallback_on=error_types,
            sticky=sticky,
            passes=passes,
            initial_delay=initial_delay,
            max_delay=max_delay,
        )


@dataclass(init=False)
class _JudgingSettingsModel(WrapperModel):
    """Raises the `UnsupportedSettingWarning` its model would emit for a request, so `ModelFallback` moves on from it.

    The warning is raised before anything is sent, as the attempt's error, so the agent records it as a failed attempt.
    """

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        with raise_unsupported_setting_warnings():
            return await super().request(messages, model_settings, model_request_parameters)

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        async with AsyncExitStack() as stack:
            # Only while the stream is opened, which is when the model prepares the request.
            with raise_unsupported_setting_warnings():
                response = await stack.enter_async_context(
                    super().request_stream(messages, model_settings, model_request_parameters, run_context)
                )
            yield response

    async def batch_encode(self, request: BatchRequest) -> EncodedBatchRequest:
        # Under `BatchModelRequests`, the model prepares the request here instead of in `request`.
        with raise_unsupported_setting_warnings():
            return await super().batch_encode(request)


def _pin_id(model: Model | str) -> str:
    """How a candidate is identified in a response's `model_id`: the string it was given as, or its `model_id`."""
    return model if isinstance(model, str) else model.model_id


def _fallen_back_to(messages: Sequence[ModelMessage]) -> str | None:
    """The model the conversation fell back to, if the latest answers all came from it since it was fallen back to.

    That's the `model_id` of the latest responses, as long as one of them was reached by falling back, as the
    attempts that failed before it record. Answers from a model chosen for its run, like with `run(model=...)`, with
    no attempt failing before them, don't make the conversation stick to it. Neither does an answer from a model that
    failed and then answered on a retry of its own, which `RetryOnModelErrors` records as a `'retry'` attempt: the
    conversation never moved on to another model, so there is nothing to stick to.
    """
    model_id: str | None = None
    for message in reversed(messages):
        if not isinstance(message, ModelResponse):
            continue
        if model_id is None:
            model_id = message.model_id
        if message.model_id is None or message.model_id != model_id:
            return None
        if any(attempt.kind == 'fallback' for attempt in message.failed_attempts or []):
            return model_id
    return None


def _is_or_wraps(model: Model, candidate: Model) -> bool:
    while True:
        if model is candidate:
            return True
        if not isinstance(model, WrapperModel):
            return False
        model = model.wrapped
